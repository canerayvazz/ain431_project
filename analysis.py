"""
Batch dataset analysis: UCF inference + Grad-CAM + LIME + faithfulness metrics → ``results.csv``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Tuple

import pandas as pd
import torch
from tqdm import tqdm

from dataset_loader import load_samples
from inference import UCFInference, _project_root
from xai import (
    create_predict_fn,
    generate_heatmap,
    generate_lime_explanation,
    get_target_layer,
    load_rgb01,
    save_heatmap_outputs,
)
from xai_metrics import compare_saliency_maps, evaluate_explanation


def run_analysis(
    dataset_path: str | Path,
    output_dir: str | Path,
    n_samples: int = 100,
    *,
    weights_path: str | Path | None = None,
    config_path: str | Path | None = None,
    seed: int = 42,
    lime_samples: int = 200,
    metric_steps: int = 8,
    skip_lime: bool = False,
) -> pd.DataFrame:
    """
    Load ``n_samples`` real + ``n_samples`` fake images, run inference, Grad-CAM, LIME,
    faithfulness metrics, save artifacts and ``results.csv``.

    ``n_samples`` is **per class** (100 → 200 rows total).
    """
    root = _project_root()
    weights_path = Path(weights_path or root / "DeepfakeBench" / "training" / "pretrained" / "ucf_best.pth")
    config_path = Path(config_path or root / "DeepfakeBench" / "training" / "config" / "detector" / "ucf.yaml")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = output_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    samples = load_samples(dataset_path, n_real=n_samples, n_fake=n_samples, seed=seed)

    inf = UCFInference(weights_path=weights_path, config_path=config_path)
    target_layer = get_target_layer(inf.model)
    mean = tuple(float(x) for x in inf.config["mean"])
    std = tuple(float(x) for x in inf.config["std"])
    predict_fn = create_predict_fn(
        inf.model,
        inf.device,
        mean=mean,
        std=std,
        resolution=inf._resolution,
    )

    rows: list[dict[str, Any]] = []

    for i, sample in enumerate(
        tqdm(samples, desc="Analyzing", unit="img", dynamic_ncols=True),
        start=1,
    ):
        src = Path(sample["path"])
        true_label = sample["label"]

        stem_safe = src.stem.replace(" ", "_")[:80]
        suffix = src.suffix.lower() if src.suffix else ".png"
        unique = artifacts / f"{i:05d}__{stem_safe}{suffix}"
        shutil.copy2(src, unique)

        pred = inf.predict(unique)
        predicted_label = pred["label"]
        confidence = float(pred["confidence"])
        target_cat = 1 if predicted_label == "fake" else 0

        tensor = inf.preprocess(unique).to(inf.device)
        rgb01 = load_rgb01(unique, inf._resolution)

        grad_hm, grad_ov = generate_heatmap(
            inf.model,
            tensor,
            target_layer,
            target_category=target_cat,
            denorm_mean=mean,
            denorm_std=std,
        )
        _, _, grad_over_path = save_heatmap_outputs(
            unique, grad_hm, grad_ov, artifacts, prefix="gradcam"
        )

        row: dict[str, Any] = {
            "image_path": str(src.resolve()),
            "true_label": true_label,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "gradcam_overlay_path": str(grad_over_path.resolve()),
        }

        grad_metrics = evaluate_explanation(
            predict_fn,
            rgb01,
            grad_hm,
            target_cat,
            steps=metric_steps,
        )
        for key, val in grad_metrics.items():
            row[f"gradcam_{key}"] = val

        if not skip_lime:
            lime_hm, lime_ov = generate_lime_explanation(
                predict_fn,
                rgb01,
                target_category=target_cat,
                num_samples=lime_samples,
            )
            _, _, lime_over_path = save_heatmap_outputs(
                unique, lime_hm, lime_ov, artifacts, prefix="lime"
            )
            row["lime_overlay_path"] = str(lime_over_path.resolve())

            lime_metrics = evaluate_explanation(
                predict_fn,
                rgb01,
                lime_hm,
                target_cat,
                steps=metric_steps,
            )
            for key, val in lime_metrics.items():
                row[f"lime_{key}"] = val

            agreement = compare_saliency_maps(grad_hm, lime_hm)
            row["agreement_spearman"] = agreement["spearman"]
            row["agreement_iou_top10"] = agreement["iou_top10"]

        rows.append(row)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    csv_path = output_dir / "results.csv"
    df.to_csv(csv_path, index=False)

    summary = _build_summary(df, skip_lime=skip_lime)
    summary_path = output_dir / "xai_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    acc_real, acc_fake, acc_all = _accuracy_breakdown(df)
    mask_real = df["true_label"] == "real"
    mask_fake = df["true_label"] == "fake"
    n_real = int(mask_real.sum())
    n_fake = int(mask_fake.sum())
    c_real = int((mask_real & (df["predicted_label"] == df["true_label"])).sum())
    c_fake = int((mask_fake & (df["predicted_label"] == df["true_label"])).sum())
    c_all = int((df["predicted_label"] == df["true_label"]).sum())
    n_all = len(df)

    print(f"Results saved to: {csv_path}")
    print(f"XAI summary saved to: {summary_path}")
    print(f"Accuracy (true real): {acc_real:.4f} ({c_real}/{n_real})")
    print(f"Accuracy (true fake): {acc_fake:.4f} ({c_fake}/{n_fake})")
    print(f"Accuracy (overall): {acc_all:.4f} ({c_all}/{n_all})")
    if not skip_lime:
        print(
            "Grad-CAM deletion AUC (mean): "
            f"{df['gradcam_deletion_auc'].mean():.4f} | "
            "LIME deletion AUC (mean): "
            f"{df['lime_deletion_auc'].mean():.4f}"
        )
        print(
            "Grad-CAM insertion AUC (mean): "
            f"{df['gradcam_insertion_auc'].mean():.4f} | "
            "LIME insertion AUC (mean): "
            f"{df['lime_insertion_auc'].mean():.4f}"
        )
        print(
            f"Cross-method Spearman (mean): {df['agreement_spearman'].mean():.4f} | "
            f"IoU@10% (mean): {df['agreement_iou_top10'].mean():.4f}"
        )

    return df


def _build_summary(df: pd.DataFrame, *, skip_lime: bool) -> dict[str, Any]:
    acc_real, acc_fake, acc_all = _accuracy_breakdown(df)
    summary: dict[str, Any] = {
        "n_samples": len(df),
        "detector_accuracy": {
            "overall": acc_all,
            "real": acc_real,
            "fake": acc_fake,
        },
        "gradcam_faithfulness": {
            "deletion_auc_mean": float(df["gradcam_deletion_auc"].mean()),
            "insertion_auc_mean": float(df["gradcam_insertion_auc"].mean()),
            "average_drop_mean": float(df["gradcam_average_drop"].mean()),
            "average_increase_mean": float(df["gradcam_average_increase"].mean()),
        },
    }
    if not skip_lime:
        summary["lime_faithfulness"] = {
            "deletion_auc_mean": float(df["lime_deletion_auc"].mean()),
            "insertion_auc_mean": float(df["lime_insertion_auc"].mean()),
            "average_drop_mean": float(df["lime_average_drop"].mean()),
            "average_increase_mean": float(df["lime_average_increase"].mean()),
        }
        summary["cross_method_agreement"] = {
            "spearman_mean": float(df["agreement_spearman"].mean()),
            "iou_top10_mean": float(df["agreement_iou_top10"].mean()),
        }
    return summary


def _accuracy_breakdown(df: pd.DataFrame) -> Tuple[float, float, float]:
    correct = df["true_label"] == df["predicted_label"]
    mask_real = df["true_label"] == "real"
    mask_fake = df["true_label"] == "fake"

    n_real = int(mask_real.sum())
    n_fake = int(mask_fake.sum())
    acc_real = float(correct[mask_real].mean()) if n_real else 0.0
    acc_fake = float(correct[mask_fake].mean()) if n_fake else 0.0
    acc_all = float(correct.mean()) if len(df) else 0.0
    return acc_real, acc_fake, acc_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run UCF + Grad-CAM + LIME + faithfulness metrics on a dataset folder."
    )
    parser.add_argument("--dataset", type=str, required=True, help="Path with real/ and fake/ subfolders.")
    parser.add_argument("--output", type=str, required=True, help="Output directory for results.csv and artifacts/.")
    parser.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="Number of images per class (real and fake). Default 100 → 200 total.",
    )
    parser.add_argument("--weights", type=str, default=None, help="Optional path to ucf_best.pth.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to ucf.yaml.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--lime-samples",
        type=int,
        default=200,
        help="LIME perturbation count per image (higher = slower, default 200).",
    )
    parser.add_argument(
        "--metric-steps",
        type=int,
        default=8,
        help="Steps for deletion/insertion curves (default 8).",
    )
    parser.add_argument(
        "--skip-lime",
        action="store_true",
        help="Skip LIME (Grad-CAM only, faster).",
    )
    args = parser.parse_args()

    run_analysis(
        args.dataset,
        args.output,
        n_samples=args.n_samples,
        weights_path=args.weights,
        config_path=args.config,
        seed=args.seed,
        lime_samples=args.lime_samples,
        metric_steps=args.metric_steps,
        skip_lime=args.skip_lime,
    )


if __name__ == "__main__":
    main()
