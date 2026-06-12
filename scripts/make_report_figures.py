"""Generate figures for the final report."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from xai import lime_overlay_for_display

OUT = ROOT / "report_figures"

# Hand-picked rows (avoid unsuitable thumbnails in the report).
PICKS: dict[str, dict[str, int]] = {
    "dataset1": {"correct": 0, "wrong": 0},  # first correct / first wrong in CSV order
    "dataset2": {"correct": 7, "wrong": 2},  # clothed face portraits (skip row 0)
}


def _row_by_pick(df: pd.DataFrame, ds: str, kind: str) -> pd.Series:
    if kind == "correct":
        subset = df[df["true_label"] == df["predicted_label"]]
    else:
        subset = df[df["true_label"] != df["predicted_label"]]
    idx = PICKS[ds][kind]
    if idx < len(subset):
        return subset.iloc[idx]
    return subset.iloc[0]


def _save_qual_triplet(ds: str, row: pd.Series) -> None:
    """Save qual_{ds}_{orig,gradcam,lime}.png for report assets."""
    orig = Path(str(row["gradcam_overlay_path"]).replace("_gradcam_overlay", "_gradcam_original"))
    gc = Path(row["gradcam_overlay_path"])
    lp = Path(row["lime_overlay_path"])

    shutil.copy2(orig, OUT / f"qual_{ds}_orig.png")
    shutil.copy2(gc, OUT / f"qual_{ds}_gradcam.png")

    lime_rgb = lime_overlay_for_display(lp, orig)
    cv2.imwrite(str(OUT / f"qual_{ds}_lime.png"), cv2.cvtColor(lime_rgb, cv2.COLOR_RGB2BGR))


def make_panel(ds: str, row: pd.Series, name: str) -> None:
    orig = Path(str(row["gradcam_overlay_path"]).replace("_gradcam_overlay", "_gradcam_original"))
    gc = Path(row["gradcam_overlay_path"])
    lp = Path(row["lime_overlay_path"])

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    pairs = [
        ("Original", cv2.cvtColor(cv2.imread(str(orig)), cv2.COLOR_BGR2RGB)),
        ("Grad-CAM", cv2.cvtColor(cv2.imread(str(gc)), cv2.COLOR_BGR2RGB)),
        ("LIME", lime_overlay_for_display(lp, orig)),
    ]
    for ax, (title, rgb) in zip(axes, pairs):
        ax.imshow(rgb)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    cap = (
        f"true={row['true_label']}, pred={row['predicted_label']}, "
        f"conf={float(row['confidence']):.2f}"
    )
    fig.suptitle(f"{ds}: {cap}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"panel_{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for ds in ("dataset1", "dataset2"):
        df = pd.read_csv(ROOT / "results" / ds / "results.csv")
        correct = _row_by_pick(df, ds, "correct")
        wrong = _row_by_pick(df, ds, "wrong")
        make_panel(ds, correct, f"{ds}_correct")
        make_panel(ds, wrong, f"{ds}_wrong")
        _save_qual_triplet(ds, correct)
    print("Saved panels and qual_* images to", OUT)


if __name__ == "__main__":
    main()
