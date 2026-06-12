"""
Faithfulness metrics for saliency / attribution maps (no ground-truth masks required).

Standard evaluation for local XAI on classifiers:
- Deletion AUC (MoRF): masking important pixels should lower target-class confidence.
- Insertion AUC (LeRF): revealing important pixels from a baseline should raise it.
- Average Drop / Increase at a fixed masking fraction.
- Cross-method agreement (Spearman, top-k IoU) between two saliency maps.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy import stats


PredictFn = Callable[[np.ndarray], np.ndarray]


def normalize_saliency(saliency: np.ndarray) -> np.ndarray:
    """Per-map min-max normalize to [0, 1]."""
    sal = np.asarray(saliency, dtype=np.float32)
    sal = sal - float(sal.min())
    mx = float(sal.max())
    if mx > 1e-8:
        sal = sal / mx
    return np.clip(sal, 0.0, 1.0)


def resize_saliency(saliency: np.ndarray, height: int, width: int) -> np.ndarray:
    import cv2

    sal = normalize_saliency(saliency)
    return cv2.resize(sal, (width, height), interpolation=cv2.INTER_LINEAR)


def saliency_spearman(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Rank correlation between two saliency maps (higher = more agreement)."""
    a = resize_saliency(map_a, *map_b.shape[:2] if map_b.ndim == 2 else map_b.shape)
    if map_a.shape != map_b.shape:
        a = resize_saliency(map_a, map_b.shape[0], map_b.shape[1])
    b = normalize_saliency(map_b)
    if a.size < 2:
        return 0.0
    rho, _ = stats.spearmanr(a.ravel(), b.ravel())
    return float(rho) if np.isfinite(rho) else 0.0


def saliency_iou_topk(map_a: np.ndarray, map_b: np.ndarray, fraction: float = 0.1) -> float:
    """IoU of top-``fraction`` salient pixels between two maps."""
    a = resize_saliency(map_a, map_b.shape[0], map_b.shape[1])
    b = normalize_saliency(map_b)
    k = max(1, int(fraction * a.size))
    idx_a = set(np.argsort(a.ravel())[-k:])
    idx_b = set(np.argsort(b.ravel())[-k:])
    inter = len(idx_a & idx_b)
    union = len(idx_a | idx_b)
    return float(inter / union) if union else 0.0


def _ranked_pixel_indices(saliency: np.ndarray) -> np.ndarray:
    return np.argsort(saliency.ravel())[::-1]


def _apply_pixel_mask(
    image: np.ndarray,
    indices: np.ndarray,
    source: np.ndarray,
) -> np.ndarray:
    out = image.copy()
    h, w = image.shape[:2]
    for idx in indices:
        r, c = divmod(int(idx), w)
        out[r, c] = source[r, c]
    return out


def deletion_insertion_curves(
    predict_fn: PredictFn,
    image_rgb01: np.ndarray,
    saliency: np.ndarray,
    target_class_idx: int,
    *,
    steps: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (deletion_curve, insertion_curve) of target-class probability vs. masked fraction.

    Each curve has length ``steps + 1`` (0% → 100% of ranked pixels).
    """
    if image_rgb01.ndim != 3 or image_rgb01.shape[2] != 3:
        raise ValueError("image_rgb01 must be H×W×3 RGB in [0, 1].")

    h, w = image_rgb01.shape[:2]
    sal = resize_saliency(saliency, h, w)
    order = _ranked_pixel_indices(sal)
    baseline = np.tile(image_rgb01.mean(axis=(0, 1)), (h, w, 1)).astype(np.float32)

    deletion: list[float] = []
    insertion: list[float] = []

    for step in range(steps + 1):
        n = int((step / steps) * sal.size)
        top_idx = order[:n]

        del_img = _apply_pixel_mask(image_rgb01, top_idx, baseline)
        ins_img = baseline.copy()
        if n > 0:
            ins_img = _apply_pixel_mask(ins_img, top_idx, image_rgb01)

        del_prob = float(predict_fn(del_img[None])[0][target_class_idx])
        ins_prob = float(predict_fn(ins_img[None])[0][target_class_idx])
        deletion.append(del_prob)
        insertion.append(ins_prob)

    return np.asarray(deletion, dtype=np.float32), np.asarray(insertion, dtype=np.float32)


def curve_auc(curve: np.ndarray) -> float:
    """Trapezoidal AUC normalized by curve length (in [0, 1] for probability curves)."""
    if len(curve) < 2:
        return float(curve[0]) if len(curve) else 0.0
    x = np.linspace(0.0, 1.0, len(curve))
    return float(np.trapz(curve, x))


def evaluate_explanation(
    predict_fn: PredictFn,
    image_rgb01: np.ndarray,
    saliency: np.ndarray,
    target_class_idx: int,
    *,
    steps: int = 10,
    mask_fraction: float = 0.2,
) -> Dict[str, float]:
    """
    Faithfulness summary for one attribution map.

    Returns:
        deletion_auc: lower → confidence drops faster when removing salient pixels (better).
        insertion_auc: higher → confidence rises faster when inserting salient pixels (better).
        average_drop: orig_prob − prob after masking top ``mask_fraction`` pixels.
        average_increase: prob after keeping only top ``mask_fraction`` − baseline prob.
    """
    orig_prob = float(predict_fn(image_rgb01[None])[0][target_class_idx])
    del_curve, ins_curve = deletion_insertion_curves(
        predict_fn,
        image_rgb01,
        saliency,
        target_class_idx,
        steps=steps,
    )

    h, w = image_rgb01.shape[:2]
    sal = resize_saliency(saliency, h, w)
    order = _ranked_pixel_indices(sal)
    n = max(1, int(mask_fraction * sal.size))
    top_idx = order[:n]
    baseline = np.tile(image_rgb01.mean(axis=(0, 1)), (h, w, 1)).astype(np.float32)

    masked = _apply_pixel_mask(image_rgb01, top_idx, baseline)
    kept = _apply_pixel_mask(baseline.copy(), top_idx, image_rgb01)

    prob_masked = float(predict_fn(masked[None])[0][target_class_idx])
    prob_kept = float(predict_fn(kept[None])[0][target_class_idx])
    prob_baseline = float(predict_fn(baseline[None])[0][target_class_idx])

    return {
        "deletion_auc": curve_auc(del_curve),
        "insertion_auc": curve_auc(ins_curve),
        "average_drop": orig_prob - prob_masked,
        "average_increase": prob_kept - prob_baseline,
        "orig_target_prob": orig_prob,
    }


def compare_saliency_maps(map_a: np.ndarray, map_b: np.ndarray) -> Dict[str, float]:
    """Agreement between two attribution maps."""
    return {
        "spearman": saliency_spearman(map_a, map_b),
        "iou_top10": saliency_iou_topk(map_a, map_b, fraction=0.10),
    }
