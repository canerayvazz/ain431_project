"""
XAI utilities for the UCF detector (DeepfakeBench).

- **Grad-CAM** (gradient-based, model-specific): ``encoder_f`` forgery branch.
- **LIME** (perturbation-based, model-agnostic): superpixel attribution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from lime import lime_image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms as T

from xai_metrics import normalize_saliency

PredictFn = Callable[[np.ndarray], np.ndarray]


class _UCFLogitWrapper(nn.Module):
    """Maps a plain image batch to UCF common-head logits (B, 2)."""

    def __init__(self, ucf: nn.Module) -> None:
        super().__init__()
        self.ucf = ucf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data_dict = {
            "image": x,
            "label": torch.zeros(x.size(0), dtype=torch.long, device=x.device),
        }
        pred = self.ucf(data_dict, inference=True)
        return pred["cls"]


def load_rgb01(
    image_path: Union[str, Path],
    resolution: int,
) -> np.ndarray:
    """BGR read → RGB float32 ``[H, W, 3]`` in ``[0, 1]`` at model resolution."""
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def create_predict_fn(
    model: nn.Module,
    device: torch.device,
    *,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    resolution: int = 256,
) -> PredictFn:
    """
    Model-agnostic batch predictor for LIME / faithfulness metrics.

    Args:
        images: ``(N, H, W, 3)`` RGB, float ``[0, 1]`` or uint8 ``[0, 255]``.

    Returns:
        Softmax probabilities ``(N, 2)`` — index 0=real, 1=fake.
    """
    normalize = T.Normalize(mean=mean, std=std)

    def predict_fn(images: np.ndarray) -> np.ndarray:
        model.eval()
        batch_probs: List[np.ndarray] = []
        with torch.no_grad():
            for img in images:
                arr = np.asarray(img, dtype=np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                arr = cv2.resize(arr, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
                tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
                tensor = normalize(tensor).unsqueeze(0).to(device)
                data_dict = {
                    "image": tensor,
                    "label": torch.zeros(1, dtype=torch.long, device=device),
                }
                pred = model(data_dict, inference=True)
                probs = torch.softmax(pred["cls"], dim=1)[0].cpu().numpy()
                batch_probs.append(probs)
        return np.asarray(batch_probs, dtype=np.float32)

    return predict_fn


def get_target_layer(model: nn.Module) -> nn.Module:
    """
    Return a convolutional module on the forgery encoder suitable for Grad-CAM.

    Prefer the last ``SeparableConv2d`` in the Xception exit flow (``conv4``).
    If the structure changes, inspect ``print(model.encoder_f)`` and adjust here.
    """
    enc = getattr(model, "encoder_f", None)
    if enc is None:
        raise AttributeError(
            "Model has no ``encoder_f``. Pass the raw UCF detector (same object as UCFInference.model)."
        )
    conv4 = getattr(enc, "conv4", None)
    if isinstance(conv4, nn.Module):
        return conv4
    raise AttributeError(
        "encoder_f has no ``conv4``. Paste ``print(model)`` / ``print(model.encoder_f)`` for layer pick."
    )


def generate_heatmap(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_category: Optional[int] = None,
    eigen_smooth: bool = False,
    denorm_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    denorm_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run Grad-CAM on a single preprocessed batch (B=1), same tensor as ``UCFInference.preprocess``.

    Returns:
        ``heatmap``: float32 ``[H, W]`` in ``[0, 1]``.
        ``overlay``: uint8 RGB ``[H, W, 3]`` for display.
    """
    if image_tensor.dim() != 4 or image_tensor.size(0) != 1:
        raise ValueError("Grad-CAM helper expects a single image: tensor shape [1, 3, H, W].")

    wrapper = _UCFLogitWrapper(model)
    cam = GradCAM(model=wrapper, target_layers=[target_layer])

    targets: Optional[List[ClassifierOutputTarget]] = None
    if target_category is not None:
        targets = [ClassifierOutputTarget(target_category)]

    input_tensor = image_tensor.clone().detach()
    input_tensor.requires_grad_(True)

    with cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
            aug_smooth=False,
            eigen_smooth=eigen_smooth,
        )

    heatmap = np.asarray(grayscale_cam, dtype=np.float32)
    if heatmap.ndim == 3:
        heatmap = heatmap[0]

    heatmap = normalize_saliency(heatmap)

    _, _, h, w = image_tensor.shape
    rgb = _tensor_to_rgb01(
        image_tensor.detach()[0],
        h,
        w,
        denorm_mean,
        denorm_std,
    )

    mask = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    overlay = show_cam_on_image(rgb, mask, use_rgb=True)

    return heatmap, overlay


def smooth_saliency(saliency: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """Blur blocky superpixel maps so overlays look closer to Grad-CAM."""
    sal = normalize_saliency(saliency)
    blurred = cv2.GaussianBlur(sal, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return normalize_saliency(blurred)


def build_saliency_overlay(
    image_rgb01: np.ndarray,
    saliency: np.ndarray,
    *,
    blur_sigma: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Grad-CAM-style JET overlay on the original image."""
    h, w = image_rgb01.shape[:2]
    mask = cv2.resize(saliency.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    mask = smooth_saliency(mask, sigma=blur_sigma)
    overlay = show_cam_on_image(image_rgb01.astype(np.float32), mask, use_rgb=True)
    return mask, overlay


def lime_overlay_for_display(
    overlay_path: Union[str, Path],
    original_path: Union[str, Path],
    *,
    blur_sigma: float = 10.0,
) -> np.ndarray:
    """
    Return a Grad-CAM-like LIME overlay for UI.

    Prefers a saved overlay when it clearly differs from the original; otherwise
    rebuilds from the saved JET heatmap PNG (batch artifacts).
    """
    overlay_path = Path(overlay_path)
    original_path = Path(original_path)

    orig_bgr = cv2.imread(str(original_path))
    if orig_bgr is None:
        raise ValueError(f"Could not read original image: {original_path}")

    rgb01 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    ov_bgr = cv2.imread(str(overlay_path))
    if ov_bgr is not None and ov_bgr.shape == orig_bgr.shape:
        diff = float(np.abs(ov_bgr.astype(np.float32) - orig_bgr.astype(np.float32)).mean())
        if diff > 6.0:
            return cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB)

    heatmap_path = Path(str(overlay_path).replace("_lime_overlay", "_lime_heatmap"))
    hm_bgr = cv2.imread(str(heatmap_path))
    if hm_bgr is None:
        if ov_bgr is not None:
            return cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB)
        raise ValueError(f"Could not read LIME heatmap: {heatmap_path}")

    hm_gray = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    _, overlay = build_saliency_overlay(rgb01, hm_gray, blur_sigma=blur_sigma)
    return overlay


def _lime_segments_to_heatmap(explanation: lime_image.ImageExplanation, label: int) -> np.ndarray:
    """Dense saliency map from LIME segment weights (positive contributions only)."""
    segments = explanation.segments
    weights = dict(explanation.local_exp[label])
    heatmap = np.zeros(segments.shape, dtype=np.float32)
    for seg_id, weight in weights.items():
        if weight > 0:
            heatmap[segments == seg_id] = float(weight)
    return normalize_saliency(heatmap)


def generate_lime_explanation(
    predict_fn: PredictFn,
    image_rgb01: np.ndarray,
    target_category: Optional[int] = None,
    *,
    num_samples: int = 500,
    num_features: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run LIME on a single RGB image (``[H, W, 3]`` float ``[0, 1]``).

    Returns:
        ``heatmap``: float32 saliency ``[H, W]``.
        ``overlay``: uint8 RGB with positive superpixels highlighted.
    """
    if image_rgb01.ndim != 3 or image_rgb01.shape[2] != 3:
        raise ValueError("LIME expects H×W×3 RGB in [0, 1].")

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        image_rgb01.astype(np.float64),
        predict_fn,
        top_labels=2,
        hide_color=0,
        num_samples=num_samples,
    )

    if target_category is None:
        target_category = int(explanation.top_labels[0])

    heatmap = _lime_segments_to_heatmap(explanation, target_category)
    mask, overlay = build_saliency_overlay(image_rgb01, heatmap)

    return mask, overlay


def _tensor_to_rgb01(
    chw: torch.Tensor,
    h: int,
    w: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    """Invert ToTensor + Normalize for overlay (per-channel)."""
    mean_t = chw.new_tensor(mean).view(3, 1, 1)
    std_t = chw.new_tensor(std).view(3, 1, 1)
    x = chw * std_t + mean_t
    x = x.clamp(0.0, 1.0).cpu().numpy()
    x = np.transpose(x, (1, 2, 0))
    x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.asarray(x, dtype=np.float32)


def save_heatmap_outputs(
    original_path: Union[str, Path],
    heatmap: np.ndarray,
    overlay: np.ndarray,
    output_dir: Union[str, Path],
    *,
    prefix: str = "",
) -> Tuple[Path, Path, Path]:
    """
    Write ``{stem}_{prefix}original.png``, ``{stem}_{prefix}heatmap.png``, ``{stem}_{prefix}overlay.png``.
    """
    original_path = Path(original_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = original_path.stem
    tag = f"{prefix}_" if prefix else ""

    orig_bgr = cv2.imread(str(original_path))
    if orig_bgr is None:
        raise ValueError(f"Could not read original image: {original_path}")
    orig_path = output_dir / f"{stem}_{tag}original.png"
    cv2.imwrite(str(orig_path), orig_bgr)

    hm = normalize_saliency(heatmap)
    hm_u8 = np.uint8(255 * hm)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    heat_path = output_dir / f"{stem}_{tag}heatmap.png"
    cv2.imwrite(str(heat_path), hm_color)

    over_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    over_path = output_dir / f"{stem}_{tag}overlay.png"
    cv2.imwrite(str(over_path), over_bgr)

    return orig_path, heat_path, over_path


if __name__ == "__main__":
    import tempfile

    from inference import UCFInference, _project_root

    root = _project_root()
    cfg = root / "DeepfakeBench" / "training" / "config" / "detector" / "ucf.yaml"
    ckpt = root / "DeepfakeBench" / "training" / "pretrained" / "ucf_best.pth"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        img_path = td_path / "cam_test.png"
        face = np.zeros((256, 256, 3), dtype=np.uint8)
        face[:, :] = (120, 100, 90)
        cv2.circle(face, (128, 128), 80, (200, 180, 160), -1)
        cv2.imwrite(str(img_path), cv2.cvtColor(face, cv2.COLOR_RGB2BGR))

        inf = UCFInference(weights_path=ckpt, config_path=cfg)
        layer = get_target_layer(inf.model)
        print("Target layer:", layer)
        x = inf.preprocess(img_path).to(inf.device)
        pred = inf.predict(img_path)
        cat = 1 if pred["label"] == "fake" else 0
        mean = tuple(float(v) for v in inf.config["mean"])
        std = tuple(float(v) for v in inf.config["std"])
        hm, ov = generate_heatmap(
            inf.model,
            x,
            layer,
            target_category=cat,
            denorm_mean=mean,
            denorm_std=std,
        )
        save_heatmap_outputs(img_path, hm, ov, td_path / "out", prefix="gradcam")
        print("Grad-CAM:", pred, hm.shape, ov.shape)

        rgb01 = load_rgb01(img_path, inf._resolution)
        predict_fn = create_predict_fn(
            inf.model,
            inf.device,
            mean=mean,
            std=std,
            resolution=inf._resolution,
        )
        lime_hm, lime_ov = generate_lime_explanation(
            predict_fn,
            rgb01,
            target_category=cat,
            num_samples=50,
        )
        save_heatmap_outputs(img_path, lime_hm, lime_ov, td_path / "out", prefix="lime")
        print("LIME:", lime_hm.shape, lime_ov.shape)
        print("OK — xai.py smoke test finished.")
