"""
UCF detector inference using DeepfakeBench weights.

Imports are deferred until ``training`` is on ``sys.path`` so DeepfakeBench
internal imports (``from detectors import ...``, ``from networks import ...``) resolve.
"""

from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any, Optional, Type, Union

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms as T


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _deepfakebench_root() -> Path:
    return _project_root() / "DeepfakeBench"


def _training_root() -> Path:
    return _deepfakebench_root() / "training"


def _ensure_deepfakebench_on_path() -> Path:
    training = _training_root()
    if not training.is_dir():
        raise FileNotFoundError(
            f"DeepfakeBench training dir not found: {training}. "
            "Clone DeepfakeBench next to this file (see cursor_prompt.md Adım 0)."
        )
    t = str(training)
    if t not in sys.path:
        sys.path.insert(0, t)
    return training


def _resolve_config_paths(config: dict, bench_root: Path) -> dict:
    """Turn yaml-relative paths (./training/...) into absolute paths under DeepfakeBench."""
    cfg = dict(config)
    pre = cfg.get("pretrained")
    if isinstance(pre, str) and not os.path.isabs(pre):
        rel = pre.replace("\\", "/").removeprefix("./").lstrip("/")
        cfg["pretrained"] = str((bench_root / rel).resolve())
    return cfg


def _get_ucf_detector_class(training_dir: Path) -> Type[Any]:
    """
    Load only ``UCFDetector`` without executing ``detectors/__init__.py``
    (that module imports SLADD → dataset → ``dlib``, which is often missing on Windows).
    """
    from metrics.registry import DETECTOR  # noqa: PLC0415

    if "ucf" in DETECTOR.data:
        return DETECTOR["ucf"]

    pkg_name = "detectors"
    if pkg_name in sys.modules:
        mod = sys.modules[pkg_name]
        if not getattr(mod, "__deepfakebench_stub__", False):
            for key in list(sys.modules):
                if key == pkg_name or key.startswith(f"{pkg_name}."):
                    del sys.modules[key]

    pkg = types.ModuleType(pkg_name)
    pkg.__deepfakebench_stub__ = True
    detectors_subdir = training_dir / "detectors"
    pkg.__path__ = [str(detectors_subdir)]
    sys.modules[pkg_name] = pkg
    pkg.DETECTOR = DETECTOR

    importlib.import_module("detectors.ucf_detector")

    try:
        return DETECTOR["ucf"]
    except KeyError as e:
        raise RuntimeError(
            "UCF detector is not registered on DETECTOR. "
            "Check that detectors.ucf_detector imported correctly."
        ) from e


class UCFInference:
    """Load UCF from DeepfakeBench and run single-image classification."""

    def __init__(
        self,
        weights_path: Union[str, Path],
        config_path: Union[str, Path],
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.bench_root = _deepfakebench_root()
        training = _ensure_deepfakebench_on_path()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        config_path = Path(config_path).resolve()
        with open(config_path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = yaml.safe_load(f)
        self.config = _resolve_config_paths(self.config, self.bench_root)

        xcep = Path(self.config["pretrained"])
        if not xcep.is_file():
            raise FileNotFoundError(
                f"Xception backbone weights missing: {xcep}\n"
                "UCF needs ImageNet-pretrained Xception before loading ucf_best.pth. "
                "Place xception-b5690688.pth in DeepfakeBench/training/pretrained/ "
                "(see DeepfakeBench docs or a public mirror)."
            )

        model_cls = _get_ucf_detector_class(training)
        self.model = model_cls(self.config).to(self.device)
        self.model.eval()

        weights_path = Path(weights_path).resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"UCF checkpoint not found: {weights_path}")

        ckpt = torch.load(str(weights_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt, strict=True)

        self._resolution = int(self.config["resolution"])
        self._mean = self.config["mean"]
        self._std = self.config["std"]
        self._normalize = T.Normalize(mean=self._mean, std=self._std)

    def preprocess(self, image_path: Union[str, Path]) -> torch.Tensor:
        """
        Match DeepfakeBench test pipeline (``abstract_dataset`` / ``load_rgb``):
        BGR read → RGB, resize to ``config['resolution']`` square, ToTensor, Normalize.
        """
        image_path = Path(image_path)
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(
            img,
            (self._resolution, self._resolution),
            interpolation=cv2.INTER_CUBIC,
        )
        tensor = T.ToTensor()(Image.fromarray(np.asarray(img, dtype=np.uint8)))
        tensor = self._normalize(tensor)
        return tensor.unsqueeze(0)

    @torch.no_grad()
    def predict(self, image_path: Union[str, Path]) -> dict[str, Any]:
        """
        Returns:
            ``label``: ``\"real\"`` or ``\"fake\"`` (argmax on common-head logits).
            ``confidence``: probability of the predicted class in ``[0, 1]``.
        """
        batch = self.preprocess(image_path).to(self.device, non_blocking=True)
        data_dict = {
            "image": batch,
            "label": torch.zeros(batch.size(0), dtype=torch.long, device=self.device),
        }
        pred = self.model(data_dict, inference=True)
        logits = pred["cls"]
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        label = "fake" if pred_idx == 1 else "real"
        confidence = float(probs[pred_idx].item())
        return {"label": label, "confidence": confidence}


if __name__ == "__main__":
    root = _project_root()
    default_cfg = root / "DeepfakeBench" / "training" / "config" / "detector" / "ucf.yaml"
    default_ckpt = root / "DeepfakeBench" / "training" / "pretrained" / "ucf_best.pth"

    import tempfile

    def _write_dummy_face(path: Path, seed: int) -> None:
        rng = np.random.default_rng(seed)
        h = w = 256
        face = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        cv2.circle(face, (128, 140), 70, (200, 180, 160), -1)
        cv2.imwrite(str(path), cv2.cvtColor(face, cv2.COLOR_RGB2BGR))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p_real = td_path / "dummy_real.png"
        p_fake = td_path / "dummy_fake.png"
        _write_dummy_face(p_real, seed=42)
        _write_dummy_face(p_fake, seed=99)

        inf = UCFInference(weights_path=default_ckpt, config_path=default_cfg)
        for name, p in [("dummy A", p_real), ("dummy B", p_fake)]:
            r = inf.predict(p)
            print(f"{name}: {r}")
        print("OK — inference ran without errors.")
