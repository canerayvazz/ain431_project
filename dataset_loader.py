"""Balanced random sampling from dataset folders (real / fake)."""

from __future__ import annotations

import glob
import random
from pathlib import Path
from typing import List, TypedDict


class Sample(TypedDict):
    path: str
    label: str


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _list_images(folder: Path) -> List[Path]:
    """All images under ``folder`` (including nested dirs), e.g. ``real/00/``, ``real/01/``."""
    if not folder.is_dir():
        return []
    seen: set[Path] = set()
    out: List[Path] = []
    for pattern in ("**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.JPG", "**/*.JPEG", "**/*.PNG"):
        for p_str in glob.glob(str(folder / pattern), recursive=True):
            p = Path(p_str)
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(p)
    return sorted(out, key=lambda x: str(x.resolve()).lower())


def load_samples(
    dataset_path: str | Path,
    n_real: int = 100,
    n_fake: int = 100,
    seed: int = 42,
) -> List[Sample]:
    """
    Scan ``dataset_path/real/`` and ``dataset_path/fake/`` recursively (nested subfolders
    included), pick ``n_real`` / ``n_fake`` images at random (reproducible with ``seed=42``).

    Returns:
        List of ``{"path": str, "label": "real"|"fake"}`` (all paths absolute as strings).
    """
    root = Path(dataset_path).resolve()
    real_dir = root / "real"
    fake_dir = root / "fake"

    if not real_dir.is_dir():
        raise FileNotFoundError(
            f"Missing folder: {real_dir}. Expected ``{root / 'real'}`` with images."
        )
    if not fake_dir.is_dir():
        raise FileNotFoundError(
            f"Missing folder: {fake_dir}. Expected ``{root / 'fake'}`` with images."
        )

    real_paths = _list_images(real_dir)
    fake_paths = _list_images(fake_dir)

    if len(real_paths) < n_real:
        raise ValueError(
            f"Not enough real images in {real_dir}: found {len(real_paths)}, need {n_real}."
        )
    if len(fake_paths) < n_fake:
        raise ValueError(
            f"Not enough fake images in {fake_dir}: found {len(fake_paths)}, need {n_fake}."
        )

    rng = random.Random(seed)
    pick_real = rng.sample(real_paths, n_real)
    pick_fake = rng.sample(fake_paths, n_fake)

    samples: List[Sample] = (
        [{"path": str(p), "label": "real"} for p in pick_real]
        + [{"path": str(p), "label": "fake"} for p in pick_fake]
    )
    rng.shuffle(samples)
    return samples
