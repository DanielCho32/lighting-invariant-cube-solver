"""Offline dataset loader for scramble-labeled cube scans."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from cube_solver.cube.constants import FACE_ORDER
from cube_solver.vision.patch_extractor import GridROI, extract_face_from_frame

FACE_TO_IDX: dict[str, int] = {f: i for i, f in enumerate(FACE_ORDER)}


@dataclass(frozen=True)
class CubeScanSample:
    """One complete 6-face (54-sticker) scan loaded from disk."""

    scan_id: str
    lighting: str
    cube_id: str
    rgb_medians: np.ndarray  # (54, 3) float32 in [0, 255]
    lab_medians: np.ndarray  # (54, 3) float32 OpenCV CIE Lab
    rgb_iqr: np.ndarray      # (54, 3) float32
    labels: np.ndarray | None  # (54,) int64 in {0..5}, or None if unlabeled
    scan_dir: Path


def load_scan(scan_dir: Path, reextract_from_png: bool = True) -> CubeScanSample:
    """Load a single scan bundle.

    When `reextract_from_png=True` and all 6 `face_*.png` files exist, re-runs
    the latest `extract_face_from_frame` (including logo-safe annular center
    sampling) so older captures automatically benefit from extractor upgrades.
    """
    meta = json.loads((scan_dir / "metadata.json").read_text())
    gt_facelets: str | None = meta.get("ground_truth_facelets")
    labels = (
        np.array([FACE_TO_IDX[ch] for ch in gt_facelets], dtype=np.int64)
        if gt_facelets is not None
        else None
    )

    png_paths = [scan_dir / f"face_{f}.png" for f in FACE_ORDER]
    if reextract_from_png and all(p.exists() for p in png_paths):
        r = meta["roi"]
        roi = GridROI(x=int(r["x"]), y=int(r["y"]), size=int(r["size"]))
        extractions = [extract_face_from_frame(cv2.imread(str(p)), roi) for p in png_paths]
        rgb_medians = np.concatenate([e.rgb_medians for e in extractions], axis=0)
        lab_medians = np.concatenate([e.lab_medians for e in extractions], axis=0)
        rgb_iqr = np.concatenate([e.rgb_iqr for e in extractions], axis=0)
    else:
        feats = np.load(scan_dir / "features.npz")
        rgb_medians = feats["rgb_medians"].astype(np.float32)
        lab_medians = feats["lab_medians"].astype(np.float32)
        rgb_iqr = feats["rgb_iqr"].astype(np.float32)

    return CubeScanSample(
        scan_id=scan_dir.name,
        lighting=str(meta.get("lighting", "unknown")),
        cube_id=str(meta.get("cube_id", "unknown")),
        rgb_medians=rgb_medians,
        lab_medians=lab_medians,
        rgb_iqr=rgb_iqr,
        labels=labels,
        scan_dir=scan_dir,
    )


def load_dataset(
    data_root: Path = Path("data"),
    lightings: Iterable[str] | None = None,
    cube_ids: Iterable[str] | None = None,
    reextract_from_png: bool = True,
) -> list[CubeScanSample]:
    """Discover and load all saved scans matching optional lighting/cube filters."""
    lighting_filter = set(lightings) if lightings is not None else None
    cube_filter = set(cube_ids) if cube_ids is not None else None

    samples: list[CubeScanSample] = []
    if not data_root.exists():
        return samples

    for meta_path in sorted(data_root.glob("*/*/scan_*/metadata.json")):
        scan_dir = meta_path.parent
        sample = load_scan(scan_dir, reextract_from_png=reextract_from_png)
        if lighting_filter is not None and sample.lighting not in lighting_filter:
            continue
        if cube_filter is not None and sample.cube_id not in cube_filter:
            continue
        samples.append(sample)

    return samples
