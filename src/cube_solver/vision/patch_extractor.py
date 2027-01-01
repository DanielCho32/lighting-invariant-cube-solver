"""Glare-aware interior sticker patch extraction from a guided 3x3 overlay grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class GridROI:
    """Square 3x3 overlay grid region in pixel coordinates."""

    x: int
    y: int
    size: int  # Total width & height of the 3x3 grid (divisible by 3 ideally)

    @property
    def cell_size(self) -> float:
        return self.size / 3.0

    def cell_inner_box(self, row: int, col: int, inner_ratio: float = 0.5) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) for the interior ~50% of cell (row, col)."""
        cs = self.cell_size
        cx = self.x + (col + 0.5) * cs
        cy = self.y + (row + 0.5) * cs
        half = 0.5 * cs * inner_ratio
        x1 = int(round(cx - half))
        y1 = int(round(cy - half))
        x2 = int(round(cx + half))
        y2 = int(round(cy + half))
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


@dataclass(frozen=True)
class StickerQuality:
    """Per-sticker illumination & glare diagnostics."""

    clipped_frac: float  # Fraction of interior pixels with max(R,G,B) >= 245
    dark_frac: float     # Fraction of interior pixels with max(R,G,B) <= 15
    severe_glare: bool
    severe_dark: bool


@dataclass(frozen=True)
class FaceExtraction:
    """Aggregated 9-sticker color features and quality diagnostics for one face."""

    rgb_medians: np.ndarray        # shape (9, 3), float32 in [0, 255]
    lab_medians: np.ndarray        # shape (9, 3), float32 OpenCV CIE Lab
    rgb_iqr: np.ndarray            # shape (9, 3), float32 spread (Q75 - Q25)
    qualities: tuple[StickerQuality, ...]  # length 9


def compute_centered_grid_roi(frame_height: int, frame_width: int, scale: float = 0.48) -> GridROI:
    """Compute a centered square 3x3 grid ROI for a given webcam frame resolution."""
    min_dim = min(frame_height, frame_width)
    size = int((min_dim * scale) // 3) * 3
    size = max(size, 90)
    x = (frame_width - size) // 2
    y = (frame_height - size) // 2
    return GridROI(x=x, y=y, size=size)


def _extract_single_patch(
    patch_bgr: np.ndarray,
    clip_thresh: int = 245,
    dark_thresh: int = 15,
    min_valid_frac: float = 0.30,
    annulus_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, StickerQuality]:
    """Compute glare-filtered RGB median, IQR, and quality flags for one sticker patch.

    When `annulus_bounds=(r_inner, r_outer)` is set (used for the center sticker),
    sampling is restricted to a circular ring around the center to dodge brand logos
    (e.g. GAN / Rubik's logos) printed in the middle of the white center tile.
    """
    patch_rgb_2d = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if annulus_bounds is not None:
        h, w = patch_rgb_2d.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        r_norm = np.sqrt(((yy - cy) / max(cy, 1.0)) ** 2 + ((xx - cx) / max(cx, 1.0)) ** 2)
        r_in, r_out = annulus_bounds
        mask = (r_norm >= r_in) & (r_norm <= r_out)
        patch_rgb = patch_rgb_2d[mask] if mask.sum() >= 10 else patch_rgb_2d.reshape(-1, 3)
    else:
        patch_rgb = patch_rgb_2d.reshape(-1, 3)

    max_ch = patch_rgb.max(axis=1)
    min_ch = patch_rgb.min(axis=1)

    # True specular glare washes ALL 3 channels toward bright white (not vivid red/orange with high R only)
    clipped_mask = (max_ch >= clip_thresh) & (min_ch >= clip_thresh - 15)
    dark_mask = max_ch <= dark_thresh
    clipped_frac = float(clipped_mask.mean())
    dark_frac = float(dark_mask.mean())

    # Reject specular highlights (and black border bleed on annular center sampling)
    if annulus_bounds is not None:
        valid_mask = (~clipped_mask) & (max_ch > 45)
    else:
        valid_mask = ~clipped_mask

    non_glare = patch_rgb[valid_mask]
    if len(non_glare) >= max(4, int(len(patch_rgb) * min_valid_frac)):
        selected = non_glare
    else:
        selected = patch_rgb

    median_rgb = np.median(selected, axis=0).astype(np.float32)
    q25 = np.percentile(selected, 25, axis=0)
    q75 = np.percentile(selected, 75, axis=0)
    iqr_rgb = (q75 - q25).astype(np.float32)

    quality = StickerQuality(
        clipped_frac=clipped_frac,
        dark_frac=dark_frac,
        severe_glare=clipped_frac >= 0.65,
        severe_dark=dark_frac >= 0.80,
    )
    return median_rgb, iqr_rgb, quality


def _rgb_to_lab(rgb_9x3: np.ndarray) -> np.ndarray:
    """Convert (9, 3) float32 RGB [0..255] array to OpenCV float32 CIE Lab."""
    uint8_img = np.clip(np.round(rgb_9x3), 0, 255).astype(np.uint8).reshape(1, 9, 3)
    lab = cv2.cvtColor(uint8_img, cv2.COLOR_RGB2LAB).reshape(9, 3).astype(np.float32)
    return lab


def extract_face_from_frame(
    frame_bgr: np.ndarray,
    roi: GridROI,
    inner_ratio: float = 0.5,
) -> FaceExtraction:
    """Extract glare-filtered color stats for all 9 stickers from a single BGR frame."""
    h, w = frame_bgr.shape[:2]
    rgb_medians = np.zeros((9, 3), dtype=np.float32)
    rgb_iqrs = np.zeros((9, 3), dtype=np.float32)
    qualities: list[StickerQuality] = []

    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            is_center = r == 1 and c == 1
            ratio = 0.76 if is_center else inner_ratio
            annulus = (0.65, 0.92) if is_center else None
            x1, y1, x2, y2 = roi.cell_inner_box(r, c, inner_ratio=ratio)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            patch = frame_bgr[y1:y2, x1:x2]
            med, iqr, qual = _extract_single_patch(patch, annulus_bounds=annulus)
            rgb_medians[idx] = med
            rgb_iqrs[idx] = iqr
            qualities.append(qual)

    lab_medians = _rgb_to_lab(rgb_medians)
    return FaceExtraction(
        rgb_medians=rgb_medians,
        lab_medians=lab_medians,
        rgb_iqr=rgb_iqrs,
        qualities=tuple(qualities),
    )


def extract_face_from_burst(
    frames_bgr: Sequence[np.ndarray],
    roi: GridROI,
    inner_ratio: float = 0.5,
) -> FaceExtraction:
    """Aggregate glare-filtered sticker stats across a multi-frame burst via temporal median."""
    if not frames_bgr:
        raise ValueError("Burst must contain at least one frame")

    per_frame = [extract_face_from_frame(f, roi, inner_ratio=inner_ratio) for f in frames_bgr]
    rgb_stack = np.stack([e.rgb_medians for e in per_frame], axis=0)  # (T, 9, 3)
    iqr_stack = np.stack([e.rgb_iqr for e in per_frame], axis=0)

    rgb_med = np.median(rgb_stack, axis=0).astype(np.float32)
    rgb_iqr = np.median(iqr_stack, axis=0).astype(np.float32)
    lab_med = _rgb_to_lab(rgb_med)

    qualities: list[StickerQuality] = []
    for idx in range(9):
        clip_f = float(np.median([e.qualities[idx].clipped_frac for e in per_frame]))
        dark_f = float(np.median([e.qualities[idx].dark_frac for e in per_frame]))
        qualities.append(
            StickerQuality(
                clipped_frac=clip_f,
                dark_frac=dark_f,
                severe_glare=clip_f >= 0.65,
                severe_dark=dark_f >= 0.80,
            )
        )

    return FaceExtraction(
        rgb_medians=rgb_med,
        lab_medians=lab_med,
        rgb_iqr=rgb_iqr,
        qualities=tuple(qualities),
    )


def check_center_quality(extraction: FaceExtraction) -> str | None:
    """Return a gentle warning message only if the center sticker is severely degraded."""
    center = extraction.qualities[4]
    if center.severe_glare:
        return "Strong glare on center sticker — tilt cube slightly and press R to retake."
    if center.severe_dark:
        return "Center sticker is very dark — add light or press R to retake."
    return None


def detect_cube_in_roi(frame_bgr: np.ndarray, roi: GridROI) -> tuple[bool, str | None]:
    """Check whether a stickered 3x3 cube face is actually aligned inside `roi`.

    Rejects human faces, hands, and empty room backgrounds using two physical cues
    measured on real neutral + dim cube scans:
      1. Dark plastic grid seams along the 1/3 and 2/3 dividers (seam/interior <= 0.78).
      2. Smooth, uniform pigment inside the 8 non-center sticker interiors (median std <= 12).
    """
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, roi.x), max(0, roi.y)
    x2, y2 = min(w, roi.x + roi.size), min(h, roi.y + roi.size)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False, "Empty capture region."

    crop_180 = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop_180, cv2.COLOR_BGR2GRAY).astype(np.float32)

    seam_mask = np.zeros((180, 180), dtype=bool)
    for pos in (60, 120):
        seam_mask[pos - 3 : pos + 4, :] = True
        seam_mask[:, pos - 3 : pos + 4] = True

    inner_mask = np.zeros((180, 180), dtype=bool)
    cell_stds: list[float] = []
    for row in range(3):
        for col in range(3):
            ry1, ry2 = row * 60 + 18, row * 60 + 42
            rx1, rx2 = col * 60 + 18, col * 60 + 42
            inner_mask[ry1:ry2, rx1:rx2] = True
            if not (row == 1 and col == 1):
                cell_stds.append(float(gray[ry1:ry2, rx1:rx2].std()))

    inner_med = float(np.median(gray[inner_mask]))
    seam_med = float(np.median(gray[seam_mask]))
    seam_ratio = seam_med / max(inner_med, 1.0)
    med_std = float(np.median(cell_stds))

    if inner_med < 18.0:
        return False, "Too dark — hold the cube clearly inside the grid."
    if seam_ratio > 0.78:
        return False, "No cube grid detected — align the cube's 3x3 stickers inside the grid."
    if med_std > 12.0:
        return False, "Stickers not aligned — hold the cube flat inside the 3x3 grid."
    return True, None
