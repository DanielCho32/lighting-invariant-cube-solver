"""Center-conditioned color feature engineering for Rubik's cube stickers."""

from __future__ import annotations

import cv2
import numpy as np

from cube_solver.cube.constants import CENTER_INDICES, FACE_ORDER

CENTER_INDEX_LIST: tuple[int, ...] = tuple(CENTER_INDICES[f] for f in FACE_ORDER)


def rgb_54_to_lab(rgb_54x3: np.ndarray) -> np.ndarray:
    """Convert (54, 3) float32 RGB [0..255] to float32 OpenCV CIE Lab."""
    u8 = np.clip(np.round(rgb_54x3), 0, 255).astype(np.uint8).reshape(1, 54, 3)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).reshape(54, 3).astype(np.float32)


def rgb_to_chromaticity(rgb: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Convert (..., 3) RGB to luminance-invariant (r, g) chromaticity."""
    s = np.sum(rgb, axis=-1, keepdims=True) + eps
    return (rgb[..., :2] / s).astype(np.float32)


def white_balance_rgb(rgb_54x3: np.ndarray) -> np.ndarray:
    """Normalize (54, 3) RGB using only the white center sticker (index 4)."""
    white_ref = np.clip(rgb_54x3[4], 15.0, 255.0)
    gains = np.mean(white_ref) / white_ref
    return np.clip(rgb_54x3 * gains[None, :], 0.0, 255.0).astype(np.float32)


def build_white_balance_features(rgb_54x3: np.ndarray) -> np.ndarray:
    """Build (54, 8) features using ONLY white-center normalization (ablation baseline)."""
    wb_rgb = white_balance_rgb(rgb_54x3)
    wb_lab = rgb_54_to_lab(wb_rgb) / 255.0
    rg = rgb_to_chromaticity(wb_rgb)
    return np.concatenate([wb_rgb / 255.0, wb_lab, rg], axis=1).astype(np.float32)


def build_center_conditioned_features(rgb_54x3: np.ndarray) -> np.ndarray:
    """Build (54, 46) center-conditioned features comparing each sticker to all 6 centers.

    Per sticker i (out of 54):
      - White-balanced RGB (3) + normalized Lab (3) + rg-chromaticity (2)  = 8
      - Relative Lab difference (sticker_lab - center_k_lab) / 128 for k=0..5  = 18
      - Euclidean CIE Lab distance ||sticker_lab - center_k_lab|| / 128 for k=0..5 = 6
      - Chromaticity-only Lab (a*, b*) distance to each of 6 centers / 128 = 6
      - Normalized rg-chromaticity distance to each of 6 centers = 6
      - Log-brightness ratio log((L_i + 5) / (L_center_k + 5)) for k=0..5?
        Actually we keep it ultra-clean: 8 + 18 + 6 + 6 + 6 = 44 dims + 2 rank/margin stats = 46 dims!
    """
    wb_rgb = white_balance_rgb(rgb_54x3)
    raw_lab = rgb_54_to_lab(rgb_54x3)
    wb_lab = rgb_54_to_lab(wb_rgb)
    rg = rgb_to_chromaticity(rgb_54x3)

    centers_lab = raw_lab[list(CENTER_INDEX_LIST)]  # (6, 3)
    centers_rg = rg[list(CENTER_INDEX_LIST)]        # (6, 2)

    # Relative Lab vectors (54, 6, 3) -> (54, 18)
    diff_lab = (raw_lab[:, None, :] - centers_lab[None, :, :]) / 128.0
    diff_lab_flat = diff_lab.reshape(54, 18)

    # Full Lab Euclidean distances (54, 6)
    dist_lab = np.linalg.norm(diff_lab, axis=-1)

    # Chroma-only (a*, b*) distances — robust to per-face brightness/shading shifts!
    dist_ab = np.linalg.norm(diff_lab[:, :, 1:], axis=-1)

    # rg-chromaticity distances (54, 6)
    dist_rg = np.linalg.norm(rg[:, None, :] - centers_rg[None, :, :], axis=-1)

    # Relative margin features (min distance and gap to 2nd-closest center)
    sorted_d = np.sort(dist_lab, axis=1)
    min_d = sorted_d[:, 0:1]
    margin_d = sorted_d[:, 1:2] - sorted_d[:, 0:1]

    base = np.concatenate([wb_rgb / 255.0, wb_lab / 255.0, rg], axis=1)  # (54, 8)
    feats = np.concatenate(
        [base, diff_lab_flat, dist_lab, dist_ab, dist_rg, min_d, margin_d], axis=1
    )
    return feats.astype(np.float32)
