"""Non-ML baselines for the Milestone 2/3 ablation ladder.

1. RawHSVBaseline: Naive OpenCV HSV thresholding (classic brittle baseline).
2. SixCenterDeltaEBaseline: Non-ML nearest-center CIE Lab ΔE classifier with
   temperature-scaled softmax probabilities.
"""

from __future__ import annotations

import cv2
import numpy as np

from cube_solver.model.features import CENTER_INDEX_LIST, rgb_54_to_lab


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=axis, keepdims=True)).astype(np.float32)


class RawHSVBaseline:
    """Naive rule-based OpenCV HSV classifier (face order: U=W, R=R, F=G, D=Y, L=O, B=B)."""

    def predict_logits(self, rgb_54x3: np.ndarray) -> np.ndarray:
        """Return rough confidence logits (54, 6) from naive HSV thresholds."""
        u8 = np.clip(np.round(rgb_54x3), 0, 255).astype(np.uint8).reshape(1, 54, 3)
        hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).reshape(54, 3).astype(np.float32)
        logits = np.full((54, 6), -2.0, dtype=np.float32)

        for i in range(54):
            h, s, v = hsv[i]
            if s < 55 and v > 110:
                cls = 0  # U = White
            elif h < 8 or h >= 165:
                cls = 1  # R = Red
            elif 8 <= h < 22:
                cls = 4  # L = Orange
            elif 22 <= h < 42:
                cls = 3  # D = Yellow
            elif 42 <= h < 92:
                cls = 2  # F = Green
            else:
                cls = 5  # B = Blue
            logits[i, cls] = 2.0
        return logits

    def predict_proba(self, rgb_54x3: np.ndarray) -> np.ndarray:
        return _softmax(self.predict_logits(rgb_54x3), axis=-1)


class SixCenterDeltaEBaseline:
    """Non-ML 6-center anchor baseline using negative CIE Lab Euclidean distance."""

    def __init__(self, temperature: float = 15.0) -> None:
        self.temperature = float(temperature)

    def predict_logits(self, rgb_54x3: np.ndarray) -> np.ndarray:
        """Return negative Lab distance logits (54, 6) relative to the 6 center stickers."""
        lab = rgb_54_to_lab(rgb_54x3)
        centers = lab[list(CENTER_INDEX_LIST)]  # (6, 3)
        dists = np.linalg.norm(lab[:, None, :] - centers[None, :, :], axis=-1)  # (54, 6)
        return (-dists).astype(np.float32)

    def predict_proba(self, rgb_54x3: np.ndarray) -> np.ndarray:
        return _softmax(self.predict_logits(rgb_54x3) / max(self.temperature, 1e-3), axis=-1)
