"""Tests for glare-aware interior patch extraction and multi-frame burst aggregation."""

from __future__ import annotations

import unittest

import numpy as np

from cube_solver.vision.patch_extractor import (
    GridROI,
    check_center_quality,
    extract_face_from_burst,
    extract_face_from_frame,
)


def _make_synthetic_face(colors_rgb: list[tuple[int, int, int]], cell_px: int = 60) -> tuple[np.ndarray, GridROI]:
    """Create a synthetic BGR image with 9 solid colored cells inside a centered 3x3 ROI."""
    size = cell_px * 3
    img_rgb = np.zeros((size, size, 3), dtype=np.uint8)
    for r in range(3):
        for c in range(3):
            y1, y2 = r * cell_px, (r + 1) * cell_px
            x1, x2 = c * cell_px, (c + 1) * cell_px
            img_rgb[y1:y2, x1:x2] = colors_rgb[r * 3 + c]
    img_bgr = img_rgb[:, :, ::-1].copy()
    return img_bgr, GridROI(x=0, y=0, size=size)


class TestPatchExtractor(unittest.TestCase):
    def test_clean_patch_extraction_exact_rgb(self) -> None:
        colors = [
            (200, 30, 30), (220, 110, 20), (230, 210, 30),
            (30, 160, 50), (235, 235, 235), (30, 70, 200),
            (180, 40, 40), (210, 100, 25), (40, 150, 60),
        ]
        frame, roi = _make_synthetic_face(colors)
        ext = extract_face_from_frame(frame, roi)
        self.assertIsNone(check_center_quality(ext))
        for i, expected in enumerate(colors):
            np.testing.assert_allclose(ext.rgb_medians[i], expected, atol=1.0)

    def test_rejects_partial_specular_glare(self) -> None:
        # Red sticker with 40% blown-out white glare inside the interior patch
        colors = [(200, 30, 30)] * 9
        frame, roi = _make_synthetic_face(colors, cell_px=60)
        x1, y1, x2, y2 = roi.cell_inner_box(0, 0, inner_ratio=0.5)
        glare_h = int((y2 - y1) * 0.40)
        frame[y1 : y1 + glare_h, x1:x2] = (255, 255, 255)  # Pure white specular highlight

        ext = extract_face_from_frame(frame, roi)
        # Glare-filtered median should still recover true red (200, 30, 30), not washed-out pink
        np.testing.assert_allclose(ext.rgb_medians[0], (200, 30, 30), atol=1.0)
        self.assertFalse(ext.qualities[0].severe_glare)

    def test_flags_severe_center_glare(self) -> None:
        colors = [(200, 30, 30)] * 9
        frame, roi = _make_synthetic_face(colors, cell_px=60)
        x1, y1, x2, y2 = roi.cell_inner_box(1, 1, inner_ratio=0.76)
        frame[y1:y2, x1:x2] = (255, 255, 255)  # 100% blown-out center

        ext = extract_face_from_frame(frame, roi)
        self.assertTrue(ext.qualities[4].severe_glare)
        warn = check_center_quality(ext)
        self.assertIsNotNone(warn)
        self.assertIn("glare", warn.lower())

    def test_center_annulus_dodges_brand_logo(self) -> None:
        # White center with a big blue GAN-style logo in the inner 45% of the cell
        colors = [(200, 200, 210)] * 9
        frame, roi = _make_synthetic_face(colors, cell_px=90)
        x1, y1, x2, y2 = roi.cell_inner_box(1, 1, inner_ratio=0.42)
        frame[y1:y2, x1:x2] = (200, 80, 10)  # Blue logo in BGR

        ext = extract_face_from_frame(frame, roi)
        np.testing.assert_allclose(ext.rgb_medians[4], (200, 200, 210), atol=1.0)

    def test_vivid_red_orange_not_flagged_as_glare(self) -> None:
        # Bright red/orange stickers can have R >= 245 without any white specular glare
        colors = [(252, 55, 45)] * 9
        frame, roi = _make_synthetic_face(colors, cell_px=60)
        ext = extract_face_from_frame(frame, roi)
        self.assertFalse(ext.qualities[4].severe_glare)
        self.assertIsNone(check_center_quality(ext))
        np.testing.assert_allclose(ext.rgb_medians[4], (252, 55, 45), atol=1.0)

    def test_multi_frame_burst_suppresses_sensor_noise(self) -> None:
        rng = np.random.default_rng(0)
        colors = [(40, 140, 60)] * 9
        base, roi = _make_synthetic_face(colors, cell_px=60)
        burst = []
        for _ in range(10):
            noise = rng.normal(0, 12.0, size=base.shape)
            noisy = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            burst.append(noisy)

        ext = extract_face_from_burst(burst, roi)
        np.testing.assert_allclose(ext.rgb_medians[4], (40, 140, 60), atol=3.0)


if __name__ == "__main__":
    unittest.main()
