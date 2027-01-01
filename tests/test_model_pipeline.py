"""Tests for Milestone 2: linear-RGB augmentations, features, baselines, MLP, and calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cube_solver.cube.constants import FACE_ORDER
from cube_solver.eval.dataset import CubeScanSample
from cube_solver.model.augmentations import (
    augment_cube_rgb,
    linear_to_srgb,
    make_lighting_preset_config,
    srgb_to_linear,
)
from cube_solver.model.baselines import RawHSVBaseline, SixCenterDeltaEBaseline
from cube_solver.model.calibration import compute_ece, compute_nll, fit_temperature
from cube_solver.model.classifier import StickerColorMLP
from cube_solver.model.features import (
    build_center_conditioned_features,
    build_white_balance_features,
)
from cube_solver.model.train import train_and_calibrate


def _make_synthetic_scan(seed: int = 0) -> CubeScanSample:
    """Create a synthetic 54-sticker scan with realistic Western cube RGBs."""
    rng = np.random.default_rng(seed)
    palette = np.array(
        [
            [225, 225, 230],  # U = White
            [210, 35, 35],    # R = Red
            [20, 145, 55],    # F = Green
            [215, 200, 35],   # D = Yellow
            [240, 105, 15],   # L = Orange
            [15, 80, 185],    # B = Blue
        ],
        dtype=np.float32,
    )
    labels = np.repeat(np.arange(6, dtype=np.int64), 9)
    # Shuffle non-center stickers
    non_centers = [i for i in range(54) if i % 9 != 4]
    shuffled = rng.permutation(labels[non_centers])
    labels[non_centers] = shuffled

    rgb = palette[labels] + rng.normal(0.0, 4.0, size=(54, 3)).astype(np.float32)
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.float32)
    return CubeScanSample(
        scan_id=f"synth_{seed}",
        lighting="neutral",
        cube_id="synth",
        rgb_medians=rgb,
        lab_medians=np.zeros((54, 3), dtype=np.float32),
        rgb_iqr=np.zeros((54, 3), dtype=np.float32),
        labels=labels,
        scan_dir=Path("."),
    )


class TestMilestone2Pipeline(unittest.TestCase):
    def test_srgb_linear_round_trip(self) -> None:
        x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        rt = linear_to_srgb(srgb_to_linear(x))
        np.testing.assert_allclose(rt, x, atol=1e-5)

    def test_augment_cube_rgb_bounds_and_presets(self) -> None:
        scan = _make_synthetic_scan(0)
        rng = np.random.default_rng(123)
        for preset in ("warm", "dim", "glare"):
            cfg = make_lighting_preset_config(preset)
            aug = augment_cube_rgb(scan.rgb_medians, rng=rng, config=cfg)
            self.assertEqual(aug.shape, (54, 3))
            self.assertTrue(np.all((aug >= 0.0) & (aug <= 255.0)))

    def test_feature_dimensions(self) -> None:
        scan = _make_synthetic_scan(1)
        wb = build_white_balance_features(scan.rgb_medians)
        cc = build_center_conditioned_features(scan.rgb_medians)
        self.assertEqual(wb.shape, (54, 8))
        self.assertEqual(cc.shape, (54, 46))
        self.assertTrue(np.all(np.isfinite(wb)))
        self.assertTrue(np.all(np.isfinite(cc)))

    def test_baselines_valid_probabilities_and_accuracy(self) -> None:
        scan = _make_synthetic_scan(2)
        assert scan.labels is not None
        for baseline in (RawHSVBaseline(), SixCenterDeltaEBaseline()):
            probs = baseline.predict_proba(scan.rgb_medians)
            self.assertEqual(probs.shape, (54, 6))
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(54), atol=1e-5)
            acc = float((probs.argmax(axis=1) == scan.labels).mean())
            self.assertGreaterEqual(acc, 0.95)

    def test_temperature_scaling_improves_overconfident_logits(self) -> None:
        rng = np.random.default_rng(7)
        labels = rng.integers(0, 6, size=300)
        # Construct overconfident logits (scale=12) with ~15% label noise
        logits = rng.normal(0.0, 1.0, size=(300, 6)).astype(np.float32)
        for i, y in enumerate(labels):
            target = y if rng.random() > 0.15 else (y + 1) % 6
            logits[i, target] += 10.0

        report = fit_temperature(logits, labels)
        self.assertGreater(report.temperature, 1.0)
        self.assertLess(report.nll_after, report.nll_before)
        self.assertLessEqual(report.ece_after, report.ece_before + 1e-3)
        self.assertGreaterEqual(compute_ece(np.full((10, 6), 1 / 6), np.zeros(10, dtype=np.int64)), 0.0)
        self.assertGreater(compute_nll(logits, labels), 0.0)

    def test_train_calibrate_and_checkpoint_round_trip(self) -> None:
        scans = [_make_synthetic_scan(i) for i in range(3)]
        model, report = train_and_calibrate(
            train_scans=scans[:2],
            cal_scans=scans[2:],
            mode="center_conditioned",
            aug_per_train_scan=12,
            aug_per_cal_scan=8,
            epochs=8,
            seed=0,
        )
        self.assertGreater(report.accuracy, 0.85)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test_mlp.pt"
            model.save_checkpoint(ckpt)
            loaded = StickerColorMLP.load_checkpoint(ckpt)
            p1 = model.predict_proba(scans[2].rgb_medians)
            p2 = loaded.predict_proba(scans[2].rgb_medians)
            np.testing.assert_allclose(p1, p2, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
