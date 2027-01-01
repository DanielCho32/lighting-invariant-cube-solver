"""Milestone 2 training, temperature-scaling calibration, and synthetic stress-test CLI.

Usage:
    python -m cube_solver.model.train --data-dir data --lighting neutral --cube cube_a
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from cube_solver.eval.dataset import CubeScanSample, load_dataset
from cube_solver.model.augmentations import (
    LightingAugmentConfig,
    augment_cube_rgb,
    make_lighting_preset_config,
)
from cube_solver.model.baselines import RawHSVBaseline, SixCenterDeltaEBaseline
from cube_solver.model.calibration import CalibrationReport, compute_ece, compute_nll, fit_temperature
from cube_solver.model.classifier import FeatureMode, StickerColorMLP, extract_feature_matrix
from cube_solver.model.features import CENTER_INDEX_LIST

# Exclude the 6 fixed center stickers from training loss so the MLP never memorizes trivial identity
_NON_CENTER_MASK = np.ones(54, dtype=bool)
_NON_CENTER_MASK[list(CENTER_INDEX_LIST)] = False


def _generate_augmented_dataset(
    scans: Sequence[CubeScanSample],
    mode: FeatureMode,
    aug_per_scan: int,
    seed: int,
    config: LightingAugmentConfig = LightingAugmentConfig(),
    include_clean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (N, D) feature matrix and (N,) labels over non-center stickers."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for scan in scans:
        if scan.labels is None:
            continue
        non_center_labels = scan.labels[_NON_CENTER_MASK]

        if include_clean:
            feats = extract_feature_matrix(scan.rgb_medians, mode=mode)
            xs.append(feats[_NON_CENTER_MASK])
            ys.append(non_center_labels)

        for _ in range(aug_per_scan):
            aug_rgb = augment_cube_rgb(scan.rgb_medians, rng=rng, config=config)
            feats = extract_feature_matrix(aug_rgb, mode=mode)
            xs.append(feats[_NON_CENTER_MASK])
            ys.append(non_center_labels)

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_and_calibrate(
    train_scans: Sequence[CubeScanSample],
    cal_scans: Sequence[CubeScanSample],
    mode: FeatureMode = "center_conditioned",
    aug_per_train_scan: int = 80,
    aug_per_cal_scan: int = 30,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[StickerColorMLP, CalibrationReport]:
    """Train a StickerColorMLP with linear-RGB augmentations and fit temperature scaling."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train, y_train = _generate_augmented_dataset(
        train_scans, mode=mode, aug_per_scan=aug_per_train_scan, seed=seed
    )
    x_cal, y_cal = _generate_augmented_dataset(
        cal_scans, mode=mode, aug_per_scan=aug_per_cal_scan, seed=seed + 1000
    )

    input_dim = int(x_train.shape[1])
    model = StickerColorMLP(input_dim=input_dim, hidden_dim=96, dropout=0.15, mode=mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        cal_logits = model(torch.from_numpy(x_cal)).numpy().astype(np.float32)

    cal_report = fit_temperature(cal_logits, y_cal)
    model.temperature.fill_(cal_report.temperature)
    return model, cal_report


def _evaluate_model_on_rgb_set(
    model: RawHSVBaseline | SixCenterDeltaEBaseline | StickerColorMLP,
    rgb_list: Sequence[np.ndarray],
    label_list: Sequence[np.ndarray],
) -> tuple[float, float, float]:
    """Return (non-center accuracy, NLL, ECE) across a list of (54, 3) scans."""
    all_probs: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for rgb, labels in zip(rgb_list, label_list):
        probs = model.predict_proba(rgb)[_NON_CENTER_MASK]
        logits = model.predict_logits(rgb)[_NON_CENTER_MASK]
        if isinstance(model, StickerColorMLP):
            logits = logits / max(float(model.temperature.item()), 1e-3)
        elif isinstance(model, SixCenterDeltaEBaseline):
            logits = logits / max(model.temperature, 1e-3)
        all_probs.append(probs)
        all_logits.append(logits)
        all_labels.append(labels[_NON_CENTER_MASK])

    probs_arr = np.concatenate(all_probs, axis=0)
    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)

    acc = float((np.argmax(probs_arr, axis=1) == labels_arr).mean())
    nll = compute_nll(logits_arr, labels_arr, temperature=1.0)
    ece = compute_ece(probs_arr, labels_arr)
    return acc, nll, ece


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate Milestone 2 sticker classifiers.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lighting", default="neutral")
    parser.add_argument("--cube", default="cube_a")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--aug-per-scan", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scans = load_dataset(args.data_dir, lightings=[args.lighting], cube_ids=[args.cube])
    labeled_scans = [s for s in scans if s.labels is not None]
    if not labeled_scans:
        raise SystemExit(f"No labeled scans found in {args.data_dir}/{args.lighting}/{args.cube}")

    # Hold out ~25% of neutral scans for calibration when >= 4 scans exist; otherwise share with distinct augs
    if len(labeled_scans) >= 4:
        split = max(1, int(round(len(labeled_scans) * 0.75)))
        train_scans, cal_scans = labeled_scans[:split], labeled_scans[split:]
    else:
        train_scans, cal_scans = labeled_scans, labeled_scans

    print(f"Loaded {len(labeled_scans)} labeled scans ({len(train_scans)} train, {len(cal_scans)} cal).")

    # 1. Train & calibrate center-conditioned MLP
    cc_mlp, cc_cal = train_and_calibrate(
        train_scans,
        cal_scans,
        mode="center_conditioned",
        aug_per_train_scan=args.aug_per_scan,
        epochs=args.epochs,
        seed=args.seed,
    )
    cc_path = args.checkpoint_dir / "center_conditioned_mlp.pt"
    cc_mlp.save_checkpoint(cc_path)

    # 2. Train & calibrate white-balance-only MLP (ablation baseline)
    wb_mlp, wb_cal = train_and_calibrate(
        train_scans,
        cal_scans,
        mode="white_balance_only",
        aug_per_train_scan=args.aug_per_scan,
        epochs=args.epochs,
        seed=args.seed,
    )
    wb_path = args.checkpoint_dir / "white_balance_mlp.pt"
    wb_mlp.save_checkpoint(wb_path)

    # 3. Fit temperature for non-ML 6-Center ΔE baseline on the same calibration scans
    delta_e = SixCenterDeltaEBaseline(temperature=15.0)
    rng_cal = np.random.default_rng(args.seed + 2000)
    de_logits, de_labels = [], []
    for s in cal_scans:
        assert s.labels is not None
        for _ in range(20):
            aug_rgb = augment_cube_rgb(s.rgb_medians, rng=rng_cal)
            de_logits.append(delta_e.predict_logits(aug_rgb)[_NON_CENTER_MASK])
            de_labels.append(s.labels[_NON_CENTER_MASK])
    de_cal = fit_temperature(np.concatenate(de_logits), np.concatenate(de_labels))
    delta_e.temperature = de_cal.temperature

    raw_hsv = RawHSVBaseline()

    print("\n=== Calibration Summary (Held-Out Augmented Split) ===")
    print(
        f"6-Center MLP: T={cc_cal.temperature:.3f} | "
        f"NLL {cc_cal.nll_before:.4f} -> {cc_cal.nll_after:.4f} | "
        f"ECE {cc_cal.ece_before:.4f} -> {cc_cal.ece_after:.4f} | Acc={100*cc_cal.accuracy:.1f}%"
    )
    print(
        f"WB-Only  MLP: T={wb_cal.temperature:.3f} | "
        f"NLL {wb_cal.nll_before:.4f} -> {wb_cal.nll_after:.4f} | "
        f"ECE {wb_cal.ece_before:.4f} -> {wb_cal.ece_after:.4f} | Acc={100*wb_cal.accuracy:.1f}%"
    )
    print(
        f"6-Center  ΔE: T={de_cal.temperature:.3f} | "
        f"NLL {de_cal.nll_before:.4f} -> {de_cal.nll_after:.4f} | "
        f"ECE {de_cal.ece_before:.4f} -> {de_cal.ece_after:.4f} | Acc={100*de_cal.accuracy:.1f}%"
    )

    # 4. Synthetic stress-test comparison across unseen lighting presets
    rng_eval = np.random.default_rng(args.seed + 9999)
    models = [
        ("Raw HSV", raw_hsv),
        ("WB-Only MLP", wb_mlp),
        ("6-Center ΔE", delta_e),
        ("6-Center MLP", cc_mlp),
    ]
    print("\n=== Synthetic Zero-Shot Lighting Stress Test (Non-Center Sticker Accuracy) ===")
    header = f"{'Model':<16} | {'Warm (2500K)':>12} | {'Dim':>12} | {'Glare':>12}"
    print(header)
    print("-" * len(header))

    preset_sets: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for preset in ("warm", "dim", "glare"):
        cfg = make_lighting_preset_config(preset)
        rgbs, lbls = [], []
        for s in cal_scans:
            assert s.labels is not None
            for _ in range(15):
                rgbs.append(augment_cube_rgb(s.rgb_medians, rng=rng_eval, config=cfg))
                lbls.append(s.labels)
        preset_sets[preset] = (rgbs, lbls)

    for name, mdl in models:
        scores = {}
        for preset in ("warm", "dim", "glare"):
            acc, _, _ = _evaluate_model_on_rgb_set(mdl, *preset_sets[preset])
            scores[preset] = f"{100 * acc:5.1f}%"
        print(f"{name:<16} | {scores['warm']:>12} | {scores['dim']:>12} | {scores['glare']:>12}")

    print(f"\nSaved checkpoints to {args.checkpoint_dir}/")


if __name__ == "__main__":
    main()
