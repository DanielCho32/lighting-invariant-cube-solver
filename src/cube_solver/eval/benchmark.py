"""Milestone 3 full end-to-end ablation & benchmark runner.

Evaluates the 6-stage ablation ladder across real lighting slices in `data/`
(and optional synthetic warm/dim/glare stress slices) and prints a Markdown
benchmark table ready for README.md.

Usage:
    python -m cube_solver.eval.benchmark --data-dir data --include-synthetic
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from cube_solver.cube.constants import CENTER_INDICES, FACE_ORDER
from cube_solver.cube.state import CubeState, verify_cube_laws
from cube_solver.decoder.cubie_decoder import decode_cube_state
from cube_solver.decoder.rescan_gate import evaluate_rescan_gate, tune_rescan_threshold
from cube_solver.eval.dataset import CubeScanSample, load_dataset
from cube_solver.model.augmentations import augment_cube_rgb, make_lighting_preset_config
from cube_solver.model.baselines import RawHSVBaseline, SixCenterDeltaEBaseline
from cube_solver.model.calibration import fit_temperature
from cube_solver.model.classifier import StickerColorMLP
from cube_solver.model.train import train_and_calibrate

_CENTER_SET = set(CENTER_INDICES.values())
_NON_CENTER_MASK = np.array([i not in _CENTER_SET for i in range(54)], dtype=bool)


@dataclass(frozen=True)
class SliceMetrics:
    sticker_acc: float
    raw_valid_rate: float
    exact_state_rate: float
    silent_error_rate: float
    rescan_rate: float


def _argmax_facelets(probs_54x6: np.ndarray) -> str:
    chars = [FACE_ORDER[int(i)] for i in np.argmax(probs_54x6, axis=1)]
    for face, idx in CENTER_INDICES.items():
        chars[idx] = face
    return "".join(chars)


def evaluate_stage_on_slice(
    model: RawHSVBaseline | SixCenterDeltaEBaseline | StickerColorMLP,
    rgbs: Sequence[np.ndarray],
    gt_facelets: Sequence[str],
    use_decoder: bool = False,
    use_rescan_gate: bool = False,
    tau: float = 2.0,
) -> SliceMetrics:
    """Evaluate a pipeline stage on a slice of (rgb_54x3, gt_facelets) scans."""
    n = len(rgbs)
    if n == 0:
        return SliceMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    sticker_correct = 0
    sticker_total = 0
    raw_valid_cnt = 0
    exact_cnt = 0
    accepted_cnt = 0
    accepted_wrong_cnt = 0
    rescan_cnt = 0

    for rgb, gt in zip(rgbs, gt_facelets):
        probs = model.predict_proba(rgb)
        raw_str = _argmax_facelets(probs)
        raw_state = CubeState(raw_str)
        is_raw_valid = verify_cube_laws(raw_state).is_valid
        if is_raw_valid:
            raw_valid_cnt += 1

        # Per-sticker accuracy (non-center)
        for i in range(54):
            if i not in _CENTER_SET:
                sticker_total += 1
                if raw_str[i] == gt[i]:
                    sticker_correct += 1

        if use_decoder:
            dec = decode_cube_state(probs)
            pred_str = dec.best_state.facelets
            is_exact = pred_str == gt
            if is_exact:
                exact_cnt += 1

            if use_rescan_gate:
                gate = evaluate_rescan_gate(probs, dec, margin_threshold=tau)
                if gate.should_rescan or gate.aborted_unrecoverable:
                    rescan_cnt += 1
                else:
                    accepted_cnt += 1
                    if not is_exact:
                        accepted_wrong_cnt += 1
            else:
                accepted_cnt += 1
                if not is_exact:
                    accepted_wrong_cnt += 1
        else:
            is_exact = raw_str == gt
            if is_exact:
                exact_cnt += 1
            accepted_cnt += 1
            if not is_exact:
                accepted_wrong_cnt += 1

    silent_err = (accepted_wrong_cnt / accepted_cnt) if accepted_cnt > 0 else 0.0
    return SliceMetrics(
        sticker_acc=sticker_correct / max(sticker_total, 1),
        raw_valid_rate=raw_valid_cnt / n,
        exact_state_rate=exact_cnt / n,
        silent_error_rate=silent_err,
        rescan_rate=rescan_cnt / n,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 6-stage ablation benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--retrain", action="store_true", help="Force retraining MLPs before benchmarking")
    parser.add_argument("--include-synthetic", action="store_true", help="Include synthetic warm/dim/glare slices")
    parser.add_argument("--synth-per-preset", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_scans = [s for s in load_dataset(args.data_dir) if s.labels is not None]
    neutral_a = [s for s in all_scans if s.lighting == "neutral" and s.cube_id == "cube_a"]
    if not neutral_a:
        raise SystemExit(f"No labeled neutral cube_a scans found in {args.data_dir}")

    if len(neutral_a) >= 4:
        split = max(1, int(round(len(neutral_a) * 0.75)))
        train_scans, cal_scans = neutral_a[:split], neutral_a[split:]
    else:
        train_scans, cal_scans = neutral_a, neutral_a

    cc_path = args.checkpoint_dir / "center_conditioned_mlp.pt"
    wb_path = args.checkpoint_dir / "white_balance_mlp.pt"

    if args.retrain or not cc_path.exists() or not wb_path.exists():
        print("Training & calibrating MLPs...")
        cc_mlp, _ = train_and_calibrate(train_scans, cal_scans, mode="center_conditioned", seed=args.seed)
        wb_mlp, _ = train_and_calibrate(train_scans, cal_scans, mode="white_balance_only", seed=args.seed)
        cc_mlp.save_checkpoint(cc_path)
        wb_mlp.save_checkpoint(wb_path)
    else:
        cc_mlp = StickerColorMLP.load_checkpoint(cc_path)
        wb_mlp = StickerColorMLP.load_checkpoint(wb_path)

    # Calibrate 6-Center ΔE baseline
    delta_e = SixCenterDeltaEBaseline(temperature=15.0)
    rng_cal = np.random.default_rng(args.seed + 2000)
    de_logits, de_labels = [], []
    cal_margins, cal_exact = [], []
    for s in cal_scans:
        assert s.labels is not None
        gt_str = "".join(FACE_ORDER[int(i)] for i in s.labels)
        for _ in range(15):
            aug_rgb = augment_cube_rgb(s.rgb_medians, rng=rng_cal)
            de_logits.append(delta_e.predict_logits(aug_rgb)[_NON_CENTER_MASK])
            de_labels.append(s.labels[_NON_CENTER_MASK])

            probs = cc_mlp.predict_proba(aug_rgb)
            dec = decode_cube_state(probs)
            cal_margins.append(dec.margin)
            cal_exact.append(dec.best_state.facelets == gt_str)

    delta_e.temperature = fit_temperature(np.concatenate(de_logits), np.concatenate(de_labels)).temperature
    tau = tune_rescan_threshold(cal_margins, cal_exact, max_silent_error_rate=0.02)
    raw_hsv = RawHSVBaseline()
    print(f"Tuned active-rescanning margin threshold tau = {tau:.2f} (target silent error <= 2.0%)")

    # Assemble evaluation slices: real slices in data/ + optional synthetic stress slices
    slices: dict[str, tuple[list[np.ndarray], list[str]]] = {}
    for s in all_scans:
        assert s.labels is not None
        key = f"real:{s.lighting}/{s.cube_id}"
        slices.setdefault(key, ([], []))
        slices[key][0].append(s.rgb_medians)
        slices[key][1].append("".join(FACE_ORDER[int(i)] for i in s.labels))

    if args.include_synthetic:
        rng_eval = np.random.default_rng(args.seed + 7777)
        for preset in ("warm", "dim", "glare"):
            cfg = make_lighting_preset_config(preset)
            rgbs, gts = [], []
            for idx in range(args.synth_per_preset):
                src = cal_scans[idx % len(cal_scans)]
                assert src.labels is not None
                rgbs.append(augment_cube_rgb(src.rgb_medians, rng=rng_eval, config=cfg))
                gts.append("".join(FACE_ORDER[int(i)] for i in src.labels))
            slices[f"synth:{preset}"] = (rgbs, gts)

    stages = [
        ("Raw HSV", raw_hsv, False, False),
        ("WB-Only MLP", wb_mlp, False, False),
        ("6-Center ΔE (Non-ML)", delta_e, False, False),
        ("6-Center MLP (Calibrated)", cc_mlp, False, False),
        ("+ Exact Cubie K-Best Decoder", cc_mlp, True, False),
        ("+ Active Rescanning Gate", cc_mlp, True, True),
    ]

    slice_names = list(slices.keys())
    print("\n### Exact-State Recovery Rate (and Silent-Error / Rescan Rate for Gate)\n")
    header = "| Pipeline Stage | " + " | ".join(slice_names) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(slice_names)) + " |"
    print(header)
    print(sep)

    for stage_name, mdl, use_dec, use_gate in stages:
        cells = []
        for sname in slice_names:
            m = evaluate_stage_on_slice(
                mdl, *slices[sname], use_decoder=use_dec, use_rescan_gate=use_gate, tau=tau
            )
            if use_gate:
                cells.append(
                    f"err {100*m.silent_error_rate:.1f}% / rescan {100*m.rescan_rate:.0f}%"
                )
            else:
                cells.append(f"{100*m.exact_state_rate:.1f}% (stk {100*m.sticker_acc:.1f}%)")
        print(f"| {stage_name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
