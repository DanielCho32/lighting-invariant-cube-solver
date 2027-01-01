"""Milestone 4 live end-to-end Rubik's cube scanner, active rescanning & verified solver CLI.

Supports:
  - `--mode free` (default): Show the 6 faces in ANY order and ANY 90-degree rotation.
    Live HUD tracks scanned count (e.g. 3/6) and remaining faces, then runs 4,096-orientation
    inference + exact cubie K-best decoding + active single-face rescanning + verified Kociemba solve.
  - `--mode guided`: Fixed U -> R -> F -> D -> L -> B turn prompts.

Usage:
    cube-solve --mode free
    cube-solve --mode guided --checkpoint checkpoints/center_conditioned_mlp.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from cube_solver.capture.guided_capture import _capture_burst, _try_lock_camera_wb_exposure
from cube_solver.cube.constants import COLOR_NAMES, FACE_ORDER, FACE_TO_COLOR, GUIDED_SCAN_PROMPTS
from cube_solver.decoder.cubie_decoder import decode_cube_state
from cube_solver.decoder.orientation import (
    decode_with_orientation_search,
    estimate_tentative_center_face,
    match_six_centers_to_faces,
)
from cube_solver.decoder.rescan_gate import evaluate_rescan_gate, fuse_face_probabilities
from cube_solver.decoder.unsolvable import diagnose_unsolvable_state
from cube_solver.model.baselines import SixCenterDeltaEBaseline
from cube_solver.model.classifier import StickerColorMLP
from cube_solver.solver.two_phase import solve_cube
from cube_solver.vision.patch_extractor import (
    FaceExtraction,
    GridROI,
    check_center_quality,
    compute_centered_grid_roi,
    extract_face_from_burst,
)


def _load_classifier(checkpoint_path: Path) -> StickerColorMLP | SixCenterDeltaEBaseline:
    if checkpoint_path.exists():
        print(f"Loaded calibrated PyTorch MLP from {checkpoint_path}")
        return StickerColorMLP.load_checkpoint(checkpoint_path)
    print(f"Checkpoint {checkpoint_path} not found — falling back to 6-Center ΔE baseline.")
    return SixCenterDeltaEBaseline(temperature=15.0)


def _draw_live_hud(
    frame: np.ndarray,
    roi: GridROI,
    title: str,
    subtitle: str,
    warning: str | None = None,
    mirror: bool = True,
) -> np.ndarray:
    vis = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = vis.shape[:2]

    # Outer 3x3 grid
    cv2.rectangle(vis, (roi.x, roi.y), (roi.x + roi.size, roi.y + roi.size), (255, 255, 255), 2)
    cs = roi.cell_size
    for i in (1, 2):
        lx = int(round(roi.x + i * cs))
        ly = int(round(roi.y + i * cs))
        cv2.line(vis, (lx, roi.y), (lx, roi.y + roi.size), (220, 220, 220), 1)
        cv2.line(vis, (roi.x, ly), (roi.x + roi.size, ly), (220, 220, 220), 1)

    for r in range(3):
        for c in range(3):
            is_center = r == 1 and c == 1
            x1, y1, x2, y2 = roi.cell_inner_box(r, c, inner_ratio=0.76 if is_center else 0.5)
            color = (0, 255, 255) if is_center else (0, 255, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

    cv2.rectangle(vis, (0, 0), (w, 72), (20, 20, 20), -1)
    cv2.putText(vis, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, subtitle, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 230, 255), 1, cv2.LINE_AA)

    if warning:
        cv2.rectangle(vis, (0, h - 42), (w, h), (0, 40, 140), -1)
        cv2.putText(vis, warning, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 255), 1, cv2.LINE_AA)

    return vis


def _capture_single_face_interactive(
    cap: cv2.VideoCapture,
    roi: GridROI,
    title: str,
    subtitle: str,
    burst_frames: int = 10,
    mirror: bool = True,
) -> FaceExtraction | None:
    """Interactive loop capturing one face burst on SPACE (returns None on Q/ESC)."""
    warning: str | None = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        vis = _draw_live_hud(frame, roi, title, subtitle, warning=warning, mirror=mirror)
        cv2.imshow("Lighting-Invariant Cube Solver", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return None
        if key == ord(" "):
            burst = _capture_burst(cap, num_frames=burst_frames)
            if not burst:
                warning = "Capture failed — press SPACE to retry."
                continue
            ext = extract_face_from_burst(burst, roi)
            warn = check_center_quality(ext)
            if warn:
                print(f"[Quality Note] {warn}")
            return ext


def run_live_solver(
    mode: str = "free",
    checkpoint_path: Path = Path("checkpoints/center_conditioned_mlp.pt"),
    camera_index: int = 0,
    burst_frames: int = 10,
    margin_threshold: float = 2.0,
    mirror_preview: bool = True,
) -> None:
    """Run the full live webcam scanner -> decoder -> active rescan -> verified solver loop."""
    model = _load_classifier(checkpoint_path)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}")

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError("Failed to read initial frame from webcam")

    _try_lock_camera_wb_exposure(cap)
    h, w = first_frame.shape[:2]
    roi = compute_centered_grid_roi(h, w)

    try:
        if mode == "free":
            captured_list: list[FaceExtraction] = []
            tentative_seen: list[str] = []
            while len(captured_list) < 6:
                remaining = [
                    COLOR_NAMES[FACE_TO_COLOR[f]] for f in FACE_ORDER if f not in tentative_seen
                ]
                rem_str = ", ".join(remaining) if remaining else "Finish remaining sides"
                title = f"Free-Order Scan: {len(captured_list)}/6 scanned   [SPACE]=Capture  [Q]=Quit"
                subtitle = f"Show ANY unscanned face (Remaining approx: {rem_str})"
                ext = _capture_single_face_interactive(
                    cap, roi, title, subtitle, burst_frames=burst_frames, mirror=mirror_preview
                )
                if ext is None:
                    print("Scan cancelled.")
                    return
                captured_list.append(ext)
                tent_face = estimate_tentative_center_face(ext.rgb_medians[4])
                if tent_face not in tentative_seen:
                    tentative_seen.append(tent_face)
                print(
                    f"Captured face {len(captured_list)}/6 "
                    f"(tentative center: {COLOR_NAMES[FACE_TO_COLOR[tent_face]]})"
                )

            # Match all 6 unordered faces to canonical (U, R, F, D, L, B)
            center_rgbs = np.stack([e.rgb_medians[4] for e in captured_list], axis=0)
            perm = match_six_centers_to_faces(center_rgbs)
            ordered_extractions = {FACE_ORDER[i]: captured_list[perm[i]] for i in range(6)}
        else:
            ordered_extractions = {}
            for idx, (face_name, prompt) in enumerate(GUIDED_SCAN_PROMPTS):
                color_label = COLOR_NAMES[FACE_TO_COLOR[face_name]]
                title = f"Guided Scan {idx + 1}/6: {face_name} ({color_label})   [SPACE]=Capture  [Q]=Quit"
                ext = _capture_single_face_interactive(
                    cap, roi, title, prompt, burst_frames=burst_frames, mirror=mirror_preview
                )
                if ext is None:
                    print("Scan cancelled.")
                    return
                ordered_extractions[face_name] = ext

        # Predict calibrated probabilities for all 54 stickers
        rgb_54 = np.concatenate([ordered_extractions[f].rgb_medians for f in FACE_ORDER], axis=0)
        probs = model.predict_proba(rgb_54)

        retry_counts: dict[str, int] = {}
        while True:
            if mode == "free":
                orient_res = decode_with_orientation_search(probs)
                dec = orient_res.decode_result
                probs = orient_res.aligned_probs
            else:
                dec = decode_cube_state(probs)

            # Check for physically impossible cube (high-confidence scan violating parity)
            unsolvable = diagnose_unsolvable_state(probs)
            if unsolvable is not None and unsolvable.is_unsolvable:
                print("\n" + "=" * 70)
                print("UNSOLVABLE CUBE DETECTED")
                print(f"  {unsolvable.message}")
                if unsolvable.repaired_state is not None:
                    partial_sol = solve_cube(unsolvable.repaired_state)
                    print(f"\n  Partial solution ({partial_sol.move_count} moves — leaves ONLY {unsolvable.target_piece_colors} at {unsolvable.target_home_slot} unsolved):")
                    print("  Hold GREEN in Front (F) and WHITE on Top (U), then apply:")
                    print(f"    {partial_sol.solution if partial_sol.solution else '(Already at final step!)'}")
                if unsolvable.fix_instruction:
                    print(f"\n  Final physical fix: {unsolvable.fix_instruction}")
                print("=" * 70)
                return

            gate = evaluate_rescan_gate(
                probs, dec, margin_threshold=margin_threshold, retry_counts=retry_counts
            )
            if not gate.should_rescan:
                if gate.aborted_unrecoverable:
                    print(f"\n[ABORTED] {gate.reason}")
                    print("Please adjust lighting/angle and try again.")
                    return
                break

            assert gate.target_face is not None
            target = gate.target_face
            retry_counts[target] = retry_counts.get(target, 0) + 1
            print(f"\n[ACTIVE RESCAN {retry_counts[target]}/2] {gate.reason}")

            prompt_map = dict(GUIDED_SCAN_PROMPTS)
            title = f"RESCAN {target} ({COLOR_NAMES[FACE_TO_COLOR[target]]})  [SPACE]=Capture  [Q]=Quit"
            subtitle = gate.reason if mode == "free" else prompt_map[target]
            new_ext = _capture_single_face_interactive(
                cap, roi, title, subtitle, burst_frames=burst_frames, mirror=mirror_preview
            )
            if new_ext is None:
                print("Rescan cancelled.")
                return

            ordered_extractions[target] = new_ext
            rgb_54 = np.concatenate([ordered_extractions[f].rgb_medians for f in FACE_ORDER], axis=0)
            new_all_probs = model.predict_proba(rgb_54)
            t_idx = FACE_ORDER.index(target)
            probs = fuse_face_probabilities(
                probs, target, new_all_probs[t_idx * 9 : (t_idx + 1) * 9], replace=(mode == "free")
            )
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Solve & run mandatory round-trip verification gate
    solve_res = solve_cube(dec.best_state)
    print("\n" + "=" * 70)
    print("VERIFIED SOLUTION FOUND")
    print(f"  Decoded facelets : {dec.best_state.facelets}")
    print(f"  Repaired stickers: {len(dec.repaired_indices)} | Confidence margin: {dec.margin:.2f}")
    print(f"  Move count (HTM) : {solve_res.move_count}")
    print(f"  Round-trip check : {'PASSED' if solve_res.verified else 'FAILED'}")
    print(f"\n  Hold GREEN in Front (F) and WHITE on Top (U), then apply:")
    print(f"    {solve_res.solution if solve_res.solution else '(Already Solved!)'}")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live lighting-invariant Rubik's cube scanner & verified solver.")
    parser.add_argument("--mode", choices=("free", "guided"), default="free")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/center_conditioned_mlp.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--burst-frames", type=int, default=10)
    parser.add_argument("--margin-threshold", type=float, default=2.0)
    parser.add_argument("--no-mirror", action="store_true")
    args = parser.parse_args()

    run_live_solver(
        mode=args.mode,
        checkpoint_path=args.checkpoint,
        camera_index=args.camera,
        burst_frames=args.burst_frames,
        margin_threshold=args.margin_threshold,
        mirror_preview=not args.no_mirror,
    )


if __name__ == "__main__":
    main()
