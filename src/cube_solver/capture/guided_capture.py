"""Milestone 1 OpenCV guided 3x3 burst capture & scramble auto-labeling CLI.

Usage:
    # Collect auto-labeled offline dataset scans:
    python -m cube_solver.capture.guided_capture --mode dataset --lighting neutral --cube cube_a

    # Quick scan + manual verification into solver:
    python -m cube_solver.capture.guided_capture --mode scan
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cube_solver.cube.constants import COLOR_NAMES, FACE_ORDER, FACE_TO_COLOR, GUIDED_SCAN_PROMPTS
from cube_solver.cube.state import CubeState, apply_moves, generate_scramble
from cube_solver.solver.two_phase import solve_cube
from cube_solver.vision.patch_extractor import (
    FaceExtraction,
    GridROI,
    check_center_quality,
    compute_centered_grid_roi,
    extract_face_from_burst,
)


def _try_lock_camera_wb_exposure(cap: cv2.VideoCapture) -> dict[str, bool]:
    """Attempt to lock webcam auto-white-balance and auto-exposure on first frame."""
    status = {"auto_wb_disabled": False, "auto_exposure_disabled": False}
    try:
        status["auto_wb_disabled"] = bool(cap.set(cv2.CAP_PROP_AUTO_WB, 0))
    except Exception:
        pass
    try:
        # OpenCV backends vary: 0.25 (V4L2/AVFoundation manual) or 0
        ok = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if not ok:
            ok = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        status["auto_exposure_disabled"] = bool(ok)
    except Exception:
        pass
    return status


def _draw_overlay(
    frame: np.ndarray,
    roi: GridROI,
    face_idx: int,
    face_name: str,
    prompt: str,
    warning: str | None = None,
) -> np.ndarray:
    """Draw the guided 3x3 grid, inner patch boxes, and concise HUD on a frame copy."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Outer 3x3 grid box
    cv2.rectangle(vis, (roi.x, roi.y), (roi.x + roi.size, roi.y + roi.size), (255, 255, 255), 2)
    cs = roi.cell_size
    for i in (1, 2):
        lx = int(round(roi.x + i * cs))
        ly = int(round(roi.y + i * cs))
        cv2.line(vis, (lx, roi.y), (lx, roi.y + roi.size), (220, 220, 220), 1)
        cv2.line(vis, (roi.x, ly), (roi.x + roi.size, ly), (220, 220, 220), 1)

    # Inner ~50% sampling boxes (highlight center cell in cyan)
    for r in range(3):
        for c in range(3):
            x1, y1, x2, y2 = roi.cell_inner_box(r, c, inner_ratio=0.5)
            color = (0, 255, 255) if (r == 1 and c == 1) else (0, 255, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

    # Top HUD bar
    cv2.rectangle(vis, (0, 0), (w, 72), (20, 20, 20), -1)
    color_label = COLOR_NAMES[FACE_TO_COLOR[face_name]]
    header = f"Face {face_idx + 1}/6: {face_name} ({color_label} center)   [SPACE]=Capture  [R]=Retake Prev  [Q]=Quit"
    cv2.putText(vis, header, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, prompt, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 230, 255), 1, cv2.LINE_AA)

    if warning:
        cv2.rectangle(vis, (0, h - 42), (w, h), (0, 40, 140), -1)
        cv2.putText(vis, f"Note: {warning}", (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 255), 1, cv2.LINE_AA)

    return vis


def _capture_burst(cap: cv2.VideoCapture, num_frames: int = 10) -> list[np.ndarray]:
    """Capture a short burst of consecutive frames from the webcam."""
    burst: list[np.ndarray] = []
    for _ in range(num_frames):
        ok, frame = cap.read()
        if ok and frame is not None:
            burst.append(frame)
    return burst


def run_capture_session(
    mode: str = "dataset",
    lighting: str = "neutral",
    cube_id: str = "cube_a",
    output_root: Path = Path("data"),
    camera_index: int = 0,
    burst_frames: int = 10,
    scramble_length: int = 18,
    seed: int | None = None,
    mirror_preview: bool = True,
    initial_state: CubeState | None = None,
    batch_label: str | None = None,
) -> tuple[Path | None, CubeState | None]:
    """Run a guided 6-face webcam capture session and save artifacts to disk.

    Returns `(scan_dir, resulting_gt_state)` so batch mode can chain short
    mini-scrambles on top of the previous cube state without re-solving!
    """
    scramble: str | None = None
    gt_state: CubeState | None = None

    if mode == "dataset":
        base_state = initial_state if initial_state is not None else CubeState.solved()
        scramble = generate_scramble(length=scramble_length, seed=seed)
        gt_state = apply_moves(base_state, scramble)
        header = f"DATASET CAPTURE ({batch_label})" if batch_label else "DATASET CAPTURE"
        start_note = (
            "KEEP CUBE AS-IS (do NOT solve!) — apply these extra moves:"
            if initial_state is not None
            else "START FROM A SOLVED CUBE — apply this scramble:"
        )
        print("\n" + "=" * 70)
        print(f"{header} — {start_note}")
        print("Hold GREEN in Front (F) and WHITE on Top (U):")
        print(f"\n    {scramble}\n")
        print("Press ENTER here once done to open the webcam...")
        print("=" * 70)
        input()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}")

    # Warm up one frame so resolution & auto-exposure stabilize before locking
    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError("Failed to read initial frame from webcam")

    lock_status = _try_lock_camera_wb_exposure(cap)
    h, w = first_frame.shape[:2]
    roi = compute_centered_grid_roi(h, w)

    captured_extractions: dict[str, FaceExtraction] = {}
    captured_frames: dict[str, np.ndarray] = {}
    face_idx = 0
    last_warning: str | None = None

    try:
        while face_idx < len(GUIDED_SCAN_PROMPTS):
            face_name, prompt = GUIDED_SCAN_PROMPTS[face_idx]
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            display_frame = cv2.flip(frame, 1) if mirror_preview else frame
            vis = _draw_overlay(display_frame, roi, face_idx, face_name, prompt, warning=last_warning)
            cv2.imshow("Lighting-Invariant Cube Scanner", vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("Capture cancelled by user.")
                return None, None

            if key in (ord("r"), ord("R")) and face_idx > 0:
                face_idx -= 1
                last_warning = f"Retaking face {GUIDED_SCAN_PROMPTS[face_idx][0]}"
                continue

            if key == ord(" "):
                burst = _capture_burst(cap, num_frames=burst_frames)
                if not burst:
                    last_warning = "Failed to capture frames — try again."
                    continue

                extraction = extract_face_from_burst(burst, roi)
                captured_extractions[face_name] = extraction
                captured_frames[face_name] = burst[len(burst) // 2]

                # Gentle non-blocking center glare/darkness warning
                last_warning = check_center_quality(extraction)
                if last_warning:
                    print(f"[{face_name}] {last_warning}")
                else:
                    print(f"[{face_name}] Captured cleanly ({len(burst)} frames).")

                face_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Save scan bundle to disk
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    scan_dir = output_root / lighting / cube_id / f"scan_{timestamp}"
    scan_dir.mkdir(parents=True, exist_ok=True)

    rgb_all = np.concatenate([captured_extractions[f].rgb_medians for f in FACE_ORDER], axis=0)
    lab_all = np.concatenate([captured_extractions[f].lab_medians for f in FACE_ORDER], axis=0)
    iqr_all = np.concatenate([captured_extractions[f].rgb_iqr for f in FACE_ORDER], axis=0)

    for f in FACE_ORDER:
        cv2.imwrite(str(scan_dir / f"face_{f}.png"), captured_frames[f])

    np.savez(
        scan_dir / "features.npz",
        rgb_medians=rgb_all,
        lab_medians=lab_all,
        rgb_iqr=iqr_all,
    )

    qualities_json = {
        f: [
            {
                "clipped_frac": q.clipped_frac,
                "dark_frac": q.dark_frac,
                "severe_glare": q.severe_glare,
                "severe_dark": q.severe_dark,
            }
            for q in captured_extractions[f].qualities
        ]
        for f in FACE_ORDER
    }

    metadata = {
        "timestamp_utc": timestamp,
        "mode": mode,
        "lighting": lighting,
        "cube_id": cube_id,
        "burst_frames": burst_frames,
        "roi": {"x": roi.x, "y": roi.y, "size": roi.size},
        "camera_lock_status": lock_status,
        "scramble": scramble,
        "ground_truth_facelets": gt_state.facelets if gt_state else None,
        "ground_truth_colors": gt_state.to_colors() if gt_state else None,
        "qualities": qualities_json,
    }
    (scan_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved scan to: {scan_dir}")

    if mode == "scan":
        print("\nMilestone 1 manual-verify mode: enter 54-char color string (W/R/G/Y/O/B) to test solver, or ENTER to skip:")
        raw = input("> ").strip()
        if raw:
            state = CubeState.from_colors(raw)
            res = solve_cube(state)
            print(f"Verified solution ({res.move_count} moves): {res.solution}")

    return scan_dir, gt_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Guided 3x3 Rubik's cube webcam capture tool.")
    parser.add_argument("--mode", choices=("dataset", "scan"), default="dataset")
    parser.add_argument("--lighting", default="neutral", help="Lighting slice name (neutral, warm, dim, glare)")
    parser.add_argument("--cube", default="cube_a", help="Cube identifier (e.g. cube_a, cube_b)")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--burst-frames", type=int, default=10)
    parser.add_argument("--scramble-length", type=int, default=18, help="Moves for the first scramble")
    parser.add_argument("--batch", type=int, default=1, help="Number of chained scans without re-solving")
    parser.add_argument("--step-moves", type=int, default=6, help="Extra moves between chained batch scans")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror on webcam preview")
    args = parser.parse_args()

    current_state: CubeState | None = None
    for i in range(max(1, args.batch)):
        is_chained = i > 0 and args.mode == "dataset"
        cur_len = args.step_moves if is_chained else args.scramble_length
        cur_seed = (args.seed + i) if args.seed is not None else None
        batch_label = f"Scan {i + 1}/{args.batch}" if args.batch > 1 else None

        scan_dir, current_state = run_capture_session(
            mode=args.mode,
            lighting=args.lighting,
            cube_id=args.cube,
            output_root=args.output_dir,
            camera_index=args.camera,
            burst_frames=args.burst_frames,
            scramble_length=cur_len,
            seed=cur_seed,
            mirror_preview=not args.no_mirror,
            initial_state=current_state if is_chained else None,
            batch_label=batch_label,
        )
        if scan_dir is None:
            break

    if args.batch > 1 and current_state is not None:
        try:
            sol = solve_cube(current_state)
            print("\n" + "=" * 70)
            print(f"Batch complete! Optional moves to return your cube to solved ({sol.move_count} moves):")
            print(f"  (Hold GREEN front, WHITE top): {sol.solution}")
            print("=" * 70)
        except Exception:
            pass


if __name__ == "__main__":
    main()
