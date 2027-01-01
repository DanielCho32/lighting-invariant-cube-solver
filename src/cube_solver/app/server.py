"""Zero-dependency local HTTP server powering the 3D Rubik's Cube Solver web app.

Endpoints:
  GET  /                  -> Serves static web UI (index.html, styles.css, app.js)
  GET  /api/health        -> Model status & backend readiness
  POST /api/extract_face  -> Accepts base64 JPEG ROI frames, runs logo-safe glare-aware
                             `extract_face_from_burst`, returns RGBs + tentative face color
  POST /api/solve         -> Accepts 6 face RGB arrays (unordered, arbitrary 90-deg rotations),
                             runs calibrated 6-center MLP + 4,096-orientation search +
                             exact cubie K-best decoder + unsolvable-cube detector +
                             active rescan gate + verified Kociemba solve
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cube_solver.cube.constants import COLOR_NAMES, FACE_ORDER, FACE_TO_COLOR
from cube_solver.cube.state import CubeState, apply_move, parse_moves
from cube_solver.decoder.orientation import (
    decode_with_orientation_search,
    estimate_tentative_center_face,
    match_six_centers_to_faces,
)
from cube_solver.decoder.rescan_gate import evaluate_rescan_gate
from cube_solver.decoder.unsolvable import diagnose_unsolvable_state
from cube_solver.model.baselines import SixCenterDeltaEBaseline
from cube_solver.model.classifier import StickerColorMLP
from cube_solver.solver.two_phase import solve_cube
from cube_solver.vision.patch_extractor import (
    GridROI,
    check_center_quality,
    detect_cube_in_roi,
    extract_face_from_burst,
)

STATIC_DIR = Path(__file__).parent / "static"

# Beginner-friendly plain-English instructions (holding Green in Front, White on Top)
MOVE_DESCRIPTIONS: dict[str, str] = {
    "U": "Turn the TOP layer to the LEFT (clockwise from above)",
    "U'": "Turn the TOP layer to the RIGHT (counter-clockwise from above)",
    "U2": "Turn the TOP layer HALFWAY AROUND (180 deg)",
    "D": "Turn the BOTTOM layer to the RIGHT (clockwise from below)",
    "D'": "Turn the BOTTOM layer to the LEFT (counter-clockwise from below)",
    "D2": "Turn the BOTTOM layer HALFWAY AROUND (180 deg)",
    "R": "Turn the RIGHT side UP (away from you)",
    "R'": "Turn the RIGHT side DOWN (toward you)",
    "R2": "Turn the RIGHT side HALFWAY AROUND (180 deg)",
    "L": "Turn the LEFT side DOWN (toward you)",
    "L'": "Turn the LEFT side UP (away from you)",
    "L2": "Turn the LEFT side HALFWAY AROUND (180 deg)",
    "F": "Turn the FRONT face CLOCKWISE (to the right)",
    "F'": "Turn the FRONT face COUNTER-CLOCKWISE (to the left)",
    "F2": "Turn the FRONT face HALFWAY AROUND (180 deg)",
    "B": "Turn the BACK face LEFT (clockwise from behind)",
    "B'": "Turn the BACK face RIGHT (counter-clockwise from behind)",
    "B2": "Turn the BACK face HALFWAY AROUND (180 deg)",
}


def decode_base64_image(data_url: str) -> np.ndarray:
    """Decode a base64 JPEG/PNG data URL into an OpenCV BGR ndarray."""
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image payload")
    return img


def load_app_model(checkpoint_path: Path) -> tuple[StickerColorMLP | SixCenterDeltaEBaseline, str]:
    if checkpoint_path.exists():
        return StickerColorMLP.load_checkpoint(checkpoint_path), f"Calibrated 6-Center MLP ({checkpoint_path.name})"
    return SixCenterDeltaEBaseline(temperature=15.0), "6-Center ΔE Baseline (no checkpoint found)"


def handle_extract_face(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract logo-safe glare-filtered 9-sticker RGBs from a burst of cropped ROI frames."""
    frames_b64 = payload.get("frames", [])
    if not frames_b64:
        raise ValueError("No frames provided")

    require_cube_grid = bool(payload.get("require_cube_grid", False))
    burst = [decode_base64_image(f) for f in frames_b64]
    h, w = burst[0].shape[:2]
    size = min(h, w)
    roi = GridROI(x=(w - size) // 2, y=(h - size) // 2, size=size)

    if require_cube_grid:
        detected, reason = detect_cube_in_roi(burst[len(burst) // 2], roi)
        if not detected:
            return {
                "cube_detected": False,
                "reject_reason": reason,
            }

    ext = extract_face_from_burst(burst, roi)

    center_rgb = ext.rgb_medians[4]
    tentative_face = estimate_tentative_center_face(center_rgb)
    warning = check_center_quality(ext)

    return {
        "cube_detected": True,
        "rgb_medians": ext.rgb_medians.tolist(),  # 9 x 3
        "center_rgb": center_rgb.tolist(),        # 3
        "tentative_face": tentative_face,
        "tentative_color": COLOR_NAMES[FACE_TO_COLOR[tentative_face]],
        "warning": warning,
    }


def _build_step_states(start_state: CubeState, moves: list[str]) -> list[str]:
    states = [start_state.facelets]
    cur = start_state
    for mv in moves:
        cur = apply_move(cur, mv)
        states.append(cur.facelets)
    return states


def handle_solve(
    payload: dict[str, Any],
    model: StickerColorMLP | SixCenterDeltaEBaseline,
    margin_threshold: float = 2.0,
) -> dict[str, Any]:
    """Run full ML + 4,096-orientation + exact cubie decoder + unsolvable check + Kociemba solve."""
    faces_rgb = payload.get("faces_rgb", [])
    if len(faces_rgb) != 6:
        raise ValueError(f"Expected 6 faces, got {len(faces_rgb)}")

    retry_counts: dict[str, int] = payload.get("retry_counts", {})
    face_arrays = [np.asarray(f, dtype=np.float32) for f in faces_rgb]
    for arr in face_arrays:
        if arr.shape != (9, 3):
            raise ValueError(f"Each face must have shape (9, 3), got {arr.shape}")

    # 1. Match 6 unordered faces to canonical (U, R, F, D, L, B)
    center_rgbs = np.stack([arr[4] for arr in face_arrays], axis=0)
    perm = match_six_centers_to_faces(center_rgbs)
    ordered_rgb_54 = np.concatenate([face_arrays[perm[i]] for i in range(6)], axis=0)

    # 2. Calibrated probability prediction + 4,096-orientation search + exact cubie K-best decode
    raw_probs = model.predict_proba(ordered_rgb_54)
    orient_res = decode_with_orientation_search(raw_probs)
    dec = orient_res.decode_result
    aligned_probs = orient_res.aligned_probs

    # 3. Check for physically unsolvable cube (high-confidence twisted corner / flipped edge)
    unsolvable = diagnose_unsolvable_state(aligned_probs)
    if unsolvable is not None and unsolvable.is_unsolvable:
        resp: dict[str, Any] = {
            "status": "unsolvable_partial" if unsolvable.repaired_state is not None else "unsolvable",
            "violation_type": unsolvable.violation_type,
            "message": unsolvable.message,
            "target_piece_colors": unsolvable.target_piece_colors,
            "target_home_slot": unsolvable.target_home_slot,
            "fix_instruction": unsolvable.fix_instruction,
            "face_mapping": [int(p) for p in perm],
        }
        if unsolvable.repaired_state is not None:
            sol = solve_cube(unsolvable.repaired_state)
            moves = parse_moves(sol.solution)
            resp["initial_facelets"] = unsolvable.repaired_state.facelets
            resp["moves"] = [
                {"notation": m, "description": MOVE_DESCRIPTIONS[m]} for m in moves
            ]
            resp["step_states"] = _build_step_states(unsolvable.repaired_state, moves)
            resp["move_count"] = sol.move_count
            resp["verified"] = sol.verified
        return resp

    # 4. Active rescanning uncertainty gate
    gate = evaluate_rescan_gate(
        aligned_probs, dec, margin_threshold=margin_threshold, retry_counts=retry_counts
    )
    if gate.should_rescan:
        target = gate.target_face or "F"
        target_canonical_idx = FACE_ORDER.index(target)
        return {
            "status": "rescan_needed",
            "target_face": target,
            "target_color": COLOR_NAMES[FACE_TO_COLOR[target]],
            "target_captured_index": int(perm[target_canonical_idx]),
            "reason": gate.reason,
            "margin": round(dec.margin, 2),
        }
    if gate.aborted_unrecoverable:
        return {
            "status": "aborted",
            "reason": gate.reason,
            "margin": round(dec.margin, 2),
        }

    # 5. Verified Kociemba two-phase solve
    sol = solve_cube(dec.best_state)
    moves = parse_moves(sol.solution)
    return {
        "status": "solved",
        "initial_facelets": dec.best_state.facelets,
        "moves": [{"notation": m, "description": MOVE_DESCRIPTIONS[m]} for m in moves],
        "step_states": _build_step_states(dec.best_state, moves),
        "move_count": sol.move_count,
        "verified": sol.verified,
        "repaired_count": len(dec.repaired_indices),
        "confidence_margin": round(dec.margin, 2),
        "face_mapping": [int(p) for p in perm],
    }


def make_handler_class(
    model: StickerColorMLP | SixCenterDeltaEBaseline,
    model_name: str,
    margin_threshold: float,
) -> type[BaseHTTPRequestHandler]:
    class CubeAppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean
            return

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json({"ok": True, "model": model_name})
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (STATIC_DIR / rel).resolve()
            if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return

            ctype, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path == "/api/extract_face":
                    self._send_json(handle_extract_face(payload))
                elif path == "/api/solve":
                    self._send_json(handle_solve(payload, model=model, margin_threshold=margin_threshold))
                else:
                    self._send_json({"error": f"Unknown endpoint {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return CubeAppHandler


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    checkpoint_path: Path = Path("checkpoints/center_conditioned_mlp.pt"),
    margin_threshold: float = 2.0,
    open_browser: bool = True,
) -> None:
    model, model_name = load_app_model(checkpoint_path)
    handler_cls = make_handler_class(model, model_name, margin_threshold)
    server = ThreadingHTTPServer((host, port), handler_cls)
    url = f"http://{host}:{port}"
    print("=" * 68)
    print(f"  Lighting-Invariant 3D Rubik's Cube Solver App")
    print(f"  Model : {model_name}")
    print(f"  URL   : {url}")
    print("  Press Ctrl+C to stop.")
    print("=" * 68)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the 3D Rubik's Cube Solver web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/center_conditioned_mlp.pt"))
    parser.add_argument("--margin-threshold", type=float, default=2.0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        checkpoint_path=args.checkpoint,
        margin_threshold=args.margin_threshold,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
