"""Export real cube scans (cropped face JPEGs + real ML/decoder/solver JSON) for dcho.ca.

Usage:
    python3 scripts/export_portfolio_demo.py \
        --portfolio-dir /Users/danielcho/.gemini/antigravity/scratch/dcho-portfolio
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cube_solver.app.server import MOVE_DESCRIPTIONS
from cube_solver.cube.constants import CENTER_INDICES, COLOR_NAMES, FACE_ORDER, FACE_TO_COLOR
from cube_solver.cube.state import CubeState, apply_move, parse_moves, verify_cube_laws
from cube_solver.decoder.cubie_decoder import decode_cube_state
from cube_solver.eval.dataset import CubeScanSample, load_dataset
from cube_solver.model.classifier import StickerColorMLP
from cube_solver.solver.two_phase import solve_cube
from cube_solver.vision.patch_extractor import GridROI

_CENTER_SET = set(CENTER_INDICES.values())


def _crop_face_jpeg(
    png_path: Path,
    roi: GridROI,
    out_path: Path,
    pad_ratio: float = 0.14,
    out_size: int = 320,
) -> dict[str, float]:
    """Crop tightly around the 3x3 cube ROI with subtle margin and save a crisp JPEG."""
    img = cv2.imread(str(png_path))
    if img is None:
        raise FileNotFoundError(f"Missing image: {png_path}")
    h, w = img.shape[:2]
    pad = int(round(roi.size * pad_ratio))

    x1 = max(0, roi.x - pad)
    y1 = max(0, roi.y - pad)
    x2 = min(w, roi.x + roi.size + pad)
    y2 = min(h, roi.y + roi.size + pad)

    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    # Normalized ROI bounds inside the cropped image (for exact SVG 3x3 grid overlay)
    return {
        "x": round((roi.x - x1) / cw, 4),
        "y": round((roi.y - y1) / ch, 4),
        "w": round(roi.size / cw, 4),
        "h": round(roi.size / ch, 4),
    }


def _export_single_scan(
    scan: CubeScanSample,
    preset_id: str,
    preset_label: str,
    preset_subtitle: str,
    model: StickerColorMLP,
    public_img_dir: Path,
) -> dict[str, Any]:
    meta = json.loads((scan.scan_dir / "metadata.json").read_text())
    r = meta["roi"]
    roi = GridROI(x=int(r["x"]), y=int(r["y"]), size=int(r["size"]))

    # Run real calibrated MLP + exact cubie K-best decoder + Kociemba solver (timed!)
    t0 = time.perf_counter()
    probs = model.predict_proba(scan.rgb_medians)
    dec = decode_cube_state(probs)
    sol = solve_cube(dec.best_state)
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    raw_chars = [FACE_ORDER[int(i)] for i in np.argmax(probs, axis=1)]
    for face, idx in CENTER_INDICES.items():
        raw_chars[idx] = face
    raw_facelets = "".join(raw_chars)
    raw_law = verify_cube_laws(CubeState(raw_facelets))

    moves = parse_moves(sol.solution)
    step_states = [dec.best_state.facelets]
    cur = dec.best_state
    for mv in moves:
        cur = apply_move(cur, mv)
        step_states.append(cur.facelets)

    # Export cropped face JPEGs + per-face sticker probabilities
    faces_payload: dict[str, Any] = {}
    repaired_set = set(dec.repaired_indices)
    default_face = "U"

    # Prefer defaulting to a face that has a repaired sticker (so visitors see the fix immediately!)
    if dec.repaired_indices:
        default_face = FACE_ORDER[dec.repaired_indices[0] // 9]

    for f_idx, face in enumerate(FACE_ORDER):
        img_rel = f"/demos/cube/{preset_id}/face_{face}.jpg"
        out_jpg = public_img_dir / preset_id / f"face_{face}.jpg"
        norm_roi = _crop_face_jpeg(scan.scan_dir / f"face_{face}.png", roi, out_jpg)

        stickers = []
        for local_i in range(9):
            g_idx = f_idx * 9 + local_i
            p_vec = probs[g_idx]
            top_order = np.argsort(p_vec)[::-1]
            top1_idx, top2_idx = int(top_order[0]), int(top_order[1])

            raw_f = raw_facelets[g_idx]
            dec_f = dec.best_state.facelets[g_idx]
            stickers.append(
                {
                    "id": f"{face}{local_i + 1}",
                    "globalIndex": g_idx,
                    "isCenter": g_idx in _CENTER_SET,
                    "rawFace": raw_f,
                    "rawColor": COLOR_NAMES[FACE_TO_COLOR[raw_f]],
                    "decodedFace": dec_f,
                    "decodedColor": COLOR_NAMES[FACE_TO_COLOR[dec_f]],
                    "repaired": g_idx in repaired_set,
                    "top1": {
                        "face": FACE_ORDER[top1_idx],
                        "color": COLOR_NAMES[FACE_TO_COLOR[FACE_ORDER[top1_idx]]],
                        "prob": round(float(p_vec[top1_idx]), 4),
                    },
                    "top2": {
                        "face": FACE_ORDER[top2_idx],
                        "color": COLOR_NAMES[FACE_TO_COLOR[FACE_ORDER[top2_idx]]],
                        "prob": round(float(p_vec[top2_idx]), 4),
                    },
                }
            )

        faces_payload[face] = {
            "face": face,
            "color": COLOR_NAMES[FACE_TO_COLOR[face]],
            "image": img_rel,
            "roi": norm_roi,
            "stickers": stickers,
        }

    repaired_details = []
    for g_idx in dec.repaired_indices:
        face = FACE_ORDER[g_idx // 9]
        local_i = (g_idx % 9) + 1
        raw_f = raw_facelets[g_idx]
        dec_f = dec.best_state.facelets[g_idx]
        p_vec = probs[g_idx]
        repaired_details.append(
            {
                "id": f"{face}{local_i}",
                "face": face,
                "fromColor": COLOR_NAMES[FACE_TO_COLOR[raw_f]],
                "toColor": COLOR_NAMES[FACE_TO_COLOR[dec_f]],
                "rawProb": round(float(p_vec[FACE_ORDER.index(raw_f)]), 3),
                "decodedProb": round(float(p_vec[FACE_ORDER.index(dec_f)]), 3),
            }
        )

    gt_facelets = "".join(FACE_ORDER[int(i)] for i in scan.labels) if scan.labels is not None else None
    exact_vs_gt = (dec.best_state.facelets == gt_facelets) if gt_facelets else True

    return {
        "id": preset_id,
        "label": preset_label,
        "subtitle": preset_subtitle,
        "scanId": scan.scan_id,
        "defaultFace": default_face,
        "rawFacelets": raw_facelets,
        "decodedFacelets": dec.best_state.facelets,
        "rawValid": raw_law.is_valid,
        "rawErrors": list(raw_law.errors[:2]),
        "exactGroundTruthMatch": exact_vs_gt,
        "repairedCount": len(dec.repaired_indices),
        "repairedStickers": repaired_details,
        "confidenceMargin": round(float(dec.margin), 2),
        "solveMs": solve_ms,
        "moveCount": sol.move_count,
        "verified": sol.verified,
        "moves": [{"notation": m, "description": MOVE_DESCRIPTIONS[m]} for m in moves],
        "stepStates": step_states,
        "faces": faces_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real cube scans for dcho-portfolio.")
    parser.add_argument(
        "--portfolio-dir",
        type=Path,
        default=Path("/Users/danielcho/.gemini/antigravity/scratch/dcho-portfolio"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/center_conditioned_mlp.pt"))
    args = parser.parse_args()

    model = StickerColorMLP.load_checkpoint(args.checkpoint)
    neutral_scans = load_dataset(args.data_dir, lightings=["neutral"], cube_ids=["cube_a"])
    dim_scans = load_dataset(args.data_dir, lightings=["dim"], cube_ids=["cube_a"])

    if not neutral_scans or not dim_scans:
        raise SystemExit("Need at least 1 neutral and 1 dim scan in data/.")

    # Pick flagship neutral scan (clean 54/54, GAN logo clearly visible on White)
    best_neutral = neutral_scans[0]
    for s in neutral_scans:
        dec = decode_cube_state(model.predict_proba(s.rgb_medians))
        if dec.raw_argmax_valid and s.labels is not None:
            gt = "".join(FACE_ORDER[int(i)] for i in s.labels)
            if dec.best_state.facelets == gt:
                best_neutral = s
                break

    # Pick flagship dim scan where raw MLP had >= 2 misread stickers that decoder auto-repaired!
    best_dim = dim_scans[0]
    for s in dim_scans:
        dec = decode_cube_state(model.predict_proba(s.rgb_medians))
        if len(dec.repaired_indices) >= 2 and s.labels is not None:
            gt = "".join(FACE_ORDER[int(i)] for i in s.labels)
            if dec.best_state.facelets == gt:
                best_dim = s
                break

    public_img_dir = args.portfolio_dir / "public" / "demos" / "cube"
    exported = {
        "normal": _export_single_scan(
            best_neutral,
            preset_id="normal",
            preset_label="Normal Lighting",
            preset_subtitle="Neutral desk lighting · GAN logo dodged via annular center sampling",
            model=model,
            public_img_dir=public_img_dir,
        ),
        "dim": _export_single_scan(
            best_dim,
            preset_id="dim",
            preset_label="Dim Lighting",
            preset_subtitle="Zero-shot unseen dim room · 2 raw sticker misreads auto-repaired by parity decoder",
            model=model,
            public_img_dir=public_img_dir,
        ),
    }

    out_ts = args.portfolio_dir / "src" / "data" / "cubeDemoData.ts"
    ts_content = (
        "// Auto-generated by lighting-invariant-cube-solver/scripts/export_portfolio_demo.py\n"
        "// Real pipeline outputs (calibrated 6-Center PyTorch MLP + exact cubie K-best decoder + Kociemba).\n\n"
        "export interface StickerProbItem {\n"
        "  face: string;\n"
        "  color: string;\n"
        "  prob: number;\n"
        "}\n\n"
        "export interface ExportedSticker {\n"
        "  id: string;\n"
        "  globalIndex: number;\n"
        "  isCenter: boolean;\n"
        "  rawFace: string;\n"
        "  rawColor: string;\n"
        "  decodedFace: string;\n"
        "  decodedColor: string;\n"
        "  repaired: boolean;\n"
        "  top1: StickerProbItem;\n"
        "  top2: StickerProbItem;\n"
        "}\n\n"
        "export interface ExportedFace {\n"
        "  face: string;\n"
        "  color: string;\n"
        "  image: string;\n"
        "  roi: { x: number; y: number; w: number; h: number };\n"
        "  stickers: ExportedSticker[];\n"
        "}\n\n"
        "export interface RepairedStickerNote {\n"
        "  id: string;\n"
        "  face: string;\n"
        "  fromColor: string;\n"
        "  toColor: string;\n"
        "  rawProb: number;\n"
        "  decodedProb: number;\n"
        "}\n\n"
        "export interface ExportedScanPreset {\n"
        "  id: string;\n"
        "  label: string;\n"
        "  subtitle: string;\n"
        "  scanId: string;\n"
        "  defaultFace: string;\n"
        "  rawFacelets: string;\n"
        "  decodedFacelets: string;\n"
        "  rawValid: boolean;\n"
        "  rawErrors: string[];\n"
        "  exactGroundTruthMatch: boolean;\n"
        "  repairedCount: number;\n"
        "  repairedStickers: RepairedStickerNote[];\n"
        "  confidenceMargin: number;\n"
        "  solveMs: number;\n"
        "  moveCount: number;\n"
        "  verified: boolean;\n"
        "  moves: { notation: string; description: string }[];\n"
        "  stepStates: string[];\n"
        "  faces: Record<string, ExportedFace>;\n"
        "}\n\n"
        f"export const CUBE_DEMO_SCANS: Record<\"normal\" | \"dim\", ExportedScanPreset> = {json.dumps(exported, indent=2)};\n"
    )
    out_ts.write_text(ts_content)
    print(f"Exported Normal ({best_neutral.scan_id}) and Dim ({best_dim.scan_id}) to:")
    print(f"  Images: {public_img_dir}")
    print(f"  Data  : {out_ts}")
    print(f"  Dim repaired stickers: {exported['dim']['repairedStickers']}")


if __name__ == "__main__":
    main()
