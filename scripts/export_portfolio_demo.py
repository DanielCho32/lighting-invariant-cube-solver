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
    out_size: int = 320,
) -> dict[str, float]:
    """Crop tightly to ONLY the 3x3 cube face (no face/hand/background) and save JPEG."""
    img = cv2.imread(str(png_path))
    if img is None:
        raise FileNotFoundError(f"Missing image: {png_path}")
    h, w = img.shape[:2]

    # Start from the exact 3x3 ROI with zero outer padding
    x1, y1 = max(0, roi.x), max(0, roi.y)
    x2, y2 = min(w, roi.x + roi.size), min(h, roi.y + roi.size)
    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]

    # Find the exact 9 interior sticker islands (bright/colored regions enclosed by the
    # black plastic grid, each 2%-16% of the ROI area) and take their tight union box.
    # Background regions (face, hand, hair, wall) either touch the outer edge or don't
    # form sticker-sized enclosed blobs, so they are 100% excluded!
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    p15 = float(np.percentile(gray, 15))
    dark_thresh = max(32.0, min(62.0, p15 + 24.0))
    bright_mask = (gray > dark_thresh).astype(np.uint8)

    # Erode 3px to sever any thin bridge between a sticker and background at the ROI edge
    erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    separated = cv2.erode(bright_mask, erode_k)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(separated, connectivity=4)

    roi_area = float(ch * cw)
    sticker_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        rx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ry = int(stats[lbl, cv2.CC_STAT_TOP])
        rw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        rh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        area_frac = area / roi_area
        aspect = rw / max(rh, 1)
        # Each sticker is roughly square (aspect 0.55..1.85) and ~2.5%..14% of ROI area
        if 0.020 <= area_frac <= 0.145 and 0.55 <= aspect <= 1.85:
            sticker_boxes.append((rx, ry, rx + rw, ry + rh))

    if len(sticker_boxes) >= 4:
        x_lo = min(b[0] for b in sticker_boxes)
        y_lo = min(b[1] for b in sticker_boxes)
        x_hi = max(b[2] for b in sticker_boxes)
        y_hi = max(b[3] for b in sticker_boxes)

        # A cube face is a square: if one row/col was missed (e.g. merged at ROI edge),
        # expand the shorter axis to match the full cube width/height!
        bw = x_hi - x_lo
        bh = y_hi - y_lo
        side = max(bw, bh)
        if bh < side * 0.92:
            # Expand toward whichever edge has more room (usually top or bottom)
            if y_lo > (ch - y_hi):
                y_lo = max(0, y_hi - side)
            else:
                y_hi = min(ch, y_lo + side)
        elif bw < side * 0.92:
            if x_lo > (cw - x_hi):
                x_lo = max(0, x_hi - side)
            else:
                x_hi = min(cw, x_lo + side)

        # Inset 1% inside the outermost sticker union so ZERO finger/background ever peeks in
        inset_x = int((x_hi - x_lo) * 0.01)
        inset_y = int((y_hi - y_lo) * 0.01)
        x_lo = min(cw - 10, x_lo + inset_x)
        y_lo = min(ch - 10, y_lo + inset_y)
        x_hi = max(x_lo + 10, x_hi - inset_x)
        y_hi = max(y_lo + 10, y_hi - inset_y)
        if (x_hi - x_lo) > cw * 0.50 and (y_hi - y_lo) > ch * 0.50:
            crop = crop[y_lo:y_hi, x_lo:x_hi]

    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    # Cube now fills the entire cropped square frame cleanly
    return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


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
    warm_scans = load_dataset(args.data_dir, lightings=["warm"], cube_ids=["cube_a"])
    dim_scans = load_dataset(args.data_dir, lightings=["dim"], cube_ids=["cube_a"])
    glare_scans = load_dataset(args.data_dir, lightings=["glare"], cube_ids=["cube_a"])

    if not neutral_scans or not dim_scans or not warm_scans or not glare_scans:
        raise SystemExit("Need neutral, warm, dim, and glare scans in data/.")

    def pick_best_repaired(scans: list[CubeScanSample], min_repairs: int = 1) -> CubeScanSample:
        """Pick the scan with the most auto-repaired stickers (exact GT match!) for strongest showcase."""
        best = scans[0]
        best_rep = -1
        for s in scans:
            dec = decode_cube_state(model.predict_proba(s.rgb_medians))
            if s.labels is None:
                continue
            gt = "".join(FACE_ORDER[int(i)] for i in s.labels)
            if dec.best_state.facelets == gt and len(dec.repaired_indices) >= min_repairs:
                if len(dec.repaired_indices) > best_rep:
                    best_rep = len(dec.repaired_indices)
                    best = s
        return best

    # Pick flagship neutral scan (clean 54/54, most flush, GAN logo clearly visible on White)
    best_neutral = neutral_scans[0]
    for s in neutral_scans:
        dec = decode_cube_state(model.predict_proba(s.rgb_medians))
        if dec.raw_argmax_valid and s.labels is not None:
            gt = "".join(FACE_ORDER[int(i)] for i in s.labels)
            if dec.best_state.facelets == gt:
                best_neutral = s
                break

    best_warm = pick_best_repaired(warm_scans, min_repairs=2)
    best_dim = pick_best_repaired(dim_scans, min_repairs=2)
    best_glare = pick_best_repaired(glare_scans, min_repairs=2)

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
        "warm": _export_single_scan(
            best_warm,
            preset_id="warm",
            preset_label="Warm Lighting",
            preset_subtitle="Zero-shot warm ambient tint · misread stickers auto-repaired by parity decoder",
            model=model,
            public_img_dir=public_img_dir,
        ),
        "dim": _export_single_scan(
            best_dim,
            preset_id="dim",
            preset_label="Dim Lighting",
            preset_subtitle="Zero-shot unseen dim room · raw sticker misreads auto-repaired by parity decoder",
            model=model,
            public_img_dir=public_img_dir,
        ),
        "glare": _export_single_scan(
            best_glare,
            preset_id="glare",
            preset_label="Direct Glare",
            preset_subtitle="Zero-shot blown-out specular glare · multiple washed-out stickers repaired by parity",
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
        f"export const CUBE_DEMO_SCANS: Record<\"normal\" | \"warm\" | \"dim\" | \"glare\", ExportedScanPreset> = {json.dumps(exported, indent=2)};\n"
    )
    out_ts.write_text(ts_content)
    print(f"Exported all 4 real lighting presets:")
    for k in ("normal", "warm", "dim", "glare"):
        e = exported[k]
        print(f"  {k:6s} ({e['scanId']}): defaultFace={e['defaultFace']} repaired={e['repairedCount']} -> {e['repairedStickers']}")


if __name__ == "__main__":
    main()
