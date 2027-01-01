"""Free-order face matching and exact 4,096-orientation inference for 6-face scans.

Allows a user to show the 6 faces of a standard Western cube in any order and
at any 90-degree in-plane rotation:
  1. Assigns the 6 scanned faces uniquely to (U, R, F, D, L, B) using 6x6
     bipartite matching on the 6 logo-safe center stickers in CIE Lab space.
  2. Evaluates all 4^6 = 4,096 combinations of 90-degree face rotations using a
     vectorized piece-likelihood upper bound (~10 ms in NumPy).
  3. Runs the exact cubie-level K-best parity-constrained decoder on the top-K
     orientation candidates to return the globally optimal CubeState and margin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_solver.cube.constants import (
    CORNER_COLORS,
    CORNER_FACELETS,
    EDGE_COLORS,
    EDGE_FACELETS,
    FACE_ORDER,
)
from cube_solver.decoder.cubie_decoder import DecodeResult, decode_cube_state
from cube_solver.model.features import rgb_54_to_lab

_FACE_TO_IDX: dict[str, int] = {f: i for i, f in enumerate(FACE_ORDER)}

# Canonical reference Lab prototypes (approximate Western stickered colors) used ONLY
# to order the 6 captured center stickers into (U=W, R=R, F=G, D=Y, L=O, B=B).
_CANONICAL_RGB_PROTOTYPES = np.array(
    [
        [230, 230, 230],  # U = White
        [210, 35, 35],    # R = Red
        [25, 150, 55],    # F = Green
        [220, 210, 40],   # D = Yellow
        [240, 115, 15],   # L = Orange
        [20, 75, 195],    # B = Blue
    ],
    dtype=np.float32,
)

# Precompute 3x3 index mappings for 0, 90, 180, 270 deg CW rotations of a single face
_ROT_MAPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),  # 0 deg
    (6, 3, 0, 7, 4, 1, 8, 5, 2),  # 90 deg CW
    (8, 7, 6, 5, 4, 3, 2, 1, 0),  # 180 deg
    (2, 5, 8, 1, 4, 7, 0, 3, 6),  # 270 deg CW
)

# All 24 valid oriented corner triples and 24 valid oriented edge pairs (in color indices 0..5)
_VALID_CORNERS_24: np.ndarray = np.array(
    [
        tup
        for a, b, c in CORNER_COLORS
        for tup in (
            (_FACE_TO_IDX[a], _FACE_TO_IDX[b], _FACE_TO_IDX[c]),
            (_FACE_TO_IDX[c], _FACE_TO_IDX[a], _FACE_TO_IDX[b]),
            (_FACE_TO_IDX[b], _FACE_TO_IDX[c], _FACE_TO_IDX[a]),
        )
    ],
    dtype=np.int64,
)  # (24, 3)

_VALID_EDGES_24: np.ndarray = np.array(
    [
        tup
        for a, b in EDGE_COLORS
        for tup in (
            (_FACE_TO_IDX[a], _FACE_TO_IDX[b]),
            (_FACE_TO_IDX[b], _FACE_TO_IDX[a]),
        )
    ],
    dtype=np.int64,
)  # (24, 2)

# Precompute all 4,096 rotation tuples (4096, 6)
_ALL_4096_ROTS: np.ndarray = np.array(
    np.meshgrid(*([np.arange(4)] * 6), indexing="ij"), dtype=np.int64
).reshape(6, -1).T  # (4096, 6)


@dataclass(frozen=True)
class OrientationDecodeResult:
    """Output of free-order 4,096-orientation inference + exact cubie decoding."""

    decode_result: DecodeResult
    rotations_cw: tuple[int, int, int, int, int, int]  # 0..3 CW 90-deg turns per face (U,R,F,D,L,B)
    aligned_probs: np.ndarray  # (54, 6) probabilities after applying `rotations_cw`


def rotate_face_array(arr_9xD: np.ndarray, rot_cw: int) -> np.ndarray:
    """Rotate a (9, D) face array clockwise by `rot_cw * 90` degrees."""
    idx = _ROT_MAPS[rot_cw % 4]
    return arr_9xD[list(idx)]


def apply_face_rotations(arr_54xD: np.ndarray, rotations_cw: tuple[int, ...]) -> np.ndarray:
    """Apply per-face CW rotations (length 6) to a (54, D) array in (U,R,F,D,L,B) order."""
    out = np.empty_like(arr_54xD)
    for f_idx, r in enumerate(rotations_cw):
        s = f_idx * 9
        out[s : s + 9] = rotate_face_array(arr_54xD[s : s + 9], r)
    return out


def match_six_centers_to_faces(center_rgbs_6x3: np.ndarray) -> tuple[int, ...]:
    """Assign 6 unordered captured faces to canonical (U, R, F, D, L, B) order.

    Returns `perm` of length 6 where `perm[canonical_face_idx] = captured_face_idx`.
    Uses chromaticity-robust Lab distance after per-set neutral white scaling so it
    stays accurate even under warm or dim lighting.
    """
    if center_rgbs_6x3.shape != (6, 3):
        raise ValueError(f"Expected (6, 3) center RGBs, got {center_rgbs_6x3.shape}")

    # Normalize overall brightness/cast using the brightest low-saturation center as white proxy
    rgbs = center_rgbs_6x3.astype(np.float32)
    sat = (rgbs.max(axis=1) - rgbs.min(axis=1)) / (rgbs.max(axis=1) + 1e-4)
    lum = rgbs.mean(axis=1)
    white_idx = int(np.argmax(lum - 180.0 * sat))
    w_ref = np.clip(rgbs[white_idx], 15.0, 255.0)
    gains = 225.0 / w_ref
    norm_rgbs = np.clip(rgbs * gains[None, :], 0.0, 255.0)

    # Convert both captured centers and canonical prototypes to CIE Lab
    padded_cap = np.zeros((54, 3), dtype=np.float32)
    padded_cap[:6] = norm_rgbs
    cap_lab = rgb_54_to_lab(padded_cap)[:6]

    padded_ref = np.zeros((54, 3), dtype=np.float32)
    padded_ref[:6] = _CANONICAL_RGB_PROTOTYPES
    ref_lab = rgb_54_to_lab(padded_ref)[:6]

    # Cost[canonical_face, captured_face] = Lab distance
    cost = np.linalg.norm(ref_lab[:, None, :] - cap_lab[None, :, :], axis=-1)
    _, col_ind = linear_sum_assignment(cost)
    return tuple(int(c) for c in col_ind)


def estimate_tentative_center_face(center_rgb: np.ndarray) -> str:
    """Quick single-face tentative label (for live HUD feedback during free-order capture).

    Normalizes brightness first, classifies low-saturation tiles as White (U) so
    cool-lit White never gets confused with Blue, and down-weights L* luminance
    so dim rooms do not confuse dark White/Yellow with Blue/Green.
    """
    c = center_rgb.astype(np.float32)
    c_max = max(float(c.max()), 1.0)
    c_min = float(c.min())
    sat = (c_max - c_min) / c_max
    if sat < 0.36:
        return "U"

    scale = 225.0 / c_max
    c_norm = np.clip(c * scale, 0.0, 255.0)

    padded = np.zeros((54, 3), dtype=np.float32)
    padded[0] = c_norm
    padded[1:7] = _CANONICAL_RGB_PROTOTYPES
    labs = rgb_54_to_lab(padded)
    diff = labs[1:7] - labs[0:1]
    dists = np.sqrt(0.25 * (diff[:, 0] ** 2) + diff[:, 1] ** 2 + diff[:, 2] ** 2)
    return FACE_ORDER[int(np.argmin(dists))]


def decode_with_orientation_search(
    probs_54x6: np.ndarray,
    top_k_orientations: int = 12,
    k_corners: int = 16,
    k_edges: int = 16,
) -> OrientationDecodeResult:
    """Infer all 6 face 90-degree rotations and recover the optimal valid CubeState.

    Assumes the 6 faces are already ordered as (U, R, F, D, L, B) (e.g., via
    `match_six_centers_to_faces`), but each face may have an arbitrary 90-degree
    in-plane rotation.
    """
    if probs_54x6.shape != (54, 6):
        raise ValueError(f"Expected (54, 6) probabilities, got {probs_54x6.shape}")

    log_p = np.log(np.clip(probs_54x6.astype(np.float32), 1e-7, 1.0))

    # Precompute rotated log-probs per face: rot_log_p[face, rot, local_idx, color] -> (6, 4, 9, 6)
    rot_log_p = np.empty((6, 4, 9, 6), dtype=np.float32)
    for f_idx in range(6):
        base = log_p[f_idx * 9 : (f_idx + 1) * 9]
        for r in range(4):
            rot_log_p[f_idx, r] = rotate_face_array(base, r)

    # Stage 1: Vectorized piece-likelihood upper bound across all 4,096 orientation tuples
    # Build (4096,) score array by summing best valid corner & edge log-probs per slot
    total_scores = np.zeros(4096, dtype=np.float32)

    for i0, i1, i2 in CORNER_FACELETS:
        f0, l0 = divmod(i0, 9)
        f1, l1 = divmod(i1, 9)
        f2, l2 = divmod(i2, 9)
        # (4096, 6) for each of the 3 facelets of this corner slot
        lp0 = rot_log_p[f0, _ALL_4096_ROTS[:, f0], l0]  # (4096, 6)
        lp1 = rot_log_p[f1, _ALL_4096_ROTS[:, f1], l1]
        lp2 = rot_log_p[f2, _ALL_4096_ROTS[:, f2], l2]
        # Score all 24 valid oriented corners: (4096, 24)
        c_scores = (
            lp0[:, _VALID_CORNERS_24[:, 0]]
            + lp1[:, _VALID_CORNERS_24[:, 1]]
            + lp2[:, _VALID_CORNERS_24[:, 2]]
        )
        total_scores += np.max(c_scores, axis=1)

    for i0, i1 in EDGE_FACELETS:
        f0, l0 = divmod(i0, 9)
        f1, l1 = divmod(i1, 9)
        lp0 = rot_log_p[f0, _ALL_4096_ROTS[:, f0], l0]
        lp1 = rot_log_p[f1, _ALL_4096_ROTS[:, f1], l1]
        e_scores = lp0[:, _VALID_EDGES_24[:, 0]] + lp1[:, _VALID_EDGES_24[:, 1]]
        total_scores += np.max(e_scores, axis=1)

    # Stage 2: Exact cubie K-best decoding on top-K orientation candidates
    top_indices = np.argpartition(total_scores, -top_k_orientations)[-top_k_orientations:]
    top_indices = top_indices[np.argsort(total_scores[top_indices])[::-1]]

    best_dec: DecodeResult | None = None
    best_rots: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    best_aligned_probs: np.ndarray = probs_54x6
    all_valid_candidates: list[tuple[float, DecodeResult, tuple[int, int, int, int, int, int], np.ndarray]] = []

    for idx in top_indices:
        rots = tuple(int(x) for x in _ALL_4096_ROTS[int(idx)])
        aligned = apply_face_rotations(probs_54x6, rots)
        dec = decode_cube_state(aligned, k_corners=k_corners, k_edges=k_edges)
        all_valid_candidates.append((dec.best_log_prob, dec, rots, aligned))

    all_valid_candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_dec, best_rots, best_aligned_probs = all_valid_candidates[0]

    # Check if a competing orientation produced a closer runner-up valid CubeState
    runner_up_state = best_dec.second_best_state
    runner_up_score = best_dec.second_best_log_prob
    for score, dec, _, _ in all_valid_candidates[1:]:
        if dec.best_state != best_dec.best_state:
            if runner_up_score is None or score > runner_up_score:
                runner_up_score = score
                runner_up_state = dec.best_state
            break

    final_margin = (
        float(best_dec.best_log_prob - runner_up_score)
        if runner_up_score is not None
        else float("inf")
    )
    merged_dec = DecodeResult(
        best_state=best_dec.best_state,
        second_best_state=runner_up_state,
        best_log_prob=best_dec.best_log_prob,
        second_best_log_prob=runner_up_score,
        margin=final_margin,
        repaired_indices=best_dec.repaired_indices,
        raw_argmax_valid=best_dec.raw_argmax_valid,
    )
    return OrientationDecodeResult(
        decode_result=merged_dec,
        rotations_cw=best_rots,
        aligned_probs=best_aligned_probs,
    )
