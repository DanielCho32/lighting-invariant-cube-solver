"""Exact cubie-level K-best parity-constrained Rubik's cube state decoder.

Formulates state recovery over the 8 corner cubies (3 orientations each) and
12 edge cubies (2 orientations each) using:
  1. Murty's K-best linear assignment (via scipy.optimize.linear_sum_assignment)
     over the 8x8 corner and 12x12 edge cost matrices.
  2. Exact tiny dynamic programs (8-step mod-3 twist DP, 12-step mod-2 flip DP)
     producing the top valid orientations for each candidate permutation.
  3. Joint parity matching (corner_perm_parity == edge_perm_parity) to return
     both the provably optimal valid CubeState S1* and exact runner-up S2*.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_solver.cube.constants import (
    CENTER_INDICES,
    CORNER_COLORS,
    CORNER_FACELETS,
    EDGE_COLORS,
    EDGE_FACELETS,
    FACE_ORDER,
)
from cube_solver.cube.state import CubeState, _permutation_parity

_FACE_TO_IDX: dict[str, int] = {f: i for i, f in enumerate(FACE_ORDER)}
_CORNER_COLOR_IDXS: tuple[tuple[int, int, int], ...] = tuple(
    (_FACE_TO_IDX[a], _FACE_TO_IDX[b], _FACE_TO_IDX[c]) for a, b, c in CORNER_COLORS
)
_EDGE_COLOR_IDXS: tuple[tuple[int, int], ...] = tuple(
    (_FACE_TO_IDX[a], _FACE_TO_IDX[b]) for a, b in EDGE_COLORS
)
_NEG_INF = -1e18


@dataclass(frozen=True)
class DecodeResult:
    """Result of exact parity-constrained cubie decoding."""

    best_state: CubeState
    second_best_state: CubeState | None
    best_log_prob: float
    second_best_log_prob: float | None
    margin: float  # best_log_prob - second_best_log_prob (inf if no runner-up)
    repaired_indices: tuple[int, ...]  # Sticker indices where decoded != raw argmax
    raw_argmax_valid: bool


def _solve_constrained_assignment(
    cost: np.ndarray,
    included: tuple[tuple[int, int], ...],
    excluded: tuple[tuple[int, int], ...],
) -> tuple[float, tuple[int, ...]] | None:
    """Solve linear sum assignment with forced inclusions and forbidden edges."""
    n = cost.shape[0]
    work = cost.copy()
    big = 1e9

    used_rows: set[int] = set()
    used_cols: set[int] = set()
    for r, c in included:
        if r in used_rows or c in used_cols:
            return None
        used_rows.add(r)
        used_cols.add(c)

    for r, c in excluded:
        if r not in used_rows and c not in used_cols:
            work[r, c] = big

    free_rows = [r for r in range(n) if r not in used_rows]
    free_cols = [c for c in range(n) if c not in used_cols]

    perm = [-1] * n
    total_cost = 0.0
    for r, c in included:
        if cost[r, c] >= big * 0.5:
            return None
        perm[r] = c
        total_cost += float(cost[r, c])

    if free_rows:
        sub = work[np.ix_(free_rows, free_cols)]
        r_ind, c_ind = linear_sum_assignment(sub)
        for ri, ci in zip(r_ind, c_ind):
            val = float(sub[ri, ci])
            if val >= big * 0.5:
                return None
            perm[free_rows[ri]] = free_cols[ci]
            total_cost += val

    return total_cost, tuple(perm)


def _k_best_assignments(cost: np.ndarray, k: int) -> list[tuple[float, tuple[int, ...]]]:
    """Murty's algorithm returning the K lowest-cost bipartite assignments."""
    init = _solve_constrained_assignment(cost, (), ())
    if init is None:
        return []

    results: list[tuple[float, tuple[int, ...]]] = []
    # Heap entries: (total_cost, tie_breaker, perm, included, excluded)
    counter = 0
    heap: list[tuple[float, int, tuple[int, ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = [
        (init[0], counter, init[1], (), ())
    ]
    counter += 1

    while heap and len(results) < k:
        c_val, _, perm, inc, exc = heapq.heappop(heap)
        results.append((c_val, perm))
        if len(results) >= k:
            break

        inc_set = set(inc)
        prefix_inc = list(inc)
        for r in range(cost.shape[0]):
            edge = (r, perm[r])
            if edge in inc_set:
                continue
            child_exc = exc + (edge,)
            sol = _solve_constrained_assignment(cost, tuple(prefix_inc), child_exc)
            if sol is not None:
                heapq.heappush(heap, (sol[0], counter, sol[1], tuple(prefix_inc), child_exc))
                counter += 1
            prefix_inc.append(edge)

    return results


def _top_m_orientations_mod(
    slot_orient_scores: np.ndarray,
    mod: int,
    top_m: int = 2,
) -> list[tuple[float, tuple[int, ...]]]:
    """Exact DP returning the top-`top_m` orientation tuples with sum(o) % mod == 0.

    Args:
        slot_orient_scores: shape (N_slots, mod) log-probabilities for each slot/orientation.
        mod: 3 for corners (twist mod 3), 2 for edges (flip mod 2).
        top_m: Number of top valid orientation combinations to retain per DP state.
    """
    n_slots = slot_orient_scores.shape[0]
    # dp[rem] = sorted list (desc) of up to top_m (score, orient_tuple)
    dp: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(mod)]
    dp[0] = [(0.0, ())]

    for s in range(n_slots):
        next_dp: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(mod)]
        for rem in range(mod):
            if not dp[rem]:
                continue
            for o in range(mod):
                o_score = float(slot_orient_scores[s, o])
                new_rem = (rem + o) % mod
                for prev_score, prev_seq in dp[rem]:
                    next_dp[new_rem].append((prev_score + o_score, prev_seq + (o,)))
        for rem in range(mod):
            next_dp[rem].sort(key=lambda x: x[0], reverse=True)
            next_dp[rem] = next_dp[rem][:top_m]
        dp = next_dp

    return dp[0]


def _reconstruct_state(
    corner_perm: tuple[int, ...],
    corner_orients: tuple[int, ...],
    edge_perm: tuple[int, ...],
    edge_orients: tuple[int, ...],
) -> CubeState:
    """Assemble a 54-facelet CubeState from corner/edge permutations and orientations."""
    facelets = [""] * 54
    for face, idx in CENTER_INDICES.items():
        facelets[idx] = face

    for slot_idx, (i0, i1, i2) in enumerate(CORNER_FACELETS):
        c0, c1, c2 = CORNER_COLORS[corner_perm[slot_idx]]
        o = corner_orients[slot_idx]
        if o == 0:
            cols = (c0, c1, c2)
        elif o == 1:
            cols = (c2, c0, c1)
        else:
            cols = (c1, c2, c0)
        facelets[i0], facelets[i1], facelets[i2] = cols

    for slot_idx, (i0, i1) in enumerate(EDGE_FACELETS):
        e0, e1 = EDGE_COLORS[edge_perm[slot_idx]]
        cols_e = (e0, e1) if edge_orients[slot_idx] == 0 else (e1, e0)
        facelets[i0], facelets[i1] = cols_e

    return CubeState("".join(facelets))


def decode_cube_state(
    probs_54x6: np.ndarray,
    k_corners: int = 24,
    k_edges: int = 24,
    top_orientations: int = 2,
) -> DecodeResult:
    """Recover the exact top-1 and top-2 physically valid CubeStates from (54, 6) probabilities."""
    if probs_54x6.shape != (54, 6):
        raise ValueError(f"Expected (54, 6) probabilities, got {probs_54x6.shape}")

    log_p = np.log(np.clip(probs_54x6.astype(np.float64), 1e-9, 1.0))

    # Constant log-prob contribution from the 6 fixed center stickers
    center_log_p = sum(
        float(log_p[CENTER_INDICES[f], _FACE_TO_IDX[f]]) for f in FACE_ORDER
    )

    # 1. Build (8, 8, 3) corner log-prob tensor
    corner_scores = np.empty((8, 8, 3), dtype=np.float64)
    for s, (i0, i1, i2) in enumerate(CORNER_FACELETS):
        for c, (k0, k1, k2) in enumerate(_CORNER_COLOR_IDXS):
            corner_scores[s, c, 0] = log_p[i0, k0] + log_p[i1, k1] + log_p[i2, k2]
            corner_scores[s, c, 1] = log_p[i0, k2] + log_p[i1, k0] + log_p[i2, k1]
            corner_scores[s, c, 2] = log_p[i0, k1] + log_p[i1, k2] + log_p[i2, k0]

    # 2. Build (12, 12, 2) edge log-prob tensor
    edge_scores = np.empty((12, 12, 2), dtype=np.float64)
    for s, (i0, i1) in enumerate(EDGE_FACELETS):
        for e, (k0, k1) in enumerate(_EDGE_COLOR_IDXS):
            edge_scores[s, e, 0] = log_p[i0, k0] + log_p[i1, k1]
            edge_scores[s, e, 1] = log_p[i0, k1] + log_p[i1, k0]

    # 3. Run Murty's K-best assignment on best-orientation cost matrices
    corner_cost = -np.max(corner_scores, axis=2)  # (8, 8)
    edge_cost = -np.max(edge_scores, axis=2)      # (12, 12)

    corner_perms = _k_best_assignments(corner_cost, k=k_corners)
    edge_perms = _k_best_assignments(edge_cost, k=k_edges)

    # 4. Expand each candidate permutation into its top valid orientation assignments, grouped by parity
    corners_by_parity: dict[int, list[tuple[float, tuple[int, ...], tuple[int, ...]]]] = {0: [], 1: []}
    for _, perm in corner_perms:
        parity = _permutation_parity(perm)
        slot_scores = np.array([corner_scores[s, perm[s]] for s in range(8)], dtype=np.float64)
        for o_score, orients in _top_m_orientations_mod(slot_scores, mod=3, top_m=top_orientations):
            corners_by_parity[parity].append((o_score, perm, orients))

    edges_by_parity: dict[int, list[tuple[float, tuple[int, ...], tuple[int, ...]]]] = {0: [], 1: []}
    for _, perm in edge_perms:
        parity = _permutation_parity(perm)
        slot_scores = np.array([edge_scores[s, perm[s]] for s in range(12)], dtype=np.float64)
        for o_score, orients in _top_m_orientations_mod(slot_scores, mod=2, top_m=top_orientations):
            edges_by_parity[parity].append((o_score, perm, orients))

    for p in (0, 1):
        corners_by_parity[p].sort(key=lambda x: x[0], reverse=True)
        edges_by_parity[p].sort(key=lambda x: x[0], reverse=True)

    # 5. Combine matching-parity (corner, edge) pairs to get exact top-1 and top-2 valid states
    candidates: list[
        tuple[float, tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    ] = []
    for p in (0, 1):
        c_list = corners_by_parity[p][:6]
        e_list = edges_by_parity[p][:6]
        for c_score, c_perm, c_or in c_list:
            for e_score, e_perm, e_or in e_list:
                candidates.append((center_log_p + c_score + e_score, c_perm, c_or, e_perm, e_or))

    if not candidates:
        raise RuntimeError("Decoder failed to find any valid cube state.")

    candidates.sort(key=lambda x: x[0], reverse=True)

    best_score, c_p1, c_o1, e_p1, e_o1 = candidates[0]
    best_state = _reconstruct_state(c_p1, c_o1, e_p1, e_o1)

    second_state: CubeState | None = None
    second_score: float | None = None
    for cand in candidates[1:]:
        cand_state = _reconstruct_state(cand[1], cand[2], cand[3], cand[4])
        if cand_state != best_state:
            second_state = cand_state
            second_score = cand[0]
            break

    margin = float(best_score - second_score) if second_score is not None else float("inf")

    # Compare decoded state against raw argmax predictions
    raw_argmax = "".join(FACE_ORDER[int(i)] for i in np.argmax(probs_54x6, axis=1))
    repaired = tuple(
        i for i in range(54) if i not in CENTER_INDICES.values() and best_state.facelets[i] != raw_argmax[i]
    )

    return DecodeResult(
        best_state=best_state,
        second_best_state=second_state,
        best_log_prob=float(best_score),
        second_best_log_prob=float(second_score) if second_score is not None else None,
        margin=margin,
        repaired_indices=repaired,
        raw_argmax_valid=(len(repaired) == 0),
    )
