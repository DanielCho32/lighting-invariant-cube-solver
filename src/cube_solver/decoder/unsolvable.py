"""Physical unsolvable-cube detector (twisted corner / flipped edge) & partial-solve repair.

When a high-confidence scan violates Rubik's cube parity laws (rather than being
ambiguous due to dim/glare lighting), this module:
  1. Diagnoses the exact violated parity law (corner twist mod 3, edge flip mod 2,
     or permutation parity).
  2. For a single twisted corner (or single flipped edge), picks the visibly
     twisted piece if one is in its home slot (otherwise URF / UF), constructs a
     virtually repaired valid CubeState, and computes the exact fix direction.
  3. Applying the solver's move sequence for `repaired_state` to the real physical
     cube solves all other 19 pieces and leaves ONLY that single corner twisted
     (or edge flipped) in its home slot!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cube_solver.cube.constants import (
    CENTER_INDICES,
    COLOR_NAMES,
    CORNER_COLORS,
    CORNER_FACELETS,
    EDGE_COLORS,
    EDGE_FACELETS,
    FACE_ORDER,
    FACE_TO_COLOR,
)
from cube_solver.cube.state import (
    CubeState,
    _CORNER_LOOKUP,
    _EDGE_LOOKUP,
    _permutation_parity,
    verify_cube_laws,
)

_CORNER_NAMES: tuple[str, ...] = ("URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB")
_EDGE_NAMES: tuple[str, ...] = ("UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR")


@dataclass(frozen=True)
class UnsolvableDiagnosis:
    """Diagnosis and optional partial-solve repair for a physically impossible cube."""

    is_unsolvable: bool
    violation_type: str  # "twisted_corner", "flipped_edge", "permutation_parity", "other"
    message: str
    target_piece_colors: str | None = None
    target_home_slot: str | None = None
    fix_instruction: str | None = None
    repaired_state: CubeState | None = None


def _piece_color_label(face_letters: tuple[str, ...]) -> str:
    return "-".join(COLOR_NAMES[FACE_TO_COLOR[f]] for f in face_letters)


def _argmax_cube_state(probs_54x6: np.ndarray) -> CubeState:
    chars = [FACE_ORDER[int(i)] for i in np.argmax(probs_54x6, axis=1)]
    for face, idx in CENTER_INDICES.items():
        chars[idx] = face
    return CubeState("".join(chars))


def _twist_corner_in_state(state: CubeState, slot_idx: int, delta_orient: int) -> CubeState:
    """Virtually twist the corner in `slot_idx` by `delta_orient` in {1, 2} mod 3."""
    f = list(state.facelets)
    i0, i1, i2 = CORNER_FACELETS[slot_idx]
    a, b, c = f[i0], f[i1], f[i2]
    # Note: orientation +1 corresponds to (c, a, b), orientation +2 to (b, c, a)
    if delta_orient % 3 == 1:
        f[i0], f[i1], f[i2] = c, a, b
    elif delta_orient % 3 == 2:
        f[i0], f[i1], f[i2] = b, c, a
    return CubeState("".join(f))


def _flip_edge_in_state(state: CubeState, slot_idx: int) -> CubeState:
    """Virtually flip the edge in `slot_idx`."""
    f = list(state.facelets)
    i0, i1 = EDGE_FACELETS[slot_idx]
    f[i0], f[i1] = f[i1], f[i0]
    return CubeState("".join(f))


def diagnose_unsolvable_state(
    probs_54x6: np.ndarray,
    min_sticker_conf: float = 0.88,
) -> UnsolvableDiagnosis | None:
    """Detect a physically impossible cube when all 54 stickers are high-confidence.

    Returns `None` if the raw argmax state is valid OR if sticker confidence is low
    (in which case the issue is lighting noise and should go to active rescanning).
    """
    non_center_confs = [
        float(np.max(probs_54x6[i])) for i in range(54) if i not in CENTER_INDICES.values()
    ]
    if min(non_center_confs) < min_sticker_conf:
        return None

    raw_state = _argmax_cube_state(probs_54x6)
    law_res = verify_cube_laws(raw_state)
    if law_res.is_valid:
        return None

    f = raw_state.facelets

    # Parse all 8 corners and 12 edges
    corners: list[tuple[int, int]] = []
    for i0, i1, i2 in CORNER_FACELETS:
        m = _CORNER_LOOKUP.get((f[i0], f[i1], f[i2]))
        if m is None:
            return UnsolvableDiagnosis(
                is_unsolvable=True,
                violation_type="other",
                message=f"High-confidence scan violates cube laws: {'; '.join(law_res.errors)}",
            )
        corners.append(m)

    edges: list[tuple[int, int]] = []
    for i0, i1 in EDGE_FACELETS:
        m = _EDGE_LOOKUP.get((f[i0], f[i1]))
        if m is None:
            return UnsolvableDiagnosis(
                is_unsolvable=True,
                violation_type="other",
                message=f"High-confidence scan violates cube laws: {'; '.join(law_res.errors)}",
            )
        edges.append(m)

    c_ids = [c[0] for c in corners]
    e_ids = [e[0] for e in edges]
    if len(set(c_ids)) != 8 or len(set(e_ids)) != 12:
        return UnsolvableDiagnosis(
            is_unsolvable=True,
            violation_type="other",
            message=f"High-confidence scan has duplicate pieces: {'; '.join(law_res.errors)}",
        )

    c_twist_sum = sum(c[1] for c in corners) % 3
    e_flip_sum = sum(e[1] for e in edges) % 2
    perm_mismatch = _permutation_parity(c_ids) != _permutation_parity(e_ids)

    # Case 1: Pure twisted corner (only corner twist parity mod 3 is violated)
    if c_twist_sum != 0 and e_flip_sum == 0 and not perm_mismatch:
        # If any corner is in its home slot and visibly twisted, pick it! Otherwise pick URF (slot 0).
        home_twisted = [s for s, (cid, orient) in enumerate(corners) if cid == s and orient != 0]
        target_slot = home_twisted[0] if len(home_twisted) == 1 else 0
        target_cid = corners[target_slot][0]

        delta = (3 - c_twist_sum) % 3  # 1 or 2
        repaired = _twist_corner_in_state(raw_state, target_slot, delta)
        assert verify_cube_laws(repaired).is_valid

        piece_label = _piece_color_label(CORNER_COLORS[target_cid])
        home_slot_name = _CORNER_NAMES[target_cid]
        direction = "120 deg counter-clockwise" if delta == 1 else "120 deg clockwise"

        if len(home_twisted) == 1:
            msg = (
                f"Unsolvable cube detected — Corner twist parity violated! "
                f"The {piece_label} corner ({home_slot_name}) is physically twisted."
            )
        else:
            msg = (
                f"Unsolvable cube detected — Corner twist parity violated (a corner was physically twisted). "
                f"Applying the partial solution below will solve the entire cube EXCEPT the "
                f"{piece_label} corner in its {home_slot_name} home slot."
            )

        return UnsolvableDiagnosis(
            is_unsolvable=True,
            violation_type="twisted_corner",
            message=msg,
            target_piece_colors=piece_label,
            target_home_slot=home_slot_name,
            fix_instruction=f"After applying the moves, physically twist the {piece_label} corner ({home_slot_name}) {direction}.",
            repaired_state=repaired,
        )

    # Case 2: Pure flipped edge (only edge flip parity mod 2 is violated)
    if e_flip_sum != 0 and c_twist_sum == 0 and not perm_mismatch:
        home_flipped = [s for s, (eid, flip) in enumerate(edges) if eid == s and flip != 0]
        target_slot = home_flipped[0] if len(home_flipped) == 1 else 1  # UF
        target_eid = edges[target_slot][0]
        repaired = _flip_edge_in_state(raw_state, target_slot)
        assert verify_cube_laws(repaired).is_valid

        piece_label = _piece_color_label(EDGE_COLORS[target_eid])
        home_slot_name = _EDGE_NAMES[target_eid]
        msg = (
            f"Unsolvable cube detected — Edge flip parity violated (an edge was physically flipped). "
            f"Applying the partial solution below will solve the entire cube EXCEPT the "
            f"{piece_label} edge in its {home_slot_name} home slot."
        )
        return UnsolvableDiagnosis(
            is_unsolvable=True,
            violation_type="flipped_edge",
            message=msg,
            target_piece_colors=piece_label,
            target_home_slot=home_slot_name,
            fix_instruction=f"After applying the moves, physically pop and flip the {piece_label} edge ({home_slot_name}).",
            repaired_state=repaired,
        )

    # Case 3: Permutation parity or combined physical impossibility
    return UnsolvableDiagnosis(
        is_unsolvable=True,
        violation_type="permutation_parity" if perm_mismatch else "other",
        message=f"Unsolvable cube detected — physical parity violated: {'; '.join(law_res.errors)}",
    )
