"""CubeState representation, HTM move simulator, scramble generator, and invariant verifier."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from cube_solver.cube.constants import (
    CENTER_INDICES,
    COLOR_TO_FACE,
    CORNER_COLORS,
    CORNER_FACELETS,
    EDGE_COLORS,
    EDGE_FACELETS,
    FACE_ORDER,
    FACE_TO_COLOR,
    SOLVED_FACELETS,
)

# Basic 90-degree clockwise face-turn cycles: each tuple (a, b, c, d) means
# sticker at a moves to b, b -> c, c -> d, d -> a.
_FACE_OFFSETS: dict[str, int] = {face: i * 9 for i, face in enumerate(FACE_ORDER)}

_ADJACENT_STRIPS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "U": ((18, 19, 20), (36, 37, 38), (45, 46, 47), (9, 10, 11)),
    "D": ((24, 25, 26), (15, 16, 17), (51, 52, 53), (42, 43, 44)),
    "F": ((6, 7, 8), (9, 12, 15), (29, 28, 27), (44, 41, 38)),
    "B": ((2, 1, 0), (36, 39, 42), (33, 34, 35), (17, 14, 11)),
    "R": ((20, 23, 26), (2, 5, 8), (51, 48, 45), (29, 32, 35)),
    "L": ((0, 3, 6), (18, 21, 24), (27, 30, 33), (53, 50, 47)),
}


def _build_cw_permutation(face: str) -> tuple[int, ...]:
    """Return index permutation `perm` where `new[i] = old[perm[i]]` for a CW turn."""
    perm = list(range(54))
    o = _FACE_OFFSETS[face]

    # Rotate the face itself clockwise 90 degrees
    face_map = (6, 3, 0, 7, 4, 1, 8, 5, 2)
    for dst_local, src_local in enumerate(face_map):
        perm[o + dst_local] = o + src_local

    # Cycle the 4 adjacent 3-sticker strips: strip[k] -> strip[(k+1) % 4]
    strips = _ADJACENT_STRIPS[face]
    for k in range(4):
        src_strip = strips[k]
        dst_strip = strips[(k + 1) % 4]
        for s_idx, d_idx in zip(src_strip, dst_strip):
            perm[d_idx] = s_idx

    return tuple(perm)


def _compose(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Compose two permutations: apply p1 first, then p2."""
    return tuple(p1[p2[i]] for i in range(54))


_MOVE_PERMS: dict[str, tuple[int, ...]] = {}
for _f in FACE_ORDER:
    _cw = _build_cw_permutation(_f)
    _half = _compose(_cw, _cw)
    _ccw = _compose(_half, _cw)
    _MOVE_PERMS[_f] = _cw
    _MOVE_PERMS[f"{_f}2"] = _half
    _MOVE_PERMS[f"{_f}'"] = _ccw

VALID_MOVES: frozenset[str] = frozenset(_MOVE_PERMS.keys())

_OPPOSITE_FACE: dict[str, str] = {
    "U": "D",
    "D": "U",
    "R": "L",
    "L": "R",
    "F": "B",
    "B": "F",
}


@dataclass(frozen=True)
class CubeState:
    """Immutable 54-facelet representation of a 3x3x3 cube in Kociemba notation."""

    facelets: str

    def __post_init__(self) -> None:
        if len(self.facelets) != 54:
            raise ValueError(f"Expected 54 facelets, got {len(self.facelets)}")
        invalid = set(self.facelets) - set(FACE_ORDER)
        if invalid:
            raise ValueError(f"Invalid facelet characters: {sorted(invalid)}")

    @classmethod
    def solved(cls) -> "CubeState":
        return cls(SOLVED_FACELETS)

    @classmethod
    def from_colors(cls, color_string: str) -> "CubeState":
        """Create a CubeState from a 54-char W/R/G/Y/O/B color string."""
        cleaned = color_string.strip().upper().replace(" ", "")
        if len(cleaned) != 54:
            raise ValueError(f"Expected 54 colors, got {len(cleaned)}")
        try:
            facelets = "".join(COLOR_TO_FACE[c] for c in cleaned)
        except KeyError as exc:
            raise ValueError(f"Unknown color symbol: {exc.args[0]!r}") from exc
        return cls(facelets)

    def to_colors(self) -> str:
        """Return the 54-char W/R/G/Y/O/B color string."""
        return "".join(FACE_TO_COLOR[f] for f in self.facelets)

    def face(self, face_name: str) -> str:
        """Return the 9-char slice for a single face ('U', 'R', 'F', 'D', 'L', 'B')."""
        offset = _FACE_OFFSETS[face_name]
        return self.facelets[offset : offset + 9]

    def is_solved(self) -> bool:
        return self.facelets == SOLVED_FACELETS


@dataclass(frozen=True)
class VerificationResult:
    """Structured result from `verify_cube_laws`."""

    is_valid: bool
    errors: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.is_valid


def parse_moves(moves: str | Sequence[str]) -> list[str]:
    """Parse a space-separated move string or sequence into validated HTM tokens."""
    tokens = moves.split() if isinstance(moves, str) else list(moves)
    cleaned: list[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if t not in VALID_MOVES:
            raise ValueError(f"Invalid HTM move token: {t!r}")
        cleaned.append(t)
    return cleaned


def apply_move(state: CubeState, move: str) -> CubeState:
    """Apply a single HTM move (e.g. 'R', \"U'\", 'F2') and return a new CubeState."""
    if move not in _MOVE_PERMS:
        raise ValueError(f"Invalid HTM move: {move!r}")
    perm = _MOVE_PERMS[move]
    src = state.facelets
    return CubeState("".join(src[i] for i in perm))


def apply_moves(state: CubeState, moves: str | Sequence[str]) -> CubeState:
    """Apply a sequence of HTM moves and return the resulting CubeState."""
    current = state
    for move in parse_moves(moves):
        current = apply_move(current, move)
    return current


def invert_moves(moves: str | Sequence[str]) -> list[str]:
    """Return the exact inverse move sequence."""
    inv: list[str] = []
    for move in reversed(parse_moves(moves)):
        if move.endswith("'"):
            inv.append(move[0])
        elif move.endswith("2"):
            inv.append(move)
        else:
            inv.append(f"{move}'")
    return inv


def generate_scramble(length: int = 20, seed: int | None = None) -> str:
    """Generate a non-redundant WCA-style random scramble string."""
    if length < 1:
        raise ValueError("Scramble length must be >= 1")
    rng = random.Random(seed)
    suffixes = ("", "'", "2")
    moves: list[str] = []
    prev_face: str | None = None
    prev_prev_face: str | None = None

    while len(moves) < length:
        face = rng.choice(FACE_ORDER)
        if face == prev_face:
            continue
        # Avoid redundant opposite-axis sequences like U D U
        if prev_prev_face is not None and face == prev_prev_face and prev_face == _OPPOSITE_FACE[face]:
            continue
        moves.append(f"{face}{rng.choice(suffixes)}")
        prev_prev_face = prev_face
        prev_face = face

    return " ".join(moves)


def _permutation_parity(perm: Iterable[int]) -> int:
    """Return 0 for an even permutation, 1 for an odd permutation."""
    arr = list(perm)
    visited = [False] * len(arr)
    parity = 0
    for i in range(len(arr)):
        if not visited[i]:
            cycle_len = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = arr[cur]
                cycle_len += 1
            if cycle_len > 1:
                parity ^= (cycle_len - 1) & 1
    return parity


# Precompute lookup maps from cyclic corner/edge tuples to (cubie_id, orientation)
_CORNER_LOOKUP: dict[tuple[str, str, str], tuple[int, int]] = {}
for _cid, _cols in enumerate(CORNER_COLORS):
    _c0, _c1, _c2 = _cols
    _CORNER_LOOKUP[(_c0, _c1, _c2)] = (_cid, 0)
    _CORNER_LOOKUP[(_c2, _c0, _c1)] = (_cid, 1)
    _CORNER_LOOKUP[(_c1, _c2, _c0)] = (_cid, 2)

_EDGE_LOOKUP: dict[tuple[str, str], tuple[int, int]] = {}
for _eid, _cols in enumerate(EDGE_COLORS):
    _e0, _e1 = _cols
    _EDGE_LOOKUP[(_e0, _e1)] = (_eid, 0)
    _EDGE_LOOKUP[(_e1, _e0)] = (_eid, 1)


def verify_cube_laws(state: CubeState) -> VerificationResult:
    """Check all necessary and sufficient mathematical laws for a solvable 3x3x3 cube.

    Verifies:
      1. Fixed centers match standard U, R, F, D, L, B.
      2. Exact color counts (9 of each face color).
      3. All 8 corner cubies are valid and distinct.
      4. All 12 edge cubies are valid and distinct.
      5. Corner orientation sum === 0 (mod 3).
      6. Edge orientation sum === 0 (mod 2).
      7. Corner permutation parity == Edge permutation parity.
    """
    errors: list[str] = []
    f = state.facelets

    # 1. Fixed centers
    for face, idx in CENTER_INDICES.items():
        if f[idx] != face:
            errors.append(f"Center mismatch on {face}: expected {face}, got {f[idx]}")

    # 2. Exact color counts
    for face in FACE_ORDER:
        cnt = f.count(face)
        if cnt != 9:
            errors.append(f"Invalid count for {face}: expected 9, got {cnt}")

    # 3. Corner identities and orientation
    corner_perm: list[int] = []
    corner_twist_sum = 0
    seen_corners: set[int] = set()
    for slot_idx, (i0, i1, i2) in enumerate(CORNER_FACELETS):
        tup = (f[i0], f[i1], f[i2])
        match = _CORNER_LOOKUP.get(tup)
        if match is None:
            errors.append(f"Invalid corner at slot {slot_idx}: {tup}")
            continue
        cid, orient = match
        if cid in seen_corners:
            errors.append(f"Duplicate corner cubie {cid} ({CORNER_COLORS[cid]})")
        seen_corners.add(cid)
        corner_perm.append(cid)
        corner_twist_sum += orient

    # 4. Edge identities and orientation
    edge_perm: list[int] = []
    edge_flip_sum = 0
    seen_edges: set[int] = set()
    for slot_idx, (i0, i1) in enumerate(EDGE_FACELETS):
        tup = (f[i0], f[i1])
        match = _EDGE_LOOKUP.get(tup)
        if match is None:
            errors.append(f"Invalid edge at slot {slot_idx}: {tup}")
            continue
        eid, flip = match
        if eid in seen_edges:
            errors.append(f"Duplicate edge cubie {eid} ({EDGE_COLORS[eid]})")
        seen_edges.add(eid)
        edge_perm.append(eid)
        edge_flip_sum += flip

    # 5-7. Parity checks (only meaningful when all 8 corners and 12 edges are valid & distinct)
    if len(seen_corners) == 8 and len(corner_perm) == 8:
        if corner_twist_sum % 3 != 0:
            errors.append(f"Corner twist parity violated: sum={corner_twist_sum} (mod 3 != 0)")

    if len(seen_edges) == 12 and len(edge_perm) == 12:
        if edge_flip_sum % 2 != 0:
            errors.append(f"Edge flip parity violated: sum={edge_flip_sum} (mod 2 != 0)")

    if len(seen_corners) == 8 and len(seen_edges) == 12:
        cp = _permutation_parity(corner_perm)
        ep = _permutation_parity(edge_perm)
        if cp != ep:
            errors.append(
                f"Permutation parity mismatch: corner_parity={cp}, edge_parity={ep}"
            )

    return VerificationResult(is_valid=len(errors) == 0, errors=tuple(errors))


def verify_solution(state: CubeState, solution: str | Sequence[str]) -> bool:
    """Mandatory round-trip gate: state is valid AND applying solution reaches SOLVED."""
    if not verify_cube_laws(state).is_valid:
        return False
    final_state = apply_moves(state, solution)
    return final_state.is_solved()
