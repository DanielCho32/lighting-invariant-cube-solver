"""Kociemba two-phase solver wrapper with mandatory cube-law and round-trip gates."""

from __future__ import annotations

from dataclasses import dataclass

from cube_solver.cube.state import CubeState, parse_moves, verify_cube_laws, verify_solution


@dataclass(frozen=True)
class SolveResult:
    """Verified solution output."""

    solution: str
    move_count: int
    verified: bool


def solve_cube(state: CubeState) -> SolveResult:
    """Solve a CubeState via Kociemba with pre- and post-verification gates.

    Raises:
        ValueError: If `state` violates Rubik's cube laws.
        RuntimeError: If `kociemba` is not installed or fails round-trip verification.
    """
    law_check = verify_cube_laws(state)
    if not law_check.is_valid:
        details = "; ".join(law_check.errors)
        raise ValueError(f"Cannot solve invalid cube state: {details}")

    if state.is_solved():
        return SolveResult(solution="", move_count=0, verified=True)

    try:
        import kociemba  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'kociemba' package is required to compute solutions. "
            "Install it with: pip install kociemba"
        ) from exc

    raw_solution: str = kociemba.solve(state.facelets)
    moves = parse_moves(raw_solution)
    solution_str = " ".join(moves)

    if not verify_solution(state, moves):
        raise RuntimeError(
            f"Solver round-trip verification FAILED for solution: {solution_str!r}"
        )

    return SolveResult(solution=solution_str, move_count=len(moves), verified=True)
