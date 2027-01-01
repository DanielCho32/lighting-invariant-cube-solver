"""Comprehensive tests for CubeState, move simulator, cube-law verifier, and round-trip gate."""

from __future__ import annotations

import unittest

from cube_solver.cube.constants import CORNER_FACELETS, EDGE_FACELETS, FACE_ORDER
from cube_solver.cube.state import (
    CubeState,
    apply_move,
    apply_moves,
    generate_scramble,
    invert_moves,
    verify_cube_laws,
    verify_solution,
)


class TestCubeCore(unittest.TestCase):
    def test_solved_state_is_valid(self) -> None:
        s = CubeState.solved()
        self.assertTrue(s.is_solved())
        res = verify_cube_laws(s)
        self.assertTrue(res.is_valid, msg=res.errors)

    def test_color_round_trip(self) -> None:
        s = apply_moves(CubeState.solved(), "R U R' F2 D' L B2")
        s2 = CubeState.from_colors(s.to_colors())
        self.assertEqual(s, s2)

    def test_basic_move_orders_and_inverses(self) -> None:
        solved = CubeState.solved()
        for f in FACE_ORDER:
            # M^4 == I
            s = apply_moves(solved, [f, f, f, f])
            self.assertEqual(s, solved, msg=f"{f}^4 did not return to solved")

            # M M' == I
            s = apply_moves(solved, [f, f"{f}'"])
            self.assertEqual(s, solved, msg=f"{f} {f}' did not return to solved")

            # M2 M2 == I
            s = apply_moves(solved, [f"{f}2", f"{f}2"])
            self.assertEqual(s, solved, msg=f"{f}2 {f}2 did not return to solved")

    def test_known_cube_identities(self) -> None:
        solved = CubeState.solved()

        # Sexy move (R U R' U') has order 6
        sexy = "R U R' U'"
        s = apply_moves(solved, " ".join([sexy] * 6))
        self.assertEqual(s, solved)

        # T-perm has order 2
        t_perm = "R U R' U' R' F R2 U' R' U' R U R' F'"
        s_once = apply_moves(solved, t_perm)
        self.assertFalse(s_once.is_solved())
        self.assertTrue(verify_cube_laws(s_once).is_valid)
        s_twice = apply_moves(s_once, t_perm)
        self.assertEqual(s_twice, solved)

        # Superflip (all 12 edges flipped, all corners solved, order 2)
        superflip = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
        sf = apply_moves(solved, superflip)
        self.assertTrue(verify_cube_laws(sf).is_valid)
        self.assertEqual(apply_moves(sf, superflip), solved)

    def test_random_scrambles_valid_and_invertible(self) -> None:
        solved = CubeState.solved()
        for seed in range(50):
            scramble = generate_scramble(length=20, seed=seed)
            scrambled = apply_moves(solved, scramble)
            res = verify_cube_laws(scrambled)
            self.assertTrue(res.is_valid, msg=f"seed={seed}: {res.errors}")
            inv = invert_moves(scramble)
            self.assertTrue(verify_solution(scrambled, inv))

    def test_catches_wrong_color_count(self) -> None:
        f = list(CubeState.solved().facelets)
        f[0] = "R"  # 8 U, 10 R
        res = verify_cube_laws(CubeState("".join(f)))
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Invalid count" in e for e in res.errors))

    def test_catches_single_corner_twist(self) -> None:
        f = list(CubeState.solved().facelets)
        i0, i1, i2 = CORNER_FACELETS[0]  # URF
        f[i0], f[i1], f[i2] = f[i1], f[i2], f[i0]
        res = verify_cube_laws(CubeState("".join(f)))
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Corner twist parity" in e for e in res.errors))

    def test_catches_single_edge_flip(self) -> None:
        f = list(CubeState.solved().facelets)
        i0, i1 = EDGE_FACELETS[0]  # UR
        f[i0], f[i1] = f[i1], f[i0]
        res = verify_cube_laws(CubeState("".join(f)))
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Edge flip parity" in e for e in res.errors))

    def test_catches_single_two_edge_swap_permutation_parity(self) -> None:
        f = list(CubeState.solved().facelets)
        a0, a1 = EDGE_FACELETS[0]
        b0, b1 = EDGE_FACELETS[1]
        f[a0], f[b0] = f[b0], f[a0]
        f[a1], f[b1] = f[b1], f[a1]
        res = verify_cube_laws(CubeState("".join(f)))
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Permutation parity" in e for e in res.errors))

    def test_kociemba_solver_if_installed(self) -> None:
        try:
            import kociemba  # noqa: F401
        except ImportError:
            self.skipTest("kociemba not installed in this environment")
        from cube_solver.solver.two_phase import solve_cube

        scrambled = apply_moves(CubeState.solved(), generate_scramble(20, seed=42))
        result = solve_cube(scrambled)
        self.assertTrue(result.verified)
        self.assertGreater(result.move_count, 0)
        self.assertLessEqual(result.move_count, 25)


if __name__ == "__main__":
    unittest.main()
