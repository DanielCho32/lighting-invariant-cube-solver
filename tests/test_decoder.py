"""Tests for Milestone 3: exact cubie-level K-best decoder & active rescanning gate."""

from __future__ import annotations

import unittest

import numpy as np

from cube_solver.cube.constants import CENTER_INDICES, CORNER_FACELETS, EDGE_FACELETS, FACE_ORDER
from cube_solver.cube.state import CubeState, apply_moves, generate_scramble, verify_cube_laws
from cube_solver.decoder.cubie_decoder import decode_cube_state
from cube_solver.decoder.rescan_gate import (
    evaluate_rescan_gate,
    fuse_face_probabilities,
    tune_rescan_threshold,
)

_FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}


def _state_to_probs(state: CubeState, conf: float = 0.96) -> np.ndarray:
    """Create a clean (54, 6) probability matrix peaked at `state`."""
    other = (1.0 - conf) / 5.0
    probs = np.full((54, 6), other, dtype=np.float32)
    for i, ch in enumerate(state.facelets):
        probs[i, _FACE_TO_IDX[ch]] = conf
    return probs


class TestCubieDecoderAndRescanGate(unittest.TestCase):
    def test_clean_scrambled_state_decodes_exact_with_high_margin(self) -> None:
        gt = apply_moves(CubeState.solved(), generate_scramble(20, seed=11))
        probs = _state_to_probs(gt, conf=0.95)
        res = decode_cube_state(probs)

        self.assertEqual(res.best_state, gt)
        self.assertTrue(verify_cube_laws(res.best_state).is_valid)
        self.assertTrue(res.raw_argmax_valid)
        self.assertEqual(res.repaired_indices, ())
        self.assertIsNotNone(res.second_best_state)
        self.assertNotEqual(res.second_best_state, gt)
        self.assertTrue(verify_cube_laws(res.second_best_state).is_valid)
        self.assertGreater(res.margin, 3.0)

    def test_repairs_single_and_multi_sticker_misreads(self) -> None:
        gt = apply_moves(CubeState.solved(), generate_scramble(20, seed=22))
        probs = _state_to_probs(gt, conf=0.94)

        # Corrupt 3 non-center stickers with uncertain wrong predictions (e.g., Red/Orange confusion)
        corrupt_idxs = [CORNER_FACELETS[0][0], EDGE_FACELETS[3][1], CORNER_FACELETS[5][2]]
        for idx in corrupt_idxs:
            true_c = _FACE_TO_IDX[gt.facelets[idx]]
            wrong_c = (true_c + 1) % 6
            probs[idx] = 0.02
            probs[idx, wrong_c] = 0.52
            probs[idx, true_c] = 0.40

        res = decode_cube_state(probs)
        self.assertFalse(res.raw_argmax_valid)
        self.assertEqual(res.best_state, gt)
        self.assertTrue(verify_cube_laws(res.best_state).is_valid)
        self.assertEqual(set(res.repaired_indices), set(corrupt_idxs))

    def test_repairs_parity_violating_single_edge_flip_and_corner_twist(self) -> None:
        gt = apply_moves(CubeState.solved(), generate_scramble(20, seed=33))
        probs = _state_to_probs(gt, conf=0.95)

        # Flip 1 edge with mild confidence (violates edge flip parity mod 2)
        e0, e1 = EDGE_FACELETS[0]
        c0 = _FACE_TO_IDX[gt.facelets[e0]]
        c1 = _FACE_TO_IDX[gt.facelets[e1]]
        probs[e0] = 0.01
        probs[e0, c1], probs[e0, c0] = 0.55, 0.41
        probs[e1] = 0.01
        probs[e1, c0], probs[e1, c1] = 0.55, 0.41

        # Twist 1 corner with mild confidence (violates corner twist parity mod 3)
        k0, k1, k2 = CORNER_FACELETS[1]
        kc0, kc1, kc2 = (_FACE_TO_IDX[gt.facelets[i]] for i in (k0, k1, k2))
        for idx, wrong, right in ((k0, kc1, kc0), (k1, kc2, kc1), (k2, kc0, kc2)):
            probs[idx] = 0.01
            probs[idx, wrong], probs[idx, right] = 0.52, 0.44

        res = decode_cube_state(probs)
        self.assertTrue(verify_cube_laws(res.best_state).is_valid)
        self.assertEqual(res.best_state, gt)

    def test_active_rescan_gate_triggers_and_identifies_ambiguous_face(self) -> None:
        gt = CubeState.solved()
        probs = _state_to_probs(gt, conf=0.95)

        # Make two edges on the F face nearly 50/50 swapped so S1* and S2* are almost tied
        # Swap UF (7, 19) and DF (28, 25) -> both stickers 19 and 25 are on face F!
        for idx in (19, 25):
            probs[idx] = 0.02
            probs[idx, _FACE_TO_IDX["F"]] = 0.48
            probs[idx, _FACE_TO_IDX["R"]] = 0.44
        # Also make a valid 2-edge flip on F face (UF & DF both flipped simultaneously -> valid parity!)
        probs[7] = 0.02
        probs[7, _FACE_TO_IDX["U"]] = 0.47
        probs[7, _FACE_TO_IDX["F"]] = 0.45
        probs[19] = 0.02
        probs[19, _FACE_TO_IDX["F"]] = 0.47
        probs[19, _FACE_TO_IDX["U"]] = 0.45
        probs[28] = 0.02
        probs[28, _FACE_TO_IDX["D"]] = 0.47
        probs[28, _FACE_TO_IDX["F"]] = 0.45
        probs[25] = 0.02
        probs[25, _FACE_TO_IDX["F"]] = 0.47
        probs[25, _FACE_TO_IDX["D"]] = 0.45

        dec = decode_cube_state(probs)
        self.assertLess(dec.margin, 1.0)

        decision = evaluate_rescan_gate(probs, dec, margin_threshold=2.0)
        self.assertTrue(decision.should_rescan)
        self.assertFalse(decision.aborted_unrecoverable)
        self.assertEqual(decision.target_face, "F")

        # Test 2-retry cap aborts safely
        abort_dec = evaluate_rescan_gate(
            probs, dec, margin_threshold=2.0, retry_counts={"F": 2}, max_retries_per_face=2
        )
        self.assertFalse(abort_dec.should_rescan)
        self.assertTrue(abort_dec.aborted_unrecoverable)

        # Test fusing a clean rescanned F face resolves ambiguity
        clean_f = _state_to_probs(gt, conf=0.98)[18:27]
        fused = fuse_face_probabilities(probs, "F", clean_f, replace=True)
        dec2 = decode_cube_state(fused)
        self.assertEqual(dec2.best_state, gt)
        self.assertGreater(dec2.margin, dec.margin)

    def test_tune_rescan_threshold_bounds_silent_error(self) -> None:
        margins = [0.2, 0.5, 0.8, 1.5, 2.2, 3.0, 4.5, 6.0]
        correct = [False, False, True, False, True, True, True, True]
        tau = tune_rescan_threshold(margins, correct, max_silent_error_rate=0.05)
        self.assertAlmostEqual(tau, 2.2)

    def test_unsolvable_twisted_corner_diagnosis_and_partial_solve(self) -> None:
        from cube_solver.decoder.unsolvable import _twist_corner_in_state, diagnose_unsolvable_state
        from cube_solver.solver.two_phase import solve_cube

        # 1. Nearly solved cube with UFL (slot 1) twisted -> identifies UFL exactly!
        twisted_solved = _twist_corner_in_state(CubeState.solved(), slot_idx=1, delta_orient=1)
        probs = _state_to_probs(twisted_solved, conf=0.98)
        diag = diagnose_unsolvable_state(probs)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertEqual(diag.violation_type, "twisted_corner")
        self.assertEqual(diag.target_home_slot, "UFL")
        self.assertEqual(diag.repaired_state, CubeState.solved())

        # 2. Scrambled cube with a twisted corner -> partial solution solves 51/54 stickers,
        # leaving ONLY the named corner twisted in its home slot!
        scrambled = apply_moves(CubeState.solved(), generate_scramble(18, seed=77))
        twisted_scrambled = _twist_corner_in_state(scrambled, slot_idx=3, delta_orient=1)
        probs2 = _state_to_probs(twisted_scrambled, conf=0.98)
        diag2 = diagnose_unsolvable_state(probs2)
        self.assertIsNotNone(diag2)
        assert diag2 is not None and diag2.repaired_state is not None
        self.assertEqual(diag2.violation_type, "twisted_corner")

        partial_sol = solve_cube(diag2.repaired_state)
        after_partial = apply_moves(twisted_scrambled, partial_sol.solution)
        solved_str = CubeState.solved().facelets
        unsolved_indices = [i for i in range(54) if after_partial.facelets[i] != solved_str[i]]
        # Exactly 3 stickers (1 single corner!) remain unsolved!
        self.assertEqual(len(unsolved_indices), 3)


if __name__ == "__main__":
    unittest.main()
