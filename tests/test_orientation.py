"""Tests for Milestone 4: free-order center matching and 4,096-orientation inference."""

from __future__ import annotations

import unittest

import numpy as np

from cube_solver.cube.constants import CORNER_FACELETS, EDGE_FACELETS, FACE_ORDER
from cube_solver.cube.state import CubeState, apply_moves, generate_scramble, verify_cube_laws
from cube_solver.decoder.orientation import (
    apply_face_rotations,
    decode_with_orientation_search,
    match_six_centers_to_faces,
)

_FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}


def _state_to_probs(state: CubeState, conf: float = 0.94) -> np.ndarray:
    other = (1.0 - conf) / 5.0
    probs = np.full((54, 6), other, dtype=np.float32)
    for i, ch in enumerate(state.facelets):
        probs[i, _FACE_TO_IDX[ch]] = conf
    return probs


class TestFreeOrderOrientation(unittest.TestCase):
    def test_match_six_centers_handles_arbitrary_order_and_warm_shift(self) -> None:
        base_centers = np.array(
            [
                [220, 220, 225],  # U = White
                [205, 35, 35],    # R = Red
                [20, 145, 55],    # F = Green
                [215, 200, 35],   # D = Yellow
                [240, 105, 15],   # L = Orange
                [15, 80, 185],    # B = Blue
            ],
            dtype=np.float32,
        )
        # Apply a warm yellow tint (boost R/G, drop B) and shuffle the 6 faces
        warm_centers = np.clip(base_centers * np.array([1.05, 0.92, 0.55], dtype=np.float32), 0, 255)
        shuffle = [4, 2, 0, 5, 1, 3]
        shuffled_centers = warm_centers[shuffle]

        perm = match_six_centers_to_faces(shuffled_centers)
        # perm[canonical_idx] should point to where canonical_idx landed in `shuffle`
        for canonical_idx in range(6):
            self.assertEqual(shuffle[perm[canonical_idx]], canonical_idx)

    def test_4096_orientation_search_recovers_exact_scrambled_state(self) -> None:
        rng = np.random.default_rng(42)
        for seed in (1, 2, 3):
            gt = apply_moves(CubeState.solved(), generate_scramble(18, seed=seed))
            clean_probs = _state_to_probs(gt, conf=0.93)

            # Rotate all 6 faces randomly (0, 90, 180, or 270 deg)
            random_rots = tuple(int(x) for x in rng.integers(0, 4, size=6))
            scrambled_orient_probs = apply_face_rotations(clean_probs, random_rots)

            res = decode_with_orientation_search(scrambled_orient_probs)
            self.assertEqual(res.decode_result.best_state, gt)
            self.assertTrue(verify_cube_laws(res.decode_result.best_state).is_valid)
            # Recovered rotations should invert random_rots mod 4
            for r_applied, r_recovered in zip(random_rots, res.rotations_cw):
                self.assertEqual((r_applied + r_recovered) % 4, 0)

    def test_4096_orientation_search_recovers_state_with_noisy_stickers(self) -> None:
        gt = apply_moves(CubeState.solved(), generate_scramble(18, seed=99))
        probs = _state_to_probs(gt, conf=0.93)

        # Inject 2 uncertain wrong stickers before rotating all 6 faces
        for idx in (CORNER_FACELETS[0][0], EDGE_FACELETS[2][1]):
            true_c = _FACE_TO_IDX[gt.facelets[idx]]
            wrong_c = (true_c + 1) % 6
            probs[idx] = 0.02
            probs[idx, wrong_c] = 0.52
            probs[idx, true_c] = 0.40

        random_rots = (1, 2, 3, 1, 0, 2)
        rotated_probs = apply_face_rotations(probs, random_rots)

        res = decode_with_orientation_search(rotated_probs)
        self.assertEqual(res.decode_result.best_state, gt)
        self.assertTrue(verify_cube_laws(res.decode_result.best_state).is_valid)


if __name__ == "__main__":
    unittest.main()
