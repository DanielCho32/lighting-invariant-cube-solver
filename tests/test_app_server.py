"""Tests for the 3D Web App HTTP backend endpoints (/api/extract_face and /api/solve)."""

from __future__ import annotations

import base64
import unittest

import cv2
import numpy as np

from cube_solver.app.server import handle_extract_face, handle_solve
from cube_solver.cube.constants import FACE_ORDER
from cube_solver.cube.state import CubeState, apply_moves, generate_scramble
from cube_solver.decoder.orientation import apply_face_rotations
from cube_solver.decoder.unsolvable import _twist_corner_in_state
from cube_solver.model.baselines import SixCenterDeltaEBaseline

_PALETTE = {
    "U": [228, 228, 232],
    "R": [210, 35, 35],
    "F": [25, 148, 55],
    "D": [220, 205, 38],
    "L": [240, 108, 18],
    "B": [20, 78, 192],
}


def _encode_solid_face_b64(rgb: tuple[int, int, int]) -> str:
    img_bgr = np.zeros((180, 180, 3), dtype=np.uint8)
    img_bgr[:, :] = (rgb[2], rgb[1], rgb[0])
    ok, buf = cv2.imencode(".jpg", img_bgr)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _state_to_unordered_faces(state: CubeState, rots: tuple[int, ...], shuffle: list[int]) -> list[list[list[float]]]:
    rgb_54 = np.array([_PALETTE[ch] for ch in state.facelets], dtype=np.float32)
    rot_54 = apply_face_rotations(rgb_54, rots)
    faces = [rot_54[i * 9 : (i + 1) * 9].tolist() for i in range(6)]
    return [faces[idx] for idx in shuffle]


class TestWebAppBackend(unittest.TestCase):
    def test_extract_face_endpoint_returns_clean_rgb_and_tentative_color(self) -> None:
        b64 = _encode_solid_face_b64((25, 148, 55))  # Green
        res = handle_extract_face({"frames": [b64, b64, b64]})
        self.assertTrue(res["cube_detected"])
        self.assertEqual(res["tentative_face"], "F")
        self.assertEqual(res["tentative_color"], "Green")
        self.assertIsNone(res["warning"])
        self.assertEqual(len(res["rgb_medians"]), 9)

    def test_extract_face_rejects_non_cube_background_when_auto_gating(self) -> None:
        # Uniform skin-tone/wall image with no black 3x3 seams must be rejected in auto mode
        skin_b64 = _encode_solid_face_b64((195, 155, 130))
        res = handle_extract_face({"frames": [skin_b64, skin_b64], "require_cube_grid": True})
        self.assertFalse(res["cube_detected"])
        self.assertIn("grid", res["reject_reason"].lower())

        # Real 3x3 grid with dark plastic seams passes!
        img_bgr = np.full((180, 180, 3), (55, 148, 25), dtype=np.uint8)
        for pos in (60, 120):
            img_bgr[pos - 4 : pos + 4, :] = (10, 10, 10)
            img_bgr[:, pos - 4 : pos + 4] = (10, 10, 10)
        ok, buf = cv2.imencode(".jpg", img_bgr)
        assert ok
        grid_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        res2 = handle_extract_face({"frames": [grid_b64, grid_b64], "require_cube_grid": True})
        self.assertTrue(res2["cube_detected"])

    def test_solve_endpoint_unordered_rotated_scrambled_cube(self) -> None:
        gt = apply_moves(CubeState.solved(), generate_scramble(16, seed=12))
        faces_rgb = _state_to_unordered_faces(gt, rots=(1, 3, 2, 0, 1, 2), shuffle=[3, 0, 5, 1, 4, 2])
        res = handle_solve({"faces_rgb": faces_rgb}, model=SixCenterDeltaEBaseline(temperature=10.0))

        self.assertEqual(res["status"], "solved")
        self.assertTrue(res["verified"])
        self.assertEqual(res["initial_facelets"], gt.facelets)
        self.assertEqual(len(res["step_states"]), len(res["moves"]) + 1)
        self.assertEqual(res["step_states"][-1], CubeState.solved().facelets)
        self.assertTrue(all("description" in m and "notation" in m for m in res["moves"]))

    def test_solve_endpoint_detects_twisted_corner_and_returns_partial_solve(self) -> None:
        twisted = _twist_corner_in_state(
            apply_moves(CubeState.solved(), "R U R' F'"), slot_idx=0, delta_orient=1
        )
        faces_rgb = _state_to_unordered_faces(twisted, rots=(0, 1, 2, 3, 0, 1), shuffle=[0, 1, 2, 3, 4, 5])
        res = handle_solve({"faces_rgb": faces_rgb}, model=SixCenterDeltaEBaseline(temperature=5.0))

        self.assertEqual(res["status"], "unsolvable_partial")
        self.assertEqual(res["violation_type"], "twisted_corner")
        self.assertTrue(res["verified"])
        self.assertIn("fix_instruction", res)
        self.assertGreater(len(res["moves"]), 0)


if __name__ == "__main__":
    unittest.main()
