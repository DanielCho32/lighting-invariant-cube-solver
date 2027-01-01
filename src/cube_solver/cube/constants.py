"""Standard Western 3x3x3 Rubik's cube geometry and Kociemba facelet indexing.

Standard WCA orientation:
    U (Up)    = White  (W)  -> indices  0..8   (center 4)
    R (Right) = Red    (R)  -> indices  9..17  (center 13)
    F (Front) = Green  (G)  -> indices 18..26  (center 22)
    D (Down)  = Yellow (Y)  -> indices 27..35  (center 31)
    L (Left)  = Orange (O)  -> indices 36..44  (center 40)
    B (Back)  = Blue   (B)  -> indices 45..53  (center 49)
"""

from __future__ import annotations

# Kociemba face order (9 facelets per face, row-major 0..8)
FACE_ORDER: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")

# Standard Western color scheme (WCA orientation: White on U, Green on F)
FACE_TO_COLOR: dict[str, str] = {
    "U": "W",
    "R": "R",
    "F": "G",
    "D": "Y",
    "L": "O",
    "B": "B",
}
COLOR_TO_FACE: dict[str, str] = {v: k for k, v in FACE_TO_COLOR.items()}

COLOR_NAMES: dict[str, str] = {
    "W": "White",
    "R": "Red",
    "G": "Green",
    "Y": "Yellow",
    "O": "Orange",
    "B": "Blue",
}

# Center sticker indices in the 54-facelet array
CENTER_INDICES: dict[str, int] = {
    face: idx * 9 + 4 for idx, face in enumerate(FACE_ORDER)
}

# Solved cube in Kociemba face notation ('UUUUUUUUURRRRRRRRR...')
SOLVED_FACELETS: str = "".join(face * 9 for face in FACE_ORDER)

# Solved cube in color notation ('WWWWWWWWWRRRRRRRRR...')
SOLVED_COLORS: str = "".join(FACE_TO_COLOR[face] * 9 for face in FACE_ORDER)

# 8 corner cubie slots: (U/D facelet, clockwise-next, clockwise-next)
CORNER_FACELETS: tuple[tuple[int, int, int], ...] = (
    (8, 9, 20),    # URF
    (6, 18, 38),   # UFL
    (0, 36, 47),   # ULB
    (2, 45, 11),   # UBR
    (29, 26, 15),  # DFR
    (27, 44, 24),  # DLF
    (33, 53, 42),  # DBL
    (35, 17, 51),  # DRB
)

CORNER_COLORS: tuple[tuple[str, str, str], ...] = tuple(
    tuple(SOLVED_FACELETS[i] for i in corner)  # type: ignore[misc]
    for corner in CORNER_FACELETS
)

# 12 edge cubie slots: (primary facelet, secondary facelet)
EDGE_FACELETS: tuple[tuple[int, int], ...] = (
    (5, 10),   # UR
    (7, 19),   # UF
    (3, 37),   # UL
    (1, 46),   # UB
    (32, 16),  # DR
    (28, 25),  # DF
    (30, 43),  # DL
    (34, 52),  # DB
    (23, 12),  # FR
    (21, 41),  # FL
    (50, 39),  # BL
    (48, 14),  # BR
)

EDGE_COLORS: tuple[tuple[str, str], ...] = tuple(
    tuple(SOLVED_FACELETS[i] for i in edge)  # type: ignore[misc]
    for edge in EDGE_FACELETS
)

# Guided scanning instructions for Milestones 1-3 (ensures deterministic 90° orientation)
# Always face the target color toward the CAMERA with the specified color on top/bottom.
GUIDED_SCAN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("U", "Show WHITE (Up) face to camera, with GREEN on the bottom edge."),
    ("R", "Show RED (Right) face to camera, with WHITE on top."),
    ("F", "Show GREEN (Front) face to camera, with WHITE on top."),
    ("D", "Show YELLOW (Down) face to camera, with GREEN on the top edge."),
    ("L", "Show ORANGE (Left) face to camera, with WHITE on top."),
    ("B", "Show BLUE (Back) face to camera, with WHITE on top."),
)
