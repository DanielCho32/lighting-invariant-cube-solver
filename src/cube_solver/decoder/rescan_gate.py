"""Active single-face rescanning gate, targeted face selection, and multi-scan fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cube_solver.cube.constants import COLOR_NAMES, FACE_ORDER, FACE_TO_COLOR
from cube_solver.decoder.cubie_decoder import DecodeResult

_FACE_TO_IDX: dict[str, int] = {f: i for i, f in enumerate(FACE_ORDER)}


@dataclass(frozen=True)
class RescanDecision:
    """Decision from the active uncertainty gate."""

    should_rescan: bool
    aborted_unrecoverable: bool
    target_face: str | None
    reason: str
    margin: float
    max_overridden_conf: float


def _select_most_ambiguous_face(
    probs_54x6: np.ndarray,
    decode_result: DecodeResult,
) -> tuple[str, str]:
    """Identify the single face contributing the most uncertainty and a human-readable hint."""
    # Prefer stickers where S1* and S2* disagree; fall back to repaired stickers or lowest-margin stickers
    focus_indices: list[int] = []
    if decode_result.second_best_state is not None:
        s1 = decode_result.best_state.facelets
        s2 = decode_result.second_best_state.facelets
        focus_indices = [i for i in range(54) if s1[i] != s2[i]]

    if not focus_indices and decode_result.repaired_indices:
        focus_indices = list(decode_result.repaired_indices)

    if not focus_indices:
        focus_indices = [i for i in range(54) if i % 9 != 4]

    # Score each face by sum of uncertainty (1 - max_prob) over focus stickers
    face_scores = {f: 0.0 for f in FACE_ORDER}
    worst_sticker_per_face: dict[str, tuple[float, int]] = {}
    for idx in focus_indices:
        face = FACE_ORDER[idx // 9]
        p_sorted = np.sort(probs_54x6[idx])[::-1]
        uncertainty = float(1.0 - (p_sorted[0] - p_sorted[1]))
        face_scores[face] += uncertainty
        prev = worst_sticker_per_face.get(face)
        if prev is None or uncertainty > prev[0]:
            worst_sticker_per_face[face] = (uncertainty, idx)

    target_face = max(FACE_ORDER, key=lambda f: face_scores[f])
    _, worst_idx = worst_sticker_per_face[target_face]
    top2 = np.argsort(probs_54x6[worst_idx])[::-1][:2]
    c1 = COLOR_NAMES[FACE_TO_COLOR[FACE_ORDER[int(top2[0])]]]
    c2 = COLOR_NAMES[FACE_TO_COLOR[FACE_ORDER[int(top2[1])]]]
    local_pos = (worst_idx % 9) + 1
    face_color = COLOR_NAMES[FACE_TO_COLOR[target_face]]
    hint = f"Rescan {target_face} ({face_color}) face — {c1}/{c2} ambiguity on sticker {target_face}{local_pos}."
    return target_face, hint


def evaluate_rescan_gate(
    probs_54x6: np.ndarray,
    decode_result: DecodeResult,
    margin_threshold: float = 2.0,
    override_conf_threshold: float = 0.85,
    retry_counts: dict[str, int] | None = None,
    max_retries_per_face: int = 2,
) -> RescanDecision:
    """Decide whether to accept the decoded state, request a targeted face rescan, or abort."""
    retries = retry_counts or {}

    max_override = 0.0
    for idx in decode_result.repaired_indices:
        conf = float(np.max(probs_54x6[idx]))
        if conf > max_override:
            max_override = conf

    low_margin = decode_result.margin < margin_threshold
    high_conf_override = max_override >= override_conf_threshold

    if not low_margin and not high_conf_override:
        return RescanDecision(
            should_rescan=False,
            aborted_unrecoverable=False,
            target_face=None,
            reason="High confidence valid state.",
            margin=decode_result.margin,
            max_overridden_conf=max_override,
        )

    target_face, hint = _select_most_ambiguous_face(probs_54x6, decode_result)
    if retries.get(target_face, 0) >= max_retries_per_face:
        return RescanDecision(
            should_rescan=False,
            aborted_unrecoverable=True,
            target_face=target_face,
            reason=f"Unrecoverable lighting on {target_face} face after {max_retries_per_face} retries ({hint})",
            margin=decode_result.margin,
            max_overridden_conf=max_override,
        )

    return RescanDecision(
        should_rescan=True,
        aborted_unrecoverable=False,
        target_face=target_face,
        reason=hint,
        margin=decode_result.margin,
        max_overridden_conf=max_override,
    )


def fuse_face_probabilities(
    probs_54x6: np.ndarray,
    face_name: str,
    new_face_probs_9x6: np.ndarray,
    replace: bool = False,
) -> np.ndarray:
    """Update a single face's probabilities via replacement or log-probability fusion."""
    updated = probs_54x6.copy().astype(np.float32)
    start = _FACE_TO_IDX[face_name] * 9
    end = start + 9

    if replace:
        fused = np.clip(new_face_probs_9x6, 1e-7, 1.0)
        fused = fused / np.sum(fused, axis=1, keepdims=True)
    else:
        log_old = np.log(np.clip(updated[start:end], 1e-7, 1.0))
        log_new = np.log(np.clip(new_face_probs_9x6, 1e-7, 1.0))
        avg_log = 0.5 * (log_old + log_new)
        avg_log -= np.max(avg_log, axis=1, keepdims=True)
        fused = np.exp(avg_log)
        fused = fused / np.sum(fused, axis=1, keepdims=True)

    updated[start:end] = fused.astype(np.float32)
    return updated


def tune_rescan_threshold(
    margins: Sequence[float],
    is_exact_correct: Sequence[bool],
    max_silent_error_rate: float = 0.02,
) -> float:
    """Select the smallest margin threshold tau keeping silent-error rate <= target ceiling."""
    if not margins:
        return 2.0

    m_arr = np.asarray(margins, dtype=np.float64)
    c_arr = np.asarray(is_exact_correct, dtype=bool)

    candidate_taus = sorted(set([0.0] + [float(x) for x in m_arr]))
    for tau in candidate_taus:
        accepted = m_arr >= tau
        if not np.any(accepted):
            continue
        silent_err = float(np.mean(~c_arr[accepted]))
        if silent_err <= max_silent_error_rate:
            return float(tau)

    return float(np.max(m_arr) + 0.5)
