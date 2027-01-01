"""Post-hoc temperature scaling and probability calibration metrics (ECE & NLL)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration metrics before and after temperature scaling."""

    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    accuracy: float


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Compute mean cross-entropy (Negative Log-Likelihood) on (N, C) logits."""
    t_logits = torch.from_numpy(logits.astype(np.float32)) / max(float(temperature), 1e-4)
    t_labels = torch.from_numpy(labels.astype(np.int64))
    return float(F.cross_entropy(t_logits, t_labels).item())


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over `n_bins` confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if lo == 0.0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)

    return float(ece)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling and return softmax probabilities (N, C)."""
    scaled = torch.from_numpy(logits.astype(np.float32)) / max(float(temperature), 1e-4)
    return torch.softmax(scaled, dim=-1).numpy().astype(np.float32)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iter: int = 100,
) -> CalibrationReport:
    """Fit a positive scalar temperature T minimizing validation NLL via L-BFGS."""
    t_logits = torch.from_numpy(logits.astype(np.float32))
    t_labels = torch.from_numpy(labels.astype(np.int64))

    probs_before = apply_temperature(logits, temperature=1.0)
    nll_before = compute_nll(logits, labels, temperature=1.0)
    ece_before = compute_ece(probs_before, labels)
    accuracy = float((np.argmax(probs_before, axis=1) == labels).mean())

    # Optimize log_temp so temperature = exp(log_temp) > 0 is guaranteed
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=100.0)
        loss = F.cross_entropy(t_logits / temp, t_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_temp = float(torch.exp(log_temp).clamp(min=0.05, max=100.0).item())

    probs_after = apply_temperature(logits, temperature=best_temp)
    nll_after = compute_nll(logits, labels, temperature=best_temp)
    ece_after = compute_ece(probs_after, labels)

    return CalibrationReport(
        temperature=best_temp,
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
        accuracy=accuracy,
    )
