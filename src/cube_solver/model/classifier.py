"""Compact PyTorch MLP for center-conditioned (or white-balance-only) sticker classification."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from cube_solver.model.features import (
    build_center_conditioned_features,
    build_white_balance_features,
)

FeatureMode = Literal["center_conditioned", "white_balance_only"]


def extract_feature_matrix(rgb_54x3: np.ndarray, mode: FeatureMode) -> np.ndarray:
    """Dispatch feature extraction for a (54, 3) RGB cube scan."""
    if mode == "center_conditioned":
        return build_center_conditioned_features(rgb_54x3)
    if mode == "white_balance_only":
        return build_white_balance_features(rgb_54x3)
    raise ValueError(f"Unknown feature mode: {mode!r}")


class StickerColorMLP(nn.Module):
    """Lightweight calibrated MLP (~12k params) for 6-class sticker color classification."""

    def __init__(
        self,
        input_dim: int = 46,
        hidden_dim: int = 96,
        dropout: float = 0.15,
        mode: FeatureMode = "center_conditioned",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.mode: FeatureMode = mode

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 6),
        )
        # Post-hoc temperature scaling parameter (fitted on held-out calibration split)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw (unscaled) logits of shape (..., 6)."""
        return self.net(x)

    @torch.no_grad()
    def predict_logits(self, rgb_54x3: np.ndarray) -> np.ndarray:
        """Compute raw logits (54, 6) for a single cube scan."""
        self.eval()
        feats = extract_feature_matrix(rgb_54x3, mode=self.mode)
        device = next(self.parameters()).device
        x = torch.from_numpy(feats).to(device)
        return self.forward(x).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_proba(self, rgb_54x3: np.ndarray) -> np.ndarray:
        """Compute temperature-scaled calibrated probabilities (54, 6)."""
        logits = torch.from_numpy(self.predict_logits(rgb_54x3))
        t = float(self.temperature.item())
        probs = torch.softmax(logits / max(t, 1e-3), dim=-1)
        return probs.numpy().astype(np.float32)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "dropout": self.dropout,
                "mode": self.mode,
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str = "cpu") -> "StickerColorMLP":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(
            input_dim=int(ckpt["input_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            dropout=float(ckpt["dropout"]),
            mode=ckpt["mode"],
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
