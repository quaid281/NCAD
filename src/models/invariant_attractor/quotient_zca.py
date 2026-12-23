"""Quotient-ZCA flagship: VICReg-conditioned quotient encoder plus closed-form resolvent ZCA.

Fits without the denoising score network of ``QuotientScoreAttractor``. For the same seed it
reproduces the encoder and scores of the archived ``Control_QuotientGaussian`` arm.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from src.models.invariant_attractor.quotient_score import (
    DEFAULT_WIN_LEN,
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
)


class QuotientZCA:
    """Standalone Quotient-ZCA detector on causal 64-step windows ``(N, W, K)``."""

    def __init__(self, input_dim: int, win_len: int = DEFAULT_WIN_LEN, reg: float = 1e-3, center: bool = True) -> None:
        self.input_dim, self.win_len, self.center = int(input_dim), int(win_len), bool(center)
        self.memory = QuotientGaussianControl(reg=reg)
        self.encoder: Optional[QuotientMultiscaleEncoder] = None

    @property
    def n_params(self) -> int:
        return 0 if self.encoder is None else int(sum(p.numel() for p in self.encoder.parameters()))

    @property
    def n_damped_axes(self) -> int:
        """Latent axes whose training variance falls below ``reg`` and are therefore suppressed."""
        return self.memory.n_damped_axes_

    def fit(
        self,
        tr_windows: np.ndarray,
        *,
        seed: int = 42,
        epochs: int = 6,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> "QuotientZCA":
        """Train Stage 1 and fit the closed-form memory strictly on nominal ``X_tr`` windows."""
        torch.manual_seed(int(seed))
        encoder = QuotientMultiscaleEncoder(self.input_dim, center=self.center).to(device or torch.device("cpu"))
        tail = np.ascontiguousarray(tr_windows[:, -self.win_len :, :], dtype=np.float32)
        encoder.fit_stage1(
            torch.from_numpy(tail).to(encoder.u_mean.device),
            np.random.default_rng(int(seed)),
            win_len=self.win_len,
            epochs=epochs,
            batch_size=min(int(batch_size), max(8, len(tail))),
        )
        self.encoder = encoder
        self.memory.fit_latents(encoder.encode_windows(tail, self.win_len))
        return self

    def score_windows(self, windows: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Score causal windows with the damped Mahalanobis distance, bounded by ``1 / sqrt(reg)``."""
        if self.encoder is None:
            raise RuntimeError("QuotientZCA must be fitted before scoring.")
        return self.memory.score_latents(self.encoder.encode_windows(windows, self.win_len, batch_size))


__all__ = ["QuotientZCA"]
