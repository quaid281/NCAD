"""Galilean-Invariant Laminar-JEPA (G-L-JEPA): Exact Prefix-Centered Spherical JEPA.

Enforces exact additive shift invariance ``G_c(X) = X + 1 c^T`` structurally via
strictly causal float64 context-prefix mean subtraction before the inherited
``LaminarJEPAModel`` forward pass, with zero target leakage, zero copy-paste
duplication, and zero ``src.scoring`` dependencies.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel

VALID_TARGET_MODES: tuple[str, ...] = ("prefix", "trailing")


def galilean_prefix_center(
    ctx_win: torch.Tensor,
    tgt_win: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Center `(ctx_win, tgt_win)` in float64 using strictly the context-prefix mean.

    Computes ``mu64 = ctx_win.to(torch.float64).mean(dim=1, keepdim=True)`` from
    ``ctx_win`` alone (zero target leakage), subtracts ``mu64`` in float64 from
    both tensors, and casts back to ``ctx_win.dtype``.
    """
    if ctx_win.ndim != 3 or ctx_win.shape[1] == 0:
        raise ValueError(
            f"Expected 3D non-empty ctx_win (B, C, K), got shape {tuple(ctx_win.shape)}."
        )
    if tgt_win is not None:
        if tgt_win.ndim != 3 or tgt_win.shape[1] == 0:
            raise ValueError(
                f"Expected 3D non-empty tgt_win (B, S, K), got shape {tuple(tgt_win.shape)}."
            )
        if tgt_win.shape[0] != ctx_win.shape[0] or tgt_win.shape[2] != ctx_win.shape[2]:
            raise ValueError(
                f"Mismatched batch/channel dims between ctx_win {tuple(ctx_win.shape)} "
                f"and tgt_win {tuple(tgt_win.shape)}."
            )

    out_dtype = ctx_win.dtype
    ctx64 = ctx_win.to(torch.float64)
    mu64 = ctx64.mean(dim=1, keepdim=True)
    ctx_centered = (ctx64 - mu64).to(out_dtype)
    if tgt_win is None:
        return ctx_centered, None
    tgt_centered = (tgt_win.to(torch.float64) - mu64).to(out_dtype)
    return ctx_centered, tgt_centered


class GalileanLaminarJEPAModel(LaminarJEPAModel):
    """Shift-invariant 3-horizon Spherical JEPA with prefix/trailing target slicing.

    Subclasses :class:`LaminarJEPAModel` directly so ``compute_objective``,
    ``fit_resolvent_whitening``, and ``extract_raw_and_whitened_residuals`` are
    inherited verbatim with zero duplicated logic.
    """

    def __init__(
        self,
        context_encoder: nn.Module,
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        num_horizons: int = 3,
        target_mode: str = "prefix",
        untrained_identity: bool = False,
    ) -> None:
        if target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"Invalid target_mode={target_mode!r}; expected one of {VALID_TARGET_MODES}."
            )
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            num_horizons=num_horizons,
        )
        self.target_mode = target_mode
        self.untrained_identity = bool(untrained_identity)

    @torch.no_grad()
    def encode_target_prefixes(self, tgt_win: torch.Tensor) -> torch.Tensor:
        """Encode `M` target horizons via nested prefixes (`[:s]`) or zero-delay trailing slices (`[-s:]`)."""
        if self.target_mode == "prefix":
            return super().encode_target_prefixes(tgt_win)
        self.target_encoder.eval()
        lengths = self.prefix_lengths(tgt_win.shape[1], self.num_horizons)
        z_list = [self.target_encoder(tgt_win[:, -s_len:, :]).detach() for s_len in lengths]
        return torch.stack(z_list, dim=1)

    def predict_horizons(self, z_ctx: torch.Tensor) -> torch.Tensor:
        """Predict `M` horizons via the plain residual MLP, or broadcast `z_ctx` for identity knockout."""
        if self.untrained_identity:
            return z_ctx.unsqueeze(1).expand(-1, self.num_horizons, -1)
        return super().predict_horizons(z_ctx)

    def forward(
        self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ctx_c, tgt_c = galilean_prefix_center(ctx_win, tgt_win)
        return super().forward(ctx_c, tgt_c)


def build_galilean_ljepa(
    input_dim: int,
    device: torch.device,
    *,
    target_mode: str = "prefix",
    untrained_identity: bool = False,
    latent_dim: int = 32,
    predictor_hidden_dim: int = 64,
    num_horizons: int = 3,
) -> GalileanLaminarJEPAModel:
    """Construct a :class:`GalileanLaminarJEPAModel` with a canonical :class:`LaminarEncoder`."""
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim}.")
    encoder = LaminarEncoder(input_dim=input_dim, latent_dim=latent_dim)
    return GalileanLaminarJEPAModel(
        context_encoder=encoder,
        latent_dim=latent_dim,
        predictor_hidden_dim=predictor_hidden_dim,
        num_horizons=num_horizons,
        target_mode=target_mode,
        untrained_identity=untrained_identity,
    ).to(device)


__all__ = [
    "VALID_TARGET_MODES",
    "GalileanLaminarJEPAModel",
    "build_galilean_ljepa",
    "galilean_prefix_center",
]
