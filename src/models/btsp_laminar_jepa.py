"""BTSP-Inspired Architectural Modifications for Laminar-JEPA (Retraining Ablations).

Implements two structurally parsimonious, zero-extra-loss modifications on top of
`LaminarEncoder` and `LaminarJEPAModel`:
  1. Two-compartment dendritic multiplicative coincidence gate (`use_dendritic_gate`)
     modulating shallow-tap vs. deep-context fusion from `(z_deep, |z_tap|, z_deep * z_tap)`.
  2. Asymmetric multi-timescale causal exponential eligibility-trace bank (`use_asym_et`)
     with learnable horizon-matched decay constants over deep TCN features, conditioning
     predictor horizon embeddings on past context timescales.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel


class BTSPLaminarEncoder(LaminarEncoder):
    """LaminarEncoder extended with dendritic coincidence gating and/or causal ET bank."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 32,
        filters: int = 48,
        tcn_layers: int = 4,
        kernel_size: int = 5,
        dyadic_min_channels: int = 25,
        num_dyadic_shells: int = 4,
        proj_dim: Optional[int] = None,
        depthwise_dyadic: bool = True,
        use_dendritic_gate: bool = False,
        use_asym_et: bool = False,
        num_horizons: int = 3,
    ):
        super().__init__(
            input_dim=input_dim,
            latent_dim=latent_dim,
            filters=filters,
            tcn_layers=tcn_layers,
            kernel_size=kernel_size,
            dyadic_min_channels=dyadic_min_channels,
            num_dyadic_shells=num_dyadic_shells,
            proj_dim=proj_dim,
            depthwise_dyadic=depthwise_dyadic,
        )
        self.use_dendritic_gate = bool(use_dendritic_gate)
        self.use_asym_et = bool(use_asym_et)
        self.num_horizons = int(num_horizons)

        if self.use_dendritic_gate:
            self.register_parameter("tap_gate", None)
            self.dendritic_gate: Optional[nn.Linear] = nn.Linear(3 * latent_dim, latent_dim)
            nn.init.normal_(self.dendritic_gate.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.dendritic_gate.bias, 0.35)
        else:
            self.dendritic_gate = None

        if self.use_asym_et:
            if self.num_horizons == 3:
                taus = np.array([8.0, 32.0, 128.0], dtype=np.float64)
            else:
                taus = np.geomspace(8.0, 128.0, self.num_horizons)
            y = taus - 2.0
            init_raw = np.where(y > 20.0, y, np.log(np.expm1(np.maximum(y, 1e-6))))
            self.et_log_tau: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(init_raw, dtype=torch.float32)
            )
        else:
            self.et_log_tau = None

    def compute_et_weights(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return causal softmax eligibility weights `[M, T]` increasing toward `t = T - 1`."""
        if self.et_log_tau is None:
            raise RuntimeError("compute_et_weights requires `use_asym_et=True`.")
        age = torch.arange(seq_len - 1, -1, -1, device=device, dtype=dtype)
        taus = 2.0 + F.softplus(self.et_log_tau.to(device=device, dtype=dtype))
        return F.softmax(-age.unsqueeze(0) / taus.unsqueeze(1), dim=-1)

    def forward_with_et(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run single-pass encoder returning `(z_out, et_bank)` (`et_bank` is `[B, M, F]` or `None`)."""
        if inputs.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq_len, channels), got {tuple(inputs.shape)}.")

        x = inputs.transpose(1, 2)
        if self.channel_stem is not None and self.stem_gate is not None and x.shape[-1] >= self.stem_kernel:
            stem_out = F.gelu(self.channel_stem(F.pad(x, (self.stem_kernel - 1, 0))))
            stem_rms = torch.sqrt(torch.mean(stem_out.pow(2), dim=-1, keepdim=True) + 1.0)
            x = x + torch.tanh(self.stem_gate) * (stem_out / stem_rms)

        x = self.input_projection(x)
        if self.dyadic_block is not None:
            x = self.dyadic_block(x)
        t0 = x

        mid_idx = max(0, (len(self.blocks) - 1) // 3)
        t1 = x
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx == mid_idx:
                t1 = x
        t2 = x

        et_bank: Optional[torch.Tensor] = None
        if self.use_asym_et:
            et_w = self.compute_et_weights(t2.shape[-1], t2.device, t2.dtype)
            et_bank = torch.einsum("bft,mt->bmf", t2, et_w)
            mean_pool = et_bank.mean(dim=1)
        else:
            mean_pool = torch.mean(t2, dim=2)

        d = (self.latent_dim,)
        temporal_cat = torch.cat([t2[:, :, -1], torch.max(t2, dim=2).values, mean_pool], dim=1)
        deep_fused = torch.cat(
            [self.temporal_dense(temporal_cat), self.stat_dense(self._statistical_descriptors(t2))], dim=1
        )
        z_deep = F.layer_norm(self.bottleneck(deep_fused), d)

        tap_vec = torch.cat([self._tap_stats(t0), self._tap_stats(t1), self._tap_stats(t2)], dim=1)
        z_tap = F.layer_norm(self.tap_net(tap_vec), d)

        if self.dendritic_gate is not None:
            coinc = torch.cat([z_deep, z_tap.abs(), z_deep * z_tap], dim=-1)
            g = 0.5 * torch.sigmoid(self.dendritic_gate(coinc))
        else:
            g = 0.5 * torch.sigmoid(self.tap_gate)
        fused = (1.0 - g) * z_deep + g * z_tap

        if self.training:
            with torch.no_grad():
                c = fused.detach().mean(dim=0)
                if not bool(self.has_centroid.item()):
                    self.running_centroid.copy_(c)
                    self.has_centroid.fill_(True)
                else:
                    self.running_centroid.lerp_(c, 0.05)
            centered = fused - self.running_centroid.unsqueeze(0)
        elif bool(self.has_centroid.item()):
            centered = fused - self.running_centroid.unsqueeze(0)
        elif fused.shape[0] > 1:
            centered = fused - fused.mean(dim=0, keepdim=True)
        else:
            centered = fused
        return torch.nan_to_num(F.layer_norm(centered, d)), et_bank

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_with_et(inputs)[0]


class BTSPLaminarJEPAModel(LaminarJEPAModel):
    """LaminarJEPAModel with optional predictor-side horizon-matched ET conditioning."""

    def __init__(
        self,
        context_encoder: LaminarEncoder,
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        num_horizons: int = 3,
        use_asym_et: bool = False,
    ):
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            num_horizons=num_horizons,
        )
        self.use_asym_et = bool(use_asym_et)
        if self.use_asym_et:
            self.et_horizon_proj: Optional[nn.Linear] = nn.Linear(context_encoder.filters, latent_dim, bias=False)
            nn.init.normal_(self.et_horizon_proj.weight, mean=0.0, std=0.02)
            self.et_horizon_gate: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-1.1))
        else:
            self.et_horizon_proj = None
            self.et_horizon_gate = None

    def predict_horizons(
        self, z_ctx: torch.Tensor, et_bank: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Predict `M` target horizon summaries conditioned on optional `et_bank` `[B, M, F]`."""
        z_in = z_ctx.unsqueeze(1) + self.horizon_embeddings.unsqueeze(0)
        if self.use_asym_et and et_bank is not None and self.et_horizon_proj is not None and self.et_horizon_gate is not None:
            z_et = F.layer_norm(self.et_horizon_proj(et_bank), (self.latent_dim,))
            z_in = z_in + (0.5 * torch.sigmoid(self.et_horizon_gate)) * z_et
        return self.predictor(z_in)

    def forward(
        self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(self.context_encoder, BTSPLaminarEncoder):
            z_ctx, et_bank = self.context_encoder.forward_with_et(ctx_win)
        else:
            z_ctx = self.context_encoder(ctx_win)
            et_bank = None
        z_sub_pred = self.predict_horizons(z_ctx, et_bank=et_bank)
        z_pred = z_sub_pred[:, -1, :]

        z_tgt: Optional[torch.Tensor] = None
        z_sub_tgt: Optional[torch.Tensor] = None
        if tgt_win is not None:
            z_sub_tgt = self.encode_target_prefixes(tgt_win)
            z_tgt = z_sub_tgt[:, -1, :]
        return z_ctx, z_tgt, z_pred, z_sub_pred, z_sub_tgt


BTSP_ARCH_VARIANTS = ("LJEPA_Base", "BTSP_Dendritic", "BTSP_AsymET", "BTSP_Arch_Combined")


def build_btsp_laminar_model(
    input_dim: int,
    variant: str,
    latent_dim: int = 32,
    filters: int = 48,
    tcn_layers: int = 4,
    predictor_hidden_dim: int = 64,
    num_horizons: int = 3,
    device: Optional[torch.device] = None,
) -> LaminarJEPAModel:
    """Construct one of the 4 controlled BTSP architectural ablation variants."""
    if variant not in BTSP_ARCH_VARIANTS:
        raise ValueError(f"Unknown BTSP arch variant '{variant}'. Expected one of {BTSP_ARCH_VARIANTS}.")

    if variant == "LJEPA_Base":
        enc: LaminarEncoder = LaminarEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            filters=filters,
            tcn_layers=tcn_layers,
            proj_dim=predictor_hidden_dim,
        )
        model: LaminarJEPAModel = LaminarJEPAModel(
            enc,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            num_horizons=num_horizons,
        )
    else:
        use_dend = variant in ("BTSP_Dendritic", "BTSP_Arch_Combined")
        use_et = variant in ("BTSP_AsymET", "BTSP_Arch_Combined")
        enc = BTSPLaminarEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            filters=filters,
            tcn_layers=tcn_layers,
            proj_dim=predictor_hidden_dim,
            use_dendritic_gate=use_dend,
            use_asym_et=use_et,
            num_horizons=num_horizons,
        )
        model = BTSPLaminarJEPAModel(
            enc,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            num_horizons=num_horizons,
            use_asym_et=use_et,
        )
    return model.to(device) if device is not None else model


__all__ = [
    "BTSP_ARCH_VARIANTS",
    "BTSPLaminarEncoder",
    "BTSPLaminarJEPAModel",
    "build_btsp_laminar_model",
]
