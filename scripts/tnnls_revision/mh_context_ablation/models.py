"""Multi-Horizon (Multi-Scale Trailing) Context Encoder variants for Laminar-JEPA-Lite.

Standalone experimental models for the TNNLS ablation (zero edits to `src/`):
  - Base_SingleCtx        : Unmodified LaminarJEPALiteModel (1 x 256-step context summary)
  - MHCtx_SinglePass_Match: Causal TCN run once on 256 steps; pooled on trailing {64, 128, 256}
  - MHCtx_MultiPass_Match : Encoder run independently on trailing {64, 128, 256} raw slices
  - MHCtx_DualAnchor_Gate : Single-pass {64, 128, 256} blended via gated residual onto 256-step anchor
  - MHCtx_HorizonAttn     : Single-pass {32, 64, 128, 256} softly queried per target horizon
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder

ALL_ARMS = (
    "Base_SingleCtx",
    "MHCtx_SinglePass_Match",
    "MHCtx_MultiPass_Match",
    "MHCtx_DualAnchor_Gate",
    "MHCtx_HorizonAttn",
)


def _extract_backbone_features(
    enc: LaminarLiteEncoder, inputs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror `LaminarLiteEncoder` stem, projection, optional dyadic block, and TCN taps `(t0, t1, t2)`."""
    if inputs.ndim != 3:
        raise ValueError(f"Expected 3D input (batch, seq_len, channels), got {tuple(inputs.shape)}.")
    x = inputs.transpose(1, 2)
    if enc.channel_stem is not None and enc.stem_gate is not None and x.shape[-1] >= enc.stem_kernel:
        stem_out = F.gelu(enc.channel_stem(F.pad(x, (enc.stem_kernel - 1, 0))))
        stem_rms = torch.sqrt(torch.mean(stem_out.pow(2), dim=-1, keepdim=True) + 1.0)
        x = x + torch.tanh(enc.stem_gate) * (stem_out / stem_rms)

    x = enc.input_projection(x)
    if enc.dyadic_block is not None:
        x = enc.dyadic_block(x)
    t0 = x

    mid_idx = max(0, (len(enc.blocks) - 1) // 3)
    t1 = x
    for idx, block in enumerate(enc.blocks):
        x = block(x)
        if idx == mid_idx:
            t1 = x
    return t0, t1, x


def _pool_uncentered(
    enc: LaminarLiteEncoder, t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor
) -> torch.Tensor:
    """Mirror `LaminarLiteEncoder` deep + multi-depth tap pooling prior to centroid subtraction."""
    d = (enc.latent_dim,)
    temporal_cat = torch.cat([t2[:, :, -1], torch.max(t2, dim=2).values, torch.mean(t2, dim=2)], dim=1)
    deep_fused = torch.cat(
        [enc.temporal_dense(temporal_cat), enc.stat_dense(enc._statistical_descriptors(t2))], dim=1
    )
    z_deep = F.layer_norm(enc.bottleneck(deep_fused), d)

    tap_vec = torch.cat([enc._tap_stats(t0), enc._tap_stats(t1), enc._tap_stats(t2)], dim=1)
    z_tap = F.layer_norm(enc.tap_net(tap_vec), d)

    g = 0.5 * torch.sigmoid(enc.tap_gate)
    return (1.0 - g) * z_deep + g * z_tap


class MultiHorizonContextLiteModel(LaminarJEPALiteModel):
    """Spherical 3-horizon JEPA with multi-scale trailing context encoding & parsimonious objective."""

    def __init__(
        self,
        context_encoder: LaminarLiteEncoder,
        mode: str = "single_pass_match",
        context_scales: tuple[int, ...] = (64, 128, 256),
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        num_horizons: int = 3,
    ):
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            num_horizons=num_horizons,
        )
        valid_modes = ("single_pass_match", "multi_pass_match", "dual_anchor_gate", "horizon_attn")
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {valid_modes}.")
        if mode != "horizon_attn" and len(context_scales) != num_horizons:
            raise ValueError(f"Mode {mode!r} requires len(context_scales)=={num_horizons}, got {context_scales}.")

        self.mode = mode
        self.context_scales = tuple(int(s) for s in context_scales)
        # Keep per-scale centroids on the model so context_encoder <-> target_encoder buffers stay exact.
        self.register_buffer("ctx_scale_centroids", torch.zeros(len(self.context_scales), latent_dim))
        self.register_buffer("has_ctx_scale_centroids", torch.tensor(False, dtype=torch.bool))

        if mode == "dual_anchor_gate":
            self.scale_gates: Optional[nn.Parameter] = nn.Parameter(torch.zeros(max(1, num_horizons - 1)))
        else:
            self.scale_gates = None

        if mode == "horizon_attn":
            self.horizon_queries: Optional[nn.Parameter] = nn.Parameter(0.02 * torch.randn(num_horizons, latent_dim))
        else:
            self.horizon_queries = None

    def encode_context_scales(self, ctx_win: torch.Tensor) -> torch.Tensor:
        """Encode `ctx_win` (`[B, C, K]`) into normalized trailing scale summaries `[B, S_cnt, D]`."""
        enc: LaminarLiteEncoder = self.context_encoder  # type: ignore[assignment]
        t_len = ctx_win.shape[1]
        fused_list: list[torch.Tensor] = []

        if self.mode == "multi_pass_match":
            for c_len in self.context_scales:
                s = min(c_len, t_len)
                t0, t1, t2 = _extract_backbone_features(enc, ctx_win[:, -s:, :])
                fused_list.append(_pool_uncentered(enc, t0, t1, t2))
        else:
            t0_full, t1_full, t2_full = _extract_backbone_features(enc, ctx_win)
            for c_len in self.context_scales:
                s = min(c_len, t_len)
                fused_list.append(_pool_uncentered(enc, t0_full[:, :, -s:], t1_full[:, :, -s:], t2_full[:, :, -s:]))

        fused_all = torch.stack(fused_list, dim=1)
        if self.training:
            with torch.no_grad():
                c_scales = fused_all.detach().mean(dim=0)
                if not bool(self.has_ctx_scale_centroids.item()):
                    self.ctx_scale_centroids.copy_(c_scales)
                    self.has_ctx_scale_centroids.fill_(True)
                else:
                    self.ctx_scale_centroids.lerp_(c_scales, 0.05)

                # Update base encoder centroid ONCE from the full-window (-1) scale for EMA target parity.
                c_full = c_scales[-1]
                if not bool(enc.has_centroid.item()):
                    enc.running_centroid.copy_(c_full)
                    enc.has_centroid.fill_(True)
                else:
                    enc.running_centroid.lerp_(c_full, 0.05)
            centered = fused_all - self.ctx_scale_centroids.unsqueeze(0)
        elif bool(self.has_ctx_scale_centroids.item()):
            centered = fused_all - self.ctx_scale_centroids.unsqueeze(0)
        elif fused_all.shape[0] > 1:
            centered = fused_all - fused_all.mean(dim=0, keepdim=True)
        else:
            centered = fused_all

        return torch.nan_to_num(F.layer_norm(centered, (self.latent_dim,)))

    def compute_attention_weights(self, z_scales: torch.Tensor) -> torch.Tensor:
        """Compute `[B, M, S_cnt]` softmax horizon-to-context-scale weights for `horizon_attn`."""
        assert self.horizon_queries is not None
        logits = torch.einsum("md,bsd->bms", self.horizon_queries, z_scales) / math.sqrt(float(self.latent_dim))
        return F.softmax(logits, dim=-1)

    def predict_from_scales(self, z_scales: torch.Tensor) -> torch.Tensor:
        """Map `[B, S_cnt, D]` context scales into `[B, M, D]` predicted future horizon embeddings."""
        if self.mode in ("single_pass_match", "multi_pass_match"):
            z_in = z_scales
        elif self.mode == "dual_anchor_gate":
            assert self.scale_gates is not None
            gammas = 0.5 * torch.sigmoid(self.scale_gates)
            z_long = z_scales[:, -1, :]
            blended = [
                (1.0 - gammas[m]) * z_long + gammas[m] * z_scales[:, m, :]
                for m in range(self.num_horizons - 1)
            ] + [z_long]
            z_in = torch.stack(blended, dim=1)
        else:
            weights = self.compute_attention_weights(z_scales)
            z_in = torch.einsum("bms,bsd->bmd", weights, z_scales)

        return self.predictor(z_in + self.horizon_embeddings.unsqueeze(0))

    def forward(
        self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        z_scales = self.encode_context_scales(ctx_win)
        z_ctx = z_scales[:, -1, :]
        z_sub_pred = self.predict_from_scales(z_scales)
        z_pred = z_sub_pred[:, -1, :]

        z_tgt: Optional[torch.Tensor] = None
        z_sub_tgt: Optional[torch.Tensor] = None
        if tgt_win is not None:
            z_sub_tgt = self.encode_target_prefixes(tgt_win)
            z_tgt = z_sub_tgt[:, -1, :]
        return z_ctx, z_tgt, z_pred, z_sub_pred, z_sub_tgt


def build_mh_ctx_arm(arm: str, input_dim: int, device: torch.device) -> LaminarJEPALiteModel:
    """Instantiate one of the 5 context-encoder ablation arms on `device`."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_ARMS}.")
    enc = LaminarLiteEncoder(input_dim=input_dim, latent_dim=32)
    common = {"latent_dim": 32, "predictor_hidden_dim": 64, "ema_decay": 0.996, "num_horizons": 3}
    if arm == "Base_SingleCtx":
        return LaminarJEPALiteModel(enc, **common).to(device)
    mode_map = {
        "MHCtx_SinglePass_Match": ("single_pass_match", (64, 128, 256)),
        "MHCtx_MultiPass_Match": ("multi_pass_match", (64, 128, 256)),
        "MHCtx_DualAnchor_Gate": ("dual_anchor_gate", (64, 128, 256)),
        "MHCtx_HorizonAttn": ("horizon_attn", (32, 64, 128, 256)),
    }
    mode, scales = mode_map[arm]
    return MultiHorizonContextLiteModel(enc, mode=mode, context_scales=scales, **common).to(device)


@torch.no_grad()
def inspect_context_telemetry(
    model: LaminarJEPALiteModel, windows: np.ndarray, context_len: int = 256, batch_size: int = 512
) -> dict[str, float]:
    """Return learned gate values or mean cross-scale attention weights for telemetry logging."""
    out: dict[str, float] = {}
    if not isinstance(model, MultiHorizonContextLiteModel) or len(windows) == 0:
        return out
    model.eval()
    if model.mode == "dual_anchor_gate" and model.scale_gates is not None:
        gammas = (0.5 * torch.sigmoid(model.scale_gates)).detach().cpu().numpy()
        for m, g_val in enumerate(gammas):
            out[f"gate_{m}"] = float(g_val)
        return out
    if model.mode == "horizon_attn" and model.horizon_queries is not None:
        dev = next(model.parameters()).device
        w_sum = torch.zeros(model.num_horizons, len(model.context_scales), dtype=torch.float64)
        n_tot = 0
        with torch.inference_mode():
            for i in range(0, len(windows), batch_size):
                b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size, :context_len, :])).float().to(dev)
                w_b = model.compute_attention_weights(model.encode_context_scales(b))
                w_sum += w_b.double().sum(dim=0).cpu()
                n_tot += len(b)
        if n_tot > 0:
            w_mean = (w_sum / float(n_tot)).numpy()
            for m in range(model.num_horizons):
                for s_idx, s_len in enumerate(model.context_scales):
                    out[f"attn_m{m}_s{s_len}"] = float(w_mean[m, s_idx])
    return out


__all__ = [
    "ALL_ARMS",
    "MultiHorizonContextLiteModel",
    "build_mh_ctx_arm",
    "inspect_context_telemetry",
]
