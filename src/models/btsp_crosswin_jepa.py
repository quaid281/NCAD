"""Cross-Window Behavioral-Timescale Synaptic Plasticity JEPA (BTSP_CrossWin).

Extends Laminar-JEPA with causal cross-window eligibility traces across adaptive
multi-hundred-step lags while preserving strict block isolation, the two-term
spherical JEPA objective, and the exact LaminarEncoder / LaminarLatentPredictor
backbone (+64 horizon-embedding parameters, +0.08% over LJEPA_Base).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from src.models._jepa_utils import resolvent_precision, symmetric_sqrt_precision, whiten_residuals
from src.models.jepa.alien_jepas import _whitening_defect_loss
from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel

_TRACE_W0: float = 1.0 / (1.0 + math.exp(-1.0))  # softmax([0, -1])[0] ~= 0.73105858
_TRACE_W1: float = 1.0 - _TRACE_W0                 # softmax([0, -1])[1] ~= 0.26894142
_CROSSWIN_WEIGHTS: Tuple[float, ...] = (0.15, 0.15, 0.30, 0.20, 0.20)


def compute_adaptive_crosswin_lags(
    n_fit_windows: int,
    tr_step: int = 16,
    max_lag: int = 1024,
) -> Tuple[int, int, int]:
    """Compute fit-only causal dyadic lags `(L0, L1, L2)` in raw timesteps.

    All lags are exact multiples of `tr_step` (default 16) so stride-`tr_step`
    training window indexing matches inference causal scanning at `step=1`.
    """
    span_fit = max(0, (int(n_fit_windows) - 1) * int(tr_step))
    l2_raw = min(int(max_lag), int(0.25 * span_fit))
    l2 = max(64, (l2_raw // tr_step) * tr_step)
    l1 = max(32, ((l2 // 2) // tr_step) * tr_step)
    l0 = max(16, ((l2 // 4) // tr_step) * tr_step)
    return int(l0), int(l1), int(l2)


def compute_behavioral_traces(
    z_ctx_seq: torch.Tensor,
    lags: Tuple[int, int, int],
    window_step: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute causal 2-tap geometric BTSP eligibility traces `(e_med, e_slow)` over `[N, D]`."""
    n_win, dim = z_ctx_seq.shape
    s0, s1, s2 = (max(1, int(lag) // int(window_step)) for lag in lags)
    idx = torch.arange(n_win, device=z_ctx_seq.device)
    z_l0 = z_ctx_seq[torch.clamp(idx - s0, min=0)]
    z_l1 = z_ctx_seq[torch.clamp(idx - s1, min=0)]
    z_l2 = z_ctx_seq[torch.clamp(idx - s2, min=0)]
    d_shape = (dim,)
    e_med = F.layer_norm(_TRACE_W0 * z_l0 + _TRACE_W1 * z_l1, d_shape)
    e_slow = F.layer_norm(_TRACE_W0 * z_l1 + _TRACE_W1 * z_l2, d_shape)
    return e_med, e_slow


def _encode_short_targets(
    target_encoder: nn.Module,
    tgt_win: torch.Tensor,
    num_short_horizons: int = 3,
    num_cw_horizons: int = 2,
) -> torch.Tensor:
    """Encode `3` short dyadic target prefixes and repeat full horizon `S` for cross-window heads."""
    target_encoder.eval()
    lengths = LaminarJEPAModel.prefix_lengths(tgt_win.shape[1], num_short_horizons)
    z_short = torch.stack([target_encoder(tgt_win[:, :s_len, :]).detach() for s_len in lengths], dim=1)
    if num_cw_horizons <= 0:
        return z_short
    z_full = z_short[:, -1:, :].expand(-1, num_cw_horizons, -1)
    return torch.cat([z_short, z_full], dim=1)


def _predict_all_5_horizons(
    predictor: nn.Module,
    horizon_embeddings: torch.Tensor,
    z_ctx: torch.Tensor,
    e_med: torch.Tensor,
    e_slow: torch.Tensor,
    map_cw_to_last_short: bool = False,
) -> torch.Tensor:
    """Predict `[B, 5, D]` target summaries in one parallel predictor pass."""
    tokens = torch.stack([z_ctx, z_ctx, z_ctx, e_med, e_slow], dim=1)
    if map_cw_to_last_short:
        emb = torch.cat([horizon_embeddings[:3], horizon_embeddings[2:3], horizon_embeddings[2:3]], dim=0)
    else:
        emb = horizon_embeddings
    return predictor(tokens + emb.unsqueeze(0))


@torch.no_grad()
def _encode_context_batched(
    encoder: nn.Module,
    windows: np.ndarray,
    context_len: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode `windows[:, :context_len]` into `[N, D]` on `device`."""
    encoder.eval()
    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size, :context_len])).float().to(device)
            chunks.append(encoder(b).detach())
    return torch.cat(chunks, dim=0)


class CrossWindowBTSPJEPAModel(LaminarJEPAModel):
    """Laminar-JEPA extended with 2 causal cross-window BTSP eligibility-trace horizons."""

    def __init__(
        self,
        context_encoder: LaminarEncoder,
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        lags: Tuple[int, int, int] = (256, 512, 1024),
        num_short_horizons: int = 3,
        num_cw_horizons: int = 2,
    ):
        total_horizons = int(num_short_horizons) + int(num_cw_horizons)
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            num_horizons=total_horizons,
        )
        self.num_short_horizons = int(num_short_horizons)
        self.num_cw_horizons = int(num_cw_horizons)
        self.lags = tuple(int(lag) for lag in lags)
        if self.num_short_horizons != 3 or self.num_cw_horizons != 2:
            raise ValueError("CrossWindowBTSPJEPAModel expects 3 short and 2 cross-window horizons.")

    @staticmethod
    def _horizon_weights() -> Tuple[float, ...]:
        return _CROSSWIN_WEIGHTS

    def predict_all_horizons(
        self, z_ctx: torch.Tensor, e_med: torch.Tensor, e_slow: torch.Tensor
    ) -> torch.Tensor:
        """Predict `[B, 5, D]` short + cross-window horizons in one parallel pass."""
        return _predict_all_5_horizons(
            self.predictor, self.horizon_embeddings, z_ctx, e_med, e_slow, map_cw_to_last_short=False
        )

    @torch.no_grad()
    def encode_target_all_horizons(self, tgt_win: torch.Tensor) -> torch.Tensor:
        """Encode 3 dyadic short prefixes and reuse full horizon `S` for cross-window targets."""
        return _encode_short_targets(
            self.target_encoder, tgt_win, self.num_short_horizons, self.num_cw_horizons
        )

    def _compute_5h_loss(self, z_sub_pred: torch.Tensor, z_sub_tgt: torch.Tensor) -> torch.Tensor:
        weights = self._horizon_weights()
        return sum(
            w_m * (F.mse_loss(z_sub_pred[:, m, :], z_sub_tgt[:, m, :]) + _whitening_defect_loss(z_sub_pred[:, m, :], gamma=0.75))
            for m, w_m in enumerate(weights)
        )

    def compute_crosswin_objective(
        self,
        ctx_now: torch.Tensor,
        tgt_now: torch.Tensor,
        ctx_l0: torch.Tensor,
        ctx_l1: torch.Tensor,
        ctx_l2: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict[str, float]]:
        """Compute two-term spherical JEPA loss across fused `(now, L0, L1, L2)` contexts."""
        bsz = ctx_now.shape[0]
        ctx_fused = torch.cat([ctx_now, ctx_l0, ctx_l1, ctx_l2], dim=0)
        z_all = self.context_encoder(ctx_fused)
        z_ctx, z_l0, z_l1, z_l2 = torch.split(z_all, bsz, dim=0)

        d_shape = (self.latent_dim,)
        e_med = F.layer_norm(_TRACE_W0 * z_l0 + _TRACE_W1 * z_l1, d_shape)
        e_slow = F.layer_norm(_TRACE_W0 * z_l1 + _TRACE_W1 * z_l2, d_shape)

        z_sub_pred = self.predict_all_horizons(z_ctx, e_med, e_slow)
        z_sub_tgt = self.encode_target_all_horizons(tgt_now)
        loss = self._compute_5h_loss(z_sub_pred, z_sub_tgt)
        return loss, {"loss": float(loss.detach().item())}

    def forward(
        self, ctx_win: torch.Tensor, tgt_win: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-window compatibility forward using `z_ctx` as fallback behavioral trace."""
        z_ctx = self.context_encoder(ctx_win)
        z_sub_pred = self.predict_all_horizons(z_ctx, z_ctx, z_ctx)
        z_pred = z_sub_pred[:, self.num_short_horizons - 1, :]
        z_tgt: Optional[torch.Tensor] = None
        z_sub_tgt: Optional[torch.Tensor] = None
        if tgt_win is not None:
            z_sub_tgt = self.encode_target_all_horizons(tgt_win)
            z_tgt = z_sub_tgt[:, self.num_short_horizons - 1, :]
        return z_ctx, z_tgt, z_pred, z_sub_pred, z_sub_tgt

    def compute_objective(self, ctx: torch.Tensor, tgt: torch.Tensor, config=None, **kwargs):
        _, _, _, z_sub_pred, z_sub_tgt = self.forward(ctx, tgt)
        assert z_sub_tgt is not None
        loss = self._compute_5h_loss(z_sub_pred, z_sub_tgt)
        return loss, {"loss": float(loss.detach().item())}

    @torch.no_grad()
    def fit_resolvent_whitening(
        self,
        train_windows: np.ndarray,
        context_len: int = 256,
        batch_size: int = 1024,
        window_step: int = 16,
    ) -> None:
        """Fit training-only `(5*D) x (5*D)` (`160 x 160`) resolvent precision from causal traces."""
        self.eval()
        device = next(self.parameters()).device
        dim_flat = self.num_horizons * self.latent_dim
        z_ctx_all = _encode_context_batched(
            self.context_encoder, train_windows, context_len, max(batch_size, 512), device
        )
        e_med_all, e_slow_all = compute_behavioral_traces(z_ctx_all, self.lags, window_step=window_step)

        residual_sum = torch.zeros(dim_flat, device=device, dtype=torch.float32)
        outer_sum = torch.zeros((dim_flat, dim_flat), device=device, dtype=torch.float32)
        total_count = 0

        with torch.inference_mode():
            for i in range(0, len(train_windows), batch_size):
                tgt_b = torch.from_numpy(
                    np.ascontiguousarray(train_windows[i : i + batch_size, context_len:])
                ).float().to(device)
                z_sub_pred = self.predict_all_horizons(
                    z_ctx_all[i : i + batch_size], e_med_all[i : i + batch_size], e_slow_all[i : i + batch_size]
                )
                z_sub_tgt = self.encode_target_all_horizons(tgt_b)
                res = (z_sub_tgt - z_sub_pred).reshape(-1, dim_flat).to(torch.float32)
                residual_sum += res.sum(dim=0)
                outer_sum += res.T @ res
                total_count += res.shape[0]

        mean_res = residual_sum / max(total_count, 1)
        cov = (outer_sum - total_count * torch.outer(mean_res, mean_res)) / max(total_count - 1, 1)
        self.residual_mean.copy_(mean_res)
        self.precision_matrix.copy_(resolvent_precision(cov, u=1e-3))
        self.precision_fitted.copy_(torch.tensor(True, dtype=torch.bool))

    @torch.no_grad()
    def extract_raw_and_whitened_residuals(
        self,
        windows: np.ndarray,
        context_len: int = 256,
        batch_size: int = 2048,
        window_step: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract `(N_win, 5, D)` raw and whitened residuals causally on one isolated block."""
        self.eval()
        device = next(self.parameters()).device
        m_cnt, dim = self.num_horizons, self.latent_dim
        z_ctx_all = _encode_context_batched(self.context_encoder, windows, context_len, batch_size, device)
        e_med_all, e_slow_all = compute_behavioral_traces(z_ctx_all, self.lags, window_step=window_step)

        fitted = bool(self.precision_fitted.item())
        omega_sqrt = self.get_precision_sqrt(torch.float32) if fitted else None
        raw_chunks: list[np.ndarray] = []
        white_chunks: list[np.ndarray] = []

        with torch.inference_mode():
            for i in range(0, len(windows), batch_size):
                tgt_b = torch.from_numpy(
                    np.ascontiguousarray(windows[i : i + batch_size, context_len:])
                ).float().to(device)
                z_sub_pred = self.predict_all_horizons(
                    z_ctx_all[i : i + batch_size], e_med_all[i : i + batch_size], e_slow_all[i : i + batch_size]
                )
                z_sub_tgt = self.encode_target_all_horizons(tgt_b)
                raw = z_sub_tgt - z_sub_pred
                if omega_sqrt is not None:
                    flat = raw.reshape(len(tgt_b), m_cnt * dim) - self.residual_mean
                    white = whiten_residuals(flat, self.precision_matrix, precision_sqrt=omega_sqrt).reshape(
                        len(tgt_b), m_cnt, dim
                    )
                else:
                    white = raw
                raw_chunks.append(raw.detach().cpu().numpy().astype(np.float32))
                white_chunks.append(white.detach().cpu().numpy().astype(np.float32))

        return np.concatenate(raw_chunks, axis=0), np.concatenate(white_chunks, axis=0)


def build_crosswin_btsp_model(
    input_dim: int,
    lags: Tuple[int, int, int] = (256, 512, 1024),
    latent_dim: int = 32,
    filters: int = 48,
    tcn_layers: int = 4,
    predictor_hidden_dim: int = 64,
    device: Optional[torch.device] = None,
) -> CrossWindowBTSPJEPAModel:
    """Build a CrossWindowBTSPJEPAModel matching LJEPA_Base capacity plus cross-window traces."""
    enc = LaminarEncoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        filters=filters,
        tcn_layers=tcn_layers,
        proj_dim=predictor_hidden_dim,
    )
    model = CrossWindowBTSPJEPAModel(
        enc,
        latent_dim=latent_dim,
        predictor_hidden_dim=predictor_hidden_dim,
        lags=lags,
    )
    return model.to(device) if device is not None else model


@torch.no_grad()
def _crosswin_val_metric(
    model: CrossWindowBTSPJEPAModel,
    sel_gpu: torch.Tensor,
    sel_idx: torch.Tensor,
    context_len: int,
    sel_step: int,
) -> float:
    """Compute disjoint `X_sel` early-stopping metric (`val_cos_err + 0.25 * val_loss`)."""
    model.eval()
    weights = model._horizon_weights()
    with torch.inference_mode():
        z_chunks = [
            model.context_encoder(sel_gpu[i : i + 512, :context_len]).detach()
            for i in range(0, len(sel_gpu), 512)
        ]
        z_all = torch.cat(z_chunks, dim=0)
        e_med_all, e_slow_all = compute_behavioral_traces(z_all, model.lags, window_step=sel_step)

        z_sel = z_all[sel_idx]
        e_med = e_med_all[sel_idx]
        e_slow = e_slow_all[sel_idx]
        tgt_sel = sel_gpu[sel_idx, context_len:]

        tot_loss, tot_cos, tot_n = 0.0, 0.0, 0
        for i in range(0, len(z_sel), 512):
            zp = model.predict_all_horizons(z_sel[i : i + 512], e_med[i : i + 512], e_slow[i : i + 512])
            zt = model.encode_target_all_horizons(tgt_sel[i : i + 512])
            loss = model._compute_5h_loss(zp, zt)
            cos_err = sum(
                w_m * (1.0 - F.cosine_similarity(zp[:, m, :], zt[:, m, :], dim=-1).mean())
                for m, w_m in enumerate(weights)
            )
            n = len(zp)
            tot_loss += float(loss.item()) * n
            tot_cos += float(cos_err.item()) * n
            tot_n += n
    denom = max(tot_n, 1)
    return (tot_cos / denom) + 0.25 * (tot_loss / denom)


def train_crosswin_jepa(
    model: CrossWindowBTSPJEPAModel,
    tr_w: np.ndarray,
    sel_w_contig: np.ndarray,
    sel_indices: Sequence[int] | np.ndarray,
    device: torch.device,
    epochs: int = 12,
    patience: int = 4,
    tr_step: int = 16,
    sel_step: int = 1,
    context_len: int = 256,
) -> None:
    """Train CrossWindowBTSPJEPAModel with exact hyperparameter & early-stopping parity."""
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_w)).float().to(device)
    sel_gpu = torch.from_numpy(np.ascontiguousarray(sel_w_contig)).float().to(device)
    sel_idx = torch.as_tensor(np.asarray(sel_indices, dtype=np.int64), device=device)

    s0, s1, s2 = (max(1, int(lag) // int(tr_step)) for lag in model.lags)
    bs = 64 if len(tr_gpu) >= 256 else 16

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np.random.permutation(len(tr_gpu))).to(device)
        for i in range(0, len(perm), bs):
            idx_b = perm[i : i + bs]
            ctx_now = tr_gpu[idx_b, :context_len]
            tgt_now = tr_gpu[idx_b, context_len:]
            ctx_l0 = tr_gpu[torch.clamp(idx_b - s0, min=0), :context_len]
            ctx_l1 = tr_gpu[torch.clamp(idx_b - s1, min=0), :context_len]
            ctx_l2 = tr_gpu[torch.clamp(idx_b - s2, min=0), :context_len]
            loss, _ = model.compute_crosswin_objective(ctx_now, tgt_now, ctx_l0, ctx_l1, ctx_l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            model.update_target_encoder(None)
        sched.step()

        sel_metric = _crosswin_val_metric(model, sel_gpu, sel_idx, context_len, sel_step)
        if ep == 1 or sel_metric < best_score - 1e-4:
            best_score = sel_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and ep >= 6 and no_improve >= patience:
            break

    model.load_state_dict(best_state)


@torch.no_grad()
def extract_frozen_crosswin_residuals(
    base_model: LaminarJEPAModel,
    tr_w: np.ndarray,
    blocks: Dict[str, Tuple[np.ndarray, int]],
    lags: Tuple[int, int, int],
    context_len: int = 256,
    batch_size: int = 2048,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Zero-retraining control: extract causal `(N, 5, D)` residuals from frozen `LJEPA_Base`."""
    base_model.eval()
    device = next(base_model.parameters()).device
    m_cnt = 5
    dim = int(base_model.latent_dim)
    dim_flat = m_cnt * dim

    def _raw_for_block(wins: np.ndarray, step: int) -> torch.Tensor:
        z_ctx = _encode_context_batched(base_model.context_encoder, wins, context_len, batch_size, device)
        e_med, e_slow = compute_behavioral_traces(z_ctx, lags, window_step=step)
        raw_parts: list[torch.Tensor] = []
        with torch.inference_mode():
            for i in range(0, len(wins), batch_size):
                tgt_b = torch.from_numpy(
                    np.ascontiguousarray(wins[i : i + batch_size, context_len:])
                ).float().to(device)
                zp = _predict_all_5_horizons(
                    base_model.predictor,
                    base_model.horizon_embeddings,
                    z_ctx[i : i + batch_size],
                    e_med[i : i + batch_size],
                    e_slow[i : i + batch_size],
                    map_cw_to_last_short=True,
                )
                zt = _encode_short_targets(base_model.target_encoder, tgt_b, num_short_horizons=3, num_cw_horizons=2)
                raw_parts.append((zt - zp).detach())
        return torch.cat(raw_parts, dim=0)

    tr_raw_flat = _raw_for_block(tr_w, step=16).reshape(-1, dim_flat).to(torch.float32)
    mean_res = tr_raw_flat.mean(dim=0)
    xc = tr_raw_flat - mean_res.unsqueeze(0)
    cov = (xc.T @ xc) / max(len(tr_raw_flat) - 1, 1)
    prec = resolvent_precision(cov, u=1e-3)
    omega_sqrt = symmetric_sqrt_precision(prec)

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, (blk_w, blk_step) in blocks.items():
        raw = _raw_for_block(blk_w, step=blk_step)
        flat = raw.reshape(len(blk_w), dim_flat) - mean_res.unsqueeze(0)
        white = whiten_residuals(flat, prec, precision_sqrt=omega_sqrt).reshape(len(blk_w), m_cnt, dim)
        out[name] = (
            raw.detach().cpu().numpy().astype(np.float32),
            white.detach().cpu().numpy().astype(np.float32),
        )
    return out


__all__ = [
    "CrossWindowBTSPJEPAModel",
    "build_crosswin_btsp_model",
    "compute_adaptive_crosswin_lags",
    "compute_behavioral_traces",
    "extract_frozen_crosswin_residuals",
    "train_crosswin_jepa",
]
