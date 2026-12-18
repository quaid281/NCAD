"""Dual-Timescale Cross-Window BTSP-JEPA preserving unnormalized level cues.

Extends `CrossWindowBTSPJEPAModel` with:
  1. Fit/reference-only exponential stationarity gating (`compute_stationarity_gate`)
     suppressing runaway drift channels without peeking at `X_cal`, `X_hold`, or `X_test`.
  2. Adaptive cross-window level eligibility (`compute_level_lags_and_eligibility`) ensuring
     `L >= context_len` and sufficient post-warmup nominal block span.
  3. Unnormalized cross-window level-increment heads (`level_heads`) outside `LayerNorm`
     plus a shared per-lag resolvent whitening & disjoint `X_q` predictability gate (`R2_q`),
     alongside a closed-form ridge control (`extract_linear_crosswin_level_residuals`).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from src.models.btsp_crosswin_jepa import (
    _TRACE_W0,
    _TRACE_W1,
    CrossWindowBTSPJEPAModel,
    _encode_context_batched,
    compute_behavioral_traces,
)
from src.models.laminar_jepa import LaminarEncoder

_LVL_LOSS_WEIGHT: float = 0.25


def compute_stationarity_gate(
    tr_mu: np.ndarray,
    sel_mu: np.ndarray,
    q_mu: np.ndarray,
) -> np.ndarray:
    """Compute nominal stationarity gate strictly from `(X_fit, X_sel, X_q)` window means."""
    q_drift = np.maximum(np.abs(sel_mu.mean(axis=0)), np.abs(q_mu.mean(axis=0)))
    g = np.exp(-4.0 * np.maximum(0.0, q_drift - 1.0) ** 2)
    tr_sd = tr_mu.std(axis=0)
    return (g * (tr_sd > 0.05).astype(np.float64)).astype(np.float32)


def compute_level_lags_and_eligibility(
    n_fit_windows: int,
    min_blk_len: int,
    context_len: int = 256,
    tr_step: int = 16,
) -> Optional[Tuple[int, int]]:
    """Return eligible cross-window level lags `>= context_len`, or `None` if stream is too short."""
    span_fit = max(0, (int(n_fit_windows) - 1) * int(tr_step))
    min_len = int(min_blk_len)
    if min_len >= 1536 and span_fit >= 4096 and context_len <= 256:
        return (512, 1024)
    if min_len >= 768 and span_fit >= 2048 and context_len <= 256:
        return (256, 512)
    return None


def _fit_per_lag_whitening_and_r2(
    raw_by_lag: Dict[str, list[np.ndarray]],
    valid_by_lag: Dict[str, list[np.ndarray]],
    q_mu_g: np.ndarray,
    level_lags: Tuple[int, int],
    q_step: int = 1,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], float, float]:
    """Fit per-lag `(K x K)` resolvent whitening strictly on valid `X_fit` and score `R2_q` on `X_q`."""
    blk_names = list(raw_by_lag.keys())
    wht_by_lag: Dict[str, list[np.ndarray]] = {name: [] for name in blk_names}
    r2_list: list[float] = []

    for j, lag in enumerate(level_lags):
        tr_raw = raw_by_lag["tr"][j].astype(np.float64)
        tr_v = valid_by_lag["tr"][j]
        tr_valid = tr_raw[tr_v] if np.any(tr_v) else tr_raw
        mu_r = tr_valid.mean(axis=0)
        xc = tr_valid - mu_r
        cov = (xc.T @ xc) / max(len(xc) - 1, 1)
        ev, evec = np.linalg.eigh(cov)
        ev = np.maximum(ev, 0.0)
        u_reg = max(2e-2, 0.05 * float(np.median(ev) + 1e-4))
        w_sqrt = evec @ np.diag(np.sqrt(ev) / (ev + u_reg)) @ evec.T

        for name in blk_names:
            raw_j = raw_by_lag[name][j].astype(np.float64)
            v_j = valid_by_lag[name][j]
            wht_j = ((raw_j - mu_r[None, :]) @ w_sqrt) * v_j[:, None]
            wht_by_lag[name].append(wht_j.astype(np.float32))
            if name == "q":
                if np.sum(v_j) > 8:
                    mse_q = float(np.mean(raw_j[v_j] ** 2))
                    idx_q = np.arange(len(q_mu_g))
                    s_q = max(1, int(lag) // int(q_step))
                    i1_q = np.maximum(0, idx_q - s_q)
                    var_q = float(np.mean((q_mu_g[v_j] - q_mu_g[i1_q[v_j]]) ** 2)) + 1e-6
                    r2_list.append(1.0 - mse_q / var_q)
                else:
                    r2_list.append(0.0)

    r2_q = float(np.mean(r2_list)) if r2_list else 0.0
    w_lvl = float(np.clip(r2_q / 0.20, 0.0, 1.0))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        name: (
            np.stack([a.astype(np.float32) for a in raw_by_lag[name]], axis=1),
            np.stack(wht_by_lag[name], axis=1),
        )
        for name in blk_names
        if name != "tr"
    }
    return out, r2_q, w_lvl


class DualCrossWindowBTSPJEPAModel(CrossWindowBTSPJEPAModel):
    """CrossWindowBTSPJEPAModel extended with unnormalized cross-window level-increment heads."""

    def __init__(
        self,
        context_encoder: LaminarEncoder,
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        lags: Tuple[int, int, int] = (256, 512, 1024),
        level_lags: Optional[Tuple[int, int]] = (512, 1024),
    ):
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            lags=lags,
        )
        self.input_dim = int(context_encoder.input_dim)
        self.level_lags: Optional[Tuple[int, int]] = (
            (int(level_lags[0]), int(level_lags[1])) if level_lags is not None else None
        )
        if self.level_lags is not None:
            self.level_heads: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.Linear(2 * self.input_dim + latent_dim, self.input_dim) for _ in range(2)]
            )
        else:
            self.level_heads = None

    def predict_level_increment(
        self,
        mu_past1: torch.Tensor,
        mu_past2: torch.Tensor,
        e_trace: torch.Tensor,
        head_idx: int,
    ) -> torch.Tensor:
        """Predict unnormalized level increment `mu_tgt(t) - mu_tgt(t - L)` outside LayerNorm."""
        if self.level_heads is None:
            raise RuntimeError("predict_level_increment requires `level_lags` to be configured.")
        u = torch.cat(
            [
                6.0 * torch.tanh(mu_past1 / 6.0),
                6.0 * torch.tanh((mu_past1 - mu_past2) / 6.0),
                e_trace,
            ],
            dim=-1,
        )
        return self.level_heads[head_idx](u)

    def _masked_level_loss(
        self,
        e_med: torch.Tensor,
        e_slow: torch.Tensor,
        mu_now: torch.Tensor,
        mu_l1: torch.Tensor,
        mu_2l1: torch.Tensor,
        mu_l2: torch.Tensor,
        mu_2l2: torch.Tensor,
        valid_l1: torch.Tensor,
        valid_l2: torch.Tensor,
        apply_dropout: bool,
    ) -> torch.Tensor:
        if self.level_heads is None:
            return torch.zeros((), device=e_med.device, dtype=e_med.dtype)
        if apply_dropout:
            drop_m = (torch.rand((mu_now.shape[0], self.input_dim), device=mu_now.device) > 0.10).to(mu_now.dtype)
            mu_now = mu_now * drop_m
            mu_l1, mu_2l1 = mu_l1 * drop_m, mu_2l1 * drop_m
            mu_l2, mu_2l2 = mu_l2 * drop_m, mu_2l2 * drop_m

        pred_1 = self.predict_level_increment(mu_l1, mu_2l1, e_med, head_idx=0)
        pred_2 = self.predict_level_increment(mu_l2, mu_2l2, e_slow, head_idx=1)
        sq1 = (pred_1 - (mu_now - mu_l1)).pow(2).mean(dim=-1)
        sq2 = (pred_2 - (mu_now - mu_l2)).pow(2).mean(dim=-1)
        v1_sum = torch.clamp(valid_l1.sum(), min=1.0)
        v2_sum = torch.clamp(valid_l2.sum(), min=1.0)
        loss_1 = (sq1 * valid_l1).sum() / v1_sum
        loss_2 = (sq2 * valid_l2).sum() / v2_sum
        return _LVL_LOSS_WEIGHT * 0.5 * (loss_1 + loss_2)

    def compute_dual_objective(
        self,
        ctx_now: torch.Tensor,
        tgt_now: torch.Tensor,
        ctx_l0: torch.Tensor,
        ctx_l1: torch.Tensor,
        ctx_l2: torch.Tensor,
        mu_now: Optional[torch.Tensor] = None,
        mu_l1: Optional[torch.Tensor] = None,
        mu_2l1: Optional[torch.Tensor] = None,
        mu_l2: Optional[torch.Tensor] = None,
        mu_2l2: Optional[torch.Tensor] = None,
        valid_l1: Optional[torch.Tensor] = None,
        valid_l2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict[str, float]]:
        """Jointly optimize 5-horizon spherical JEPA + unnormalized cross-window level heads."""
        bsz = ctx_now.shape[0]
        ctx_fused = torch.cat([ctx_now, ctx_l0, ctx_l1, ctx_l2], dim=0)
        z_all = self.context_encoder(ctx_fused)
        z_ctx, z_l0, z_l1, z_l2 = torch.split(z_all, bsz, dim=0)

        d_shape = (self.latent_dim,)
        e_med = F.layer_norm(_TRACE_W0 * z_l0 + _TRACE_W1 * z_l1, d_shape)
        e_slow = F.layer_norm(_TRACE_W0 * z_l1 + _TRACE_W1 * z_l2, d_shape)

        z_sub_pred = self.predict_all_horizons(z_ctx, e_med, e_slow)
        z_sub_tgt = self.encode_target_all_horizons(tgt_now)
        loss_sp = self._compute_5h_loss(z_sub_pred, z_sub_tgt)

        loss_lvl = torch.zeros((), device=loss_sp.device, dtype=loss_sp.dtype)
        if self.level_heads is not None and mu_now is not None and mu_l1 is not None and mu_2l1 is not None and mu_l2 is not None and mu_2l2 is not None and valid_l1 is not None and valid_l2 is not None:
            loss_lvl = self._masked_level_loss(
                e_med, e_slow, mu_now, mu_l1, mu_2l1, mu_l2, mu_2l2, valid_l1, valid_l2, apply_dropout=self.training
            )
        loss = loss_sp + loss_lvl
        return loss, {"loss": float(loss.detach().item())}

    @torch.no_grad()
    def extract_dual_level_residuals(
        self,
        tr_w: np.ndarray,
        sel_w: np.ndarray,
        q_w: np.ndarray,
        blocks: Dict[str, Tuple[np.ndarray, int]],
        context_len: int = 256,
        batch_size: int = 2048,
        tr_step: int = 16,
    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], float, float]:
        """Extract causal `(N, 2, K)` raw & whitened level residuals with stationarity & `R2_q` gates."""
        if self.level_lags is None or self.level_heads is None:
            raise RuntimeError("extract_dual_level_residuals requires eligible `level_lags`.")
        self.eval()
        device = next(self.parameters()).device

        tr_mu = tr_w[:, context_len:].mean(axis=1).astype(np.float64)
        sel_mu = sel_w[:, context_len:].mean(axis=1).astype(np.float64)
        q_mu = q_w[:, context_len:].mean(axis=1).astype(np.float64)
        g = compute_stationarity_gate(tr_mu, sel_mu, q_mu).astype(np.float64)

        # Calibrate linear readout weights strictly on gated `X_fit` (`tr_w`) under `no_grad()`
        z_ctx_tr = _encode_context_batched(self.context_encoder, tr_w, context_len, batch_size, device)
        e_med_tr, e_slow_tr = compute_behavioral_traces(z_ctx_tr, self.lags, window_step=tr_step)
        traces_tr = (e_med_tr.detach().cpu().numpy().astype(np.float64), e_slow_tr.detach().cpu().numpy().astype(np.float64))
        mu_g_tr = tr_mu * g[None, :]
        idx_tr = np.arange(len(tr_w))
        k_ch, d_lat = self.input_dim, self.latent_dim
        for j, lag in enumerate(self.level_lags):
            s_tr = max(1, int(lag) // int(tr_step))
            m_tr = idx_tr >= s_tr
            fit_mask = m_tr if int(np.sum(m_tr)) > 4 else np.ones(len(tr_w), dtype=bool)
            i1_tr = np.maximum(0, idx_tr - s_tr)[fit_mask]
            i2_tr = np.maximum(0, idx_tr - 2 * s_tr)[fit_mask]
            mu_l1 = mu_g_tr[i1_tr]
            mu_2l1 = mu_g_tr[i2_tr]
            y_tr = mu_g_tr[fit_mask] - mu_l1
            e_tr = traces_tr[j][fit_mask]
            u_tr = np.concatenate(
                [6.0 * np.tanh(mu_l1 / 6.0), 6.0 * np.tanh((mu_l1 - mu_2l1) / 6.0), e_tr, np.ones((len(mu_l1), 1))],
                axis=1,
            )
            reg_mu = max(0.1, 0.05 * (2 * k_ch + 1) * max(1.0, (2 * k_ch + 1) / max(len(u_tr), 1)))
            reg_e = max(5.0, 2.0 * reg_mu)
            diag_reg = np.concatenate([np.full(2 * k_ch, reg_mu), np.full(d_lat, reg_e), np.array([reg_mu])])
            w_sol = np.linalg.solve(u_tr.T @ u_tr + np.diag(diag_reg), u_tr.T @ y_tr)
            head = self.level_heads[j]
            head.weight.copy_(torch.as_tensor(w_sol[:-1].T, dtype=head.weight.dtype, device=head.weight.device))
            if head.bias is not None:
                head.bias.copy_(torch.as_tensor(w_sol[-1], dtype=head.bias.dtype, device=head.bias.device))

        all_blocks: Dict[str, Tuple[np.ndarray, int]] = {"tr": (tr_w, tr_step), **blocks}
        raw_by_lag: Dict[str, list[np.ndarray]] = {name: [] for name in all_blocks}
        valid_by_lag: Dict[str, list[np.ndarray]] = {name: [] for name in all_blocks}

        with torch.inference_mode():
            for name, (wins, step) in all_blocks.items():
                if name == "tr":
                    traces: Tuple[torch.Tensor, torch.Tensor] = (e_med_tr, e_slow_tr)
                else:
                    z_ctx = _encode_context_batched(self.context_encoder, wins, context_len, batch_size, device)
                    traces = compute_behavioral_traces(z_ctx, self.lags, window_step=step)
                mu_g = wins[:, context_len:].mean(axis=1).astype(np.float32) * g[None, :].astype(np.float32)
                idx = np.arange(len(wins))

                for j, lag in enumerate(self.level_lags):
                    s = max(1, int(lag) // int(step))
                    i1 = np.maximum(0, idx - s)
                    i2 = np.maximum(0, idx - 2 * s)
                    valid = idx >= s
                    mu_g_t = torch.from_numpy(np.ascontiguousarray(mu_g)).to(device)
                    pred = self.predict_level_increment(
                        mu_g_t[torch.from_numpy(i1).to(device)],
                        mu_g_t[torch.from_numpy(i2).to(device)],
                        traces[j],
                        head_idx=j,
                    )
                    target_inc = mu_g - mu_g[i1]
                    raw_j = (target_inc - pred.detach().cpu().numpy()) * valid[:, None]
                    raw_by_lag[name].append(raw_j.astype(np.float32))
                    valid_by_lag[name].append(valid)

        q_step = blocks["q"][1] if "q" in blocks else 1
        return _fit_per_lag_whitening_and_r2(raw_by_lag, valid_by_lag, q_mu * g[None, :], self.level_lags, q_step=q_step)


def build_dual_crosswin_btsp_model(
    input_dim: int,
    lags: Tuple[int, int, int] = (256, 512, 1024),
    level_lags: Optional[Tuple[int, int]] = (512, 1024),
    latent_dim: int = 32,
    filters: int = 48,
    tcn_layers: int = 4,
    predictor_hidden_dim: int = 64,
    device: Optional[torch.device] = None,
) -> DualCrossWindowBTSPJEPAModel:
    """Build DualCrossWindowBTSPJEPAModel preserving LJEPA_Base backbone capacity."""
    enc = LaminarEncoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        filters=filters,
        tcn_layers=tcn_layers,
        proj_dim=predictor_hidden_dim,
    )
    model = DualCrossWindowBTSPJEPAModel(
        enc,
        latent_dim=latent_dim,
        predictor_hidden_dim=predictor_hidden_dim,
        lags=lags,
        level_lags=level_lags,
    )
    return model.to(device) if device is not None else model


@torch.no_grad()
def _dual_val_metric(
    model: DualCrossWindowBTSPJEPAModel,
    sel_gpu: torch.Tensor,
    sel_idx: torch.Tensor,
    context_len: int,
    sel_step: int,
) -> float:
    """Compute disjoint `X_sel` early-stopping metric across spherical + optional level heads."""
    model.eval()
    weights = model._horizon_weights()
    with torch.inference_mode():
        z_all = torch.cat(
            [model.context_encoder(sel_gpu[i : i + 512, :context_len]).detach() for i in range(0, len(sel_gpu), 512)],
            dim=0,
        )
        e_med_all, e_slow_all = compute_behavioral_traces(z_all, model.lags, window_step=sel_step)

        z_sel = z_all[sel_idx]
        e_med = e_med_all[sel_idx]
        e_slow = e_slow_all[sel_idx]
        tgt_sel = sel_gpu[sel_idx, context_len:]

        level_val = torch.zeros((), device=sel_gpu.device)
        if model.level_heads is not None and model.level_lags is not None:
            mu_all = sel_gpu[:, context_len:].mean(dim=1)
            sl1, sl2 = (max(1, int(lag) // int(sel_step)) for lag in model.level_lags)
            level_val = model._masked_level_loss(
                e_med,
                e_slow,
                mu_all[sel_idx],
                mu_all[torch.clamp(sel_idx - sl1, min=0)],
                mu_all[torch.clamp(sel_idx - 2 * sl1, min=0)],
                mu_all[torch.clamp(sel_idx - sl2, min=0)],
                mu_all[torch.clamp(sel_idx - 2 * sl2, min=0)],
                (sel_idx >= sl1).float(),
                (sel_idx >= sl2).float(),
                apply_dropout=False,
            )

        tot_loss, tot_cos, tot_n = 0.0, 0.0, 0
        for i in range(0, len(z_sel), 512):
            zp = model.predict_all_horizons(z_sel[i : i + 512], e_med[i : i + 512], e_slow[i : i + 512])
            zt = model.encode_target_all_horizons(tgt_sel[i : i + 512])
            loss = model._compute_5h_loss(zp, zt) + level_val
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


def train_dual_crosswin_jepa(
    model: DualCrossWindowBTSPJEPAModel,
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
    """Train DualCrossWindowBTSPJEPAModel with exact hyperparameter & early-stopping parity."""
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_w)).float().to(device)
    sel_gpu = torch.from_numpy(np.ascontiguousarray(sel_w_contig)).float().to(device)
    sel_idx = torch.as_tensor(np.asarray(sel_indices, dtype=np.int64), device=device)

    tr_mu_gpu = tr_gpu[:, context_len:].mean(dim=1) if model.level_heads is not None else None
    s0, s1, s2 = (max(1, int(lag) // int(tr_step)) for lag in model.lags)
    if model.level_lags is not None:
        sl1, sl2 = (max(1, int(lag) // int(tr_step)) for lag in model.level_lags)
    else:
        sl1, sl2 = 1, 1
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

            if tr_mu_gpu is not None:
                loss, _ = model.compute_dual_objective(
                    ctx_now,
                    tgt_now,
                    ctx_l0,
                    ctx_l1,
                    ctx_l2,
                    mu_now=tr_mu_gpu[idx_b],
                    mu_l1=tr_mu_gpu[torch.clamp(idx_b - sl1, min=0)],
                    mu_2l1=tr_mu_gpu[torch.clamp(idx_b - 2 * sl1, min=0)],
                    mu_l2=tr_mu_gpu[torch.clamp(idx_b - sl2, min=0)],
                    mu_2l2=tr_mu_gpu[torch.clamp(idx_b - 2 * sl2, min=0)],
                    valid_l1=(idx_b >= sl1).float(),
                    valid_l2=(idx_b >= sl2).float(),
                )
            else:
                loss, _ = model.compute_dual_objective(ctx_now, tgt_now, ctx_l0, ctx_l1, ctx_l2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            model.update_target_encoder(None)
        sched.step()

        sel_metric = _dual_val_metric(model, sel_gpu, sel_idx, context_len, sel_step)
        if ep == 1 or sel_metric < best_score - 1e-4:
            best_score = sel_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and ep >= 6 and no_improve >= patience:
            break

    model.load_state_dict(best_state)


def extract_linear_crosswin_level_residuals(
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    blocks: Dict[str, Tuple[np.ndarray, int]],
    level_lags: Tuple[int, int] = (512, 1024),
    context_len: int = 256,
    tr_step: int = 16,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], float, float]:
    """Closed-form stationarity-gated ridge level predictor matching `DualCrossWindowBTSPJEPAModel`."""
    tr_mu = tr_w[:, context_len:].mean(axis=1).astype(np.float64)
    sel_mu = sel_w[:, context_len:].mean(axis=1).astype(np.float64)
    q_mu = q_w[:, context_len:].mean(axis=1).astype(np.float64)
    g = compute_stationarity_gate(tr_mu, sel_mu, q_mu).astype(np.float64)

    tr_p = tr_mu * g[None, :]
    k_ch = tr_p.shape[1]
    reg = max(0.1, 0.05 * (2 * k_ch + 1) * max(1.0, (2 * k_ch + 1) / max(len(tr_p), 1)))
    all_blocks: Dict[str, Tuple[np.ndarray, int]] = {"tr": (tr_w, tr_step), **blocks}

    raw_by_lag: Dict[str, list[np.ndarray]] = {name: [] for name in all_blocks}
    valid_by_lag: Dict[str, list[np.ndarray]] = {name: [] for name in all_blocks}

    for lag in level_lags:
        s_tr = max(1, int(lag) // int(tr_step))
        idx_tr = np.arange(s_tr, len(tr_p)) if len(tr_p) > s_tr + 4 else np.arange(len(tr_p))
        x0 = tr_p[np.maximum(0, idx_tr - s_tr)]
        x_prev = tr_p[np.maximum(0, idx_tr - 2 * s_tr)]
        y_tr = tr_p[idx_tr]
        xb = np.concatenate(
            [6.0 * np.tanh(x0 / 6.0), 6.0 * np.tanh((x0 - x_prev) / 6.0), np.ones((len(x0), 1))], axis=1
        )
        w_mat = np.linalg.solve(xb.T @ xb + reg * np.eye(xb.shape[1]), xb.T @ (y_tr - x0))

        for name, (wins, step) in all_blocks.items():
            fp = wins[:, context_len:].mean(axis=1).astype(np.float64) * g[None, :]
            s = max(1, int(lag) // int(step))
            idx = np.arange(len(fp))
            i1 = np.maximum(0, idx - s)
            i2 = np.maximum(0, idx - 2 * s)
            valid = idx >= s
            xp = np.concatenate(
                [6.0 * np.tanh(fp[i1] / 6.0), 6.0 * np.tanh((fp[i1] - fp[i2]) / 6.0), np.ones((len(fp), 1))], axis=1
            )
            raw_j = (((fp - fp[i1]) - xp @ w_mat) * valid[:, None]).astype(np.float32)
            raw_by_lag[name].append(raw_j)
            valid_by_lag[name].append(valid)

    q_step = blocks["q"][1] if "q" in blocks else 1
    return _fit_per_lag_whitening_and_r2(raw_by_lag, valid_by_lag, q_mu * g[None, :], level_lags, q_step=q_step)


__all__ = [
    "DualCrossWindowBTSPJEPAModel",
    "build_dual_crosswin_btsp_model",
    "compute_level_lags_and_eligibility",
    "compute_stationarity_gate",
    "extract_linear_crosswin_level_residuals",
    "train_dual_crosswin_jepa",
]
