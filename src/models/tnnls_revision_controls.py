"""Strictly Causal Reviewer Control Models for IEEE TNNLS Revision.

Implements three zero-leakage control architectures isolating the mechanisms of
``TwoPopNeuralBTSPModel``:
  1. ``BoundedRefNLMS``: Frozen offline LOO ridge reference ``(w_base, b_base)``
     plus bounded online NLMS plastic residual weights (``|w_pl|, |b_pl| <= w_max``)
     and competition gate ``mix_g = sigmoid(6*(||d_st||^2 - ||d_pl||^2))``.
  2. ``BoundedDeltaFWP``: Frozen Phase-1 LOO CA3 encoder + hard-clipped
     ``[-w_max, +w_max]`` Delta-Rule fast weights.
  3. ``SinglePopPlasticBTSP``: Genuine single-population BTSP with NO permanently
     frozen reference branch. Initializes ``(W(0), b(0)) = (W_base, b_base)`` and
     mutates ``(W(t), b(t))`` in-place via bounded Milstein-Magee BTSP whose
     decay ``rho`` pulls toward ``0`` (not ``W_base``).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _build_whitener_from_residuals,
    _uni_ema_traces_numba,
)
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    _BaseOnlineAdaptiveBaseline,
    _UNI_L0,
    _UNI_L1,
    _extract_tr_moments,
    _fit_loo_ridge_init,
    _to_asinh,
)


def _backbone_phase1_param_count(backbone: TwoPopNeuralBTSPModel) -> int:
    """Count static Phase-1 encoder + readout parameters (excluding unused Phase-2 slots)."""
    p1 = [
        backbone.ch_emb, backbone.mix_w, backbone.w_base, backbone.b_base,
        *backbone.node_mlp.parameters(), *backbone.ca3_mlp.parameters(),
    ]
    if backbone.uni_proj is not None and backbone.logit_lam_uni is not None:
        p1.extend([backbone.logit_lam_uni, *backbone.uni_proj.parameters()])
    return int(sum(p.numel() for p in p1))


def _load_or_fit_phase1_backbone(
    backbone: TwoPopNeuralBTSPModel, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray,
    device: torch.device, p1_epochs: int, seed: int, phase1_source: Optional[TwoPopNeuralBTSPModel],
) -> float:
    """Reuse an exact frozen Phase-1 checkpoint on CPU snapshot or fit Phase 1 cleanly."""
    if phase1_source is not None:
        assert phase1_source.x_mu_ is not None and phase1_source.x_sd_ is not None
        snap = {k: v.detach().cpu().clone() for k, v in phase1_source.state_dict().items()}
        backbone.load_state_dict({k: v.to(device) for k, v in snap.items()})
        backbone.x_mu_, backbone.x_sd_ = phase1_source.x_mu_.copy(), phase1_source.x_sd_.copy()
        p1_val_mse = float(phase1_source.telemetry_.get("p1_val_mse", 0.0))
    else:
        tel1 = backbone.fit_two_phase(
            tr_wins, sel_wins, q_wins, device, p1_epochs=p1_epochs, p2_epochs=1, seed=seed
        )
        p1_val_mse = float(tel1["p1_val_mse"])
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    return p1_val_mse


def _build_meta_episodes(
    backbone: TwoPopNeuralBTSPModel, x_sel: np.ndarray, x_q: np.ndarray, device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build disjoint nominal Phase-2 meta-learning episodes matching ``TwoPopNeuralBTSPModel``."""
    ep_y, ep_yb, ep_phi = [], [], []
    meta_blks = [b for b in (x_sel[:: backbone.meta_stride], x_q[:: backbone.meta_stride]) if len(b) >= 16]
    if not meta_blks:
        return None, None, None
    l_ep = min(128, min(len(b) for b in meta_blks))
    with torch.no_grad():
        for blk in meta_blks:
            bt = torch.from_numpy(np.ascontiguousarray(backbone._standardize(blk))).unsqueeze(0).to(device)
            ye, yb, ph = backbone.encode_ca3(bt)
            for s in range(0, len(blk) - l_ep + 1, 32):
                ep_y.append(ye[0, s : s + l_ep])
                ep_yb.append(yb[0, s : s + l_ep])
                ep_phi.append(ph[0, s : s + l_ep])
    if not ep_y:
        return None, None, None
    return torch.stack(ep_y, dim=0), torch.stack(ep_yb, dim=0), torch.stack(ep_phi, dim=0)


@njit(cache=True)
def _bounded_ref_nlms_numba(
    y_seq: np.ndarray, w_base: np.ndarray, b_base: np.ndarray,
    mu: float, w_max: float, use_competition: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Strictly causal frozen-reference + bounded LOO NLMS with optional competition gate."""
    n_steps, k_ch = y_seq.shape
    w_pl = np.zeros((k_ch, k_ch), dtype=np.float64)
    b_pl = np.zeros(k_ch, dtype=np.float64)
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_st_row, d_pl_row = np.empty(k_ch, dtype=np.float64), np.empty(k_ch, dtype=np.float64)
    max_w = 0.0

    for t in range(n_steps):
        yt = y_seq[t]
        n_st, n_pl = 0.0, 0.0
        for k in range(k_ch):
            pred_st, pred_pl = b_base[k], b_pl[k]
            for j in range(k_ch):
                if j != k:
                    yj = yt[j]
                    pred_st += w_base[k, j] * yj
                    pred_pl += w_pl[k, j] * yj
            dst = yt[k] - pred_st
            dpl = dst - pred_pl
            d_st_row[k], d_pl_row[k], d_pl_out[t, k] = dst, dpl, dpl
            n_st += dst * dst
            n_pl += dpl * dpl

        z_mix = 6.0 * (n_st - n_pl)
        mix_g = 1.0 if (not use_competition or z_mix > 40.0) else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
        one_m_g = 1.0 - mix_g
        norm_all = 1.0 + float(np.dot(yt, yt))

        for k in range(k_ch):
            d_eff_out[t, k] = one_m_g * d_st_row[k] + mix_g * d_pl_row[k]
            step = mu * d_pl_row[k] / max(1.0, norm_all - yt[k] * yt[k])
            for j in range(k_ch):
                if j != k:
                    wn = min(w_max, max(-w_max, w_pl[k, j] + step * yt[j]))
                    w_pl[k, j] = wn
                    max_w = max(max_w, abs(wn))
            w_pl[k, k] = 0.0
            bn = min(w_max, max(-w_max, b_pl[k] + step))
            b_pl[k] = bn
            max_w = max(max_w, abs(bn))

    return d_eff_out, d_pl_out, max_w


@njit(cache=True)
def _uni_bounded_ref_nlms_numba(
    y_seq: np.ndarray, w_base: np.ndarray, b_base: np.ndarray,
    mu: float, w_max: float, use_competition: bool, l0: float, l1: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Strictly causal K=1 frozen-reference + bounded 2-timescale EMA NLMS."""
    tr_buf = _uni_ema_traces_numba(y_seq, l0, l1)
    n_steps = len(y_seq)
    wb0, wb1, bb = float(w_base[0, 0]), float(w_base[0, 1]), float(b_base[0])
    wp0, wp1, bp, max_w = 0.0, 0.0, 0.0, 0.0
    d_eff_out = np.empty((n_steps, 1), dtype=np.float64)
    d_pl_out = np.empty((n_steps, 1), dtype=np.float64)

    for t in range(n_steps):
        h0, h1 = tr_buf[t, 0], tr_buf[t, 1]
        dst = float(y_seq[t, 0]) - (wb0 * h0 + wb1 * h1 + bb)
        dpl = dst - (wp0 * h0 + wp1 * h1 + bp)
        d_pl_out[t, 0] = dpl
        z_mix = 6.0 * (dst * dst - dpl * dpl)
        mix_g = 1.0 if (not use_competition or z_mix > 40.0) else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
        d_eff_out[t, 0] = (1.0 - mix_g) * dst + mix_g * dpl

        step = mu * dpl / (1.0 + h0 * h0 + h1 * h1)
        wp0 = min(w_max, max(-w_max, wp0 + step * h0))
        wp1 = min(w_max, max(-w_max, wp1 + step * h1))
        bp = min(w_max, max(-w_max, bp + step))
        max_w = max(max_w, abs(wp0), abs(wp1), abs(bp))

    return d_eff_out, d_pl_out, max_w


@torch.jit.script
def _bounded_delta_fwp_rollout_jit(
    y_ec3: torch.Tensor, y_base: torch.Tensor, phi_all: torch.Tensor,
    eta: torch.Tensor, rho: torch.Tensor, w_max: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal Delta-Rule fast-weight rollout with hard ``[-w_max, +w_max]`` clip."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3, dev, dtp = phi_all.shape[3], y_ec3.device, y_ec3.dtype
    w_mat = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    b_vec = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    d_pl_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    max_w, one_m_rho = torch.zeros((), device=dev, dtype=dtp), 1.0 - rho
    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_pl = (y_ec3[:, t, :] - y_base[:, t, :]) - (torch.sum(w_mat * phi_t, dim=-1) + b_vec)
        d_pl_out[:, t, :] = d_pl
        denom = torch.sum(phi_t * phi_t, dim=-1, keepdim=True) + 1.0
        w_mat = torch.clamp(one_m_rho * w_mat + (eta * (d_pl.unsqueeze(-1) * phi_t) / denom), -w_max, w_max)
        b_vec = torch.clamp(one_m_rho * b_vec + eta * d_pl / denom.squeeze(-1), -w_max, w_max)
        max_w = torch.maximum(max_w, torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs())))
    return d_pl_out, max_w


@njit(cache=True)
def _bounded_delta_fwp_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    eta: float, rho: float, w_max: float,
) -> Tuple[np.ndarray, float]:
    """Numba mirror of ``_bounded_delta_fwp_rollout_jit`` for fast inference."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    w_mat = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_vec = np.zeros(k_ch, dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)
    one_m_rho, max_w = 1.0 - rho, 0.0
    for t in range(n_steps):
        for k in range(k_ch):
            ph = phi_all[t, k]
            dpl = (y_ec3[t, k] - y_base[t, k]) - (b_vec[k] + float(np.dot(w_mat[k], ph)))
            d_pl_out[t, k] = dpl
            scale = eta * dpl / (1.0 + float(np.dot(ph, ph)))
            for d in range(d_ca3):
                wn = min(w_max, max(-w_max, one_m_rho * w_mat[k, d] + scale * ph[d]))
                w_mat[k, d] = wn
                max_w = max(max_w, abs(wn))
            bn = min(w_max, max(-w_max, one_m_rho * b_vec[k] + scale))
            b_vec[k] = bn
            max_w = max(max_w, abs(bn))
    return d_pl_out, max_w


@torch.jit.script
def _single_pop_btsp_rollout_jit(
    y_ec3: torch.Tensor, phi_all: torch.Tensor, w_init: torch.Tensor, b_init: torch.Tensor,
    lam_d: torch.Tensor, lam_p: torch.Tensor, lam_e: torch.Tensor,
    eta: torch.Tensor, theta: torch.Tensor, rho: torch.Tensor, w_bound: float, enable_plasticity: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Genuine single-population Milstein-Magee BTSP mutating ``(W(t), b(t))`` in-place.

    No frozen ``y_base`` branch is retained. Weight decay ``rho`` pulls toward ``0``.
    """
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3, dev, dtp = phi_all.shape[3], y_ec3.device, y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    w_mat = w_init.unsqueeze(0).expand(bsz, k_ch, d_ca3).clone()
    b_vec = b_init.unsqueeze(0).expand(bsz, k_ch).clone()
    d_eff_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    vd_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)

    lam_d_b, lam_e_b = lam_d.view(1, k_ch), lam_e.view(1, 1, d_ca3)
    max_w = torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs()))
    plat_sum, plat_cnt = torch.zeros((), device=dev, dtype=dtp), 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_eff = y_ec3[:, t, :] - (torch.sum(w_mat * phi_t, dim=-1) + b_vec)
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff
        d_eff_out[:, t, :], vd_out[:, t, :] = d_eff, vd
        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t

        if enable_plasticity and t > 4:
            vd_rms = torch.sqrt(torch.mean(vd * vd, dim=-1, keepdim=True) + 1e-6)
            g_plat = torch.sigmoid(4.0 * (vd_rms - theta))
            plat_sum = plat_sum + torch.mean(g_plat)
            plat_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_eff)

            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drive_w, w_dec = eta * (q.unsqueeze(-1) * e) / e_sq, (1.0 - rho) * w_mat
            pw, mw = F.relu(drive_w), F.relu(-drive_w)
            w_mat = w_dec + (w_bound - w_dec) * (pw / (1.0 + pw)) - (w_bound + w_dec) * (mw / (1.0 + mw))

            drive_b, b_dec = eta * q / e_sq.squeeze(-1), (1.0 - rho) * b_vec
            pb, mb = F.relu(drive_b), F.relu(-drive_b)
            b_vec = b_dec + (w_bound - b_dec) * (pb / (1.0 + pb)) - (w_bound + b_dec) * (mb / (1.0 + mb))
            max_w = torch.maximum(max_w, torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs())))

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    dw, db = w_mat - w_init.unsqueeze(0), b_vec - b_init.unsqueeze(0)
    w_drift = torch.mean(torch.sqrt(torch.sum(dw * dw, dim=(1, 2)) + torch.sum(db * db, dim=1)))
    return d_eff_out, vd_out, max_w, mean_g, w_drift


@njit(cache=True)
def _single_pop_btsp_rollout_numba(
    y_ec3: np.ndarray, phi_all: np.ndarray, w_init: np.ndarray, b_init: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: float, theta: float, rho: float, w_bound: float, enable_plasticity: bool,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Numba mirror of ``_single_pop_btsp_rollout_jit`` for fast full-resolution scoring."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd, q = np.zeros(k_ch, dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    w_mat, b_vec = w_init.copy(), b_init.copy()
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    vd_out = np.empty((n_steps, k_ch), dtype=np.float64)

    max_w = max(float(np.max(np.abs(w_mat))), float(np.max(np.abs(b_vec))))
    plat_sum, plat_cnt = 0.0, 0
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho

    for t in range(n_steps):
        vd_sq = 0.0
        for k in range(k_ch):
            pred = b_vec[k] + float(np.dot(w_mat[k], phi_all[t, k]))
            deff = y_ec3[t, k] - pred
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k], vd_out[t, k] = deff, v
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if enable_plasticity and eta > 0.0 and t > 4:
            z_plat = 4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta)
            g_plat = 1.0 if z_plat > 40.0 else (0.0 if z_plat < -40.0 else 1.0 / (1.0 + np.exp(-z_plat)))
            plat_sum += g_plat
            plat_cnt += 1
            for k in range(k_ch):
                qk = lam_p * q[k] + one_m_p * (g_plat * d_eff_out[t, k])
                q[k] = qk
                inv_esq = eta / (1.0 + float(np.dot(e[k], e[k])))
                for d in range(d_ca3):
                    drv, wdec = qk * e[k, d] * inv_esq, one_m_rho * w_mat[k, d]
                    ap, am = (drv / (1.0 + drv) if drv > 0.0 else 0.0), ((-drv) / (1.0 - drv) if drv < 0.0 else 0.0)
                    wn = wdec + (w_bound - wdec) * ap - (w_bound + wdec) * am
                    w_mat[k, d] = wn
                    max_w = max(max_w, abs(wn))
                drvb, bdec = qk * inv_esq, one_m_rho * b_vec[k]
                apb, amb = (drvb / (1.0 + drvb) if drvb > 0.0 else 0.0), ((-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0)
                bn = bdec + (w_bound - bdec) * apb - (w_bound + bdec) * amb
                b_vec[k] = bn
                max_w = max(max_w, abs(bn))

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    drift = float(np.sqrt(np.sum((w_mat - w_init) ** 2) + np.sum((b_vec - b_init) ** 2)))
    return d_eff_out, vd_out, max_w, mean_g, drift


class BoundedRefNLMS(_BaseOnlineAdaptiveBaseline):
    """Frozen offline LOO ridge reference + bounded online NLMS plastic residual."""

    grid: Tuple[float, ...] = (0.01, 0.05, 0.15, 0.30)
    hp_name: str = "mu"

    def __init__(self, input_dim: int, w_max: float = 2.5, use_competition: bool = True) -> None:
        super().__init__(input_dim=input_dim)
        self.w_max, self.use_competition = float(w_max), bool(use_competition)
        self.w_base_: Optional[np.ndarray] = None
        self.b_base_: Optional[np.ndarray] = None

    def param_count(self) -> int:
        return 4 if self.input_dim == 1 else int(self.input_dim * self.input_dim + 1)

    def _fit_tr_state(self, y_tr: np.ndarray) -> None:
        self.w_base_, self.b_base_ = _fit_loo_ridge_init(y_tr)

    def _run_both_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, np.ndarray, float]:
        assert self.w_base_ is not None and self.b_base_ is not None
        if self.input_dim == 1:
            return _uni_bounded_ref_nlms_numba(
                y_seq, self.w_base_, self.b_base_, hp, self.w_max, self.use_competition, _UNI_L0, _UNI_L1
            )
        return _bounded_ref_nlms_numba(y_seq, self.w_base_, self.b_base_, hp, self.w_max, self.use_competition)

    def _run_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, float]:
        d_eff, _, max_w = self._run_both_residuals(y_seq, hp)
        return d_eff, max_w

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> Dict[str, float]:
        """Fit frozen reference on ``X_tr``; select ``mu`` by plastic MSE on ``(X_sel, X_q)``."""
        x_tr, self.x_mu_, self.x_sd_ = _extract_tr_moments(tr_wins, self.input_dim)
        y_tr = _to_asinh(x_tr, self.x_mu_, self.x_sd_)
        y_sel = _to_asinh(sel_wins[:, -1, :], self.x_mu_, self.x_sd_)
        y_q = _to_asinh(q_wins[:, -1, :], self.x_mu_, self.x_sd_)
        self._fit_tr_state(y_tr)

        best_hp, best_mse, best_eff = float(self.grid[0]), float("inf"), None
        w_s, w_q = min(16, max(0, len(y_sel) // 4)), min(16, max(0, len(y_q) // 4))
        for hp in self.grid:
            es, ps, _ = self._run_both_residuals(y_sel, float(hp))
            eq, pq, _ = self._run_both_residuals(y_q, float(hp))
            mse = 0.5 * (float(np.mean(ps[w_s:] ** 2)) + float(np.mean(pq[w_q:] ** 2)))
            if np.isfinite(mse) and (mse < best_mse or best_eff is None):
                best_mse, best_hp, best_eff = mse, float(hp), (es, eq)

        assert best_eff is not None
        self.selected_hp_ = best_hp
        self._whiten = _build_whitener_from_residuals([best_eff[0], best_eff[1]])
        self.telemetry_ = {"selected_mu": best_hp, "sel_q_mse": best_mse, "use_competition": float(self.use_competition)}
        return dict(self.telemetry_)


class BoundedDeltaFWP(NeuralDeltaFWP):
    """Delta-Rule FWP sharing frozen Phase-1 CA3 encoder with hard ``[-w_max, +w_max]`` clip."""

    def __init__(
        self, input_dim: int, d_node: int = 16, d_ca3: int = 24,
        w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4,
    ) -> None:
        super().__init__(input_dim=input_dim, d_node=d_node, d_ca3=d_ca3, eta_l1=eta_l1, meta_stride=meta_stride)
        self.w_max = float(w_max)

    def param_count(self) -> int:
        return self.phase1_param_count()

    def fit_two_phase(
        self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
        p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42,
        phase1_source: Optional[TwoPopNeuralBTSPModel] = None,
    ) -> Dict[str, float]:
        """Reuse frozen Phase-1 CA3 encoder and meta-learn clipped Delta-Rule on ``(sel, q)``."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)
        p1_val_mse = _load_or_fit_phase1_backbone(
            self.backbone, tr_wins, sel_wins, q_wins, device, p1_epochs, seed, phase1_source
        )
        x_sel, x_q = sel_wins[:, -1, :].astype(np.float32, copy=False), q_wins[:, -1, :].astype(np.float32, copy=False)
        bat_y, bat_yb, bat_phi = _build_meta_episodes(self.backbone, x_sel, x_q, device)

        p2_meta_mse = p1_val_mse
        if bat_y is not None and bat_yb is not None and bat_phi is not None and p2_epochs > 0:
            opt2 = torch.optim.AdamW([self.raw_eta, self.raw_rho], lr=2e-2)
            warm = min(8, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            mse_pl = mse_st
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta, rho = 0.95 * torch.sigmoid(self.raw_eta), 0.02 * torch.sigmoid(self.raw_rho)
                d_pl, _ = _bounded_delta_fwp_rollout_jit(bat_y, bat_yb, bat_phi, eta, rho, self.w_max)
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                ((mse_pl / mse_st) + self.backbone.eta_l1 * eta).backward()
                torch.nn.utils.clip_grad_norm_([self.raw_eta, self.raw_rho], 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        eta_v, rho_v = self._eta_rho_float()
        ys, ybs, phs = self.backbone._encode_ca3_batched(x_sel)
        yq, ybq, phq = self.backbone._encode_ca3_batched(x_q)
        ds_p, _ = _bounded_delta_fwp_rollout_numba(ys, ybs, phs, eta_v, rho_v, self.w_max)
        dq_p, _ = _bounded_delta_fwp_rollout_numba(yq, ybq, phq, eta_v, rho_v, self.w_max)
        self._whiten = _build_whitener_from_residuals([ds_p, dq_p])

        y_ref = np.concatenate([ys[min(16, len(ys) // 4) :], yq[min(16, len(yq) // 4) :]], axis=0)
        p_ref = np.concatenate([ds_p[min(16, len(ds_p) // 4) :], dq_p[min(16, len(dq_p) // 4) :]], axis=0)
        self.w_skill_ = float(
            np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0)
        )
        self.telemetry_ = {
            "learned_eta": eta_v, "learned_rho": rho_v, "w_skill_r2": self.w_skill_,
            "p1_val_mse": p1_val_mse, "p2_meta_mse": p2_meta_mse,
        }
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self._whiten is None:
            raise RuntimeError("BoundedDeltaFWP must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0}
        ye, yb, ph = self.backbone._encode_ca3_batched(wins[:, -1, :].astype(np.float32, copy=False))
        eta_v, rho_v = self._eta_rho_float()
        d_pl, max_w = _bounded_delta_fwp_rollout_numba(ye, yb, ph, eta_v, rho_v, self.w_max)
        sc = np.linalg.norm((d_pl - self._whiten["mu_d"][None, :]) @ self._whiten["w_d"], axis=1).astype(np.float32)
        return sc, {"max_abs_w": float(max_w), "learned_eta": eta_v, "learned_rho": rho_v}


class SinglePopPlasticBTSP(nn.Module):
    """Genuine single-population BTSP mutating its sole readout ``(W(t), b(t))`` in-place.

    Discards ``y_base`` after initializing ``(W(0), b(0)) = (W_base, b_base)``.
    Milstein-Magee updates stay inside ``[-w_bound, +w_bound]`` with decay ``rho``
    pulling toward ``0`` (not ``W_base``), where ``w_bound = w_max`` whenever
    ``max(|W_base|, |b_base|) <= w_max`` and ``1.05 * max(|W_base|, |b_base|)`` otherwise.
    """

    def __init__(
        self, input_dim: int, d_node: int = 16, d_ca3: int = 24,
        w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4,
    ) -> None:
        super().__init__()
        self.input_dim, self.d_node, self.d_ca3 = int(input_dim), int(d_node), int(d_ca3)
        self.w_max, self.eta_l1, self.meta_stride = float(w_max), float(eta_l1), int(meta_stride)
        self.backbone = TwoPopNeuralBTSPModel(
            input_dim=self.input_dim, d_node=self.d_node, d_ca3=self.d_ca3,
            w_max=self.w_max, eta_l1=self.eta_l1, meta_stride=self.meta_stride,
        )
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 2.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(2.6))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 1.6))
        self.raw_eta = nn.Parameter(torch.tensor(0.08))
        self.raw_theta = nn.Parameter(torch.tensor(-0.3))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))

        self._whiten_pl: Optional[Dict[str, np.ndarray]] = None
        self._whiten_nopl: Optional[Dict[str, np.ndarray]] = None
        self.w_bound_: float = self.w_max
        self.w_skill_: float = 0.0
        self.telemetry_: Dict[str, float] = {}

    def param_count(self) -> int:
        p2 = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
        return _backbone_phase1_param_count(self.backbone) + int(sum(p.numel() for p in p2))

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone.encode_ca3(x_seq)

    def _init_readout_and_bound(self) -> Tuple[torch.Tensor, torch.Tensor, float]:
        w0, b0 = self.backbone.w_base.detach(), self.backbone.b_base.detach()
        max_init = float(torch.maximum(w0.abs().max(), b0.abs().max()).item())
        return w0, b0, float(self.w_max if max_init <= self.w_max else 1.05 * max_init)

    def _btsp_params_numpy(self) -> Tuple[np.ndarray, float, np.ndarray, float, float, float]:
        with torch.no_grad():
            return (
                torch.sigmoid(self.logit_lam_d).cpu().numpy().astype(np.float64),
                float(torch.sigmoid(self.logit_lam_p).item()),
                torch.sigmoid(self.logit_lam_e).cpu().numpy().astype(np.float64),
                float(F.relu(self.raw_eta).item()),
                float(F.softplus(self.raw_theta).item()),
                float(0.02 * torch.sigmoid(self.raw_rho).item()),
            )

    def _rollout_np(
        self, y_ec3: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        w0_t, b0_t, w_bound = self._init_readout_and_bound()
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        return _single_pop_btsp_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64), np.ascontiguousarray(phi, dtype=np.float64),
            np.ascontiguousarray(w0_t.cpu().numpy(), dtype=np.float64),
            np.ascontiguousarray(b0_t.cpu().numpy(), dtype=np.float64),
            lam_d, lam_p, lam_e, eta if enable_plasticity else 0.0, theta, rho, w_bound,
            bool(enable_plasticity and eta > 0.0),
        )

    def fit_two_phase(
        self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
        p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42,
        phase1_source: Optional[TwoPopNeuralBTSPModel] = None,
    ) -> Dict[str, float]:
        """Reuse frozen Phase-1 CA3 encoder, initialize sole readout, and meta-learn BTSP."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)
        p1_val_mse = _load_or_fit_phase1_backbone(
            self.backbone, tr_wins, sel_wins, q_wins, device, p1_epochs, seed, phase1_source
        )
        w0_t, b0_t, w_bound = self._init_readout_and_bound()
        self.w_bound_ = w_bound
        x_sel, x_q = sel_wins[:, -1, :].astype(np.float32, copy=False), q_wins[:, -1, :].astype(np.float32, copy=False)
        bat_y, bat_yb, bat_phi = _build_meta_episodes(self.backbone, x_sel, x_q, device)

        p2_meta_mse = p1_val_mse
        if bat_y is not None and bat_yb is not None and bat_phi is not None and p2_epochs > 0:
            p2_params = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
            opt2 = torch.optim.AdamW(p2_params, lr=2e-2)
            warm = min(8, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            mse_pl = mse_st
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                d_eff, _, _, _, _ = _single_pop_btsp_rollout_jit(
                    bat_y, bat_phi, w0_t, b0_t, torch.sigmoid(self.logit_lam_d), torch.sigmoid(self.logit_lam_p),
                    torch.sigmoid(self.logit_lam_e), F.relu(self.raw_eta), F.softplus(self.raw_theta),
                    0.02 * torch.sigmoid(self.raw_rho), w_bound, True,
                )
                mse_pl = torch.mean(d_eff[:, warm:] ** 2)
                ((mse_pl / mse_st) + self.eta_l1 * F.relu(self.raw_eta)).backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        ys, _, phs = self.backbone._encode_ca3_batched(x_sel)
        yq, _, phq = self.backbone._encode_ca3_batched(x_q)
        ds_p, _, _, _, _ = self._rollout_np(ys, phs, enable_plasticity=True)
        dq_p, _, _, _, _ = self._rollout_np(yq, phq, enable_plasticity=True)
        self._whiten_pl = _build_whitener_from_residuals([ds_p, dq_p])

        ds_n, _, _, _, _ = self._rollout_np(ys, phs, enable_plasticity=False)
        dq_n, _, _, _, _ = self._rollout_np(yq, phq, enable_plasticity=False)
        self._whiten_nopl = _build_whitener_from_residuals([ds_n, dq_n])

        y_ref = np.concatenate([ys[min(16, len(ys) // 4) :], yq[min(16, len(yq) // 4) :]], axis=0)
        p_ref = np.concatenate([ds_p[min(16, len(ds_p) // 4) :], dq_p[min(16, len(dq_p) // 4) :]], axis=0)
        self.w_skill_ = float(
            np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0)
        )
        self.telemetry_ = {
            "learned_eta": float(F.relu(self.raw_eta).item()), "learned_theta": float(F.softplus(self.raw_theta).item()),
            "w_skill_r2": self.w_skill_, "w_bound": float(w_bound),
            "p1_val_mse": p1_val_mse, "p2_meta_mse": p2_meta_mse,
        }
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray, enable_plasticity: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        """Score causally via resolvent-whitened residuals of the sole mutable readout."""
        if self._whiten_pl is None or self._whiten_nopl is None:
            raise RuntimeError("SinglePopPlasticBTSP must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0, "mean_plat_gate": 0.0, "final_w_drift_fro": 0.0}
        ye, _, ph = self.backbone._encode_ca3_batched(wins[:, -1, :].astype(np.float32, copy=False))
        d_eff, _, max_w, mean_g, w_drift = self._rollout_np(ye, ph, enable_plasticity=enable_plasticity)
        wh = self._whiten_pl if enable_plasticity else self._whiten_nopl
        sc_d = np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
        return sc_d, {
            "max_abs_w": float(max_w), "mean_plat_gate": float(mean_g),
            "final_w_drift_fro": float(w_drift), "w_bound": float(self.w_bound_),
        }


__all__ = [
    "BoundedDeltaFWP", "BoundedRefNLMS", "SinglePopPlasticBTSP",
    "_bounded_delta_fwp_rollout_jit", "_bounded_delta_fwp_rollout_numba",
    "_bounded_ref_nlms_numba", "_single_pop_btsp_rollout_jit",
    "_single_pop_btsp_rollout_numba", "_uni_bounded_ref_nlms_numba",
]
