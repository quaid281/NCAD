"""Second-Pass Audit Controls & Alarm-Episode Metrics for NeuralBTSP.

Provides:
  1. ``CASinglePopPlasticBTSP``: Genuine single-population control matched to
     ``CellAutonomousNeuralBTSPModel`` (no frozen reference branch; initializes
     ``(W(0), b(0)) = (W_base, b_base)`` and mutates them in-place with CA's
     per-channel sigmoid rates ``eta_k``, per-channel scale-adaptive thresholds
     ``theta_k``, and revised stride-1 Phase-2 schedule).
  2. ``alarm_episode_stats``: Event-level false-alarm episode counts, false-alarm
     episode rate per 10k healthy steps, and alarm-episode precision.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.online_adaptive_baselines import _rls_rank1_step
from src.models.tnnls_revision_controls import _load_or_fit_phase1_backbone


def alarm_episode_stats(pred: np.ndarray, y_tl: np.ndarray) -> Dict[str, float]:
    """Compute contiguous alarm-episode counts, false-alarm episode rate, and episode precision.

    A predicted alarm episode is a maximal contiguous run of ``pred > 0``. An episode
    counts as a true-alarm episode if it overlaps at least one positive label in ``y_tl``,
    and as a false-alarm episode if it lies entirely within healthy telemetry.
    """
    p = (np.asarray(pred).ravel() > 0).astype(np.int8)
    y = (np.asarray(y_tl).ravel() > 0.5)
    n_nom = int(np.sum(~y))
    if p.size == 0 or not np.any(p):
        return {
            "n_alarm_ep": 0.0,
            "n_tp_ep": 0.0,
            "n_fp_ep": 0.0,
            "fp_ep_per_10k_nom": 0.0,
            "ep_precision": float("nan"),
            "mean_fp_ep_len": 0.0,
        }
    padded = np.concatenate(([0], p, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    n_tp = 0
    fp_lens: list[int] = []
    for a, b in zip(starts, ends):
        if np.any(y[a:b]):
            n_tp += 1
        else:
            fp_lens.append(int(b - a))
    n_ep = int(len(starts))
    n_fp = n_ep - n_tp
    return {
        "n_alarm_ep": float(n_ep),
        "n_tp_ep": float(n_tp),
        "n_fp_ep": float(n_fp),
        "fp_ep_per_10k_nom": float(10000.0 * n_fp / max(n_nom, 1)),
        "ep_precision": float(n_tp / n_ep) if n_ep > 0 else float("nan"),
        "mean_fp_ep_len": float(np.mean(fp_lens)) if fp_lens else 0.0,
    }


@torch.jit.script
def _ca_single_pop_btsp_rollout_jit(
    y_ec3: torch.Tensor,
    phi_all: torch.Tensor,
    w_init: torch.Tensor,
    b_init: torch.Tensor,
    lam_d: torch.Tensor,
    lam_p: torch.Tensor,
    lam_e: torch.Tensor,
    eta: torch.Tensor,
    theta: torch.Tensor,
    rho: torch.Tensor,
    w_bound: float,
    enable_plasticity: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CA-matched genuine single-population BTSP mutating ``(W(t), b(t))`` in-place."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3, dev, dtp = phi_all.shape[3], y_ec3.device, y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    w_mat = w_init.unsqueeze(0).expand(bsz, k_ch, d_ca3).clone()
    b_vec = b_init.unsqueeze(0).expand(bsz, k_ch).clone()
    d_eff_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    vd_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)

    lam_d_b = lam_d.view(1, k_ch)
    lam_e_b = lam_e.view(1, 1, d_ca3)
    eta_b = eta.view(1, k_ch)
    theta_b = theta.view(1, k_ch)
    max_w = torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs()))
    plat_sum, plat_cnt = torch.zeros((), device=dev, dtype=dtp), 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_eff = y_ec3[:, t, :] - (torch.sum(w_mat * phi_t, dim=-1) + b_vec)
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff
        d_eff_out[:, t, :], vd_out[:, t, :] = d_eff, vd
        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t

        if enable_plasticity and t > 4:
            vd_mag = torch.sqrt(vd * vd + 1e-6)
            g_plat = torch.sigmoid(4.0 * (vd_mag - theta_b))
            plat_sum = plat_sum + torch.mean(g_plat)
            plat_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_eff)

            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drive_w, w_dec = eta_b.unsqueeze(-1) * (q.unsqueeze(-1) * e) / e_sq, (1.0 - rho) * w_mat
            pw, mw = F.relu(drive_w), F.relu(-drive_w)
            w_mat = w_dec + (w_bound - w_dec) * (pw / (1.0 + pw)) - (w_bound + w_dec) * (mw / (1.0 + mw))

            drive_b, b_dec = eta_b * q / e_sq.squeeze(-1), (1.0 - rho) * b_vec
            pb, mb = F.relu(drive_b), F.relu(-drive_b)
            b_vec = b_dec + (w_bound - b_dec) * (pb / (1.0 + pb)) - (w_bound + b_dec) * (mb / (1.0 + mb))
            max_w = torch.maximum(max_w, torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs())))

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    dw, db = w_mat - w_init.unsqueeze(0), b_vec - b_init.unsqueeze(0)
    w_drift = torch.mean(torch.sqrt(torch.sum(dw * dw, dim=(1, 2)) + torch.sum(db * db, dim=1)))
    return d_eff_out, vd_out, max_w, mean_g, w_drift


@njit(cache=True)
def _ca_single_pop_btsp_rollout_numba(
    y_ec3: np.ndarray,
    phi_all: np.ndarray,
    w_init: np.ndarray,
    b_init: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: np.ndarray,
    theta: np.ndarray,
    rho: float,
    w_bound: float,
    enable_plasticity: bool,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Numba mirror of ``_ca_single_pop_btsp_rollout_jit`` for fast full-resolution scoring."""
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
    any_eta = bool(np.any(eta > 0.0))

    for t in range(n_steps):
        for k in range(k_ch):
            pred = b_vec[k] + float(np.dot(w_mat[k], phi_all[t, k]))
            deff = y_ec3[t, k] - pred
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            d_eff_out[t, k], vd_out[t, k] = deff, v
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if enable_plasticity and any_eta and t > 4:
            step_g = 0.0
            for k in range(k_ch):
                vd_mag = np.sqrt(vd[k] * vd[k] + 1e-6)
                z_plat = 4.0 * (vd_mag - theta[k])
                g_plat = 1.0 if z_plat > 40.0 else (0.0 if z_plat < -40.0 else 1.0 / (1.0 + np.exp(-z_plat)))
                step_g += g_plat
                qk = lam_p * q[k] + one_m_p * (g_plat * d_eff_out[t, k])
                q[k] = qk
                etak = eta[k]
                if etak <= 0.0:
                    continue
                inv_esq = etak / (1.0 + float(np.dot(e[k], e[k])))
                for d in range(d_ca3):
                    drv, wdec = qk * e[k, d] * inv_esq, one_m_rho * w_mat[k, d]
                    ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
                    am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
                    wn = wdec + (w_bound - wdec) * ap - (w_bound + wdec) * am
                    w_mat[k, d] = wn
                    if abs(wn) > max_w:
                        max_w = abs(wn)
                drvb, bdec = qk * inv_esq, one_m_rho * b_vec[k]
                apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
                amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
                bn = bdec + (w_bound - bdec) * apb - (w_bound + bdec) * amb
                b_vec[k] = bn
                if abs(bn) > max_w:
                    max_w = abs(bn)
            plat_sum += step_g / float(k_ch)
            plat_cnt += 1

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    dw, db = w_mat - w_init, b_vec - b_init
    w_drift = float(np.sqrt(np.sum(dw * dw) + np.sum(db * db)))
    return d_eff_out, vd_out, max_w, mean_g, w_drift


class CASinglePopPlasticBTSP(nn.Module):
    """Genuine single-population control matched to ``CellAutonomousNeuralBTSPModel``."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.01,
    ) -> None:
        super().__init__()
        self.input_dim, self.d_node, self.d_ca3 = int(input_dim), int(d_node), int(d_ca3)
        self.w_max, self.eta_l1 = float(w_max), float(eta_l1)
        self.backbone = TwoPopNeuralBTSPModel(
            input_dim=self.input_dim, d_node=self.d_node, d_ca3=self.d_ca3, w_max=self.w_max
        )
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 0.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(0.0))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 0.0))
        self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))
        self.raw_theta = nn.Parameter(torch.full((self.input_dim,), -0.5))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.register_buffer("sig_nom", torch.ones(self.input_dim))
        self.w_bound_: float = float(w_max)
        self._whiten: Optional[Dict[str, np.ndarray]] = None
        self.telemetry_: Dict[str, float] = {}

    def param_count(self) -> int:
        p1 = self.backbone.phase1_parameters()
        p2 = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
        return int(sum(p.numel() for p in p1) + sum(p.numel() for p in p2))

    def _params_np(self) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        with torch.no_grad():
            return (
                torch.sigmoid(self.logit_lam_d).cpu().numpy().astype(np.float64),
                float(torch.sigmoid(self.logit_lam_p).item()),
                torch.sigmoid(self.logit_lam_e).cpu().numpy().astype(np.float64),
                (0.95 * torch.sigmoid(self.raw_eta)).cpu().numpy().astype(np.float64),
                (F.softplus(self.raw_theta) * self.sig_nom).cpu().numpy().astype(np.float64),
                float(0.02 * torch.sigmoid(self.raw_rho).item()),
                self.backbone.w_base.detach().cpu().numpy().astype(np.float64),
                self.backbone.b_base.detach().cpu().numpy().astype(np.float64),
            )

    def fit_two_phase(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        device: torch.device,
        p1_epochs: int = 30,
        p2_epochs: int = 45,
        seed: int = 42,
        phase1_source: Optional[TwoPopNeuralBTSPModel] = None,
    ) -> Dict[str, float]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)
        p1_val_mse = _load_or_fit_phase1_backbone(
            self.backbone, tr_wins, sel_wins, q_wins, device, p1_epochs, seed, phase1_source
        )
        with torch.no_grad():
            init_max = max(
                float(self.backbone.w_base.abs().max().item()),
                float(self.backbone.b_base.abs().max().item()),
            )
        self.w_bound_ = max(self.w_max, 1.5 * init_max)

        enc_sel = self.backbone._encode_ca3_batched(sel_wins[:, -1, :].astype(np.float32, copy=False))
        enc_q = self.backbone._encode_ca3_batched(q_wins[:, -1, :].astype(np.float32, copy=False))
        ys, ybs, _ = enc_sel
        warm_s = min(16, max(0, len(ys) // 4))
        sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
        with torch.no_grad():
            self.sig_nom.copy_(torch.from_numpy(sig_np).to(device))

        ep_y, ep_yb, ep_phi = [], [], []
        blk_pairs = [(by, byb, bph) for by, byb, bph in (enc_sel, enc_q) if len(by) >= 16]
        if blk_pairs:
            l_ep = min(192, min(len(b[0]) for b in blk_pairs))
            for b_y, b_yb, b_ph in blk_pairs:
                hop = max(32, (len(b_y) - l_ep) // 31 + 1) if len(b_y) > l_ep else 1
                for s in range(0, len(b_y) - l_ep + 1, hop):
                    ep_y.append(torch.from_numpy(b_y[s : s + l_ep].astype(np.float32)))
                    ep_yb.append(torch.from_numpy(b_yb[s : s + l_ep].astype(np.float32)))
                    ep_phi.append(torch.from_numpy(b_ph[s : s + l_ep].astype(np.float32)))

        p2_meta_mse = p1_val_mse
        if ep_y and p2_epochs > 0:
            bat_y = torch.stack(ep_y, dim=0).to(device)
            bat_yb = torch.stack(ep_yb, dim=0).to(device)
            bat_phi = torch.stack(ep_phi, dim=0).to(device)
            w_init = self.backbone.w_base.detach().to(device)
            b_init = self.backbone.b_base.detach().to(device)
            p2_params = [
                self.logit_lam_d, self.logit_lam_p, self.logit_lam_e,
                self.raw_eta, self.raw_theta, self.raw_rho,
            ]
            opt2 = torch.optim.AdamW(p2_params, lr=3e-2, weight_decay=1e-2)
            warm = min(12, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta_t = 0.95 * torch.sigmoid(self.raw_eta)
                theta_t = F.softplus(self.raw_theta) * self.sig_nom
                d_eff, _, _, _, _ = _ca_single_pop_btsp_rollout_jit(
                    bat_y, bat_phi, w_init, b_init,
                    torch.sigmoid(self.logit_lam_d), torch.sigmoid(self.logit_lam_p),
                    torch.sigmoid(self.logit_lam_e), eta_t, theta_t,
                    0.02 * torch.sigmoid(self.raw_rho), self.w_bound_, True,
                )
                mse_pl = torch.mean(d_eff[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + self.eta_l1 * torch.mean(eta_t)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        lam_d, lam_p, lam_e, eta, theta, rho, wi, bi = self._params_np()
        d_sel = _ca_single_pop_btsp_rollout_numba(
            np.ascontiguousarray(enc_sel[0], np.float64), np.ascontiguousarray(enc_sel[2], np.float64),
            wi, bi, lam_d, lam_p, lam_e, eta, theta, rho, self.w_bound_, True,
        )[0]
        d_q = _ca_single_pop_btsp_rollout_numba(
            np.ascontiguousarray(enc_q[0], np.float64), np.ascontiguousarray(enc_q[2], np.float64),
            wi, bi, lam_d, lam_p, lam_e, eta, theta, rho, self.w_bound_, True,
        )[0]
        self._whiten = _build_whitener_from_residuals([d_sel, d_q])
        self.telemetry_ = {
            "learned_eta": float(np.mean(eta)),
            "min_eta": float(np.min(eta)),
            "max_eta": float(np.max(eta)),
            "learned_theta": float(np.mean(theta)),
            "learned_rho": float(rho),
            "w_bound": float(self.w_bound_),
            "p1_val_mse": float(p1_val_mse),
            "p2_meta_mse": float(p2_meta_mse),
            "n_params": float(self.param_count()),
        }
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray, enable_plasticity: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        if self._whiten is None:
            raise RuntimeError("CASinglePopPlasticBTSP must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0, "mean_plat_gate": 0.0, "w_drift": 0.0}
        ye, _, ph = self.backbone._encode_ca3_batched(wins[:, -1, :].astype(np.float32, copy=False))
        lam_d, lam_p, lam_e, eta, theta, rho, wi, bi = self._params_np()
        d_eff, _, max_w, mean_g, w_drift = _ca_single_pop_btsp_rollout_numba(
            np.ascontiguousarray(ye, np.float64), np.ascontiguousarray(ph, np.float64),
            wi, bi, lam_d, lam_p, lam_e, eta, theta, rho, self.w_bound_, bool(enable_plasticity),
        )
        sc = np.linalg.norm((d_eff - self._whiten["mu_d"][None, :]) @ self._whiten["w_d"], axis=1).astype(np.float32)
        return sc, {"max_abs_w": float(max_w), "mean_plat_gate": float(mean_g), "w_drift": float(w_drift)}


@njit(cache=True)
def step_v1_numba(
    ye: np.ndarray, yb: np.ndarray, ph: np.ndarray,
    e: np.ndarray, vd: np.ndarray, q: np.ndarray, w_pl: np.ndarray, b_pl: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray, eta: float, theta: float, rho: float, w_max: float,
    mu_d: np.ndarray, w_d: np.ndarray,
) -> float:
    """Single-step (B=1) causal NeuralBTSP update + spectral score for latency benchmarking."""
    k_ch, d_ca3 = ph.shape
    n_st, n_pl = 0.0, 0.0
    dst_r, dpl_r = np.empty(k_ch), np.empty(k_ch)
    for k in range(k_ch):
        dst = ye[k] - yb[k]
        dot_w = b_pl[k]
        for d in range(d_ca3):
            dot_w += w_pl[k, d] * ph[k, d]
        dpl = dst - dot_w
        dst_r[k], dpl_r[k] = dst, dpl
        n_st += dst * dst
        n_pl += dpl * dpl
    zm = 6.0 * (n_st - n_pl)
    mg = 1.0 if zm > 40.0 else (0.0 if zm < -40.0 else 1.0 / (1.0 + np.exp(-zm)))
    vd_sq = 0.0
    deff = np.empty(k_ch)
    for k in range(k_ch):
        de = (1.0 - mg) * dst_r[k] + mg * dpl_r[k]
        deff[k] = de - mu_d[k]
        v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * de
        vd[k] = v
        vd_sq += v * v
        for d in range(d_ca3):
            e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * ph[k, d]
    zp = 4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta)
    gp = 1.0 if zp > 40.0 else (0.0 if zp < -40.0 else 1.0 / (1.0 + np.exp(-zp)))
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho
    for k in range(k_ch):
        qk = lam_p * q[k] + one_m_p * (gp * dpl_r[k])
        q[k] = qk
        esq = 1.0
        for d in range(d_ca3):
            esq += e[k, d] * e[k, d]
        inv_esq = eta / esq
        for d in range(d_ca3):
            drv, wd = qk * e[k, d] * inv_esq, one_m_rho * w_pl[k, d]
            ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
            am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
            w_pl[k, d] = wd + (w_max - wd) * ap - (w_max + wd) * am
        drvb, bd = qk * inv_esq, one_m_rho * b_pl[k]
        apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
        amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
        b_pl[k] = bd + (w_max - bd) * apb - (w_max + bd) * amb
    z = w_d @ deff
    return float(np.sqrt(np.dot(z, z)))


@njit(cache=True)
def step_ca_numba(
    ye: np.ndarray, yb: np.ndarray, ph: np.ndarray,
    e: np.ndarray, vd: np.ndarray, q: np.ndarray, w_pl: np.ndarray, b_pl: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray, eta: np.ndarray, theta: np.ndarray, rho: float, w_max: float,
    mu_d: np.ndarray, w_d: np.ndarray,
) -> float:
    """Single-step (B=1) causal CA-NeuralBTSP update + spectral score for latency benchmarking."""
    k_ch, d_ca3 = ph.shape
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho
    deff = np.empty(k_ch)
    for k in range(k_ch):
        dst = ye[k] - yb[k]
        dot_w = b_pl[k]
        for d in range(d_ca3):
            dot_w += w_pl[k, d] * ph[k, d]
        dpl = dst - dot_w
        zm = 6.0 * (dst * dst - dpl * dpl)
        mg = 1.0 if zm > 40.0 else (0.0 if zm < -40.0 else 1.0 / (1.0 + np.exp(-zm)))
        de = (1.0 - mg) * dst + mg * dpl
        deff[k] = de - mu_d[k]
        v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * de
        vd[k] = v
        for d in range(d_ca3):
            e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * ph[k, d]
        zp = 4.0 * (np.sqrt(v * v + 1e-6) - theta[k])
        gp = 1.0 if zp > 40.0 else (0.0 if zp < -40.0 else 1.0 / (1.0 + np.exp(-zp)))
        qk = lam_p * q[k] + one_m_p * (gp * dpl)
        q[k] = qk
        esq = 1.0
        for d in range(d_ca3):
            esq += e[k, d] * e[k, d]
        inv_esq = eta[k] / esq
        for d in range(d_ca3):
            drv, wd = qk * e[k, d] * inv_esq, one_m_rho * w_pl[k, d]
            ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
            am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
            w_pl[k, d] = wd + (w_max - wd) * ap - (w_max + wd) * am
        drvb, bd = qk * inv_esq, one_m_rho * b_pl[k]
        apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
        amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
        b_pl[k] = bd + (w_max - bd) * apb - (w_max + bd) * amb
    z = w_d @ deff
    return float(np.sqrt(np.dot(z, z)))


@njit(cache=True)
def step_nlms_numba(yt: np.ndarray, w: np.ndarray, b: np.ndarray, mu: float, mu_d: np.ndarray, w_d: np.ndarray) -> float:
    """Single-step (B=1) causal Online LOO NLMS update + spectral score."""
    k_ch = len(yt)
    norm_all = 1.0 + float(np.dot(yt, yt))
    err_v = np.empty(k_ch)
    for k in range(k_ch):
        err = yt[k] - (b[k] + float(np.dot(w[k], yt)))
        err_v[k] = err - mu_d[k]
        step = mu * err / max(1.0, norm_all - yt[k] * yt[k])
        w[k] += step * yt
        w[k, k] = 0.0
        b[k] += step
    z = w_d @ err_v
    return float(np.sqrt(np.dot(z, z)))


@njit(cache=True)
def step_rls_numba(yt: np.ndarray, w_aug: np.ndarray, p_all: np.ndarray, lam: float, mu_d: np.ndarray, w_d: np.ndarray) -> float:
    """Single-step (B=1) causal Online LOO RLS update + spectral score."""
    k_ch = len(yt)
    inv_lam, tr_max = 1.0 / lam, 2.0 * float(k_ch)
    phi_k, err_v = np.empty(k_ch), np.empty(k_ch)
    for k in range(k_ch):
        pos = 0
        for j in range(k_ch):
            if j != k:
                phi_k[pos] = yt[j]
                pos += 1
        phi_k[k_ch - 1] = 1.0
        err = yt[k] - float(np.dot(w_aug[k], phi_k))
        err_v[k] = err - mu_d[k]
        _rls_rank1_step(p_all[k], w_aug[k], phi_k, err, lam, inv_lam, tr_max)
    z = w_d @ err_v
    return float(np.sqrt(np.dot(z, z)))


__all__ = [
    "CASinglePopPlasticBTSP",
    "_ca_single_pop_btsp_rollout_jit",
    "_ca_single_pop_btsp_rollout_numba",
    "alarm_episode_stats",
    "step_ca_numba",
    "step_nlms_numba",
    "step_rls_numba",
    "step_v1_numba",
]
