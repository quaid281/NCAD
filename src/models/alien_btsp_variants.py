"""Parsimonious Strictly Causal Variants of Cell-Autonomous Neural BTSP.

Implements four mathematically clean variants sharing the exact frozen Phase-1
Leave-One-Out CA3 encoder and checkpoint interface of ``CellAutonomousNeuralBTSPModel``:
  1. ``CauchyGateBTSP``: Scale-normalized redescending Cauchy influence gate
     ``psi_k(d) = d / (1 + (d / c_k)^2)``, ``c_k = softplus(raw_c) * sigma_nom_k``.
  2. ``NatGradBTSP``: Shared ``d_ca3 x d_ca3`` Sherman-Morrison inverse Gram
     metric ``P_t`` over channel-pooled eligibility ``e_bar``, preconditioning
     ``P_t @ e_{t,k}`` in ``O(K d_ca3^2)`` with strict SPD and trace bounds.
  3. ``CauchyNatGradBTSP``: Redescending Cauchy gate + natural-gradient ``P_t``.
  4. ``CauchyStudentTBTSP``: Redescending Cauchy gate + outlier-gated causal
     per-channel variance plasticity ``sigma2_{t,k}`` (updated strictly after
     scoring step ``t``) + hijacker-immune Student-t log-predictive surprise
     ``s_t = sum_k log(1 + (d_eff_{t,k})^2 / (nu * sigma2_{t,k}))`` replacing ``W_d``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals

Phase1Source = Union[TwoPopNeuralBTSPModel, CellAutonomousNeuralBTSPModel]


def cauchy_influence(d: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-normalized redescending Cauchy influence ``psi(d) = d / (1 + (d / c)^2)``."""
    r = d / c
    w = 1.0 / (1.0 + r * r)
    return d * w, w


@torch.jit.script
def _mm_step_jit(v: torch.Tensor, drv: torch.Tensor, one_m_rho: torch.Tensor, w_max: float) -> torch.Tensor:
    """Bounded Milstein-Magee saturating weight step strictly inside ``[-w_max, +w_max]``."""
    ap = F.relu(drv)
    ap = ap / (1.0 + ap)
    am = F.relu(-drv)
    am = am / (1.0 + am)
    vd = one_m_rho * v
    return vd + (w_max - vd) * ap - (w_max + vd) * am


@njit(cache=True)
def _sig_nb(z: float) -> float:
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


@njit(cache=True)
def _mm_step_nb(v: float, drv: float, one_m_rho: float, w_max: float) -> float:
    ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
    am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
    vd = one_m_rho * v
    return vd + (w_max - vd) * ap - (w_max + vd) * am


@torch.jit.script
def _alien_btsp_rollout_jit(
    y_ec3: torch.Tensor, y_base: torch.Tensor, phi_all: torch.Tensor,
    lam_d: torch.Tensor, lam_p: torch.Tensor, lam_e: torch.Tensor,
    eta: torch.Tensor, theta: torch.Tensor, c_scale: torch.Tensor,
    rho: torch.Tensor, beta: torch.Tensor, sig_nom_sq: torch.Tensor,
    alpha_var: torch.Tensor, nu: torch.Tensor, w_max: float,
    enable_plasticity: bool, use_cauchy: bool, use_natgrad: bool, use_student_t: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified strictly causal TorchScript rollout for the four alien BTSP variants."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3, dev, dtp = phi_all.shape[3], y_ec3.device, y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    w_pl = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    b_pl = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    eye_d = torch.eye(d_ca3, device=dev, dtype=dtp)
    p_mat = eye_d.unsqueeze(0).expand(bsz, d_ca3, d_ca3).clone()
    max_tr = 2.0 * float(d_ca3)
    sig_floor = sig_nom_sq.view(1, k_ch)
    sigma2 = sig_floor.expand(bsz, k_ch).clone()
    d_eff_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    vd_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    d_pl_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    score_out = torch.empty((bsz, n_steps), device=dev, dtype=dtp) if use_student_t else torch.zeros((bsz, 1), device=dev, dtype=dtp)
    sigma2_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp) if use_student_t else torch.zeros((bsz, 1, 1), device=dev, dtype=dtp)
    lam_d_b, lam_e_b = lam_d.view(1, k_ch), lam_e.view(1, 1, d_ca3)
    eta_b, theta_b, c_b = eta.view(1, k_ch), theta.view(1, k_ch), c_scale.view(1, k_ch)
    one_m_rho = 1.0 - rho
    max_w, gate_sum, gate_cnt = torch.zeros((), device=dev, dtype=dtp), torch.zeros((), device=dev, dtype=dtp), 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_st = y_ec3[:, t, :] - y_base[:, t, :]
        d_pl = d_st - (torch.sum(w_pl * phi_t, dim=-1) + b_pl)

        mix_g = torch.sigmoid(torch.clamp(6.0 * (d_st * d_st - d_pl * d_pl), -40.0, 40.0))
        d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff
        d_eff_out[:, t, :], vd_out[:, t, :], d_pl_out[:, t, :] = d_eff, vd, d_pl

        # Strictly causal scoring at step t uses sigma2_{t} from steps 0..t-1
        if use_student_t:
            sigma2_out[:, t, :] = sigma2
            score_out[:, t] = torch.sum(torch.log1p((d_eff * d_eff) / (nu * sigma2)), dim=-1)

        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t

        # All plasticity (weights, metric P_t, variance sigma2) updated strictly AFTER step t scoring
        if enable_plasticity and t > 4:
            if use_cauchy:
                r_pl = d_pl / c_b
                w_c = 1.0 / (1.0 + r_pl * r_pl)
                err_drive = d_pl * w_c
                gate_sum = gate_sum + torch.mean(w_c)
            else:
                g_plat = torch.sigmoid(torch.clamp(4.0 * (torch.sqrt(vd * vd + 1e-6) - theta_b), -40.0, 40.0))
                err_drive = g_plat * d_pl
                gate_sum = gate_sum + torch.mean(g_plat)
            gate_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * err_drive

            if use_natgrad:
                e_bar = torch.mean(e, dim=1)
                pe = torch.bmm(p_mat, e_bar.unsqueeze(-1)).squeeze(-1)
                denom_p = beta + torch.sum(e_bar * pe, dim=-1)
                k_vec = pe / denom_p.unsqueeze(-1)
                p_sm = (p_mat - k_vec.unsqueeze(-1) * pe.unsqueeze(-2)) / beta
                p_sym = 0.5 * (p_sm + p_sm.transpose(1, 2))
                tr_p = torch.diagonal(p_sym, dim1=1, dim2=2).sum(dim=-1)
                scale_p = torch.clamp(max_tr / (tr_p + 1e-8), max=1.0).view(bsz, 1, 1)
                p_mat = scale_p * p_sym + 1e-3 * eye_d.unsqueeze(0)
                g_e = torch.bmm(e, p_mat)
                e_sq = torch.sum(e * g_e, dim=-1, keepdim=True) + 1.0
            else:
                g_e = e
                e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0

            w_pl = _mm_step_jit(w_pl, eta_b.unsqueeze(-1) * (q.unsqueeze(-1) * g_e) / e_sq, one_m_rho, w_max)
            b_pl = _mm_step_jit(b_pl, eta_b * q / e_sq.squeeze(-1), one_m_rho, w_max)
            max_w = torch.maximum(max_w, torch.maximum(torch.max(w_pl.abs()), torch.max(b_pl.abs())))

            if use_student_t:
                d_eff_v = d_eff.detach()
                r_v = d_eff_v / c_b.detach()
                w_v = 1.0 / (1.0 + r_v * r_v)
                sv = alpha_var * w_v
                sigma2 = torch.maximum((1.0 - sv) * sigma2 + sv * (w_v * d_eff_v * d_eff_v), sig_floor)

    mean_g = gate_sum / float(gate_cnt) if gate_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    return d_eff_out, vd_out, d_pl_out, score_out, sigma2_out, p_mat, max_w, mean_g


@njit(cache=True)
def _alien_btsp_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: np.ndarray, theta: np.ndarray, c_scale: np.ndarray,
    rho: float, beta: float, sig_nom_sq: np.ndarray,
    alpha_var: float, nu: float, w_max: float,
    enable_plasticity: bool, use_cauchy: bool, use_natgrad: bool, use_student_t: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Numba mirror of ``_alien_btsp_rollout_jit`` for fast full-resolution inference."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]

    e, w_pl = np.zeros((k_ch, d_ca3), dtype=np.float64), np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd, q, b_pl = np.zeros(k_ch, dtype=np.float64), np.zeros(k_ch, dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    p_mat, p_tmp = np.eye(d_ca3, dtype=np.float64), np.empty((d_ca3, d_ca3), dtype=np.float64)
    e_bar, pe, g_vec = np.empty(d_ca3, dtype=np.float64), np.empty(d_ca3, dtype=np.float64), np.empty(d_ca3, dtype=np.float64)
    max_tr, sigma2 = 2.0 * float(d_ca3), sig_nom_sq.copy()
    d_eff_out, vd_out, d_pl_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    score_out = np.empty(n_steps, dtype=np.float64) if use_student_t else np.zeros(1, dtype=np.float64)
    sigma2_out = np.empty((n_steps, k_ch), dtype=np.float64) if use_student_t else np.zeros((1, 1), dtype=np.float64)
    max_w, gate_sum, gate_cnt = 0.0, 0.0, 0
    one_m_p, one_m_rho, inv_k = 1.0 - lam_p, 1.0 - rho, 1.0 / float(k_ch)
    inv_beta = 1.0 / beta if use_natgrad else 1.0

    for t in range(n_steps):
        sc_t = 0.0
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_pl[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            mix_g = _sig_nb(6.0 * (dst * dst - dpl * dpl))
            deff = (1.0 - mix_g) * dst + mix_g * dpl
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k] = deff, v, dpl

            if use_student_t:
                s2k = sigma2[k]
                sigma2_out[t, k] = s2k
                sc_t += np.log1p((deff * deff) / (nu * s2k))

            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if use_student_t:
            score_out[t] = sc_t

        if enable_plasticity and t > 4:
            if use_natgrad:
                for d in range(d_ca3):
                    s = 0.0
                    for k in range(k_ch):
                        s += e[k, d]
                    e_bar[d] = s * inv_k
                denom_p = beta
                for i in range(d_ca3):
                    s = 0.0
                    for j in range(d_ca3):
                        s += p_mat[i, j] * e_bar[j]
                    pe[i] = s
                    denom_p += e_bar[i] * s
                inv_dp, tr_p = 1.0 / denom_p, 0.0
                for i in range(d_ca3):
                    ki = pe[i] * inv_dp
                    for j in range(d_ca3):
                        p_tmp[i, j] = (p_mat[i, j] - ki * pe[j]) * inv_beta
                    tr_p += p_tmp[i, i]
                scale_p = min(1.0, max_tr / (tr_p + 1e-8))
                for i in range(d_ca3):
                    for j in range(i, d_ca3):
                        v_sym = 0.5 * scale_p * (p_tmp[i, j] + p_tmp[j, i]) + (1e-3 if i == j else 0.0)
                        p_mat[i, j], p_mat[j, i] = v_sym, v_sym

            step_g_sum = 0.0
            for k in range(k_ch):
                dpl_k = d_pl_out[t, k]
                if use_cauchy:
                    r_pl = dpl_k / c_scale[k]
                    gk = 1.0 / (1.0 + r_pl * r_pl)
                    err_drive = dpl_k * gk
                else:
                    gk = _sig_nb(4.0 * (np.sqrt(vd[k] * vd[k] + 1e-6) - theta[k]))
                    err_drive = gk * dpl_k
                step_g_sum += gk
                qk = lam_p * q[k] + one_m_p * err_drive
                q[k] = qk

                etak = eta[k]
                if etak > 0.0:
                    esq = 1.0
                    if use_natgrad:
                        for i in range(d_ca3):
                            s = 0.0
                            for j in range(d_ca3):
                                s += p_mat[i, j] * e[k, j]
                            g_vec[i] = s
                            esq += e[k, i] * s
                    else:
                        for d in range(d_ca3):
                            ekd = e[k, d]
                            g_vec[d] = ekd
                            esq += ekd * ekd

                    inv_esq = etak / esq
                    for d in range(d_ca3):
                        wn = _mm_step_nb(w_pl[k, d], qk * g_vec[d] * inv_esq, one_m_rho, w_max)
                        w_pl[k, d] = wn
                        if abs(wn) > max_w:
                            max_w = abs(wn)
                    bn = _mm_step_nb(b_pl[k], qk * inv_esq, one_m_rho, w_max)
                    b_pl[k] = bn
                    if abs(bn) > max_w:
                        max_w = abs(bn)

                if use_student_t:
                    deff_k = d_eff_out[t, k]
                    r_v = deff_k / c_scale[k]
                    w_v = 1.0 / (1.0 + r_v * r_v)
                    sv = alpha_var * w_v
                    s2_new = (1.0 - sv) * sigma2[k] + sv * (w_v * deff_k * deff_k)
                    fl = sig_nom_sq[k]
                    sigma2[k] = s2_new if s2_new > fl else fl

            gate_sum += step_g_sum * inv_k
            gate_cnt += 1

    mean_g = gate_sum / float(gate_cnt) if gate_cnt > 0 else 0.0
    return d_eff_out, vd_out, d_pl_out, score_out, sigma2_out, p_mat, max_w, mean_g


class _AlienBTSPBase(nn.Module):
    """Shared Phase-1 encoder, Phase-2 BPTT engine, and causal scoring base for alien BTSP variants."""

    use_cauchy: bool = False
    use_natgrad: bool = False
    use_student_t: bool = False

    def __init__(
        self, input_dim: int, d_node: int = 16, d_ca3: int = 24,
        w_max: float = 2.5, eta_l1: float = 0.01, gain_floor: float = 0.0, allow_self: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim, self.d_node, self.d_ca3 = int(input_dim), int(d_node), int(d_ca3)
        self.w_max, self.eta_l1, self.gain_floor = float(w_max), float(eta_l1), float(gain_floor)
        self.allow_self = bool(allow_self)

        self.backbone = TwoPopNeuralBTSPModel(
            input_dim=self.input_dim, d_node=self.d_node, d_ca3=self.d_ca3,
            w_max=self.w_max, allow_self=self.allow_self,
        )
        self.logit_lam_p = nn.Parameter(torch.tensor(0.0))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 0.0))
        self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.register_buffer("sig_nom", torch.ones(self.input_dim))

        # Allocate mechanism-specific parameters only when active (zero dead parameters)
        self.raw_c: Optional[nn.Parameter] = nn.Parameter(torch.tensor(2.0)) if self.use_cauchy else None
        self.logit_lam_d: Optional[nn.Parameter] = None if self.use_cauchy else nn.Parameter(torch.full((self.input_dim,), 0.4))
        self.raw_theta: Optional[nn.Parameter] = None if self.use_cauchy else nn.Parameter(torch.full((self.input_dim,), -0.5))
        self.logit_beta: Optional[nn.Parameter] = nn.Parameter(torch.tensor(2.2)) if self.use_natgrad else None
        self.logit_alpha_var: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-1.4)) if self.use_student_t else None
        self.raw_nu: Optional[nn.Parameter] = nn.Parameter(torch.tensor(1.5)) if self.use_student_t else None

        self._whiten_pl: Optional[Dict[str, Any]] = None
        self._whiten_nopl: Optional[Dict[str, Any]] = None
        self._is_fit: bool = False
        self.w_skill_: float = 0.0
        self.telemetry_: Dict[str, float] = {}

    def _p2_parameters(self) -> list[nn.Parameter]:
        opt = (self.raw_c, self.logit_lam_d, self.raw_theta, self.logit_beta, self.logit_alpha_var, self.raw_nu)
        return [self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_rho, *[p for p in opt if p is not None]]

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.backbone.phase1_parameters() + self._p2_parameters()))

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone.encode_ca3(x_seq)

    def load_phase1_from(self, phase1_source: Phase1Source, device: torch.device) -> float:
        """Load an exact host-CPU-detached Phase-1 checkpoint from CA-NeuralBTSP or TwoPopNeuralBTSPModel."""
        src = phase1_source.backbone if isinstance(phase1_source, CellAutonomousNeuralBTSPModel) else phase1_source
        assert src.x_mu_ is not None and src.x_sd_ is not None
        snap = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
        self.backbone.load_state_dict({k: v.to(device) for k, v in snap.items()})
        self.backbone.x_mu_, self.backbone.x_sd_ = src.x_mu_.copy(), src.x_sd_.copy()
        self.allow_self = self.backbone.allow_self = bool(src.allow_self)
        tel = phase1_source.telemetry_ if phase1_source.telemetry_ else src.telemetry_
        return float(tel.get("p1_val_mse", 0.0))

    def _rollout_tensors(self, device: torch.device) -> Tuple[torch.Tensor, ...]:
        z_k = torch.zeros(self.input_dim, device=device, dtype=torch.float32)
        lam_d = torch.sigmoid(self.logit_lam_d) if self.logit_lam_d is not None else z_k
        lam_p, lam_e = torch.sigmoid(self.logit_lam_p), torch.sigmoid(self.logit_lam_e)
        eta = 0.95 * torch.sigmoid(self.raw_eta)
        theta = F.softplus(self.raw_theta) * self.sig_nom if self.raw_theta is not None else z_k
        c_scale = (F.softplus(self.raw_c) * self.sig_nom + 1e-6) if self.raw_c is not None else torch.ones_like(z_k)
        rho = 0.02 * torch.sigmoid(self.raw_rho)
        beta = (0.90 + 0.0995 * torch.sigmoid(self.logit_beta)) if self.logit_beta is not None else torch.tensor(0.99, device=device)
        sig_nom_sq = self.sig_nom * self.sig_nom
        alpha_var = (0.05 * torch.sigmoid(self.logit_alpha_var)) if self.logit_alpha_var is not None else torch.tensor(0.01, device=device)
        nu = (2.0 + F.softplus(self.raw_nu)) if self.raw_nu is not None else torch.tensor(3.0, device=device)
        return lam_d, lam_p, lam_e, eta, theta, c_scale, rho, beta, sig_nom_sq, alpha_var, nu

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        with torch.no_grad():
            lam_d, lam_p, lam_e, eta, theta, c_sc, rho, beta, sig2, a_var, nu = self._rollout_tensors(self.sig_nom.device)
            eta_eff = (eta if enable_plasticity else torch.zeros_like(eta)).cpu().numpy().astype(np.float64)
            args = (
                lam_d.cpu().numpy().astype(np.float64), float(lam_p.item()), lam_e.cpu().numpy().astype(np.float64),
                eta_eff, theta.cpu().numpy().astype(np.float64), c_sc.cpu().numpy().astype(np.float64),
                float(rho.item()), float(beta.item()), sig2.cpu().numpy().astype(np.float64),
                float(a_var.item()), float(nu.item()),
            )
        return _alien_btsp_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64), np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64), *args, self.w_max,
            bool(enable_plasticity and np.any(eta_eff > 0.0)), self.use_cauchy, self.use_natgrad, self.use_student_t,
        )

    def fit_two_phase(
        self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
        p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42, phase1_source: Optional[Phase1Source] = None,
    ) -> Dict[str, float]:
        """Load (or train) frozen Phase-1 LOO CA3 encoder, then meta-learn Phase-2 plasticity on ``(sel, q)``."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)

        if phase1_source is not None:
            p1_val_mse = self.load_phase1_from(phase1_source, device)
        else:
            tel1 = self.backbone.fit_two_phase(tr_wins, sel_wins, q_wins, device, p1_epochs=p1_epochs, p2_epochs=1, seed=seed)
            p1_val_mse = float(tel1["p1_val_mse"])
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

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
            bat_y, bat_yb, bat_phi = torch.stack(ep_y).to(device), torch.stack(ep_yb).to(device), torch.stack(ep_phi).to(device)
            p2_params = self._p2_parameters()
            opt2 = torch.optim.AdamW(p2_params, lr=3e-2, weight_decay=1e-2)
            warm = min(12, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                t_args = self._rollout_tensors(device)
                d_eff, _, d_pl, _, sig2_tr, _, _, _ = _alien_btsp_rollout_jit(
                    bat_y, bat_yb, bat_phi, *t_args, self.w_max, True,
                    self.use_cauchy, self.use_natgrad, self.use_student_t,
                )
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + self.eta_l1 * torch.mean(t_args[3])
                if self.use_student_t:
                    nu_t, d_det, s2_w = t_args[10], d_eff[:, warm:].detach(), sig2_tr[:, warm:]
                    nll = (
                        0.5 * torch.log(nu_t * s2_w)
                        + 0.5 * (nu_t + 1.0) * torch.log1p((d_det * d_det) / (nu_t * s2_w))
                        - torch.lgamma(0.5 * (nu_t + 1.0)) + torch.lgamma(0.5 * nu_t)
                    )
                    loss2 = loss2 + 0.1 * torch.mean(nll)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        runs_pl = [self._rollout_np(*enc, enable_plasticity=True) for enc in (enc_sel, enc_q)]
        if not self.use_student_t:
            runs_nopl = [self._rollout_np(*enc, enable_plasticity=False) for enc in (enc_sel, enc_q)]
            self._whiten_pl = _build_whitener_from_residuals([r[0] for r in runs_pl], gain_floor=self.gain_floor)
            self._whiten_nopl = _build_whitener_from_residuals([r[0] for r in runs_nopl], gain_floor=self.gain_floor)
        else:
            self._whiten_pl, self._whiten_nopl = None, None

        y_ref = np.concatenate([e[0][min(16, len(e[0]) // 4) :] for e in (enc_sel, enc_q)], axis=0)
        p_ref = np.concatenate([r[2][min(16, len(r[2]) // 4) :] for r in runs_pl], axis=0)
        self.w_skill_ = float(np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0))
        self._is_fit = True

        with torch.no_grad():
            t_args = self._rollout_tensors(device)
            tel: Dict[str, float] = {
                "learned_eta": float(t_args[3].mean().item()), "w_skill_r2": self.w_skill_,
                "p1_val_mse": p1_val_mse, "p2_meta_mse": p2_meta_mse, "n_params": float(self.param_count()),
            }
            if self.use_cauchy and self.raw_c is not None:
                tel["learned_c_scale"] = float(F.softplus(self.raw_c).item())
            else:
                tel["learned_theta"] = float(t_args[4].mean().item())
            if self.use_natgrad:
                tel["learned_beta"] = float(t_args[7].item())
            if self.use_student_t:
                tel["learned_alpha_var"], tel["learned_nu"] = float(t_args[9].item()), float(t_args[10].item())
        self.telemetry_ = tel
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray, enable_plasticity: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        """Score a block strictly causally using the variant's canonical readout."""
        if not self._is_fit:
            raise RuntimeError(f"{type(self).__name__} must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0, "mean_plat_gate": 0.0, "missing_rate": 0.0}

        x_raw = wins[:, -1, :].astype(np.float32, copy=False)
        ye, yb, ph = self.backbone._encode_ca3_batched(x_raw)
        d_eff, _, _, sc_t, sig2_tr, p_mat, max_w, mean_g = self._rollout_np(ye, yb, ph, enable_plasticity=enable_plasticity)
        info: Dict[str, float] = {
            "max_abs_w": float(max_w), "mean_plat_gate": float(mean_g),
            "missing_rate": float(np.mean(~np.isfinite(x_raw))),
        }
        if self.use_natgrad:
            info["min_eig_p"] = float(np.linalg.eigvalsh(p_mat).min())
        if self.use_student_t:
            info["mean_sigma2"] = float(np.mean(sig2_tr))
            return sc_t.astype(np.float32), info
        wh = self._whiten_pl if enable_plasticity else self._whiten_nopl
        assert wh is not None
        sc_d = np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
        return sc_d, info


class CauchyGateBTSP(_AlienBTSPBase):
    """Idea #1: Cell-autonomous BTSP with scale-normalized redescending Cauchy influence gate."""
    use_cauchy, use_natgrad, use_student_t = True, False, False


class NatGradBTSP(_AlienBTSPBase):
    """Idea #2: Cell-autonomous BTSP with shared ``d_ca3 x d_ca3`` Sherman-Morrison metric ``P_t``."""
    use_cauchy, use_natgrad, use_student_t = False, True, False


class CauchyNatGradBTSP(_AlienBTSPBase):
    """Idea #1 + #2: Redescending Cauchy influence gate + shared ``d_ca3 x d_ca3`` metric ``P_t``."""
    use_cauchy, use_natgrad, use_student_t = True, True, False


class CauchyStudentTBTSP(_AlienBTSPBase):
    """Idea #1 + #3: Redescending Cauchy gate + outlier-gated variance plasticity + Student-t surprise."""
    use_cauchy, use_natgrad, use_student_t = True, False, True


__all__ = [
    "CauchyGateBTSP", "CauchyNatGradBTSP", "CauchyStudentTBTSP", "NatGradBTSP",
    "_alien_btsp_rollout_jit", "_alien_btsp_rollout_numba", "cauchy_influence",
]
