"""Standalone Architectural Component Ablations for TwoPopNeuralBTSPModel.

Implements 7 zero-confound standalone ablations reusing ``TwoPopNeuralBTSPModel``
primitives (shared Phase-1 checkpoint per stream and seed for variants 1-5 and 7):
  1. Full           : TwoPopNeuralBTSPModel standalone (enable_plasticity=True).
  2. NoPlasticity   : Same model with plasticity disabled (eta == 0).
  3. PlasticOnly    : Forces mix_g = 1.0 (d_eff == d_pl; single plastic pop).
  4. NoPlateauGate  : Forces g_plat = 1.0 (always-on plasticity, no gate).
  5. UnboundedLMS   : Linear Hebbian/LMS update w_dec + drive_w (1e6 overflow cap).
  6. LinearLOO      : Pure linear off-diagonal LOO CA3 encoder (no node/ca3 MLPs).
  7. FixedBiophys   : Skips Phase-2 BPTT meta-learning (initial biophys params).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _btsp_rollout_jit,
    _build_whitener_from_residuals,
    _uni_ema_traces_jit,
    _uni_ema_traces_numba,
)

ABLATION_VARIANTS: tuple[str, ...] = (
    "Full", "NoPlasticity", "PlasticOnly", "NoPlateauGate", "UnboundedLMS", "LinearLOO", "FixedBiophys"
)
_SHARED_P1_VARIANTS: tuple[str, ...] = (
    "Full", "NoPlasticity", "PlasticOnly", "NoPlateauGate", "UnboundedLMS", "FixedBiophys"
)


@torch.jit.script
def _btsp_ablation_rollout_jit(
    y_ec3: torch.Tensor, y_base: torch.Tensor, phi_all: torch.Tensor,
    lam_d: torch.Tensor, lam_p: torch.Tensor, lam_e: torch.Tensor,
    eta: torch.Tensor, theta: torch.Tensor, rho: torch.Tensor, w_max: float,
    enable_plasticity: bool, plastic_only: bool, no_plateau_gate: bool, unbounded_lms: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameterized TorchScript BTSP rollout supporting component ablations."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3, dev, dtp = phi_all.shape[3], y_ec3.device, y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    w_pl_mat = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    b_btsp = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    d_eff_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    vd_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    d_pl_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)

    lam_d_b, lam_e_b = lam_d.view(1, k_ch), lam_e.view(1, 1, d_ca3)
    max_w = torch.zeros((), device=dev, dtype=dtp)
    plat_sum = torch.zeros((), device=dev, dtype=dtp)
    plat_cnt = 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_st = y_ec3[:, t, :] - y_base[:, t, :]
        d_pl = d_st - (torch.sum(w_pl_mat * phi_t, dim=-1) + b_btsp)
        if plastic_only:
            d_eff = d_pl
        else:
            n_st = torch.sum(d_st * d_st, dim=-1, keepdim=True)
            n_pl = torch.sum(d_pl * d_pl, dim=-1, keepdim=True)
            mix_g = torch.sigmoid(6.0 * (n_st - n_pl))
            d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl

        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff
        d_eff_out[:, t, :], vd_out[:, t, :], d_pl_out[:, t, :] = d_eff, vd, d_pl
        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t

        if enable_plasticity and t > 4:
            if no_plateau_gate:
                g_plat = torch.ones((bsz, 1), device=dev, dtype=dtp)
            else:
                vd_rms = torch.sqrt(torch.mean(vd * vd, dim=-1, keepdim=True) + 1e-6)
                g_plat = torch.sigmoid(4.0 * (vd_rms - theta))
            plat_sum = plat_sum + torch.mean(g_plat)
            plat_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)

            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drive_w = eta * (q.unsqueeze(-1) * e) / e_sq
            w_dec = (1.0 - rho) * w_pl_mat
            drive_b = eta * q / e_sq.squeeze(-1)
            b_dec = (1.0 - rho) * b_btsp
            if unbounded_lms:
                w_pl_mat = torch.clamp(w_dec + drive_w, -1.0e6, 1.0e6)
                b_btsp = torch.clamp(b_dec + drive_b, -1.0e6, 1.0e6)
            else:
                pw, mw = F.relu(drive_w), F.relu(-drive_w)
                ap, am = pw / (1.0 + pw), mw / (1.0 + mw)
                w_pl_mat = w_dec + (w_max - w_dec) * ap - (w_max + w_dec) * am
                pb, mb = F.relu(drive_b), F.relu(-drive_b)
                apb, amb = pb / (1.0 + pb), mb / (1.0 + mb)
                b_btsp = b_dec + (w_max - b_dec) * apb - (w_max + b_dec) * amb
            step_max = torch.maximum(torch.max(w_pl_mat.abs()), torch.max(b_btsp.abs()))
            max_w = torch.maximum(max_w, step_max)

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


@njit(cache=True)
def _btsp_ablation_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: float, theta: float, rho: float, w_max: float,
    enable_plasticity: bool, plastic_only: bool, no_plateau_gate: bool, unbounded_lms: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Numba mirror of ``_btsp_ablation_rollout_jit`` for full-resolution scoring."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd, q = np.zeros(k_ch, dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    w_pl_mat = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_btsp = np.zeros(k_ch, dtype=np.float64)
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    vd_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)

    max_w, plat_sum, plat_cnt = 0.0, 0.0, 0
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho
    d_st_row, d_pl_row = np.empty(k_ch, dtype=np.float64), np.empty(k_ch, dtype=np.float64)

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl_mat[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            d_st_row[k], d_pl_row[k] = dst, dpl
            n_st += dst * dst
            n_pl += dpl * dpl

        z_mix = 6.0 * (n_st - n_pl)
        mix_g = 1.0 if (plastic_only or z_mix > 40.0) else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
        vd_sq = 0.0
        for k in range(k_ch):
            deff = d_pl_row[k] if plastic_only else ((1.0 - mix_g) * d_st_row[k] + mix_g * d_pl_row[k])
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k] = deff, v, d_pl_row[k]
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if enable_plasticity and eta > 0.0 and t > 4:
            z_plat = 4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta)
            g_plat = 1.0 if (no_plateau_gate or z_plat > 40.0) else (0.0 if z_plat < -40.0 else 1.0 / (1.0 + np.exp(-z_plat)))
            plat_sum += g_plat
            plat_cnt += 1
            for k in range(k_ch):
                qk = lam_p * q[k] + one_m_p * (g_plat * d_pl_row[k])
                q[k] = qk
                esq = 1.0
                for d in range(d_ca3):
                    esq += e[k, d] * e[k, d]
                inv_esq = eta / esq
                for d in range(d_ca3):
                    drv, wdec = qk * e[k, d] * inv_esq, one_m_rho * w_pl_mat[k, d]
                    if unbounded_lms:
                        wn = min(1.0e6, max(-1.0e6, wdec + drv))
                    else:
                        ap, am = (drv / (1.0 + drv) if drv > 0.0 else 0.0), ((-drv) / (1.0 - drv) if drv < 0.0 else 0.0)
                        wn = wdec + (w_max - wdec) * ap - (w_max + wdec) * am
                    w_pl_mat[k, d] = wn
                    max_w = max(max_w, abs(wn))
                drvb, bdec = qk * inv_esq, one_m_rho * b_btsp[k]
                if unbounded_lms:
                    bn = min(1.0e6, max(-1.0e6, bdec + drvb))
                else:
                    apb, amb = (drvb / (1.0 + drvb) if drvb > 0.0 else 0.0), ((-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0)
                    bn = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb
                b_btsp[k] = bn
                max_w = max(max_w, abs(bn))

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


def _p1_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return Phase-1 CA3->CA1 backbone parameters for either nonlinear or LinearLOO model."""
    if isinstance(model, LinearLOONeuralBTSPModel):
        params: List[nn.Parameter] = [model.w_base, model.b_base]
        if model.input_dim > 1:
            assert model.w_loo is not None and model.b_loo is not None
            return params + [model.w_loo, model.b_loo]
        assert model.uni_ca3_proj is not None and model.logit_lam_uni is not None
        return params + [model.logit_lam_uni] + list(model.uni_ca3_proj.parameters())
    assert isinstance(model, TwoPopNeuralBTSPModel)
    params = [model.ch_emb, model.mix_w, model.w_base, model.b_base] + list(model.node_mlp.parameters()) + list(model.ca3_mlp.parameters())
    if model.uni_proj is not None and model.logit_lam_uni is not None:
        params = params + [model.logit_lam_uni] + list(model.uni_proj.parameters())
    return params


class AblationNeuralBTSPModel(TwoPopNeuralBTSPModel):
    """TwoPopNeuralBTSPModel configured for a specific standalone component ablation."""

    def __init__(
        self, input_dim: int, variant: str = "Full", d_node: int = 16, d_ca3: int = 24,
        w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4,
    ) -> None:
        if variant not in _SHARED_P1_VARIANTS:
            raise ValueError(f"Unsupported AblationNeuralBTSPModel variant: {variant}")
        super().__init__(input_dim=input_dim, d_node=d_node, d_ca3=d_ca3, w_max=w_max, eta_l1=eta_l1, meta_stride=meta_stride)
        self.variant = variant
        self.enable_plasticity_default = variant != "NoPlasticity"
        self.plastic_only = variant == "PlasticOnly"
        self.no_plateau_gate = variant == "NoPlateauGate"
        self.unbounded_lms = variant == "UnboundedLMS"

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        use_pl = bool(enable_plasticity and self.enable_plasticity_default)
        if not (self.plastic_only or self.no_plateau_gate or self.unbounded_lms):
            return super()._rollout_np(y_ec3, y_base, phi, enable_plasticity=use_pl)
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        return _btsp_ablation_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64), np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64), lam_d, lam_p, lam_e, eta if use_pl else 0.0,
            theta, rho, self.w_max, bool(use_pl and eta > 0.0),
            self.plastic_only, self.no_plateau_gate, self.unbounded_lms,
        )

    def score_block(self, wins: np.ndarray, enable_plasticity: Optional[bool] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        use_pl = self.enable_plasticity_default if enable_plasticity is None else bool(enable_plasticity)
        return super().score_block(wins, enable_plasticity=use_pl)


class LinearLOONeuralBTSPModel(nn.Module):
    """Pure linear off-diagonal Leave-One-Out CA3 encoder + Milstein-Magee BTSP head."""

    def __init__(
        self, input_dim: int, d_ca3: int = 24, w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4
    ) -> None:
        super().__init__()
        self.input_dim, self.d_ca3 = int(input_dim), int(d_ca3)
        self.w_max, self.eta_l1, self.meta_stride, self.variant = float(w_max), float(eta_l1), int(meta_stride), "LinearLOO"
        if self.input_dim > 1:
            scale = 1.0 / np.sqrt(max(self.input_dim - 1, 1) * self.d_ca3)
            self.w_loo: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.input_dim, self.input_dim, self.d_ca3) * scale)
            self.b_loo: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.input_dim, self.d_ca3))
            self.register_buffer("off_diag", 1.0 - torch.eye(self.input_dim))
            self.uni_ca3_proj: Optional[nn.Linear] = None
            self.logit_lam_uni: Optional[nn.Parameter] = None
        else:
            self.w_loo, self.b_loo, self.off_diag = None, None, None
            self.uni_ca3_proj = nn.Linear(2, self.d_ca3)
            self.logit_lam_uni = nn.Parameter(torch.tensor([0.5, 2.6]))

        self.w_base = nn.Parameter(torch.randn(self.input_dim, self.d_ca3) * (1.0 / np.sqrt(self.d_ca3)))
        self.b_base = nn.Parameter(torch.zeros(self.input_dim))
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 2.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(2.6))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 1.6))
        self.raw_eta = nn.Parameter(torch.tensor(0.08))
        self.raw_theta = nn.Parameter(torch.tensor(-0.3))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self._whiten_pl: Optional[dict[str, np.ndarray]] = None
        self._whiten_nopl: Optional[dict[str, np.ndarray]] = None
        self.w_skill_, self.telemetry_ = 0.0, {}

    def _phi_and_base(self, phi_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = torch.sum(self.w_base.view(1, 1, self.input_dim, self.d_ca3) * phi, dim=-1) + self.b_base.view(1, 1, self.input_dim)
        return y_base, phi

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets, stable CA1 baseline, and pure linear LOO CA3 features."""
        y_ec3 = torch.asinh(x_seq)
        if self.input_dim > 1:
            assert self.w_loo is not None and self.b_loo is not None and self.off_diag is not None
            phi_raw = torch.einsum("btj,kjd->btkd", y_ec3, self.w_loo * self.off_diag.unsqueeze(-1)) + self.b_loo.view(1, 1, self.input_dim, self.d_ca3)
        else:
            assert self.uni_ca3_proj is not None and self.logit_lam_uni is not None
            phi_raw = self.uni_ca3_proj(_uni_ema_traces_jit(y_ec3, torch.sigmoid(self.logit_lam_uni))).unsqueeze(2)
        y_base, phi = self._phi_and_base(phi_raw)
        return y_ec3, y_base, phi

    def _standardize(self, x_raw: np.ndarray) -> np.ndarray:
        return TwoPopNeuralBTSPModel._standardize(self, x_raw)  # type: ignore[arg-type]

    @torch.inference_mode()
    def _encode_ca3_batched(self, x_raw: np.ndarray, batch_size: int = 2048) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        x_norm, dev = self._standardize(x_raw), next(self.parameters()).device
        if self.input_dim == 1:
            assert self.uni_ca3_proj is not None and self.logit_lam_uni is not None
            y_e = np.arcsinh(x_norm.astype(np.float64)).reshape(-1, 1)
            lams = torch.sigmoid(self.logit_lam_uni).detach().cpu().numpy().astype(np.float64)
            tr_np = _uni_ema_traces_numba(y_e, float(lams[0]), float(lams[1]))
            ybs, phis = [], []
            for i in range(0, len(tr_np), batch_size):
                tr_c = torch.from_numpy(np.ascontiguousarray(tr_np[i : i + batch_size], dtype=np.float32)).unsqueeze(0).to(dev)
                yb, phi = self._phi_and_base(self.uni_ca3_proj(tr_c).unsqueeze(2))
                ybs.append(yb[0].cpu().numpy().astype(np.float64))
                phis.append(phi[0].cpu().numpy().astype(np.float64))
            return y_e, np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)
        ys, ybs, phis = [], [], []
        for i in range(0, len(x_norm), batch_size):
            chunk = torch.from_numpy(np.ascontiguousarray(x_norm[i : i + batch_size])).unsqueeze(0).to(dev)
            y_e, y_b, ph = self.encode_ca3(chunk)
            ys.append(y_e[0].cpu().numpy().astype(np.float64))
            ybs.append(y_b[0].cpu().numpy().astype(np.float64))
            phis.append(ph[0].cpu().numpy().astype(np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)

    def _btsp_params_numpy(self) -> tuple[np.ndarray, float, np.ndarray, float, float, float]:
        return TwoPopNeuralBTSPModel._btsp_params_numpy(self)  # type: ignore[arg-type]

    def _rollout_np(self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        return TwoPopNeuralBTSPModel._rollout_np(self, y_ec3, y_base, phi, enable_plasticity)  # type: ignore[arg-type]

    def score_block(self, wins: np.ndarray, enable_plasticity: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        return TwoPopNeuralBTSPModel.score_block(self, wins, enable_plasticity=enable_plasticity)  # type: ignore[arg-type]


def fit_phase1_backbone(
    model: nn.Module, tr_wins: np.ndarray, sel_wins: np.ndarray, device: torch.device, p1_epochs: int = 30, seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, float]:
    """Train Phase-1 CA3->CA1 backbone strictly on ``tr_wins`` and checkpoint on ``sel_wins``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    k_ch = int(model.input_dim)
    x_tr_full = (tr_wins[:, -min(16, tr_wins.shape[1]) :, :].reshape(-1, k_ch) if (k_ch > 1 and tr_wins.shape[1] > 1) else tr_wins[:, -1, :]).astype(np.float32, copy=False)
    x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
    x_mu, x_sd = x_tr_full.mean(axis=0).astype(np.float32), np.maximum(x_tr_full.std(axis=0), 1e-4).astype(np.float32)
    model.x_mu_, model.x_sd_ = x_mu, x_sd
    x_tr = x_tr_full[np.linspace(0, len(x_tr_full) - 1, 6000, dtype=int)] if len(x_tr_full) > 6000 else x_tr_full
    tr_t = torch.from_numpy(np.ascontiguousarray(model._standardize(x_tr))).to(device)
    sel_t = torch.from_numpy(np.ascontiguousarray(model._standardize(x_sel))).to(device)
    p1_params = _p1_parameters(model)
    for p in p1_params:
        p.requires_grad_(True)
    opt1 = torch.optim.AdamW(p1_params, lr=5e-3, weight_decay=1e-3)
    best_val, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = min(256, max(16, len(tr_t) // 8))
    for _ in range(p1_epochs):
        model.train()
        if k_ch == 1:
            opt1.zero_grad(set_to_none=True)
            y_e, y_b, _ = model.encode_ca3(tr_t.unsqueeze(0))
            F.mse_loss(y_b[:, 4:], y_e[:, 4:]).backward()
            torch.nn.utils.clip_grad_norm_(p1_params, 1.0)
            opt1.step()
        else:
            perm = torch.randperm(len(tr_t), device=device)
            for i in range(0, len(perm), bs):
                opt1.zero_grad(set_to_none=True)
                y_e, y_b, _ = model.encode_ca3(tr_t[perm[i : i + bs]].unsqueeze(1))
                F.mse_loss(y_b, y_e).backward()
                torch.nn.utils.clip_grad_norm_(p1_params, 1.0)
                opt1.step()
        model.eval()
        with torch.inference_mode():
            ye_s, yb_s, _ = model.encode_ca3(sel_t.unsqueeze(0) if k_ch == 1 else sel_t.unsqueeze(1))
            v_mse = float(F.mse_loss(yb_s, ye_s).item())
            if v_mse < best_val:
                best_val = v_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    for p in p1_params:
        p.requires_grad_(False)
    return best_state, x_mu, x_sd, best_val


def run_phase2_and_whiteners(
    model: nn.Module, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
    p2_epochs: int = 45, p1_val_mse: float = 0.0, skip_phase2: bool = False,
) -> Dict[str, float]:
    """Run matched Phase-2 BPTT on ``(sel_wins, q_wins)`` and fit somatic whiteners."""
    model.to(device)
    model.eval()
    x_sel, x_q = sel_wins[:, -1, :].astype(np.float32, copy=False), q_wins[:, -1, :].astype(np.float32, copy=False)
    plastic_only = bool(getattr(model, "plastic_only", False))
    no_plateau_gate = bool(getattr(model, "no_plateau_gate", False))
    unbounded_lms = bool(getattr(model, "unbounded_lms", False))
    use_custom_jit = plastic_only or no_plateau_gate or unbounded_lms

    p2_meta_mse = float(p1_val_mse)
    if not skip_phase2 and p2_epochs > 0:
        ep_y, ep_yb, ep_phi = [], [], []
        meta_blks = [b for b in (x_sel[:: model.meta_stride], x_q[:: model.meta_stride]) if len(b) >= 16]
        if meta_blks:
            l_ep = min(128, min(len(b) for b in meta_blks))
            with torch.no_grad():
                for blk in meta_blks:
                    bt = torch.from_numpy(np.ascontiguousarray(model._standardize(blk))).unsqueeze(0).to(device)
                    ye, yb, ph = model.encode_ca3(bt)
                    for s in range(0, len(blk) - l_ep + 1, 32):
                        ep_y.append(ye[0, s : s + l_ep])
                        ep_yb.append(yb[0, s : s + l_ep])
                        ep_phi.append(ph[0, s : s + l_ep])
        if ep_y:
            bat_y, bat_yb, bat_phi = torch.stack(ep_y, 0), torch.stack(ep_yb, 0), torch.stack(ep_phi, 0)
            p2_params = [model.logit_lam_d, model.logit_lam_p, model.logit_lam_e, model.raw_eta, model.raw_theta, model.raw_rho]
            opt2 = torch.optim.AdamW(p2_params, lr=2e-2)
            warm = min(8, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            mse_pl = mse_st
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                args_jit = (
                    bat_y, bat_yb, bat_phi, torch.sigmoid(model.logit_lam_d), torch.sigmoid(model.logit_lam_p),
                    torch.sigmoid(model.logit_lam_e), F.relu(model.raw_eta), F.softplus(model.raw_theta),
                    0.02 * torch.sigmoid(model.raw_rho), model.w_max, True,
                )
                _, _, d_pl, _, _ = (_btsp_ablation_rollout_jit(*args_jit, plastic_only, no_plateau_gate, unbounded_lms)
                                    if use_custom_jit else _btsp_rollout_jit(*args_jit))
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + model.eta_l1 * F.relu(model.raw_eta)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

    ys, ybs, phs = model._encode_ca3_batched(x_sel)
    yq, ybq, phq = model._encode_ca3_batched(x_q)
    ds_p, _, ps_p, _, _ = model._rollout_np(ys, ybs, phs, enable_plasticity=True)
    dq_p, _, pq_p, _, _ = model._rollout_np(yq, ybq, phq, enable_plasticity=True)
    model._whiten_pl = _build_whitener_from_residuals([ds_p, dq_p])
    ds_n, _, _, _, _ = model._rollout_np(ys, ybs, phs, enable_plasticity=False)
    dq_n, _, _, _, _ = model._rollout_np(yq, ybq, phq, enable_plasticity=False)
    model._whiten_nopl = _build_whitener_from_residuals([ds_n, dq_n])

    y_ref = np.concatenate([ys[min(16, len(ys) // 4) :], yq[min(16, len(yq) // 4) :]], axis=0)
    p_ref = np.concatenate([ps_p[min(16, len(ps_p) // 4) :], pq_p[min(16, len(pq_p) // 4) :]], axis=0)
    model.w_skill_ = float(np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0))

    use_pl_default = getattr(model, "enable_plasticity_default", True)
    model.telemetry_ = {
        "learned_eta": float(F.relu(model.raw_eta).item()) if use_pl_default else 0.0,
        "learned_theta": float(F.softplus(model.raw_theta).item()),
        "w_skill_r2": model.w_skill_,
        "p1_val_mse": float(p1_val_mse),
        "p2_meta_mse": p2_meta_mse,
    }
    return dict(model.telemetry_)


def fit_all_ablation_variants(
    tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
    d_node: int = 16, d_ca3: int = 24, p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42,
) -> Dict[str, nn.Module]:
    """Fit all 7 standalone ablations sharing one exact Phase-1 checkpoint for 1-5 & 7."""
    k_ch = int(tr_wins.shape[2])
    torch.manual_seed(seed)
    np.random.seed(seed)
    full_m = AblationNeuralBTSPModel(input_dim=k_ch, variant="Full", d_node=d_node, d_ca3=d_ca3)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(full_m, tr_wins, sel_wins, device, p1_epochs=p1_epochs, seed=seed)

    models: Dict[str, nn.Module] = {}
    for variant in _SHARED_P1_VARIANTS:
        m = full_m if variant == "Full" else AblationNeuralBTSPModel(input_dim=k_ch, variant=variant, d_node=d_node, d_ca3=d_ca3)
        m.load_state_dict({k: v.to(device) for k, v in p1_state.items()})
        m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
        for p in _p1_parameters(m):
            p.requires_grad_(False)
        run_phase2_and_whiteners(
            m, sel_wins, q_wins, device, p2_epochs=p2_epochs, p1_val_mse=p1_val_mse,
            skip_phase2=(variant in ("NoPlasticity", "FixedBiophys")),
        )
        models[variant] = m

    torch.manual_seed(seed)
    np.random.seed(seed)
    lin_m = LinearLOONeuralBTSPModel(input_dim=k_ch, d_ca3=d_ca3)
    p1_lin, x_mu_l, x_sd_l, p1_val_l = fit_phase1_backbone(lin_m, tr_wins, sel_wins, device, p1_epochs=p1_epochs, seed=seed)
    lin_m.load_state_dict({k: v.to(device) for k, v in p1_lin.items()})
    lin_m.x_mu_, lin_m.x_sd_ = x_mu_l.copy(), x_sd_l.copy()
    run_phase2_and_whiteners(lin_m, sel_wins, q_wins, device, p2_epochs=p2_epochs, p1_val_mse=p1_val_l)
    models["LinearLOO"] = lin_m
    return models


__all__ = [
    "ABLATION_VARIANTS", "AblationNeuralBTSPModel", "LinearLOONeuralBTSPModel",
    "_btsp_ablation_rollout_jit", "_btsp_ablation_rollout_numba",
    "fit_all_ablation_variants", "fit_phase1_backbone", "run_phase2_and_whiteners",
]
