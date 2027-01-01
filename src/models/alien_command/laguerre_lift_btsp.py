"""Causal 3-Tap Orthogonal Laguerre Phase-Portrait Lift for Cell-Autonomous Neural BTSP.

Implements Concept 4 strictly causally with zero learned temporal parameters:
  1. ``laguerre_lift_causal``: Exact O(1)-per-step discrete orthonormal Laguerre filter bank
     with fixed pole ``a`` (``|a| < 1``, default ``0.7``):
       L_0[t] = a * L_0[t-1] + sqrt(1 - a^2) * y[t]
       L_1[t] = a * L_1[t-1] + L_0[t-1] - a * L_0[t]
       L_2[t] = a * L_2[t-1] + L_1[t-1] - a * L_1[t]
     Initialized strictly at zero (``L_m[-1] = 0``), giving unit-impulse orthonormality
     ``sum_t h_m[t] h_n[t] == delta_{mn}`` and exact zero future leakage.
  2. Arm 4a (``LaguerrePeerCABTSP``): Replaces scalar ``y_{t,j}`` in ``Node MLP`` with
     ``(L_0, L_1, L_2)_{t,j}`` (``3 + d_node`` inputs) while strictly preserving ``M_kk == 0``
     leave-one-out mixing (``d phi_{t,k} / d x_{tau,k} == 0`` for all ``t, tau``).
  3. Arm 4b (``LaguerreSelfLagCABTSP``): Concatenates strictly 1-step-lagged self Laguerre
     state ``(L_0, L_1, L_2)_{t-1,k}`` into sensor ``k``'s CA3 MLP input before RMSNorm
     (``d phi_{t,k} / d x_{tau,k} == 0`` for all ``tau >= t``; zero current-step leakage).
  4. Classical Control (``LaguerreSelfLagNLMS``): Online LOO NLMS predicting ``y_{t,k}``
     from peer ``y_{t,j}`` (``j != k``) plus 1-step-lagged self ``(L_0, L_1, L_2)_{t-1,k}``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from numba import njit
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._jepa_utils import carry_forward_missing
from src.models.ca_neural_btsp import _ca_btsp_rollout_jit, _ca_btsp_rollout_numba
from src.models.neural_btsp import _build_whitener_from_residuals, _fit_standardizer, _training_tail
from src.models.online_adaptive_baselines import _stride1_phase2_episodes


@njit(cache=True)
def _laguerre_lift_numba_3d(y: np.ndarray, pole: float) -> np.ndarray:
    """Exact 3-tap discrete causal Laguerre filter bank on ``[B, T, K]``."""
    bsz, n_steps, k_ch = y.shape
    out = np.empty((bsz, n_steps, k_ch, 3), dtype=np.float64)
    c = np.sqrt(1.0 - pole * pole)
    for b in range(bsz):
        l0_p = np.zeros(k_ch, dtype=np.float64)
        l1_p = np.zeros(k_ch, dtype=np.float64)
        l2_p = np.zeros(k_ch, dtype=np.float64)
        for t in range(n_steps):
            for k in range(k_ch):
                l0 = pole * l0_p[k] + c * float(y[b, t, k])
                l1 = pole * l1_p[k] + l0_p[k] - pole * l0
                l2 = pole * l2_p[k] + l1_p[k] - pole * l1
                out[b, t, k, 0], out[b, t, k, 1], out[b, t, k, 2] = l0, l1, l2
                l0_p[k], l1_p[k], l2_p[k] = l0, l1, l2
    return out


@torch.jit.script
def _laguerre_lift_torch_3d(y: torch.Tensor, pole: float) -> torch.Tensor:
    """Autograd-safe 3-tap discrete causal Laguerre filter bank on ``[B, T, K]``."""
    bsz, n_steps, k_ch = y.shape
    if n_steps == 0:
        return torch.empty((bsz, 0, k_ch, 3), device=y.device, dtype=y.dtype)
    c = math.sqrt(1.0 - pole * pole)
    l0_p = torch.zeros((bsz, k_ch), device=y.device, dtype=y.dtype)
    l1_p = torch.zeros((bsz, k_ch), device=y.device, dtype=y.dtype)
    l2_p = torch.zeros((bsz, k_ch), device=y.device, dtype=y.dtype)
    steps: List[torch.Tensor] = []
    for t in range(n_steps):
        l0 = pole * l0_p + c * y[:, t, :]
        l1 = pole * l1_p + l0_p - pole * l0
        l2 = pole * l2_p + l1_p - pole * l1
        steps.append(torch.stack((l0, l1, l2), dim=-1))
        l0_p, l1_p, l2_p = l0, l1, l2
    return torch.stack(steps, dim=1)


def laguerre_lift_causal(
    y: Union[np.ndarray, torch.Tensor], pole: float = 0.7
) -> Union[np.ndarray, torch.Tensor]:
    """Compute exact 3-tap causal orthonormal discrete Laguerre lift ``(L_0, L_1, L_2)``."""
    a = float(pole)
    if not (-1.0 < a < 1.0):
        raise ValueError(f"Laguerre pole must satisfy |a| < 1, got {pole}.")
    if isinstance(y, torch.Tensor):
        if y.ndim == 1:
            return _laguerre_lift_torch_3d(y.view(1, -1, 1), a)[0, :, 0, :]
        if y.ndim == 2:
            return _laguerre_lift_torch_3d(y.unsqueeze(0), a)[0]
        if y.ndim == 3:
            return _laguerre_lift_torch_3d(y, a)
        raise ValueError(f"Expected 1D, 2D, or 3D tensor, got shape {tuple(y.shape)}.")

    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        return _laguerre_lift_numba_3d(np.ascontiguousarray(arr[None, :, None]), a)[0, :, 0, :]
    if arr.ndim == 2:
        return _laguerre_lift_numba_3d(np.ascontiguousarray(arr[None, :, :]), a)[0]
    if arr.ndim == 3:
        return _laguerre_lift_numba_3d(np.ascontiguousarray(arr), a)
    raise ValueError(f"Expected 1D, 2D, or 3D array, got shape {arr.shape}.")


def verify_laguerre_orthonormality(pole: float = 0.7, horizon: int = 512) -> Tuple[float, np.ndarray]:
    """Verify unit-impulse discrete orthonormality ``sum_t h_m[t] h_n[t] == delta_{mn}``."""
    imp = np.zeros(int(horizon), dtype=np.float64)
    imp[0] = 1.0
    h = np.asarray(laguerre_lift_causal(imp, pole=pole), dtype=np.float64)
    gram = h.T @ h
    return float(np.max(np.abs(gram - np.eye(3, dtype=np.float64)))), gram


def fit_dual_score_heads(
    d_blocks: List[np.ndarray], min_warm: int = 16, gain_floor: float = 0.0
) -> Dict[str, np.ndarray]:
    """Fit canonical ``Resolvent (F=0)`` and damped ``Coord. Cauchy NLL`` on nominal residuals."""
    wh = _build_whitener_from_residuals(d_blocks, min_warm=min_warm, gain_floor=gain_floor)
    parts = [b[min(min_warm, max(0, len(b) // 4)) :] for b in d_blocks if len(b) > 0]
    cat = np.concatenate(parts, axis=0).astype(np.float64)
    mu_d = wh["mu_d"].astype(np.float64)
    centered = cat - mu_d[None, :]
    var_ch = np.mean(centered * centered, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
    delta_ch = float(max(0.02, 0.05 * med_v))
    w_coord = var_ch / ((var_ch + delta_ch) ** 2)
    return {"mu_d": mu_d, "w_d": wh["w_d"].astype(np.float64), "w_coord": w_coord.astype(np.float64)}


def apply_dual_score_heads(
    residuals: np.ndarray, head_state: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Evaluate both ``resolvent`` and ``cauchy_nll`` on the exact same residual matrix."""
    if len(residuals) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return {"resolvent": empty, "cauchy_nll": empty.copy()}
    centered = residuals.astype(np.float64, copy=False) - head_state["mu_d"][None, :]
    sc_res = np.linalg.norm(centered @ head_state["w_d"], axis=1).astype(np.float32)
    sc_cauchy = np.sum(np.log1p((centered * centered) * head_state["w_coord"][None, :]), axis=1).astype(np.float32)
    return {"resolvent": sc_res, "cauchy_nll": sc_cauchy}


def _lag_1step_np(lag: np.ndarray) -> np.ndarray:
    """Shift a ``[T, K, 3]`` or ``[B, T, K, 3]`` Laguerre array right by 1 step along time."""
    out = np.zeros_like(lag)
    if lag.ndim == 3 and lag.shape[0] > 1:
        out[1:] = lag[:-1]
    elif lag.ndim == 4 and lag.shape[1] > 1:
        out[:, 1:] = lag[:, :-1]
    return out


def _extract_training_laguerre_samples(
    tr_wins: np.ndarray, x_mu: np.ndarray, x_sd: np.ndarray, pole: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute contiguous causal Laguerre states on ``tr_wins`` with zero seam jumps."""
    _, w_len, k_ch = tr_wins.shape
    x_norm = ((tr_wins.astype(np.float32, copy=False) - x_mu) / x_sd).astype(np.float32)
    y_wins = np.arcsinh(carry_forward_missing(torch.from_numpy(x_norm), dim=-2).numpy().astype(np.float64))
    if w_len <= 1:
        y_seq = y_wins[:, 0, :]
        lag_seq = _laguerre_lift_numba_3d(np.ascontiguousarray(y_seq[None, :, :]), pole)[0]
        return y_seq, lag_seq, _lag_1step_np(lag_seq)
    lag_wins = _laguerre_lift_numba_3d(np.ascontiguousarray(y_wins), pole)
    lag_prev = _lag_1step_np(lag_wins)
    tail = min(16, w_len) if w_len >= 32 else max(1, w_len // 2)
    return (
        y_wins[:, -tail:, :].reshape(-1, k_ch),
        lag_wins[:, -tail:, :, :].reshape(-1, k_ch, 3),
        lag_prev[:, -tail:, :, :].reshape(-1, k_ch, 3),
    )


def ca_btsp_param_count(input_dim: int, d_node: int = 16, d_ca3: int = 24) -> int:
    """Return exact trainable parameter count of baseline ``CellAutonomousNeuralBTSPModel``."""
    k = int(input_dim)
    node_p = (1 + d_node) * d_node + d_node + d_node * d_node + d_node
    ca3_p = (2 * d_node) * (2 * d_ca3) + (2 * d_ca3) + (2 * d_ca3) * d_ca3 + d_ca3
    uni_p = (2 * d_node + d_node + 2) if k == 1 else 0
    return int(k * d_node + k * k + k * d_ca3 + k + node_p + ca3_p + uni_p + 3 * k + d_ca3 + 2)


class LaguerreCA3Backbone(nn.Module):
    """Leave-One-Out CA3 encoder over fixed-pole causal Laguerre phase portraits."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        pole: float = 0.7,
        include_self_lag: bool = False,
    ) -> None:
        super().__init__()
        if not (-1.0 < float(pole) < 1.0):
            raise ValueError(f"Laguerre pole must satisfy |a| < 1, got {pole}.")
        self.input_dim, self.d_node, self.d_ca3 = int(input_dim), int(d_node), int(d_ca3)
        self.pole, self.include_self_lag = float(pole), bool(include_self_lag)

        self.ch_emb = nn.Parameter(torch.randn(self.input_dim, self.d_node) * 0.2)
        self.node_mlp = nn.Sequential(
            nn.Linear(3 + self.d_node, self.d_node), nn.GELU(), nn.Linear(self.d_node, self.d_node)
        )
        self.mix_w = nn.Parameter(torch.randn(self.input_dim, self.input_dim) * (1.0 / max(self.input_dim, 1)))
        self.register_buffer("off_diag", 1.0 - torch.eye(self.input_dim))
        self.uni_proj: Optional[nn.Linear] = nn.Linear(3, self.d_node) if self.input_dim == 1 else None

        ca3_in = 2 * self.d_node + (3 if self.include_self_lag else 0)
        self.ca3_mlp = nn.Sequential(
            nn.Linear(ca3_in, 2 * self.d_ca3), nn.GELU(), nn.Linear(2 * self.d_ca3, self.d_ca3)
        )
        self.w_base = nn.Parameter(torch.randn(self.input_dim, self.d_ca3) * (1.0 / np.sqrt(self.d_ca3)))
        self.b_base = nn.Parameter(torch.zeros(self.input_dim))
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None

    def phase1_parameters(self) -> List[nn.Parameter]:
        params = [
            self.ch_emb, self.mix_w, self.w_base, self.b_base,
            *self.node_mlp.parameters(), *self.ca3_mlp.parameters(),
        ]
        if self.uni_proj is not None:
            params.extend(self.uni_proj.parameters())
        return params

    def _standardize(self, x_raw: np.ndarray) -> np.ndarray:
        assert self.x_mu_ is not None and self.x_sd_ is not None
        x_norm = ((x_raw.astype(np.float32, copy=False) - self.x_mu_) / self.x_sd_).astype(np.float32)
        return carry_forward_missing(torch.from_numpy(x_norm), dim=-2).numpy()

    def _encode_from_laguerre(
        self, y_ec3: torch.Tensor, lag_y: torch.Tensor, self_lag_y: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_steps, k_ch = y_ec3.shape
        emb = self.ch_emb.view(1, 1, k_ch, self.d_node).expand(bsz, n_steps, k_ch, self.d_node)
        if k_ch > 1:
            h_node = self.node_mlp(torch.cat([lag_y, emb], dim=-1))
            peer_ctx = torch.einsum("kj,btjd->btkd", self.mix_w * self.off_diag, h_node)
        else:
            assert self.uni_proj is not None and self_lag_y is not None
            peer_ctx = self.uni_proj(self_lag_y)

        ca3_in = torch.cat([peer_ctx, emb, self_lag_y], dim=-1) if self.include_self_lag else torch.cat([peer_ctx, emb], dim=-1)
        phi_raw = self.ca3_mlp(ca3_in)
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = torch.sum(self.w_base.view(1, 1, k_ch, self.d_ca3) * phi, dim=-1) + self.b_base.view(1, 1, k_ch)
        return y_ec3, y_base, phi

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets, static baseline, and Laguerre CA3 features on ``[B, T, K]``."""
        y_ec3 = torch.asinh(x_seq)
        lag_y = _laguerre_lift_torch_3d(y_ec3, self.pole)
        if self.include_self_lag or self.input_dim == 1:
            self_lag_y: Optional[torch.Tensor] = (
                F.pad(lag_y[:, :-1, :, :], (0, 0, 0, 0, 1, 0)) if y_ec3.shape[1] > 0 else lag_y
            )
        else:
            self_lag_y = None
        return self._encode_from_laguerre(y_ec3, lag_y, self_lag_y)

    @torch.inference_mode()
    def _encode_ca3_batched(
        self, x_raw: np.ndarray, batch_size: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact zero-seam chunked encoding using full-sequence Numba Laguerre filtering."""
        self.eval()
        if len(x_raw) == 0:
            return (
                np.zeros((0, self.input_dim), dtype=np.float64),
                np.zeros((0, self.input_dim), dtype=np.float64),
                np.zeros((0, self.input_dim, self.d_ca3), dtype=np.float64),
            )
        y_np = np.arcsinh(self._standardize(x_raw).astype(np.float64))
        lag_np = _laguerre_lift_numba_3d(np.ascontiguousarray(y_np[None, :, :]), self.pole)[0]
        lag_prev_np = _lag_1step_np(lag_np) if (self.include_self_lag or self.input_dim == 1) else None
        dev = next(self.parameters()).device
        ys, ybs, phis = [], [], []
        for s in range(0, len(y_np), batch_size):
            e = min(len(y_np), s + batch_size)
            yc = torch.from_numpy(np.ascontiguousarray(y_np[s:e], dtype=np.float32)).unsqueeze(0).to(dev)
            lc = torch.from_numpy(np.ascontiguousarray(lag_np[s:e], dtype=np.float32)).unsqueeze(0).to(dev)
            lpc = (
                torch.from_numpy(np.ascontiguousarray(lag_prev_np[s:e], dtype=np.float32)).unsqueeze(0).to(dev)
                if lag_prev_np is not None else None
            )
            ye, yb, ph = self._encode_from_laguerre(yc, lc, lpc)
            ys.append(ye[0].cpu().numpy().astype(np.float64))
            ybs.append(yb[0].cpu().numpy().astype(np.float64))
            phis.append(ph[0].cpu().numpy().astype(np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)

    def fit_phase1(
        self, tr_wins: np.ndarray, sel_wins: np.ndarray, device: torch.device, p1_epochs: int = 30, seed: int = 42
    ) -> float:
        """Train Laguerre CA3 backbone on ``tr_wins`` with best ``sel_wins`` CPU checkpoint."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)

        self.x_mu_, self.x_sd_ = _fit_standardizer(_training_tail(tr_wins))
        y_pts, lag_pts, lag_prev_pts = _extract_training_laguerre_samples(tr_wins, self.x_mu_, self.x_sd_, self.pole)
        if len(y_pts) > 6000:
            idx = np.linspace(0, len(y_pts) - 1, 6000, dtype=int)
            y_pts, lag_pts, lag_prev_pts = y_pts[idx], lag_pts[idx], lag_prev_pts[idx]

        need_self = self.include_self_lag or self.input_dim == 1
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_pts, dtype=np.float32)).unsqueeze(1).to(device)
        lag_tr_t = torch.from_numpy(np.ascontiguousarray(lag_pts, dtype=np.float32)).unsqueeze(1).to(device)
        lp_tr_t = (
            torch.from_numpy(np.ascontiguousarray(lag_prev_pts, dtype=np.float32)).unsqueeze(1).to(device)
            if need_self else None
        )

        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        y_sel_np = np.arcsinh(self._standardize(x_sel).astype(np.float64))
        lag_sel_np = _laguerre_lift_numba_3d(np.ascontiguousarray(y_sel_np[None, :, :]), self.pole)[0]
        lp_sel_np = _lag_1step_np(lag_sel_np) if need_self else None
        warm_s = min(16, max(0, len(y_sel_np) // 4))
        y_sel_t = torch.from_numpy(np.ascontiguousarray(y_sel_np[warm_s:], dtype=np.float32)).unsqueeze(0).to(device)
        lag_sel_t = torch.from_numpy(np.ascontiguousarray(lag_sel_np[warm_s:], dtype=np.float32)).unsqueeze(0).to(device)
        lp_sel_t = (
            torch.from_numpy(np.ascontiguousarray(lp_sel_np[warm_s:], dtype=np.float32)).unsqueeze(0).to(device)
            if lp_sel_np is not None else None
        )

        params = self.phase1_parameters()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-3)
        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        bs = min(256, max(16, len(y_tr_t) // 8))

        for _ in range(p1_epochs):
            self.train()
            perm = torch.randperm(len(y_tr_t), device=device)
            for i in range(0, len(perm), bs):
                sl = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                ye, yb, _ = self._encode_from_laguerre(y_tr_t[sl], lag_tr_t[sl], lp_tr_t[sl] if lp_tr_t is not None else None)
                F.mse_loss(yb, ye).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            self.eval()
            with torch.inference_mode():
                ye_s, yb_s, _ = self._encode_from_laguerre(y_sel_t, lag_sel_t, lp_sel_t)
                v_mse = float(F.mse_loss(yb_s, ye_s).item())
                if v_mse < best_val:
                    best_val = v_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

        self.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        for p in params:
            p.requires_grad_(False)
        self.eval()
        return best_val


class LaguerreLiftNeuralBTSP(nn.Module):
    """Cell-Autonomous Two-Population Neural BTSP over causal 3-tap Laguerre phase portraits."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.01,
        gain_floor: float = 0.0,
        pole: float = 0.7,
        include_self_lag: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim, self.d_node, self.d_ca3 = int(input_dim), int(d_node), int(d_ca3)
        self.w_max, self.eta_l1, self.gain_floor = float(w_max), float(eta_l1), float(gain_floor)
        self.pole, self.include_self_lag = float(pole), bool(include_self_lag)

        self.backbone = LaguerreCA3Backbone(
            input_dim=self.input_dim, d_node=self.d_node, d_ca3=self.d_ca3,
            pole=self.pole, include_self_lag=self.include_self_lag,
        )
        # Canonical Cell-Autonomous Phase-2 plasticity parameters (identical to CA-NeuralBTSP)
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 0.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(0.0))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 0.0))
        self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))
        self.raw_theta = nn.Parameter(torch.full((self.input_dim,), -0.5))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.register_buffer("sig_nom", torch.ones(self.input_dim))

        self._heads_pl: Optional[Dict[str, np.ndarray]] = None
        self._heads_nopl: Optional[Dict[str, np.ndarray]] = None
        self.w_skill_: float = 0.0
        self.telemetry_: Dict[str, float] = {}

    def param_count(self) -> int:
        p2 = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
        return int(sum(p.numel() for p in self.backbone.phase1_parameters()) + sum(p.numel() for p in p2))

    def param_overhead_vs_ca(self) -> int:
        return int(self.param_count() - ca_btsp_param_count(self.input_dim, self.d_node, self.d_ca3))

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone.encode_ca3(x_seq)

    def _btsp_params_numpy(self) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
        with torch.no_grad():
            return (
                torch.sigmoid(self.logit_lam_d).cpu().numpy().astype(np.float64),
                float(torch.sigmoid(self.logit_lam_p).item()),
                torch.sigmoid(self.logit_lam_e).cpu().numpy().astype(np.float64),
                (0.95 * torch.sigmoid(self.raw_eta)).cpu().numpy().astype(np.float64),
                (F.softplus(self.raw_theta) * self.sig_nom).cpu().numpy().astype(np.float64),
                float(0.02 * torch.sigmoid(self.raw_rho).item()),
            )

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        eta_eff = eta if enable_plasticity else np.zeros_like(eta)
        return _ca_btsp_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64),
            np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64),
            lam_d, lam_p, lam_e, eta_eff, theta, rho, self.w_max,
            bool(enable_plasticity and np.any(eta_eff > 0.0)),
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
        p1_device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Train Laguerre CA3 backbone on ``tr_wins``, then meta-learn CA-BTSP on ``(sel, q)``."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        enc_dev = p1_device if p1_device is not None else device

        p1_val_mse = self.backbone.fit_phase1(tr_wins, sel_wins, enc_dev, p1_epochs=p1_epochs, seed=seed)
        enc_sel = self.backbone._encode_ca3_batched(sel_wins[:, -1, :].astype(np.float32, copy=False))
        enc_q = self.backbone._encode_ca3_batched(q_wins[:, -1, :].astype(np.float32, copy=False))

        self.to(device)
        ys, ybs, _ = enc_sel
        warm_s = min(16, max(0, len(ys) // 4))
        sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
        with torch.no_grad():
            self.sig_nom.copy_(torch.from_numpy(sig_np).to(device))

        episodes = _stride1_phase2_episodes(enc_sel, enc_q, device)
        p2_meta_mse = p1_val_mse
        if episodes is not None and p2_epochs > 0:
            bat_y, bat_yb, bat_phi = episodes
            p2_params = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
            opt2 = torch.optim.AdamW(p2_params, lr=3e-2, weight_decay=1e-2)
            warm = min(12, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta_t = 0.95 * torch.sigmoid(self.raw_eta)
                theta_t = F.softplus(self.raw_theta) * self.sig_nom
                _, _, d_pl, _, _ = _ca_btsp_rollout_jit(
                    bat_y, bat_yb, bat_phi, torch.sigmoid(self.logit_lam_d), torch.sigmoid(self.logit_lam_p),
                    torch.sigmoid(self.logit_lam_e), eta_t, theta_t, 0.02 * torch.sigmoid(self.raw_rho),
                    self.w_max, True,
                )
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                ((mse_pl / mse_st) + self.eta_l1 * torch.mean(eta_t)).backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        runs_nopl = [self._rollout_np(*enc, enable_plasticity=False) for enc in (enc_sel, enc_q)]
        runs_pl = [self._rollout_np(*enc, enable_plasticity=True) for enc in (enc_sel, enc_q)]
        self._heads_nopl = fit_dual_score_heads([r[0] for r in runs_nopl], gain_floor=self.gain_floor)
        self._heads_pl = fit_dual_score_heads([r[0] for r in runs_pl], gain_floor=self.gain_floor)

        y_ref = np.concatenate([e[0][min(16, len(e[0]) // 4) :] for e in (enc_sel, enc_q)], axis=0)
        p_ref = np.concatenate([r[2][min(16, len(r[2]) // 4) :] for r in runs_pl], axis=0)
        r2 = 1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6)
        self.w_skill_ = float(np.clip(r2, 0.0, 1.0))

        with torch.no_grad():
            eta_mean = float((0.95 * torch.sigmoid(self.raw_eta)).mean().item())
            theta_mean = float((F.softplus(self.raw_theta) * self.sig_nom).mean().item())
        self.telemetry_ = {
            "learned_eta": eta_mean, "learned_theta": theta_mean, "w_skill_r2": self.w_skill_,
            "p1_val_mse": float(p1_val_mse), "p2_meta_mse": float(p2_meta_mse),
            "n_params": float(self.param_count()), "param_overhead_vs_ca": float(self.param_overhead_vs_ca()),
        }
        return dict(self.telemetry_)

    def score_block_both_heads(
        self, wins: np.ndarray, enable_plasticity: bool = True
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Score a block strictly causally with both Resolvent and Cauchy NLL on one rollout."""
        if self._heads_pl is None or self._heads_nopl is None:
            raise RuntimeError("LaguerreLiftNeuralBTSP must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"resolvent": empty, "cauchy_nll": empty.copy()}, {"max_abs_w": 0.0, "mean_plat_gate": 0.0, "missing_rate": 0.0}
        x_raw = wins[:, -1, :].astype(np.float32, copy=False)
        ye, yb, ph = self.backbone._encode_ca3_batched(x_raw)
        d_eff, _, _, max_w, mean_g = self._rollout_np(ye, yb, ph, enable_plasticity=enable_plasticity)
        heads = self._heads_pl if enable_plasticity else self._heads_nopl
        return apply_dual_score_heads(d_eff, heads), {
            "max_abs_w": float(max_w), "mean_plat_gate": float(mean_g), "missing_rate": float(np.mean(~np.isfinite(x_raw))),
        }

    def score_block(
        self, wins: np.ndarray, enable_plasticity: bool = True, head: str = "resolvent"
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        scores, info = self.score_block_both_heads(wins, enable_plasticity=enable_plasticity)
        if head not in scores:
            raise ValueError(f"Unknown head={head!r}; expected one of {tuple(scores.keys())}.")
        return scores[head], info


class LaguerrePeerCABTSP(LaguerreLiftNeuralBTSP):
    """Arm 4a: Strictly LOO peer Laguerre phase-portrait CA-NeuralBTSP (``M_kk == 0``)."""

    def __init__(self, input_dim: int, **kwargs: Any) -> None:
        kwargs["include_self_lag"] = False
        super().__init__(input_dim=input_dim, **kwargs)


class LaguerreSelfLagCABTSP(LaguerreLiftNeuralBTSP):
    """Arm 4b: Peer Laguerre + strictly 1-step-lagged self Laguerre CA-NeuralBTSP."""

    def __init__(self, input_dim: int, **kwargs: Any) -> None:
        kwargs["include_self_lag"] = True
        super().__init__(input_dim=input_dim, **kwargs)


@njit(cache=True)
def _laguerre_selflag_nlms_numba(
    y_seq: np.ndarray, self_lag: np.ndarray, w_peer0: np.ndarray, w_self0: np.ndarray, b0: np.ndarray, mu: float
) -> Tuple[np.ndarray, float]:
    """Strictly causal LOO NLMS with peer ``y_{t,j}`` (``W_kk==0``) + 1-step-lagged self Laguerre."""
    n_steps, k_ch = y_seq.shape
    w_peer, w_self, b = w_peer0.copy(), w_self0.copy(), b0.copy()
    res_out = np.empty((n_steps, k_ch), dtype=np.float64)
    max_w = 0.0
    for t in range(n_steps):
        yt = y_seq[t]
        norm_peer_all = 1.0 + float(np.dot(yt, yt))
        for k in range(k_ch):
            sl0, sl1, sl2 = self_lag[t, k, 0], self_lag[t, k, 1], self_lag[t, k, 2]
            pred = b[k] + float(np.dot(w_peer[k], yt)) + w_self[k, 0] * sl0 + w_self[k, 1] * sl1 + w_self[k, 2] * sl2
            err = yt[k] - pred
            res_out[t, k] = err
            denom = max(1.0, norm_peer_all - yt[k] * yt[k] + sl0 * sl0 + sl1 * sl1 + sl2 * sl2)
            step = mu * err / denom
            if k_ch > 1:
                w_peer[k] += step * yt
                w_peer[k, k] = 0.0
            w_self[k, 0] += step * sl0
            w_self[k, 1] += step * sl1
            w_self[k, 2] += step * sl2
            b[k] += step
            mw = max(abs(float(b[k])), abs(float(w_self[k, 0])), abs(float(w_self[k, 1])), abs(float(w_self[k, 2])))
            if k_ch > 1:
                mw = max(mw, float(np.max(np.abs(w_peer[k]))))
            if mw > max_w:
                max_w = mw
    return res_out, max_w


def _fit_laguerre_selflag_ridge(
    y_tr: np.ndarray, self_lag_tr: np.ndarray, alpha: float = 1e-2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized initial weights for ``LaguerreSelfLagNLMS`` with ``w_peer0[k, k] == 0``."""
    n_obs, k_ch = y_tr.shape
    w_peer0 = np.zeros((k_ch, k_ch), dtype=np.float64)
    w_self0 = np.zeros((k_ch, 3), dtype=np.float64)
    b0 = np.zeros(k_ch, dtype=np.float64)
    ones, denom = np.ones((n_obs, 1), dtype=np.float64), float(max(n_obs, 1))
    for k in range(k_ch):
        peer_idx = [j for j in range(k_ch) if j != k]
        feats = [y_tr[:, peer_idx], self_lag_tr[:, k, :], ones] if peer_idx else [self_lag_tr[:, k, :], ones]
        phi = np.concatenate(feats, axis=1)
        reg = np.full(phi.shape[1], alpha, dtype=np.float64)
        reg[-1] = 1e-4
        coef = np.linalg.solve((phi.T @ phi) / denom + np.diag(reg), (phi.T @ y_tr[:, k]) / denom)
        for pos, j in enumerate(peer_idx):
            w_peer0[k, j] = float(coef[pos])
        w_self0[k, :] = coef[len(peer_idx) : len(peer_idx) + 3]
        b0[k] = float(coef[-1])
    return w_peer0, w_self0, b0


class LaguerreSelfLagNLMS:
    """Fair classical control: LOO NLMS with peer ``y_{t,j}`` + 1-step-lagged self Laguerre."""

    grid: Tuple[float, ...] = (0.01, 0.05, 0.15, 0.30)

    def __init__(self, input_dim: int, pole: float = 0.7, gain_floor: float = 0.0) -> None:
        if not (-1.0 < float(pole) < 1.0):
            raise ValueError(f"Laguerre pole must satisfy |a| < 1, got {pole}.")
        self.input_dim, self.pole, self.gain_floor = int(input_dim), float(pole), float(gain_floor)
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.w_peer0_: Optional[np.ndarray] = None
        self.w_self0_: Optional[np.ndarray] = None
        self.b0_: Optional[np.ndarray] = None
        self.selected_mu_: float = float(self.grid[0])
        self._heads: Optional[Dict[str, np.ndarray]] = None
        self.telemetry_: Dict[str, float] = {}

    def param_count(self) -> int:
        return int(self.input_dim * (self.input_dim + 3)) if self.input_dim > 1 else 4

    def _to_asinh_and_self_lag(self, x_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.x_mu_ is not None and self.x_sd_ is not None
        x_std = (x_raw.astype(np.float64, copy=False) - self.x_mu_.astype(np.float64)) / self.x_sd_.astype(np.float64)
        y_seq = np.ascontiguousarray(
            np.arcsinh(carry_forward_missing(torch.from_numpy(x_std), dim=0).numpy()), dtype=np.float64
        )
        lag = _laguerre_lift_numba_3d(np.ascontiguousarray(y_seq[None, :, :]), self.pole)[0]
        return y_seq, np.ascontiguousarray(_lag_1step_np(lag), dtype=np.float64)

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> Dict[str, float]:
        self.x_mu_, self.x_sd_ = _fit_standardizer(_training_tail(tr_wins))
        y_tr, _, lag_prev_tr = _extract_training_laguerre_samples(tr_wins, self.x_mu_, self.x_sd_, self.pole)
        self.w_peer0_, self.w_self0_, self.b0_ = _fit_laguerre_selflag_ridge(y_tr, lag_prev_tr)

        y_sel, sl_sel = self._to_asinh_and_self_lag(sel_wins[:, -1, :])
        y_q, sl_q = self._to_asinh_and_self_lag(q_wins[:, -1, :])
        w_s, w_q = min(16, max(0, len(y_sel) // 4)), min(16, max(0, len(y_q) // 4))

        best_mu, best_mse, best_res = float(self.grid[0]), float("inf"), None
        for mu in self.grid:
            rs, _ = _laguerre_selflag_nlms_numba(y_sel, sl_sel, self.w_peer0_, self.w_self0_, self.b0_, float(mu))
            rq, _ = _laguerre_selflag_nlms_numba(y_q, sl_q, self.w_peer0_, self.w_self0_, self.b0_, float(mu))
            mse = 0.5 * (float(np.mean(rs[w_s:] ** 2)) + float(np.mean(rq[w_q:] ** 2)))
            if np.isfinite(mse) and (mse < best_mse or best_res is None):
                best_mse, best_mu, best_res = mse, float(mu), (rs, rq)

        assert best_res is not None
        self.selected_mu_ = best_mu
        self._heads = fit_dual_score_heads([best_res[0], best_res[1]], gain_floor=self.gain_floor)
        self.telemetry_ = {"selected_mu": best_mu, "sel_q_mse": best_mse, "n_params": float(self.param_count())}
        return dict(self.telemetry_)

    def score_block_both_heads(self, wins: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        if self._heads is None or self.w_peer0_ is None or self.w_self0_ is None or self.b0_ is None:
            raise RuntimeError("LaguerreSelfLagNLMS must be fit before scoring.")
        if len(wins) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"resolvent": empty, "cauchy_nll": empty.copy()}, {"max_abs_w": 0.0}
        y_seq, sl_seq = self._to_asinh_and_self_lag(wins[:, -1, :])
        res, max_w = _laguerre_selflag_nlms_numba(y_seq, sl_seq, self.w_peer0_, self.w_self0_, self.b0_, self.selected_mu_)
        return apply_dual_score_heads(res, self._heads), {"max_abs_w": float(max_w), "selected_mu": float(self.selected_mu_)}

    def score_block(self, wins: np.ndarray, head: str = "resolvent") -> Tuple[np.ndarray, Dict[str, float]]:
        scores, info = self.score_block_both_heads(wins)
        if head not in scores:
            raise ValueError(f"Unknown head={head!r}; expected one of {tuple(scores.keys())}.")
        return scores[head], info


__all__ = [
    "LaguerreCA3Backbone", "LaguerreLiftNeuralBTSP", "LaguerrePeerCABTSP",
    "LaguerreSelfLagCABTSP", "LaguerreSelfLagNLMS", "apply_dual_score_heads",
    "ca_btsp_param_count", "fit_dual_score_heads", "laguerre_lift_causal",
    "verify_laguerre_orthonormality",
]
