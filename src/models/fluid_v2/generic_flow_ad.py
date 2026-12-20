"""Candidate 3: `GenericFlowAD` — Metriplectic GENERIC Reversible-Irreversible Coupling
+ Fluctuating Kinetic Transport Anomaly Detector.

Architecture & Structural Invariants (zero regularizer soup):
  1. Exact finite-window additive translation invariance (`G_c(X) = X + 1 c^T`) and
     exact `0.0` target leakage via float64 strictly causal prefix centering
     (`mu_ctx = mean(x[:, :C, :])`), causal increments (`x_t - x_{t-1}`), and
     causal prefix-RMS phase normalization (`x_unit = x_rel / sqrt(var_ctx + 1)`).
  2. Causal multi-scale delay-lifted phase encoder (`d_lat = 32`, left-padded
     dilated depthwise Conv1d with dilations `1, 4, 12`) preserving periodic phase.
  3. Exact Metriplectic GENERIC vector field:
         dz/dt = J grad_E(z) - M_perp(z) grad_S(z)
     where:
       - `J = 0.5 * (A - A^T)` is structurally skew-symmetric (`grad_E^T J grad_E == 0`),
       - `M = diag(softplus(m) + M_FLOOR)` is structurally SPD,
       - `M_perp = P_E M P_E` with `P_E = I - (grad_E grad_E^T) / (||grad_E||^2 + eps)`
         enforces BOTH GENERIC degeneracy (`M_perp grad_E == 0`, so `dE/dt == 0` along
         healthy periodic limit cycles) AND non-negative transverse dissipation
         (`grad_S^T M_perp grad_S >= 0`) structurally to machine precision.
     Both `grad_E(z)` and `grad_S(z)` are exact closed-form analytical gradients
     (`torch.inference_mode()` safe; zero double-backprop overhead).
  4. Multi-scale causal midpoint rollout across `Delta in (4, 16, 64)` paired with
     two-sided fluctuating kinetic log-energy transport `|log((E_obs + eps) / (E_pred + eps))|`,
     capturing bursts, periodic phase breaks, multivariate shear, AND flatlines/variance drops.
  5. Strictly <= 2 loss terms (`L_obs_pred + LAMBDA_ROLLOUT * L_generic_rollout`),
     <= 4 free scalar constants (`LAMBDA_ROLLOUT`, `M_FLOOR`, `EPS_ENERGY`, `SHRINK_LAM`),
     and <= 1 post-hoc mechanism (`RidgeShrinkageWhitener` fit strictly on nominal `X_fit`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIN_EPOCHS,
    TRAIN_PATIENCE,
    _stride_cap,
    compute_safe_scaler,
    slice_trailing,
    train_fluid_model,
)

# Architectural geometry (fixed structural dimensions, not tuned thresholds)
S_LEN_DEFAULT = 256
HORIZONS_DEFAULT: tuple[int, ...] = (4, 16, 64)
KIN_WIN_DEFAULT = 8
TAIL_EVAL_DEFAULT = 4
INFER_BATCH_SIZE = 2048
MAX_PARAMS = 150_000
VALID_ABLATIONS: tuple[str, ...] = ("full", "no_degeneracy", "no_kinetic", "plain_mlp", "zero_pred")

# Free scalar constants (4 <= 4 cap)
LAMBDA_ROLLOUT = 0.5
M_FLOOR = 0.02
EPS_ENERGY = 0.02
SHRINK_LAM = 0.20

# Numerical stabilizers
_PROJ_EPS = 1e-12
_NORM_EPS = 1e-8


def _resolve_split_lens(s_len: int) -> tuple[int, int]:
    """Split causal window `S` into strictly causal prefix `C` and trailing target `T`."""
    s_int = int(s_len)
    if s_int < 8:
        raise ValueError(f"Window length must be >= 8, got {s_int}.")
    tgt_len = min(64, max(4, s_int // 4))
    ctx_len = s_int - tgt_len
    return ctx_len, tgt_len


def _active_horizons(s_len: int, tgt_len: int) -> tuple[int, ...]:
    """Select multi-scale horizons `Delta in (4, 16, 64)` valid for `(s_len, tgt_len)`."""
    valid = tuple(d for d in HORIZONS_DEFAULT if d <= tgt_len and d < s_len)
    return valid if valid else (1,)


def _causal_preprocess(
    x_win: torch.Tensor,
    std: torch.Tensor,
    ctx_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact shift-invariant, zero-target-leakage preprocessing.

    Prefix mean subtraction runs in float64 (zero FP64 division) to avoid offset
    cancellation; all downstream centered ops run in native float32 for GPU speed.
    """
    dtype = x_win.dtype
    x64 = x_win.to(torch.float64)
    mu_ctx = x64[:, :ctx_len, :].mean(dim=1, keepdim=True)
    x_rel = (x64 - mu_ctx).to(dtype) / std

    dx = torch.zeros_like(x_rel)
    dx[:, 1:, :] = x_rel[:, 1:, :] - x_rel[:, :-1, :]

    rms_ctx = torch.sqrt(torch.mean(x_rel[:, :ctx_len, :] ** 2, dim=1, keepdim=True) + 1.0)
    x_unit = x_rel / rms_ctx
    return x_rel, dx, x_unit


def _local_kinetic_energy(x_rel: torch.Tensor, dx: torch.Tensor, win_len: int = KIN_WIN_DEFAULT) -> torch.Tensor:
    """Strictly causal local kinetic fluctuation energy `(B, S, K) >= 0` (cancellation-free FP32)."""
    l_eff = min(int(win_len), int(x_rel.shape[1]))
    pad = l_eff - 1
    x_w = F.pad(x_rel.transpose(1, 2), (pad, 0)).unfold(-1, l_eff, 1)
    dx_w = F.pad(dx.transpose(1, 2), (pad, 0)).unfold(-1, l_eff, 1)
    vel_ke = torch.mean(dx_w * dx_w, dim=-1)
    x_c = x_w - torch.mean(x_w, dim=-1, keepdim=True)
    pos_var = torch.mean(x_c * x_c, dim=-1)
    return (vel_ke + pos_var).transpose(1, 2)


def _channel_rms(r: torch.Tensor) -> torch.Tensor:
    """RMS across channels `(..., K) -> (...)`."""
    return torch.sqrt(torch.mean(r * r, dim=-1) + _NORM_EPS)


def _channel_peak_l4(r: torch.Tensor) -> torch.Tensor:
    """Smooth scale-free L4 peak norm across channels `(..., K) -> (...)`."""
    r2 = r * r
    return torch.pow(torch.mean(r2 * r2, dim=-1) + _NORM_EPS * _NORM_EPS, 0.25)


def _logcosh(u: torch.Tensor) -> torch.Tensor:
    """Overflow-safe `log(cosh(u)) >= 0`."""
    au = torch.abs(u)
    return au + torch.log1p(torch.exp(-2.0 * au)) - math.log(2.0)


class RidgeShrinkageWhitener:
    """Single post-hoc mechanism: one-sided ridge-regularized shrinkage Mahalanobis aggregator.

    Fit strictly on nominal `X_fit` observable vectors `(N, P)` with zero dead-channel
    division (`sd_floor` derived from median feature std, shrinkage covariance `>= SHRINK_LAM * I`).
    """

    def __init__(self, shrink_lam: float = SHRINK_LAM) -> None:
        self.shrink_lam = float(shrink_lam)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.chol_: np.ndarray | None = None

    def fit(self, u_fit: np.ndarray) -> "RidgeShrinkageWhitener":
        u64 = np.asarray(u_fit, dtype=np.float64)
        if u64.ndim != 2 or u64.shape[0] == 0 or u64.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D `(N, P)` observables, got shape {u64.shape}.")
        n_obs, p_dim = u64.shape
        mu = np.mean(u64, axis=0)
        centered = u64 - mu[None, :]
        var = np.mean(centered * centered, axis=0)
        raw_sd = np.sqrt(np.maximum(var, 0.0))
        sd_floor = max(float(np.median(raw_sd)) * self.shrink_lam, 1e-3)
        sd = np.sqrt(var + sd_floor * sd_floor)

        z = centered / sd[None, :]
        if n_obs > 1:
            cov = (z.T @ z) / float(n_obs - 1)
        else:
            cov = np.zeros((p_dim, p_dim), dtype=np.float64)
        lam = self.shrink_lam
        cov_reg = (1.0 - lam) * cov + lam * np.eye(p_dim, dtype=np.float64)
        cov_reg = 0.5 * (cov_reg + cov_reg.T)

        self.mu_ = mu
        self.sd_ = sd
        self.chol_ = np.linalg.cholesky(cov_reg)
        return self

    def score(self, u: np.ndarray) -> np.ndarray:
        if self.mu_ is None or self.sd_ is None or self.chol_ is None:
            raise RuntimeError("RidgeShrinkageWhitener must be fitted before scoring.")
        if len(u) == 0:
            return np.empty(0, dtype=np.float32)
        u64 = np.asarray(u, dtype=np.float64)
        d_pos = np.maximum(u64 - self.mu_[None, :], 0.0) / self.sd_[None, :]
        whitened = np.linalg.solve(self.chol_, d_pos.T)
        sc = np.sqrt(np.sum(whitened * whitened, axis=0) + 1e-12)
        return sc.astype(np.float32)


class GenericFlowAD(nn.Module):
    """Metriplectic GENERIC Reversible-Irreversible Coupling + Fluctuating Kinetic Transport Network."""

    mean: torch.Tensor
    std: torch.Tensor
    y_kin_base: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        d_lat: int = 32,
        h_dim: int = 64,
        h_pot: int = 32,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if ablation not in ("full", "no_degeneracy", "no_kinetic", "plain_mlp"):
            raise ValueError(f"Unsupported neural ablation '{ablation}'.")
        self.k_ch = int(k_ch)
        self.d_lat = int(d_lat)
        self.h_dim = int(h_dim)
        self.h_pot = int(h_pot)
        self.ablation = ablation
        self.use_kinetic = ablation != "no_kinetic"

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        self.register_buffer("y_kin_base", torch.zeros(1, 1, self.k_ch), persistent=True)

        # Strictly causal multi-scale delay-lifted phase encoder (left-pad only, no amplitude-erasing LN)
        self.in_proj = nn.Linear(3 * self.k_ch, self.h_dim)
        self.conv_s1 = nn.Conv1d(self.h_dim, self.h_dim, kernel_size=5, dilation=1, groups=self.h_dim)
        self.conv_s2 = nn.Conv1d(self.h_dim, self.h_dim, kernel_size=5, dilation=4, groups=self.h_dim)
        self.conv_s3 = nn.Conv1d(self.h_dim, self.h_dim, kernel_size=5, dilation=12, groups=self.h_dim)
        self.enc_pw = nn.Linear(self.h_dim, self.h_dim)
        self.enc_out = nn.Linear(self.h_dim, self.d_lat)

        # Metriplectic GENERIC generator vs capacity-matched unconstrained MLP ablation
        if self.ablation == "plain_mlp":
            # Capacity-matched 2-layer MLP (~3,412 params vs 3,360 GENERIC params at d=32, h_pot=32)
            mlp_h = max(16, int(round((2 * self.d_lat * self.h_pot + self.d_lat * self.d_lat) / (2.0 * self.d_lat))))
            self.vel_mlp = nn.Sequential(
                nn.Linear(self.d_lat, mlp_h),
                nn.SiLU(),
                nn.Linear(mlp_h, self.d_lat),
            )
        else:
            # Reversible Energy E_theta(z): coercive quadratic + positive log-cosh shells
            self.c_e = nn.Parameter(torch.zeros(self.d_lat))
            self.q_e_raw = nn.Parameter(torch.full((self.d_lat,), -1.0))
            self.w_e = nn.Parameter(0.15 * torch.randn(self.h_pot, self.d_lat))
            self.b_e = nn.Parameter(torch.zeros(self.h_pot))
            self.a_e_raw = nn.Parameter(torch.full((self.h_pot,), -1.0))

            # Irreversible Dissipation Potential S_theta(z): quadratic + signed log-cosh valleys
            self.c_s = nn.Parameter(torch.zeros(self.d_lat))
            self.q_s_raw = nn.Parameter(torch.full((self.d_lat,), -1.0))
            self.w_s = nn.Parameter(0.15 * torch.randn(self.h_pot, self.d_lat))
            self.b_s = nn.Parameter(torch.zeros(self.h_pot))
            self.a_s = nn.Parameter(0.1 * torch.randn(self.h_pot))

            # Skew-symmetric Poisson bracket J = 0.5*(A - A^T) & SPD friction M = diag(softplus(m) + M_FLOOR)
            self.j_raw = nn.Parameter(0.1 * torch.randn(self.d_lat, self.d_lat))
            self.m_raw = nn.Parameter(torch.full((self.d_lat,), -1.5))

        # Decoder: prefix-centered observation (+ per-channel kinetic log-energy when enabled)
        out_dim = 2 * self.k_ch if self.use_kinetic else self.k_ch
        self.dec_h = nn.Linear(self.d_lat, self.h_dim)
        self.dec_out = nn.Linear(self.h_dim, out_dim)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def set_nominal_kinetic(self, e_nom_ch: torch.Tensor) -> None:
        """Anchor kinetic log-energy decoder bias at inverse-softplus of nominal `X_fit` energy."""
        y_nom = torch.log1p(e_nom_ch.to(dtype=torch.float64, device=self.y_kin_base.device).clamp_min(0.0) / EPS_ENERGY)
        y_clamped = y_nom.clamp_min(1e-2)
        inv_sp = torch.log(torch.expm1(y_clamped)).to(torch.float32).view(1, 1, self.k_ch)
        self.y_kin_base.copy_(inv_sp)

    # ------------------------------------------------------------------
    # Exact Metriplectic GENERIC Structural Operators
    # ------------------------------------------------------------------
    def poisson_matrix(self) -> torch.Tensor:
        """Structurally skew-symmetric Poisson tensor `J = -J^T` (`grad_E^T J grad_E == 0`)."""
        return 0.5 * (self.j_raw - self.j_raw.T)

    def friction_diag(self) -> torch.Tensor:
        """Strictly positive SPD friction diagonal `diag(M) >= M_FLOOR`."""
        return F.softplus(self.m_raw) + M_FLOOR

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        """Coercive reversible energy `E_theta(z)` supporting anharmonic periodic limit cycles."""
        dz = z - self.c_e
        q_e = F.softplus(self.q_e_raw) + M_FLOOR
        quad = 0.5 * torch.sum((dz * dz) * q_e, dim=-1)
        lin = dz @ self.w_e.T + self.b_e
        alpha = F.softplus(self.a_e_raw)
        return quad + torch.sum(_logcosh(lin) * alpha, dim=-1)

    def grad_energy(self, z: torch.Tensor) -> torch.Tensor:
        """Exact closed-form analytical `grad_z E_theta(z)` (`torch.inference_mode()` safe)."""
        dz = z - self.c_e
        q_e = F.softplus(self.q_e_raw) + M_FLOOR
        lin = dz @ self.w_e.T + self.b_e
        alpha = F.softplus(self.a_e_raw)
        return dz * q_e + (torch.tanh(lin) * alpha) @ self.w_e

    def entropy(self, z: torch.Tensor) -> torch.Tensor:
        """Irreversible dissipation potential `S_theta(z)`."""
        dz = z - self.c_s
        q_s = F.softplus(self.q_s_raw) + M_FLOOR
        quad = 0.5 * torch.sum((dz * dz) * q_s, dim=-1)
        lin = dz @ self.w_s.T + self.b_s
        return quad + torch.sum(_logcosh(lin) * self.a_s, dim=-1)

    def grad_entropy(self, z: torch.Tensor) -> torch.Tensor:
        """Exact closed-form analytical `grad_z S_theta(z)` (`torch.inference_mode()` safe)."""
        dz = z - self.c_s
        q_s = F.softplus(self.q_s_raw) + M_FLOOR
        lin = dz @ self.w_s.T + self.b_s
        return dz * q_s + (torch.tanh(lin) * self.a_s) @ self.w_s

    def apply_m_perp(
        self,
        g_e: torch.Tensor,
        v: torch.Tensor,
        m_diag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact O(d) action of `M_perp(z) = P_E M P_E` orthogonal to `g_e = grad_E(z)`."""
        m_vec = self.friction_diag() if m_diag is None else m_diag
        norm_sq = torch.sum(g_e * g_e, dim=-1, keepdim=True)
        inv_norm_sq = 1.0 / (norm_sq + _PROJ_EPS)

        # P_E v = v - g_e * (g_e . v) / (||g_e||^2 + eps)
        v_perp = v - g_e * (torch.sum(g_e * v, dim=-1, keepdim=True) * inv_norm_sq)
        mv = v_perp * m_vec
        return mv - g_e * (torch.sum(g_e * mv, dim=-1, keepdim=True) * inv_norm_sq)

    def friction_operator_matrix(self, z: torch.Tensor) -> torch.Tensor:
        """Explicit `(..., d, d)` matrix `M_perp(z) = P_E M P_E` for structural diagnostics."""
        g_e = self.grad_energy(z)
        norm_sq = torch.sum(g_e * g_e, dim=-1, keepdim=True).unsqueeze(-1)
        eye = torch.eye(self.d_lat, device=z.device, dtype=z.dtype)
        p_e = eye - (g_e.unsqueeze(-1) * g_e.unsqueeze(-2)) / (norm_sq + _PROJ_EPS)
        m_diag = self.friction_diag()
        return (p_e * m_diag.unsqueeze(-2)) @ p_e

    def _generic_ops(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute step-invariant GENERIC operator parameters once per rollout."""
        return (
            F.softplus(self.q_e_raw) + M_FLOOR,
            F.softplus(self.a_e_raw),
            F.softplus(self.q_s_raw) + M_FLOOR,
            self.poisson_matrix(),
            self.friction_diag(),
        )

    def _vector_field_fast(
        self,
        z: torch.Tensor,
        ops: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        if self.ablation == "plain_mlp":
            return self.vel_mlp(z)
        assert ops is not None
        q_e, alpha_e, q_s, j_mat, m_diag = ops
        dz_e = z - self.c_e
        g_e = dz_e * q_e + (torch.tanh(dz_e @ self.w_e.T + self.b_e) * alpha_e) @ self.w_e
        dz_s = z - self.c_s
        g_s = dz_s * q_s + (torch.tanh(dz_s @ self.w_s.T + self.b_s) * self.a_s) @ self.w_s
        rev = g_e @ j_mat.T
        if self.ablation == "no_degeneracy":
            return rev - g_s * m_diag
        return rev - self.apply_m_perp(g_e, g_s, m_diag=m_diag)

    def vector_field(self, z: torch.Tensor) -> torch.Tensor:
        """Metriplectic GENERIC flow `J grad_E(z) - M_perp(z) grad_S(z)` (or ablation)."""
        ops = None if self.ablation == "plain_mlp" else self._generic_ops()
        return self._vector_field_fast(z, ops)

    def rollout(self, z0: torch.Tensor, delta: int) -> torch.Tensor:
        """Causal 2-step midpoint rollout of the continuous-time GENERIC flow over horizon `delta`."""
        h = (float(delta) / 64.0) * 0.5
        ops = None if self.ablation == "plain_mlp" else self._generic_ops()
        z = z0
        for _ in range(2):
            k1 = self._vector_field_fast(z, ops)
            k2 = self._vector_field_fast(z + 0.5 * h * k1, ops)
            z = z + h * k2
        return z

    def _rollout_batched(self, z0_cat: torch.Tensor, h_vec: torch.Tensor) -> torch.Tensor:
        """Batched 2-step midpoint rollout over all active horizons in 4 vector-field calls total."""
        ops = None if self.ablation == "plain_mlp" else self._generic_ops()
        z = z0_cat
        for _ in range(2):
            k1 = self._vector_field_fast(z, ops)
            k2 = self._vector_field_fast(z + 0.5 * h_vec * k1, ops)
            z = z + h_vec * k2
        return z

    # ------------------------------------------------------------------
    # Causal Encoder & Observation / Kinetic Decoder
    # ------------------------------------------------------------------
    def encode(self, x_rel: torch.Tensor, dx: torch.Tensor, x_unit: torch.Tensor) -> torch.Tensor:
        """Strictly causal delay-lifted phase encoder mapping `(B, S, K)` triples to `(B, S, d_lat)`."""
        feats = torch.cat([x_rel, dx, x_unit], dim=-1)
        h = F.silu(self.in_proj(feats))
        ht = h.transpose(1, 2)
        b1 = self.conv_s1(F.pad(ht, (4, 0)))
        b2 = self.conv_s2(F.pad(ht, (16, 0)))
        b3 = self.conv_s3(F.pad(ht, (48, 0)))
        h_ms = F.silu((b1 + b2 + b3).transpose(1, 2) / 3.0)
        h = h + F.silu(self.enc_pw(h_ms))
        return self.enc_out(h)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Decode latent phase `z` to `(x_rel_hat, y_kin_hat)` where `y_kin = log1p(E / EPS_ENERGY)`."""
        raw = self.dec_out(F.silu(self.dec_h(z)))
        if not self.use_kinetic:
            return raw, None
        x_hat = raw[..., : self.k_ch]
        y_kin_hat = F.softplus(self.y_kin_base + raw[..., self.k_ch :])
        return x_hat, y_kin_hat

    # ------------------------------------------------------------------
    # Shared Forward, Strictly 2-Term Objective & Observable Extraction
    # ------------------------------------------------------------------
    def _eval_horizons(
        self,
        x_win: torch.Tensor,
        tail_only: bool,
    ) -> dict[str, Any]:
        """Single strictly causal pass evaluating all active horizons `Delta in (4, 16, 64)`."""
        bsz, s_len, _ = x_win.shape
        ctx_len, tgt_len = _resolve_split_lens(s_len)
        horizons = _active_horizons(s_len, tgt_len)

        x_rel, dx, x_unit = _causal_preprocess(x_win, self.std, ctx_len)

        if tail_only:
            t_eval = min(TAIL_EVAL_DEFAULT, tgt_len)
            tgt_idx = torch.arange(s_len - t_eval, s_len, device=x_win.device)
        else:
            step = max(1, tgt_len // 16)
            tgt_idx = torch.arange(ctx_len + step - 1, s_len, step, device=x_win.device)
            if tgt_idx.numel() == 0 or int(tgt_idx[-1].item()) != s_len - 1:
                tgt_idx = torch.cat([tgt_idx, torch.tensor([s_len - 1], device=x_win.device)])

        # Exact causal receptive-field slice for encoder (max left-pad = 48 -> bit-exact on all >= min_z)
        min_z = int(tgt_idx[0].item()) - max(horizons)
        e_start = max(0, min_z - 48)
        z_sub = self.encode(x_rel[:, e_start:, :], dx[:, e_start:, :], x_unit[:, e_start:, :])

        # Slice only the minimal causal suffix required for local kinetic energy on `tgt_idx`
        l_kin = min(KIN_WIN_DEFAULT, tgt_len)
        k_start = max(0, int(tgt_idx[0].item()) - (l_kin - 1))
        e_sub = _local_kinetic_energy(x_rel[:, k_start:, :], dx[:, k_start:, :], win_len=l_kin)
        e_tgt = e_sub[:, tgt_idx - k_start, :]
        y_kin_tgt = torch.log1p(e_tgt / EPS_ENERGY)

        tgt_rel = tgt_idx - e_start
        z_tgt = z_sub[:, tgt_rel, :]
        x_tgt = x_rel[:, tgt_idx, :]

        # Batched 2-step midpoint rollout + single batched decode across all active horizons
        z_ancs = [z_sub[:, tgt_rel - int(delta), :] for delta in horizons]
        z_cat = torch.cat(z_ancs, dim=0)
        h_vals = torch.tensor(
            [(float(delta) / 64.0) * 0.5 for delta in horizons],
            device=x_win.device,
            dtype=z_cat.dtype,
        )
        h_vec = h_vals.repeat_interleave(bsz).view(-1, 1, 1)
        z_pred_all = self._rollout_batched(z_cat, h_vec)
        x_pred_all, y_kin_pred_all = self.decode(z_pred_all)

        n_h = len(horizons)
        z_chunks = z_pred_all.chunk(n_h, dim=0)
        x_chunks = x_pred_all.chunk(n_h, dim=0)
        y_chunks = y_kin_pred_all.chunk(n_h, dim=0) if y_kin_pred_all is not None else (None,) * n_h
        per_h: list[dict[str, torch.Tensor | None]] = [
            {"z_pred": zp, "x_pred": xp, "y_kin_pred": yp}
            for zp, xp, yp in zip(z_chunks, x_chunks, y_chunks)
        ]

        return {
            "ctx_len": ctx_len,
            "horizons": horizons,
            "x_rel": x_rel,
            "z_start": e_start,
            "z_sub": z_sub,
            "z_tgt": z_tgt,
            "x_tgt": x_tgt,
            "e_tgt": e_tgt,
            "y_kin_tgt": y_kin_tgt,
            "per_h": per_h,
        }

    def compute_loss(self, x_win: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        """Strictly 2-term parsimonious loss: `L_obs_pred + LAMBDA_ROLLOUT * L_generic_rollout`."""
        del rng
        out = self._eval_horizons(x_win, tail_only=False)
        z_tgt_det = out["z_tgt"].detach()
        x_tgt = out["x_tgt"]
        y_kin_tgt = out["y_kin_tgt"]
        y_obs_true = torch.cat([x_tgt, y_kin_tgt], dim=-1) if self.use_kinetic else x_tgt

        obs_losses, dyn_losses = [], []
        for h_out in out["per_h"]:
            z_pred = h_out["z_pred"]
            x_pred = h_out["x_pred"]
            y_kin_pred = h_out["y_kin_pred"]
            y_obs_pred = torch.cat([x_pred, y_kin_pred], dim=-1) if (self.use_kinetic and y_kin_pred is not None) else x_pred
            obs_losses.append(F.mse_loss(y_obs_pred, y_obs_true))
            dyn_losses.append(F.mse_loss(z_pred, z_tgt_det))

        l_obs_pred = torch.stack(obs_losses).mean()
        l_generic_rollout = torch.stack(dyn_losses).mean()
        return l_obs_pred + LAMBDA_ROLLOUT * l_generic_rollout

    def val_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(x_win, rng=None)

    def extract_observable_vector(self, x_win: torch.Tensor) -> torch.Tensor:
        """Extract compact multi-scale physical observable vector `(B, P)` on trailing target."""
        out = self._eval_horizons(x_win, tail_only=True)
        z_tgt = out["z_tgt"]
        x_tgt = out["x_tgt"]
        e_tgt = out["e_tgt"]
        y_kin_tgt = out["y_kin_tgt"]
        e_tot_tgt = torch.mean(e_tgt, dim=-1)

        cols: list[torch.Tensor] = []
        for h_out in out["per_h"]:
            r_dyn = z_tgt - h_out["z_pred"]
            r_obs = x_tgt - h_out["x_pred"]
            cols.append(_channel_rms(r_dyn).mean(dim=1))
            cols.append(_channel_rms(r_obs).mean(dim=1))
            cols.append(_channel_peak_l4(r_obs).mean(dim=1))
            if self.use_kinetic and h_out["y_kin_pred"] is not None:
                y_kp = h_out["y_kin_pred"]
                # Exact algebraic identity: |log((E_obs + eps) / (E_pred + eps))| == |y_kin_tgt - y_kp|
                r_kin_ch = torch.abs(y_kin_tgt - y_kp)
                e_pred_ch = EPS_ENERGY * torch.expm1(y_kp.clamp(max=12.0))
                e_pred_tot = torch.mean(e_pred_ch, dim=-1)
                r_kin_tot = torch.abs(torch.log((e_tot_tgt + EPS_ENERGY) / (e_pred_tot + EPS_ENERGY)))
                cols.append(r_kin_tot.mean(dim=1))
                cols.append(_channel_peak_l4(r_kin_ch).mean(dim=1))
        return torch.stack(cols, dim=-1)


@torch.inference_mode()
def _extract_neural_vectors(
    model: GenericFlowAD,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = INFER_BATCH_SIZE,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty((0, 0), dtype=np.float32)
    model.eval()
    bufs: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
        vec = model.extract_observable_vector(xb).detach().cpu().numpy().astype(np.float32)
        bufs.append(vec)
    return np.concatenate(bufs, axis=0)


@torch.inference_mode()
def _fit_zero_pred_nominal_energy(
    tr_sub: np.ndarray,
    std_tr: np.ndarray,
    device: torch.device,
    batch_size: int = INFER_BATCH_SIZE,
) -> torch.Tensor:
    """Estimate nominal per-channel kinetic energy strictly on `X_fit` for `zero_pred` control."""
    k_ch = int(tr_sub.shape[-1])
    std_t = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    s_len = int(tr_sub.shape[1])
    ctx_len, tgt_len = _resolve_split_lens(s_len)
    t_eval = min(TAIL_EVAL_DEFAULT, tgt_len)
    l_kin = min(KIN_WIN_DEFAULT, tgt_len)
    k_start = max(0, s_len - t_eval - (l_kin - 1))
    acc = torch.zeros(k_ch, device=device, dtype=torch.float64)
    cnt = 0
    for i in range(0, len(tr_sub), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).float().to(device)
        x_rel, dx, _ = _causal_preprocess(xb, std_t, ctx_len)
        e_sub = _local_kinetic_energy(x_rel[:, k_start:, :], dx[:, k_start:, :], win_len=l_kin)
        e_tail = e_sub[:, -t_eval:, :].to(torch.float64)
        acc += torch.sum(e_tail, dim=(0, 1))
        cnt += int(e_tail.shape[0] * e_tail.shape[1])
    return (acc / float(max(cnt, 1))).to(torch.float32)


@torch.inference_mode()
def _extract_zero_pred_vectors(
    windows: np.ndarray,
    std_tr: np.ndarray,
    e_nom_ch: torch.Tensor,
    device: torch.device,
    batch_size: int = INFER_BATCH_SIZE,
) -> np.ndarray:
    """0-parameter control on identical causal inputs, horizons, and two-sided kinetic transport."""
    if len(windows) == 0:
        return np.empty((0, 0), dtype=np.float32)
    k_ch = int(windows.shape[-1])
    s_len = int(windows.shape[1])
    ctx_len, tgt_len = _resolve_split_lens(s_len)
    horizons = _active_horizons(s_len, tgt_len)
    t_eval = min(TAIL_EVAL_DEFAULT, tgt_len)
    std_t = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    e_nom_v = e_nom_ch.view(1, 1, k_ch)
    e_nom_tot = torch.mean(e_nom_ch)
    tgt_idx = torch.arange(s_len - t_eval, s_len, device=device)

    bufs: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
        x_rel, dx, _ = _causal_preprocess(xb, std_t, ctx_len)
        e_kin = _local_kinetic_energy(x_rel, dx, win_len=min(KIN_WIN_DEFAULT, tgt_len))
        x_tgt = x_rel[:, tgt_idx, :]
        e_tgt = e_kin[:, tgt_idx, :]
        e_tot_tgt = torch.mean(e_tgt, dim=-1)

        r_kin_nom_ch = torch.abs(torch.log((e_tgt + EPS_ENERGY) / (e_nom_v + EPS_ENERGY)))
        r_kin_nom_tot = torch.abs(torch.log((e_tot_tgt + EPS_ENERGY) / (e_nom_tot + EPS_ENERGY)))
        cols: list[torch.Tensor] = [
            _channel_rms(x_tgt).mean(dim=1),
            _channel_peak_l4(x_tgt).mean(dim=1),
            r_kin_nom_tot.mean(dim=1),
            _channel_peak_l4(r_kin_nom_ch).mean(dim=1),
        ]
        for delta in horizons:
            anc_idx = tgt_idx - int(delta)
            r_lag = (x_tgt - x_rel[:, anc_idx, :]) / math.sqrt(float(delta))
            e_anc = e_kin[:, anc_idx, :]
            e_anc_tot = torch.mean(e_anc, dim=-1)
            r_kin_anc_ch = torch.abs(torch.log((e_tgt + EPS_ENERGY) / (e_anc + EPS_ENERGY)))
            r_kin_anc_tot = torch.abs(torch.log((e_tot_tgt + EPS_ENERGY) / (e_anc_tot + EPS_ENERGY)))
            cols.append(_channel_rms(r_lag).mean(dim=1))
            cols.append(r_kin_anc_tot.mean(dim=1))
            cols.append(_channel_peak_l4(r_kin_anc_ch).mean(dim=1))
        bufs.append(torch.stack(cols, dim=-1).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(bufs, axis=0)


def fit_and_score_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
    ablation: str = "full",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Unified Fluid-V2 contract supporting `full` and 4 knockout ablations.

    Returns `({"GenericFlowAD": (va_scores, te_scores)}, {"n_params": ...})` for `ablation="full"`,
    or `({f"GenericFlowAD_{ablation}": (va_scores, te_scores)}, {"n_params": ...})` for knockouts.
    """
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), S_LEN_DEFAULT)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), S_LEN_DEFAULT)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    offset_va = int(sp["offset_va"])
    va_w = slice_trailing(post_w[offset_va:], S_LEN_DEFAULT)
    te_sl = slice_trailing(te_w, S_LEN_DEFAULT)

    e_nom = _fit_zero_pred_nominal_energy(tr_sub, std_tr, device=device)

    if ablation == "zero_pred":
        n_params = 0
        u_fit = _extract_zero_pred_vectors(tr_sub, std_tr, e_nom, device=device)
        u_va = _extract_zero_pred_vectors(va_w, std_tr, e_nom, device=device)
        u_te = _extract_zero_pred_vectors(te_sl, std_tr, e_nom, device=device)
    else:
        torch.manual_seed(int(seed))
        model = GenericFlowAD(int(k_ch), ablation=ablation).to(device)
        model.set_scaler(mean_tr, std_tr)
        model.set_nominal_kinetic(e_nom)
        n_params = int(sum(p.numel() for p in model.parameters()))
        if n_params > MAX_PARAMS:
            raise RuntimeError(f"GenericFlowAD parameter count {n_params} exceeds {MAX_PARAMS} limit.")

        train_fluid_model(
            model,
            tr_sub,
            val_sub,
            seed=int(seed),
            device=device,
            epochs=TRAIN_EPOCHS,
            patience=TRAIN_PATIENCE,
        )
        u_fit = _extract_neural_vectors(model, tr_sub, device=device)
        u_va = _extract_neural_vectors(model, va_w, device=device)
        u_te = _extract_neural_vectors(model, te_sl, device=device)
        del model

    whitener = RidgeShrinkageWhitener(shrink_lam=SHRINK_LAM).fit(u_fit)
    va_scores = whitener.score(u_va) if len(va_w) > 0 else np.empty(0, dtype=np.float32)
    te_scores = whitener.score(u_te) if len(te_sl) > 0 else np.empty(0, dtype=np.float32)

    arm_name = "GenericFlowAD" if ablation == "full" else f"GenericFlowAD_{ablation}"
    return {arm_name: (va_scores, te_scores)}, {"n_params": float(n_params)}


__all__ = [
    "EPS_ENERGY",
    "GenericFlowAD",
    "HORIZONS_DEFAULT",
    "LAMBDA_ROLLOUT",
    "MAX_PARAMS",
    "M_FLOOR",
    "RidgeShrinkageWhitener",
    "SHRINK_LAM",
    "S_LEN_DEFAULT",
    "VALID_ABLATIONS",
    "fit_and_score_stream",
]
