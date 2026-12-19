"""Model 1: HelmholtzFluidNet — Phase-Space Fokker-Planck / Forced Navier-Stokes AD.

Models multivariate telemetry on trailing 64-step trajectories (zero 256->64 JEPA forecasting)
via a causal phase-space encoder `z_t = enc_causal(x_{t-4:t})` and the Helmholtz-Hodge PDE:

    dz/dt = (-D_theta + J_theta) grad_z Phi_theta(z) + F_ext(t)

Structural invariants (zero loss penalty soup):
  - `Phi_theta(z)`: strongly convex quadratic + log-cosh potential (`Q_theta >= 0.1 I`,
    exact analytical `grad_phi(z)`, satisfying a dimension-free Log-Sobolev inequality).
  - `D_theta >= 0.05 I`: structurally SPD viscous damping.
  - `J_theta = -J_theta^T`: structurally skew-symmetric divergence-free circulation.
  - Per-lag diagonal forcing RMS normalization + L^2 RMS residual norm.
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
    TRAIL_LEN,
    TailMatchedUnion,
    _stride_cap,
    compute_safe_scaler,
    extract_model_observables,
    rms_norm,
    score_split_blocks,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)

LAGS_DEFAULT = (1, 4, 16)


class HelmholtzFluidNet(nn.Module):
    """Phase-space Fokker-Planck / Forced Navier-Stokes fluid detector on trailing `S`-step windows."""

    mean: torch.Tensor
    std: torch.Tensor
    force_scale: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        d_lat: int = 24,
        h_dim: int = 64,
        h_phi: int = 32,
        rank: int = 4,
        sigma_dsm: float = 0.25,
    ) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.d_lat = int(d_lat)
        self.sigma_dsm = float(sigma_dsm)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        self.register_buffer("force_scale", torch.ones(len(LAGS_DEFAULT), 1, 1, self.d_lat), persistent=True)

        # Strictly causal phase-space encoder (position + local velocity; no radial-erasing LayerNorm)
        self.enc1 = nn.Linear(self.k_ch, h_dim)
        self.enc_dw = nn.Conv1d(h_dim, h_dim, kernel_size=5, groups=h_dim)
        self.enc2 = nn.Linear(h_dim, self.d_lat)
        self.dec1 = nn.Linear(self.d_lat, h_dim)
        self.dec2 = nn.Linear(h_dim, self.k_ch)

        # Strongly convex Log-Sobolev Helmholtz free-energy potential Phi_theta(z)
        self.mu_z = nn.Parameter(torch.zeros(self.d_lat))
        self.q_diag_raw = nn.Parameter(torch.full((self.d_lat,), -0.5))
        self.q_factor = nn.Parameter(0.05 * torch.randn(self.d_lat, rank))
        self.w_phi = nn.Parameter(0.1 * torch.randn(h_phi, self.d_lat))
        self.b_phi = nn.Parameter(torch.zeros(h_phi))
        self.a_phi_raw = nn.Parameter(torch.full((h_phi,), -1.0))

        # Helmholtz-Hodge flow operators: SPD damping D_theta and skew-symmetric circulation J_theta
        self.d_diag_raw = nn.Parameter(torch.full((self.d_lat,), -1.0))
        self.d_factor = nn.Parameter(0.05 * torch.randn(self.d_lat, rank))
        self.j_raw = nn.Parameter(0.05 * torch.randn(self.d_lat, self.d_lat))

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def q_matrix(self) -> torch.Tensor:
        """Strictly SPD curvature matrix `Q >= 0.1 * I`."""
        diag = F.softplus(self.q_diag_raw) + 0.1
        return torch.diag(diag) + self.q_factor @ self.q_factor.T

    def damping_matrix(self) -> torch.Tensor:
        """Strictly SPD viscous damping matrix `D >= 0.05 * I`."""
        diag = F.softplus(self.d_diag_raw) + 0.05
        return torch.diag(diag) + self.d_factor @ self.d_factor.T

    def circulation_matrix(self) -> torch.Tensor:
        """Strictly skew-symmetric divergence-free circulation `J = -J^T`."""
        return 0.5 * (self.j_raw - self.j_raw.T)

    def encode(self, x_norm: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.enc1(x_norm))
        h_pad = F.pad(h.transpose(1, 2), (4, 0))
        h_phase = h + F.silu(self.enc_dw(h_pad)).transpose(1, 2)
        return self.enc2(h_phase)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec2(F.silu(self.dec1(z)))

    def phi(self, z: torch.Tensor) -> torch.Tensor:
        """Strongly convex Log-Sobolev Helmholtz potential `Phi_theta(z) >= 0`."""
        dz = z - self.mu_z
        q_mat = self.q_matrix()
        quad = 0.5 * torch.sum(dz * (dz @ q_mat), dim=-1)
        lin = dz @ self.w_phi.T + self.b_phi
        abs_lin = torch.abs(lin)
        logcosh = abs_lin + torch.log1p(torch.exp(-2.0 * abs_lin)) - math.log(2.0)
        alpha = F.softplus(self.a_phi_raw)
        return quad + torch.sum(logcosh * alpha, dim=-1)

    def grad_phi(self, z: torch.Tensor) -> torch.Tensor:
        """Exact closed-form analytical gradient `grad_z Phi_theta(z)` (inference_mode safe)."""
        dz = z - self.mu_z
        q_mat = self.q_matrix()
        lin = dz @ self.w_phi.T + self.b_phi
        alpha = F.softplus(self.a_phi_raw)
        return dz @ q_mat + (torch.tanh(lin) * alpha) @ self.w_phi

    def fluid_velocity(self, z: torch.Tensor) -> torch.Tensor:
        """Autonomous Helmholtz-Hodge velocity `v_theta(z) = (-D_theta + J_theta) grad_phi(z)`."""
        op = -self.damping_matrix() + self.circulation_matrix()
        return self.grad_phi(z) @ op.T

    def _active_lags(self, s_len: int) -> tuple[int, ...]:
        lags = tuple(d for d in LAGS_DEFAULT if d < s_len)
        return lags if lags else (1,)

    def _forcing_residuals(self, z: torch.Tensor) -> list[torch.Tensor]:
        lags = self._active_lags(z.shape[1])
        v_all = self.fluid_velocity(z)
        return [(z[:, d:, :] - z[:, :-d, :]) / float(d) - v_all[:, :-d, :] for d in lags]

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        """Strictly 2-term physical objective: denoising reconstruction + Fokker-Planck/NS closure."""
        x_norm = (x_cur - self.mean) / self.std
        z = self.encode(x_norm)
        eps_r = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
        l_recon = F.mse_loss(self.decode(z + 0.15 * eps_r), x_norm)

        eps_dsm = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
        z_noisy = z + self.sigma_dsm * eps_dsm
        l_dsm = F.mse_loss(self.sigma_dsm * self.grad_phi(z_noisy), eps_dsm)

        f_res = self._forcing_residuals(z)
        l_ns = sum(torch.mean(r ** 2) for r in f_res) / float(len(f_res))
        return l_recon + (0.5 * l_dsm + 0.5 * l_ns)

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        x_norm = (x_cur - self.mean) / self.std
        z = self.encode(x_norm)
        l_recon = F.mse_loss(self.decode(z), x_norm)
        f_res = self._forcing_residuals(z)
        l_ns = sum(torch.mean(r ** 2) for r in f_res) / float(len(f_res))
        return l_recon + 0.5 * l_ns

    @torch.inference_mode()
    def fit_forcing_whitener(self, tr_sub: np.ndarray, device: torch.device, batch_size: int = 256) -> None:
        """Fit per-lag diagonal latent forcing RMS scale strictly on nominal `X_fit`."""
        self.eval()
        n_lags = len(LAGS_DEFAULT)
        sum_sq = [torch.zeros(self.d_lat, device=device, dtype=torch.float64) for _ in range(n_lags)]
        cnt = [0] * n_lags
        for i in range(0, len(tr_sub), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).float().to(device)
            z = self.encode((xb - self.mean) / self.std)
            for li, r in enumerate(self._forcing_residuals(z)):
                r_tail = r[:, -min(16, r.shape[1]) :, :].to(torch.float64)
                sum_sq[li] += torch.sum(r_tail ** 2, dim=(0, 1))
                cnt[li] += int(r_tail.shape[0] * r_tail.shape[1])
        for li in range(n_lags):
            if cnt[li] > 0:
                rms = torch.sqrt(sum_sq[li] / float(cnt[li])).clamp(min=0.05).to(torch.float32)
                self.force_scale[li].copy_(rms.view(1, 1, self.d_lat))

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single pass returning trailing latent forcing `shock` and 64-step fluid energy `state`."""
        x_norm = (x_cur - self.mean) / self.std
        z = self.encode(x_norm)
        f_res = self._forcing_residuals(z)

        sh_parts, full_f_parts = [], []
        for li, r in enumerate(f_res):
            f_step = rms_norm(r / self.force_scale[li], dim=-1)
            sh_parts.append(f_step[:, -min(4, f_step.shape[1]) :].mean(dim=1))
            full_f_parts.append(f_step.mean(dim=1))

        shock = torch.stack(sh_parts, dim=0).mean(dim=0)
        f_parcel = torch.stack(full_f_parts, dim=0).mean(dim=0)

        t32 = min(32, z.shape[1])
        z_tail, x_tail = z[:, -t32:, :], x_norm[:, -t32:, :]
        e_phi = torch.sqrt(torch.clamp(self.phi(z_tail).mean(dim=1) / float(self.d_lat), min=0.0) + 1e-8)
        e_rec = rms_norm(self.decode(z_tail) - x_tail, dim=-1).mean(dim=1)
        state = (f_parcel + e_phi + e_rec) / 3.0
        return {"shock": shock, "state": state}


def fit_and_extract_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train HelmholtzFluidNet on trailing 64-step windows and extract `(shock, state)` observables."""
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")
    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = HelmholtzFluidNet(int(k_ch)).to(device)
    model.set_scaler(mean_tr, std_tr)
    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"HelmholtzFluidNet parameter count {n_params} exceeds 500_000 limit.")

    train_fluid_model(model, tr_sub, val_sub, seed=int(seed), device=device)
    model.fit_forcing_whitener(tr_sub, device=device)

    splits, n_cal_w = slice_post_blocks(post_w, te_w, sp, TRAIL_LEN)
    obs = {k: extract_model_observables(model, v, device) for k, v in splits.items()}
    del model
    return {"obs": obs, "mean_tr": mean_tr, "std_tr": std_tr, "n_params": float(n_params), "n_cal_w": n_cal_w}


def fit_and_score_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Standard candidate contract returning `HelmholtzFluid_Max` and `HelmholtzFluid_Sum`."""
    ext = fit_and_extract_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch, seed, device)
    obs, n_cal_w = ext["obs"], int(ext["n_cal_w"])
    s_max = TailMatchedUnion(fusion="max").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    s_sum = TailMatchedUnion(fusion="sum").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    return (
        {
            "HelmholtzFluid_Max": score_split_blocks(s_max, obs["va"], obs["te"], n_cal_w),
            "HelmholtzFluid_Sum": score_split_blocks(s_sum, obs["va"], obs["te"], n_cal_w),
        },
        {"n_params": float(ext["n_params"])},
    )
