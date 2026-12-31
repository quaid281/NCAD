"""Architecture #1: Crouzeix-Mori-Zwanzig Selective State-Space Fluid Operator (Crouzeix-MZ-FDT).

Grounds every layer in literal first-principles open/dissipative fluid mechanics and MATH_CATALOG:
  1. Complete Crouzeix Left-Half-Plane Generator (MATH_CATALOG #325):
       A_theta(h) = Omega_theta(h) - D_theta(h),
       Omega_theta = P Q^T - Q P^T  (skew-symmetric vorticity),
       D_theta     = diag(d_theta) + U U^T >= eps_d I  (SPD eddy viscosity),
     so Re(v^T A_theta v) <= -eps_d ||v||^2 < 0 identically -> W(A_theta) in left half-plane.
  2. Structurally Passive Bochner-Prony Mori-Zwanzig Memory Kernel (ALIEN-220 SSM):
       K(tau) = sum_m (diag(w_m) + V_m V_m^T) * exp(-alpha_m * tau) * cos(omega_m * tau),
     with w_m >= 0, alpha_m > 0, and exact tau=0 half-weight bundled into D_theta so the
     discrete-time spectral real part Re(K_0/2 + sum_{tau>=1} K(tau) e^{-i w tau}) >= 0 for all w!
  3. Smoothly Bounded External Forcing (MATH_CATALOG #376, forced viscous universality):
       f_theta(h) = raw_f / sqrt(1 + (raw_f / c)^2),
     enabling driven cycles (e.g., ECG) without OOD amplitude explosion.
  4. Generalized 2nd Fluctuation-Dissipation Temperature (MATH_CATALOG #093 / ALIEN-128):
       T_{t,k} = phi_theta(h_{t-1})_k * d_tot_{t,k},
     trained with the exact 1-term fluctuating GLE negative log-likelihood.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvContext(nn.Module):
    """Strictly causal 1D convolutional context encoder over full-K viscoelastic stress bank."""

    def __init__(self, k_channels: int, n_scales: int, hidden: int = 48, kernel_size: int = 5) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_scales = int(n_scales)
        self.hidden = int(hidden)
        self.kernel_size = int(kernel_size)
        in_dim = self.k_channels * self.n_scales
        self.in_proj = nn.Linear(in_dim, self.hidden)
        self.conv1 = nn.Conv1d(self.hidden, self.hidden, kernel_size=self.kernel_size)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=self.kernel_size, dilation=2)
        self.norm1 = nn.LayerNorm(self.hidden)
        self.norm2 = nn.LayerNorm(self.hidden)

    def forward(self, stress_bank: torch.Tensor) -> torch.Tensor:
        """Map ``stress_bank`` ``[B, T, K, M]`` -> strictly causal context ``[B, T, H]``."""
        bsz, t_len, k_ch, m_sc = stress_bank.shape
        h = self.in_proj(stress_bank.reshape(bsz, t_len, k_ch * m_sc))
        h = F.silu(self.norm1(h))
        x_c = h.transpose(1, 2)
        pad1 = self.kernel_size - 1
        y1 = self.conv1(F.pad(x_c, (pad1, 0)))
        h = self.norm2(h + F.silu(y1.transpose(1, 2)))
        pad2 = 2 * (self.kernel_size - 1)
        y2 = self.conv2(F.pad(h.transpose(1, 2), (pad2, 0)))
        return h + F.silu(y2.transpose(1, 2))


class PassivePronyMemoryKernel(nn.Module):
    """Exact discrete-time passive Bochner-Prony Mori-Zwanzig memory operator.

    Parameterized as:
        K(tau) = sum_{m=1}^{R} (diag(w_m) + V_m V_m^T) * exp(-alpha_m * tau) * cos(omega_m * tau),
    with w_m > 0, alpha_m > 0. The causal convolution sum_{tau=1}^{L} K(tau) x_{t-tau}
    executes vectorized via F.conv1d (zero Python time loop).
    """

    def __init__(self, k_channels: int, n_modes: int = 4, rank: int = 4, mem_len: int = 24) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_modes = int(n_modes)
        self.rank = min(int(rank), self.k_channels)
        self.mem_len = int(mem_len)

        # Log-spaced initial decay rates and frequencies
        init_alpha = torch.linspace(0.15, 1.2, self.n_modes)
        init_omega = torch.linspace(0.0, 1.2, self.n_modes)
        self.raw_alpha = nn.Parameter(torch.log(torch.expm1(init_alpha)))
        self.omega = nn.Parameter(init_omega)
        # Small positive initial weights so training starts stably near smooth dynamics
        self.raw_w = nn.Parameter(torch.full((self.n_modes, self.k_channels), -3.0))
        self.v_fac = nn.Parameter(torch.randn(self.n_modes, self.k_channels, self.rank) * (0.08 / math.sqrt(max(self.k_channels, 1))))
        self.register_buffer("lags", torch.arange(1, self.mem_len + 1, dtype=torch.float32))

    def _mode_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = F.softplus(self.raw_alpha) + 0.05  # (R,) strictly > 0
        # Smooth upper cap on diagonal & low-rank memory weights for discrete stability
        w = 0.25 * torch.sigmoid(self.raw_w)  # (R, K) in (0, 0.25)
        v_norm = torch.sqrt(torch.sum(self.v_fac * self.v_fac, dim=(1, 2), keepdim=True) + 1e-6)
        v = self.v_fac * (0.35 / torch.sqrt(1.0 + (v_norm / 0.35) ** 2) / v_norm)  # ||V_m||_F <= 0.35
        return alpha, w, v

    def scalar_kernels(self) -> torch.Tensor:
        """Return exact finite-L passive Bochner-Fejer kernels ``g_m(tau)`` ``[R, L]``.

        Pointwise product of the Poisson kernel ``exp(-alpha * |tau|) cos(omega * tau)`` and
        the Fejer triangular taper ``(1 - |tau| / (L + 1))`` guarantees strictly PSD discrete
        Fourier transform at EVERY frequency ``w in [-pi, pi]`` for finite ``L`` by Schur/Bochner.
        """
        alpha, _, _ = self._mode_params()
        tau = self.lags.unsqueeze(0)  # (1, L)
        fejer = 1.0 - tau / float(self.mem_len + 1)
        return fejer * torch.exp(-alpha.unsqueeze(1) * tau) * torch.cos(self.omega.unsqueeze(1) * tau)

    def diag_k0(self) -> torch.Tensor:
        """Return diagonal of K(0) = sum_m (w_m + row_norm2(V_m)) >= 0, shape ``[K]``."""
        _, w, v = self._mode_params()
        return torch.sum(w, dim=0) + torch.sum(v * v, dim=(0, 2))

    def full_kernel_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(K0 [K, K], K_lags [L, K, K])`` for exact discrete-time passivity verification."""
        _, w, v = self._mode_params()
        g = self.scalar_kernels()  # (R, L)
        eye = torch.eye(self.k_channels, device=w.device, dtype=w.dtype)
        m_mats = w.unsqueeze(2) * eye.unsqueeze(0) + torch.bmm(v, v.transpose(1, 2))  # (R, K, K)
        k0 = torch.sum(m_mats, dim=0)
        k_lags = torch.einsum("rl,rij->lij", g, m_mats)
        return k0, k_lags

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute causal memory integral ``sum_{tau=1}^{L} K(tau) x_{t-tau}`` for ``x_seq`` ``[B, T, K]``.

        Returns ``(mem_out [B, T, K], k0_diag [K])``. Strict causality: ``mem_out[:, t]`` depends
        ONLY on ``x_seq[:, :t]`` (uses lags 1..L strictly before step t).
        """
        bsz, t_len, k_ch = x_seq.shape
        _, w, v = self._mode_params()
        g = self.scalar_kernels()  # (R, L), lag 1..L
        # Flip lags for PyTorch cross-correlation conv1d: index L-1 multiplies x_{t-1}, index 0 multiplies x_{t-L}
        g_rev = torch.flip(g, dims=[1])  # (R, L)

        # Shift x right by 1 so causal window at step t ends at t-1 (strictly causal)
        x_pad = F.pad(x_seq.transpose(1, 2), (self.mem_len, 0))[:, :, : t_len + self.mem_len - 1]
        #Wait: length of x_pad should be t_len + mem_len - 1 so conv1d(kernel=mem_len) outputs length t_len!
        # Verify: x_pad[:, :, t + mem_len - 1] == x_seq[:, t - 1, :] for t >= 1, and 0 for t == 0!
        # Indeed: F.pad(x, (mem_len, 0)) has x[0] at index mem_len.
        # Slicing [:t_len + mem_len - 1] puts x[t-1] at index (t + mem_len - 1), and window [t : t + mem_len]
        # covers indices [t .. t + mem_len - 1] == x[t - mem_len .. t - 1]. Exact!

        # 1. Diagonal passive contribution: K_diag_k(tau) = sum_m w_{m,k} g_m(tau)
        k_diag = torch.einsum("rk,rl->kl", w, g_rev).unsqueeze(1)  # (K, 1, L)
        mem_diag = F.conv1d(x_pad, k_diag, groups=k_ch).transpose(1, 2)  # (B, T, K)

        # 2. Low-rank cross-channel passive contribution: sum_m V_m * conv1d(V_m^T x, g_m)
        # Project x_pad into (B, R*rank, T+L-1)
        x_proj = torch.einsum("rkp,bkt->brpt", v, x_pad).reshape(bsz, self.n_modes * self.rank, -1)
        g_rep = g_rev.unsqueeze(1).expand(self.n_modes, self.rank, self.mem_len).reshape(self.n_modes * self.rank, 1, self.mem_len)
        conv_proj = F.conv1d(x_proj, g_rep, groups=self.n_modes * self.rank)  # (B, R*rank, T)
        conv_proj = conv_proj.reshape(bsz, self.n_modes, self.rank, t_len)
        mem_lr = torch.einsum("rkp,brpt->btk", v, conv_proj)  # (B, T, K)

        k0_diag = torch.sum(w, dim=0) + torch.sum(v * v, dim=(0, 2))
        return mem_diag + mem_lr, k0_diag


def multi_horizon_fdt_loss(
    resid: torch.Tensor, temp: torch.Tensor, horizons: tuple[int, ...] = (1, 8, 64)
) -> torch.Tensor:
    """Exact 1-term multi-horizon fluctuating GLE negative log-likelihood.

    For causal fluctuating force ``F_t`` with variance ``T_t``, the h-step integrated balance
    residual ``R^(h)_t = sum_{s=t-h+1}^t F_s`` has integrated bath variance ``V^(h)_t = sum T_s``.
    """
    t_len = resid.shape[1]
    # Zero out index 0 (no causal previous step) before cumulative sums
    r0 = resid.clone()
    r0[:, 0, :] = 0.0
    v0 = temp.clone()
    v0[:, 0, :] = 0.0
    cs_r = torch.cumsum(r0, dim=1)
    cs_v = torch.cumsum(v0, dim=1)
    losses = []
    for h in horizons:
        if t_len <= h + 1:
            continue
        r_h = cs_r[:, h:, :] - cs_r[:, :-h, :]
        v_h = torch.clamp(cs_v[:, h:, :] - cs_v[:, :-h, :], min=1e-4, max=1e6)
        losses.append(0.5 * torch.mean((r_h * r_h) / v_h + torch.log(v_h)))
    if not losses:
        v1 = torch.clamp(temp[:, 1:, :], min=1e-4, max=1e6)
        return 0.5 * torch.mean((resid[:, 1:, :] ** 2) / v1 + torch.log(v1))
    return sum(losses) / float(len(losses))


class CrouzeixMZFDTField(nn.Module):
    """Full-K Crouzeix-LHP Non-Normal Generator + Passive Prony-MZ Memory + 2nd-FDT Temperature."""

    def __init__(
        self,
        k_channels: int,
        n_scales: int = 3,
        *,
        hidden: int = 48,
        rank: int = 8,
        n_mem_modes: int = 4,
        mem_rank: int = 4,
        mem_len: int = 24,
        horizons: tuple[int, ...] = (1, 8, 64),
        eps_d: float = 0.02,
        eps_temp: float = 1e-3,
        forcing_cap: float = 4.0,
    ) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_scales = int(n_scales)
        self.hidden = int(hidden)
        self.rank = min(int(rank), self.k_channels)
        self.horizons = tuple(int(h) for h in horizons)
        self.eps_d = float(eps_d)
        self.eps_temp = float(eps_temp)
        self.forcing_cap = float(forcing_cap)

        self.ctx_net = CausalConvContext(k_channels, n_scales, hidden=hidden)
        self.memory = PassivePronyMemoryKernel(k_channels, n_modes=n_mem_modes, rank=mem_rank, mem_len=mem_len)

        # Crouzeix LHP local generator heads (diagonal + low-rank in O(K*rank))
        self.head_d = nn.Linear(hidden, k_channels)
        self.head_u = nn.Linear(hidden, k_channels * self.rank)
        self.head_p = nn.Linear(hidden, k_channels * self.rank)
        self.head_q = nn.Linear(hidden, k_channels * self.rank)
        # Smoothly bounded external forcing (MATH_CATALOG #376)
        self.head_f = nn.Linear(hidden, k_channels)
        # Generalized 2nd-FDT bath effective temperature multiplier phi_theta > 0
        self.head_phi = nn.Linear(hidden, k_channels)

        # Small stable initialization
        for lin in (self.head_u, self.head_p, self.head_q, self.head_f):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02 / math.sqrt(max(hidden, 1)))
            nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.head_d.weight)
        nn.init.constant_(self.head_d.bias, -1.5)
        nn.init.zeros_(self.head_phi.weight)
        # Initialize log(phi) = +1.2 so initial Einstein-FDT temp = exp(log(d_tot) + log_phi) ~ 1.0 (exact parity!)
        nn.init.constant_(self.head_phi.bias, 1.2)

    def _local_operator_factors(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute bounded Crouzeix LHP factors ``(d_diag, U, P, Q)`` from context ``h`` ``[B, T, H]``."""
        bsz, t_len, _ = h.shape
        k_ch, r = self.k_channels, self.rank
        d_diag = self.eps_d + 1.48 * torch.sigmoid(self.head_d(h))  # [B, T, K] in [0.02, 1.50]

        def _cap_mat(raw: torch.Tensor, cap: float) -> torch.Tensor:
            mat = raw.reshape(bsz, t_len, k_ch, r)
            nrm = torch.sqrt(torch.sum(mat * mat, dim=(2, 3), keepdim=True) + 1e-6)
            scale = cap / torch.sqrt(1.0 + (nrm / cap) ** 2) / nrm
            return mat * scale

        u_mat = _cap_mat(self.head_u(h), 0.65)
        p_mat = _cap_mat(self.head_p(h), 0.85)
        q_mat = _cap_mat(self.head_q(h), 0.85)
        return d_diag, u_mat, p_mat, q_mat

    def forward(self, stress_bank: torch.Tensor, primary_stress: torch.Tensor) -> dict[str, torch.Tensor]:
        """Strictly causal prediction of ``delta_x[t] = x[t] - x[t-1]`` for ``t = 1..T-1``.

        Input at index ``t-1`` predicts step ``t``; outputs are aligned to ``[B, T, K]`` with
        index 0 zero-padded (first causal increment occurs at ``t = 1``).
        """
        bsz, t_len, k_ch = primary_stress.shape
        h_all = self.ctx_net(stress_bank)  # [B, T, H], causal up to t

        # Shift context and primary_stress right by 1 so step t uses ONLY history <= t-1
        h_prev = F.pad(h_all[:, :-1, :], (0, 0, 1, 0))
        x_prev = F.pad(primary_stress[:, :-1, :], (0, 0, 1, 0))

        d_diag, u_mat, p_mat, q_mat = self._local_operator_factors(h_prev)

        # Apply A_theta(h_{t-1}) x_{t-1} = (P Q^T - Q P^T - diag(d) - U U^T) x_{t-1}
        ux = torch.einsum("btkr,btk->btr", u_mat, x_prev)
        dissip_lr = torch.einsum("btkr,btr->btk", u_mat, ux)
        dissip = d_diag * x_prev + dissip_lr

        qx = torch.einsum("btkr,btk->btr", q_mat, x_prev)
        px = torch.einsum("btkr,btk->btr", p_mat, x_prev)
        vort_adv = torch.einsum("btkr,btr->btk", p_mat, qx) - torch.einsum("btkr,btr->btk", q_mat, px)

        # Passive Prony-MZ memory integral strictly over lags 1..L before step t
        mem_term, k0_diag = self.memory(primary_stress)

        # Smoothly bounded external forcing (MATH_CATALOG #376)
        raw_f = self.head_f(h_prev)
        forcing = raw_f / torch.sqrt(1.0 + (raw_f / self.forcing_cap) ** 2)

        # Full open Crouzeix-MZ predicted increment (minus 0.5*K0*x_prev to complete discrete passivity)
        dx_pred = vort_adv - dissip - 0.5 * k0_diag.view(1, 1, k_ch) * x_prev - mem_term + forcing

        # Exact log-space Einstein-FDT temperature: T_{t,k} = exp(clamp(log(d_tot) + psi_theta(h_{t-1}), -9, 9))
        # Matches unconstrained exp(logvar) optimization geometry across orders of magnitude while tying T to d_tot!
        d_tot = d_diag + torch.sum(u_mat * u_mat, dim=-1) + 0.5 * k0_diag.view(1, 1, k_ch)
        log_temp = torch.clamp(torch.log(torch.clamp(d_tot, min=1e-4)) + self.head_phi(h_prev), min=-9.0, max=9.0)
        temp = torch.exp(log_temp)

        dx_obs = torch.zeros_like(primary_stress)
        if t_len > 1:
            dx_obs[:, 1:, :] = primary_stress[:, 1:, :] - primary_stress[:, :-1, :]
        resid = dx_obs - dx_pred
        eta = (resid * resid) / temp

        return {
            "dx_pred": dx_pred,
            "dx_obs": dx_obs,
            "resid": resid,
            "temp": temp,
            "eta": eta,
            "d_tot": d_tot,
        }

    def compute_loss(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact 1-term multi-horizon Fluctuating GLE / 2nd-FDT negative log-likelihood."""
        return multi_horizon_fdt_loss(out["resid"], out["temp"], self.horizons)
