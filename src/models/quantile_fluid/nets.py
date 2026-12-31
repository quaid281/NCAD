"""Neural Operators & Strip-the-Physics Control Backbones for Proposal 1 v3.

  1. BrenierContinuityNet:      Helmholtz-decoupled 1D Lagrangian compressible fluid operator with
                                separate advection (g_front, g_med) and dilatation (theta_dilat)
                                causal trunks so d(L_baro)/d(adv_params) == 0 identically while
                                guaranteeing exact dQ/du >= 0 and fewer total params than StripQ.
  2. UnconstrainedQuantileNet:  Equal-capacity Strip-the-Physics control on Q_t(u) (linear dQ/dt = v,
                                zero Brenier monotonicity, zero barotropic pressure law).
  3. UnconstrainedMomentNet:    Equal-capacity non-fluid rolling-moment control on [mean, std, min, max]
                                over W=32 (isolates Lagrangian quantile coordinates vs rolling moments).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.quantile_fluid.lagrangian_ops import (
    barotropic_free_energy_torch,
    propagate_dilatation_tau_torch,
    reconstruct_brenier_quantiles_torch,
)


def trapezoidal_mse_loss(x: torch.Tensor, v: torch.Tensor, horizons: tuple[int, ...]) -> torch.Tensor:
    """Exact multi-horizon trapezoidal integral balance MSE over horizons H."""
    t_len = x.shape[1]
    trap = torch.zeros_like(v)
    if t_len > 1:
        trap[:, 1:] = torch.cumsum(0.5 * (v[:, :-1] + v[:, 1:]), dim=1)
    losses = []
    for h in horizons:
        if t_len <= h:
            continue
        r = (x[:, h:] - x[:, :-h]) - (trap[:, h:] - trap[:, :-h])
        losses.append(torch.mean((r * r) / float(h)))
    return sum(losses) / float(max(len(losses), 1))


def brenier_continuity_loss(
    x_obs: torch.Tensor,
    v0: torch.Tensor,
    q_obs: torch.Tensor,
    tau_obs: torch.Tensor,
    g_front: torch.Tensor,
    g_med: torch.Tensor,
    theta_dilat: torch.Tensor,
    tau_floor: torch.Tensor,
    cont_mask: torch.Tensor,
    horizons: tuple[int, ...],
    alpha_baro: float = 0.10,
) -> torch.Tensor:
    """Two-term physical Brenier-Korteweg continuity objective (zero penalty soup!).

    Term 1: Benamou-Brenier W_2^2 kinetic transport rate (front + monotone advected/dilated quantile fluid, / h).
    Term 2: Dynamic barotropic Helmholtz free-energy rate f_baro(tau_t || tilde_tau_{t|t-h}) / h,
            matching diffusive 1/h horizon scaling so long horizons do not swamp kinetic alignment.
    Uses strictly explicit causal Euler integral for theta_dilat (uses <= t-1 to predict tau_t!).
    """
    l_front = trapezoidal_mse_loss(x_obs, v0 + g_front, horizons)

    t_len = q_obs.shape[1]
    q_med_obs = q_obs[:, :, :, q_obs.shape[-1] // 2]
    v_med = v0 + g_med
    trap_m = torch.zeros_like(v_med)
    if t_len > 1:
        trap_m[:, 1:] = torch.cumsum(0.5 * (v_med[:, :-1] + v_med[:, 1:]), dim=1)

    # Strictly explicit causal integral I_theta[t] = sum_{s=0}^{t-1} theta_s (zero access to tau[t]!)
    int_th = torch.zeros_like(theta_dilat)
    if t_len > 1:
        int_th[:, 1:] = torch.cumsum(theta_dilat[:, :-1], dim=1)

    w2_terms, baro_terms = [], []
    for h in horizons:
        if t_len <= h:
            continue
        q_med_hat = q_med_obs[:, :-h] + (trap_m[:, h:] - trap_m[:, :-h])
        d_th = int_th[:, h:] - int_th[:, :-h]
        tau_hat, tilde_hat = propagate_dilatation_tau_torch(tau_obs[:, :-h], d_th, tau_floor)
        q_hat = reconstruct_brenier_quantiles_torch(q_med_hat, tau_hat)
        diff = q_obs[:, h:] - q_hat
        w2_terms.append(torch.mean((diff * diff) / float(h)))

        # Dynamic barotropic free energy rate (divided by h to match diffusive kinetic rate scaling)
        fb_h = barotropic_free_energy_torch(tau_obs[:, h:] + tau_floor, tilde_hat, tau_floor=0.0) * cont_mask
        denom = torch.clamp(cont_mask.sum() * float(fb_h.shape[0] * fb_h.shape[1] * fb_h.shape[-1]), min=1.0)
        baro_terms.append((fb_h.sum() / denom) / float(h))

    l_w2 = sum(w2_terms) / float(max(len(w2_terms), 1))
    l_baro = sum(baro_terms) / float(max(len(baro_terms), 1))
    return 0.5 * (l_front + l_w2) + float(alpha_baro) * l_baro


class BrenierContinuityNet(nn.Module):
    """Helmholtz-decoupled 1D Lagrangian compressible continuity operator: (g_front, g_med, theta_dilat).

    Splits advection (h_adv = 3/4 * hidden -> g_front, g_med) from compressible dilatation
    (h_dil = 1/2 * hidden -> theta_dilat) so barotropic gradients never interfere with advection
    while keeping strictly fewer total parameters than equal-width UnconstrainedQuantileNet(hidden).
    """

    def __init__(self, k_s: int, n_int: int, hidden: int = 48) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.n_int = int(n_int)
        self.hidden = int(hidden)
        self.h_adv = max(4, (3 * self.hidden) // 4)
        self.h_dil = max(4, self.hidden // 2)
        self.pad1 = 4
        self.pad2 = 8
        self.adv_conv1 = nn.Conv1d(3 * self.k_s, self.h_adv, kernel_size=5, dilation=1)
        self.adv_conv2 = nn.Conv1d(self.h_adv, self.h_adv, kernel_size=5, dilation=2)
        self.head_front = nn.Linear(self.h_adv, self.k_s)
        self.head_med = nn.Linear(self.h_adv, self.k_s)

        self.dil_conv1 = nn.Conv1d(3 * self.k_s, self.h_dil, kernel_size=5, dilation=1)
        self.dil_conv2 = nn.Conv1d(self.h_dil, self.h_dil, kernel_size=5, dilation=2)
        self.head_theta = nn.Linear(self.h_dil, self.k_s * self.n_int)
        for hd in (self.head_front, self.head_med, self.head_theta):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

    def forward(self, feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(g_front [B,T,K], g_med [B,T,K], theta_dilat [B,T,K,M-1])``."""
        ft_c = feat.transpose(1, 2)
        a1 = F.gelu(self.adv_conv1(F.pad(ft_c, (self.pad1, 0))))
        a2 = F.gelu(self.adv_conv2(F.pad(a1, (self.pad2, 0)))).transpose(1, 2)
        d1 = F.gelu(self.dil_conv1(F.pad(ft_c, (self.pad1, 0))))
        d2 = F.gelu(self.dil_conv2(F.pad(d1, (self.pad2, 0)))).transpose(1, 2)
        r_rms = torch.sqrt(torch.mean(x_raw * x_raw, dim=-1, keepdim=True) + 1e-6)
        gamma = 1.0 / (1.0 + 0.1 * r_rms)
        g_front = gamma * self.head_front(a2)
        g_med = gamma * self.head_med(a2)
        # Bounded instantaneous dilatation rate theta_t in (-0.5, 0.5) per step (prevents exp blowup)
        raw_th = self.head_theta(d2).view(feat.shape[0], feat.shape[1], self.k_s, self.n_int)
        theta_dilat = 0.5 * torch.tanh(gamma.unsqueeze(-1) * raw_th)
        return g_front, g_med, theta_dilat


class UnconstrainedQuantileNet(nn.Module):
    """Equal-capacity Strip-the-Physics control on Q_t(u): linear parcel velocity dQ/dt = v, zero monotonicity."""

    def __init__(self, k_s: int, m_pts: int, hidden: int = 48) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.m_pts = int(m_pts)
        self.hidden = int(hidden)
        self.pad1 = 4
        self.pad2 = 8
        self.conv1 = nn.Conv1d(3 * self.k_s, self.hidden, kernel_size=5, dilation=1)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=5, dilation=2)
        self.head_front = nn.Linear(self.hidden, self.k_s)
        self.head_qvel = nn.Linear(self.hidden, self.k_s * self.m_pts)
        for hd in (self.head_front, self.head_qvel):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

    def forward(self, feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = F.gelu(self.conv1(F.pad(feat.transpose(1, 2), (self.pad1, 0))))
        a2 = F.gelu(self.conv2(F.pad(a1, (self.pad2, 0)))).transpose(1, 2)
        r_rms = torch.sqrt(torch.mean(x_raw * x_raw, dim=-1, keepdim=True) + 1e-6)
        gamma = 1.0 / (1.0 + 0.1 * r_rms)
        g_front = gamma * self.head_front(a2)
        g_qvel = gamma.unsqueeze(-1) * self.head_qvel(a2).view(feat.shape[0], feat.shape[1], self.k_s, self.m_pts)
        return g_front, g_qvel


class UnconstrainedMomentNet(nn.Module):
    """Equal-capacity non-fluid Strip-the-Physics control on rolling [mean, std, min, max] over W=32."""

    def __init__(self, k_s: int, hidden: int = 48) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.hidden = int(hidden)
        self.pad1 = 4
        self.pad2 = 8
        # Input: [x_t, mean_t, log_std_t] (exact 3*K_s input parity with fluid nets!)
        self.conv1 = nn.Conv1d(3 * self.k_s, self.hidden, kernel_size=5, dilation=1)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=5, dilation=2)
        self.head_front = nn.Linear(self.hidden, self.k_s)
        self.head_mvel = nn.Linear(self.hidden, self.k_s * 4)
        for hd in (self.head_front, self.head_mvel):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

    def forward(self, m_feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = F.gelu(self.conv1(F.pad(m_feat.transpose(1, 2), (self.pad1, 0))))
        a2 = F.gelu(self.conv2(F.pad(a1, (self.pad2, 0)))).transpose(1, 2)
        r_rms = torch.sqrt(torch.mean(x_raw * x_raw, dim=-1, keepdim=True) + 1e-6)
        gamma = 1.0 / (1.0 + 0.1 * r_rms)
        g_front = gamma * self.head_front(a2)
        g_mvel = gamma.unsqueeze(-1) * self.head_mvel(a2).view(m_feat.shape[0], m_feat.shape[1], self.k_s, 4)
        return g_front, g_mvel
