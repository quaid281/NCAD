"""Multi-horizon explicit-Euler Lagrangian quantile continuity + exact det J == 1 Cauchy-Stokes operators.

Fuses Phase 1's multi-horizon 1D Lagrangian quantile continuity (``dQ_t/dt = v_t``, ``H=(1,8,64)``)
with Phase 2's coordinate-free Cauchy-Stokes incompressible feature flow (``det J == 1``):
  - ``CausalFluidTrunk``: single shared causal dilated Conv1d producing velocity corrections at
    step ``s`` AND strictly past context ``h_{t-1}`` (shifted right by 1 step so ``dh_{t-1}/dx_t == 0``).
  - ``explicit_euler_residuals_torch`` / ``explicit_euler_residuals_np``: exact left-Riemann integral
    ``I_v[t] = sum_{s=0}^{t-1} v_s`` so ``d(r_front_1(t)) / d(x_t) == I_{K_s}`` identically.
  - ``MultiHorizonIncompFlow``: shared Cauchy-Stokes ``IncompressibleFlowBlock`` stack applied
    along the channel axis across front and all ``M`` Lagrangian quantile residuals (single batched
    Woodbury-Cayley LU solve per timestep across all parcels/horizons).
  - ``MultiHorizonAdditiveNICEFlow``: equal-capacity coordinate-split additive NICE coupling control.
  - ``multi_horizon_incomp_nll_loss``: exact volume-preserving multi-horizon Gaussian NLL (zero penalty soup).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.incompressible_flow.operators import (
    CayleyVorticityLayer,
    IncompressibleFlowBlock,
    _AdditiveCouplingStep,
)


def _apply_cayley_multi(
    vort: CayleyVorticityLayer, y: torch.Tensor, h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply ``CayleyVorticityLayer`` to multi-parcel ``y [..., P, K_s]`` with ONE LU solve per step."""
    if vort.k_s < 2:
        return y, None
    q0 = vort.static_orthogonal(y.dtype)
    assert q0 is not None
    m_vec = vort.s_bound * torch.tanh(vort.m_proj(h) / vort.s_bound)  # [..., n_dyn]
    m_mat = m_vec.new_zeros((*m_vec.shape[:-1], vort.d_r, vort.d_r))
    m_mat[..., vort._dyn_r, vort._dyn_c] = m_vec
    m_mat[..., vort._dyn_c, vort._dyn_r] = -m_vec

    u_mat = vort.u_basis.to(dtype=y.dtype)
    gram = u_mat.T @ u_mat  # [d_r, d_r]
    uty_t = torch.matmul(y, u_mat).transpose(-1, -2)  # [..., d_r, P]
    rhs = torch.matmul(m_mat, uty_t)  # [..., d_r, P]
    lhs = vort._eye_r.to(dtype=y.dtype) - torch.matmul(m_mat, gram)  # [..., d_r, d_r]
    w = torch.linalg.solve(lhs, rhs).transpose(-1, -2)  # [..., P, d_r]
    y_dyn = y + 2.0 * torch.matmul(w, u_mat.T)
    return torch.matmul(y_dyn, q0.T), q0


def apply_incomp_block_multi(blk: IncompressibleFlowBlock, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Apply Cauchy-Stokes block ``Q_0^T o Shear o Strain o Q_0 Q_dyn(h)`` to ``y [..., P, K_s]``."""
    u, q0 = _apply_cayley_multi(blk.vorticity, y, h)
    h_exp = h.unsqueeze(-2)
    u = blk.strain(u, h_exp)
    u = blk.shear(u, h_exp)
    if q0 is not None:
        u = torch.matmul(u, q0)
    return u


def explicit_euler_residuals_torch(
    obs: torch.Tensor, vel: torch.Tensor, horizons: tuple[int, ...]
) -> list[tuple[int, torch.Tensor]]:
    """Exact strictly-causal left-Riemann multi-horizon balance residuals scaled by ``1/sqrt(h)``.

    ``I_v[t] = sum_{s=0}^{t-1} v_s`` uses ONLY steps ``<= t-1``, guaranteeing
    ``d(r_1(t)) / d(obs_t) == I`` identically (since ``sqrt(1) == 1``).
    """
    t_len = obs.shape[1]
    int_v = torch.zeros_like(vel)
    if t_len > 1:
        int_v[:, 1:] = torch.cumsum(vel[:, :-1], dim=1)
    out: list[tuple[int, torch.Tensor]] = []
    for h in horizons:
        if t_len <= h:
            continue
        r_h = (obs[:, h:] - obs[:, :-h]) - (int_v[:, h:] - int_v[:, :-h])
        scale = 1.0 / math.sqrt(float(h))
        out.append((int(h), r_h * scale if h > 1 else r_h))
    return out


def explicit_euler_residuals_np(
    obs: np.ndarray, vel: np.ndarray, horizons: tuple[int, ...]
) -> np.ndarray:
    """Float64 NumPy exact left-Riemann balance residuals ``[T, ..., |H|]`` scaled by ``1/sqrt(h)``."""
    t_len = obs.shape[0]
    int_v = np.zeros_like(vel, dtype=np.float64)
    if t_len > 1:
        int_v[1:] = np.cumsum(vel[:-1], axis=0, dtype=np.float64)
    out = np.zeros((*obs.shape, len(horizons)), dtype=np.float64)
    for j, h in enumerate(horizons):
        if t_len > h:
            r_h = (obs[h:] - obs[:-h]) - (int_v[h:] - int_v[:-h])
            out[h:, ..., j] = r_h / math.sqrt(float(h)) if h > 1 else r_h
    return out


class CausalFluidTrunk(nn.Module):
    """Single shared strictly causal dilated Conv1d trunk for velocity corrections and past context ``h_{t-1}``."""

    def __init__(self, in_dim: int, k_s: int, m_pts: int = 0, *, hidden: int = 36) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.k_s = int(k_s)
        self.m_pts = int(m_pts)
        self.hidden = int(hidden)
        self.pad1 = 4
        self.pad2 = 8
        self.conv1 = nn.Conv1d(self.in_dim, self.hidden, kernel_size=5, dilation=1)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=5, dilation=2)
        self.head_front = nn.Linear(self.hidden, self.k_s)
        nn.init.zeros_(self.head_front.weight)
        nn.init.zeros_(self.head_front.bias)
        self.head_qvel: nn.Linear | None = None
        if self.m_pts > 0:
            self.head_qvel = nn.Linear(self.hidden, self.k_s * self.m_pts)
            nn.init.zeros_(self.head_qvel.weight)
            nn.init.zeros_(self.head_qvel.bias)

    def forward(
        self, feat: torch.Tensor, x_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return ``(g_front [B,T,K], g_qvel [B,T,K,M]|None, h_prev [B,T,H])`` with ``dh_prev[t]/dx[t] == 0``."""
        r_rms = torch.sqrt(torch.mean(x_raw * x_raw, dim=-1, keepdim=True) + 1e-6)
        gamma = 1.0 / (1.0 + 0.1 * r_rms)
        a1 = F.gelu(self.conv1(F.pad(feat.transpose(1, 2), (self.pad1, 0))))
        a2 = F.gelu(self.conv2(F.pad(a1, (self.pad2, 0)))).transpose(1, 2)
        g_front = gamma * self.head_front(a2)
        g_qvel: torch.Tensor | None = None
        if self.head_qvel is not None:
            g_qvel = gamma.unsqueeze(-1) * self.head_qvel(a2).view(
                feat.shape[0], feat.shape[1], self.k_s, self.m_pts
            )
        # Shift trunk features right by 1 step so h_prev[:, t] depends strictly on <= t-1
        h_prev = F.pad(a2[:, :-1, :], (0, 0, 1, 0)) if feat.shape[1] > 0 else a2
        return g_front, g_qvel, h_prev


class MultiHorizonIncompFlow(nn.Module):
    """Unified multi-horizon Lagrangian quantile continuity + coordinate-free Cauchy-Stokes ``det J == 1`` flow."""

    def __init__(
        self,
        in_dim: int,
        k_s: int,
        m_pts: int = 0,
        *,
        hidden: int = 36,
        n_blocks: int = 2,
        rank: int = 8,
        eta_max: float = 1.5,
        shear_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.m_pts = int(m_pts)
        self.hidden = int(hidden)
        self.trunk = CausalFluidTrunk(in_dim, k_s, m_pts, hidden=hidden)
        self.blocks = nn.ModuleList(
            [
                IncompressibleFlowBlock(
                    self.k_s, self.hidden, rank=rank, eta_max=eta_max, shear_scale=shear_scale
                )
                for _ in range(int(n_blocks))
            ]
        )

    def apply_flow_multi(self, r_multi: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Apply exact ``det J == 1`` Cauchy-Stokes flow to ``r_multi [..., P, K_s]`` given ``h_prev [..., H]``."""
        y = r_multi
        for blk in self.blocks:
            y = apply_incomp_block_multi(blk, y, h_prev)
        return y

    def forward_trunk(
        self, feat: torch.Tensor, x_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk(feat, x_raw)

    def front_step1_transform(self, feat: torch.Tensor, x_raw: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        """End-to-end ``z_front_1`` map ``[B, T-1, K_s]`` whose Jacobian w.r.t. ``x_t`` has exact ``det == 1``."""
        g_front, _, h_prev = self.trunk(feat, x_raw)
        _, r1 = explicit_euler_residuals_torch(x_raw, v0 + g_front, (1,))[0]
        return self.apply_flow_multi(r1.unsqueeze(-2), h_prev[:, 1:]).squeeze(-2)


class MultiHorizonAdditiveNICEFlow(nn.Module):
    """Strip-the-Physics control: identical multi-horizon quantile continuity + coordinate-split NICE flow."""

    def __init__(
        self,
        in_dim: int,
        k_s: int,
        m_pts: int = 0,
        *,
        hidden: int = 36,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.m_pts = int(m_pts)
        self.hidden = int(hidden)
        self.trunk = CausalFluidTrunk(in_dim, k_s, m_pts, hidden=hidden)
        mlp_h = max(self.hidden, int(round(0.65 * self.k_s)))
        steps: list[nn.Module] = []
        if self.k_s >= 2:
            for i in range(2 * int(n_blocks)):
                steps.append(_AdditiveCouplingStep(self.k_s, self.hidden, mlp_h, flip=(i % 2 == 1)))
        self.steps = nn.ModuleList(steps)

    def apply_flow_multi(self, r_multi: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Apply exact ``det J == 1`` coordinate-split NICE coupling to ``r_multi [..., P, K_s]``."""
        if not self.steps:
            return r_multi
        h_exp = h_prev.unsqueeze(-2).expand(*r_multi.shape[:-1], h_prev.shape[-1])
        y = r_multi
        for st in self.steps:
            y = st(y, h_exp)
        return y

    def forward_trunk(
        self, feat: torch.Tensor, x_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk(feat, x_raw)

    def front_step1_transform(self, feat: torch.Tensor, x_raw: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        """End-to-end ``z_front_1`` map ``[B, T-1, K_s]`` with exact ``det(d z_front_1(t) / d x_t) == 1``."""
        g_front, _, h_prev = self.trunk(feat, x_raw)
        _, r1 = explicit_euler_residuals_torch(x_raw, v0 + g_front, (1,))[0]
        return self.apply_flow_multi(r1.unsqueeze(-2), h_prev[:, 1:]).squeeze(-2)


def multi_horizon_incomp_nll_loss(
    model: MultiHorizonIncompFlow | MultiHorizonAdditiveNICEFlow,
    feat: torch.Tensor,
    x_obs: torch.Tensor,
    v0: torch.Tensor,
    horizons: tuple[int, ...],
    q_obs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact volume-preserving multi-horizon Gaussian NLL (zero penalty soup, zero collapse).

    Residuals are scaled by ``1/sqrt(h)`` inside ``explicit_euler_residuals_torch`` so
    ``0.5 * mean(z^2)`` yields exact diffusive ``1/h`` horizon weighting while keeping
    ``h=1`` unscaled (``det(d z_front_1 / d x_t) == 1`` identically).
    """
    g_front, g_qvel, h_prev = model.forward_trunk(feat, x_obs)
    f_list = explicit_euler_residuals_torch(x_obs, v0 + g_front, horizons)
    q_list = (
        explicit_euler_residuals_torch(q_obs, v0.unsqueeze(-1) + g_qvel, horizons)
        if (q_obs is not None and g_qvel is not None)
        else None
    )

    losses: list[torch.Tensor] = []
    for idx, (h, r_f) in enumerate(f_list):
        h_h = h_prev[:, h:]  # [B, T-h, H]
        if q_list is not None:
            _, r_q = q_list[idx]  # [B, T-h, K_s, M]
            # Stack [front (1), quantiles (M)] -> [B, T-h, 1+M, K_s] for single batched flow pass
            r_stack = torch.cat([r_f.unsqueeze(-2), r_q.transpose(-1, -2)], dim=-2)
            z_stack = model.apply_flow_multi(r_stack, h_h)
            l_f = 0.5 * torch.mean(z_stack[:, :, 0, :] ** 2)
            l_q = 0.5 * torch.mean(z_stack[:, :, 1:, :] ** 2)
            losses.append(l_f + l_q)
        else:
            z_f = model.apply_flow_multi(r_f.unsqueeze(-2), h_h).squeeze(-2)
            losses.append(0.5 * torch.mean(z_f * z_f))
    return sum(losses) / float(max(len(losses), 1))
