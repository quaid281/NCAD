"""Architecture #2: Neural Fluctuating Multi-Relaxation-Time Kinetic Operator (BGK-Permanence-AD).

100% beyond Navier-Stokes, grounded in mesoscopic Boltzmann-BGK kinetic theory and MATH_CATALOG:
  1. D1Q5 Gauss-Hermite Discrete Kinetic Velocity Lattice:
       Exact 5-point Gauss-Hermite quadrature nodes c_q and weights w_q carrying 5 orthogonal
       physical moments: mass, momentum, kinetic temperature, non-equilibrium heat flux, kurtosis.
       Includes exact out-of-lattice tail kinetic energy so extreme shocks (>2.86 sigma) never saturate.
  2. Exact Orthogonal Hermite MRT Collision + Permanence Limiter (MATH_CATALOG #364 & #149):
       f_bgk = (1 - omega_0) f_{t-1} + omega_0 f_eq
       delta_mrt = M^{-1} diag(0, dL1, dL2, dL3, dL4) M (f_eq - f_{t-1})  (exact zero mass sum!)
       f^+ = f_bgk + alpha_pos * delta_mrt  >= eps_0 > 0,  sum_q f^+_q == 1 identically.
     Enforces exact weakly reversible simplex permanence (c_min = eps_0 > 0, c_max <= 1) and
     distinct hydrodynamic (momentum/temperature) vs. kinetic (heat-flux/kurtosis) relaxation.
  3. 1-Term Discrete Boltzmann H-Functional Objective & Knudsen Non-Equilibrium Score:
       H_t = D_KL(f_obs || f^+) + E_tail(u_t),
     catching BOTH Regime I bursts (extreme velocity bins + tail) AND Regime II freezes
     (collapse onto rest velocity c_0 violating permanent Maxwellian equilibrium).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.open_fluid.crouzeix_mz import CausalConvContext


def build_d1q5_hermite_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact unit-variance D1Q5 Gauss-Hermite ``(c, w, M, M_inv)`` in float64.

    Under unit-variance Gaussian measure ``N(0, 1)``, ``sum_q w_q H_m(c_q) H_n(c_q) = m! delta_{mn}``.
    With ``M_{mq} = H_m(c_q) / sqrt(m!)`` and ``M_inv_{qm} = w_q H_m(c_q) / sqrt(m!)``,
    ``M @ M_inv == I_5`` and ``sum_q M_inv_{qm} == delta_{m,0}`` to machine precision.
    """
    # Probabilists' Gauss-Hermite nodes/weights for N(0, 1): x = sqrt(2) * x_phys, w = w_phys / sqrt(pi)
    x_phys, w_phys = np.polynomial.hermite.hermgauss(5)
    c = np.sqrt(2.0) * x_phys
    w = w_phys / math.sqrt(math.pi)
    w = w / np.sum(w)

    # Probabilists' Hermite polynomials He_0 .. He_4
    he = np.stack([
        np.ones_like(c),
        c,
        c**2 - 1.0,
        c**3 - 3.0 * c,
        c**4 - 6.0 * c**2 + 3.0,
    ], axis=0)  # (5, 5)
    norms = np.array([math.sqrt(math.factorial(m)) for m in range(5)], dtype=np.float64)[:, None]
    m_mat = he / norms  # (5, 5)
    m_inv = (w[None, :] * he / norms).T  # (5, 5)
    return c, w, m_mat, m_inv


class BGKPermanenceField(nn.Module):
    """Full-K Neural Fluctuating MRT-BGK Kinetic Operator with Guaranteed Simplex Permanence."""

    def __init__(
        self,
        k_channels: int,
        n_scales: int = 3,
        *,
        hidden: int = 48,
        sigma_v: float = 0.85,
        eps_perm: float = 1e-3,
        use_mrt: bool = True,
    ) -> None:
        super().__init__()
        self.k_channels = int(k_channels)
        self.n_scales = int(n_scales)
        self.hidden = int(hidden)
        self.q_bins = 5
        self.sigma_v = float(sigma_v)
        self.eps_perm = float(eps_perm)
        self.use_mrt = bool(use_mrt)

        c, w, m_mat, m_inv = build_d1q5_hermite_basis()
        self.register_buffer("c_nodes", torch.tensor(c, dtype=torch.float32))
        self.register_buffer("w_quad", torch.tensor(w, dtype=torch.float32))
        self.register_buffer("log_w", torch.log(torch.tensor(w, dtype=torch.float32)))
        self.register_buffer("M_herm", torch.tensor(m_mat, dtype=torch.float32))
        self.register_buffer("M_inv", torch.tensor(m_inv, dtype=torch.float32))
        self.c_max = float(np.max(np.abs(c)))

        # Input to causal encoder: viscoelastic stress bank (M scales) + previous kinetic populations (Q bins)
        self.ctx_net = CausalConvContext(k_channels, n_scales + self.q_bins, hidden=hidden)
        self.eq_head = nn.Linear(hidden, k_channels * self.q_bins)
        nn.init.normal_(self.eq_head.weight, mean=0.0, std=0.02 / math.sqrt(max(hidden, 1)))
        nn.init.zeros_(self.eq_head.bias)

        # Learned BGK base relaxation + 4 MRT differential Hermite moment relaxation rates (m=1..4)
        self.raw_omega0 = nn.Parameter(torch.full((k_channels,), 1.0))  # sigmoid(1.0) ~ 0.73
        self.raw_mrt_delta = nn.Parameter(torch.zeros(k_channels, 4))  # tanh * 0.45 differential relaxation
        # Channel-local prior equilibrium bias (helps stationary channels)
        self.eq_prior = nn.Parameter(torch.zeros(k_channels, self.q_bins))

    def project_to_kinetic(self, u_inc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lift normalized increment ``u_inc`` ``[B, T, K]`` -> ``(f_obs [B, T, K, 5], e_tail [B, T, K])``."""
        diff = u_inc.unsqueeze(-1) - self.c_nodes.view(1, 1, 1, self.q_bins)
        logits = self.log_w.view(1, 1, 1, self.q_bins) - 0.5 * (diff / self.sigma_v) ** 2
        probs = F.softmax(logits, dim=-1)
        f_obs = (1.0 - self.q_bins * self.eps_perm) * probs + self.eps_perm
        # Exact out-of-lattice tail kinetic energy (zero inside [-c_max, +c_max], quadratic outside)
        excess = F.relu(torch.abs(u_inc) - self.c_max)
        e_tail = 0.5 * (excess * excess)
        return f_obs, e_tail

    def mrt_collision(self, f_prev: torch.Tensor, f_eq: torch.Tensor) -> torch.Tensor:
        """Exact mass-conserving, positivity-preserving Hermite MRT-BGK collision (MATH_CATALOG #364 & #149)."""
        if not self.use_mrt:
            return f_eq

        # 1. Convex BGK step: guaranteed in simplex with f_bgk >= eps_perm
        omega0 = (0.10 + 0.88 * torch.sigmoid(self.raw_omega0)).view(1, 1, self.k_channels, 1)
        diff = f_eq - f_prev  # exact zero mass sum: sum_q diff == 0
        f_bgk = f_prev + omega0 * diff

        # 2. Differential Hermite-moment MRT collision on m = 1, 2, 3, 4 (m = 0 mass is strictly conserved!)
        d_lam = 0.45 * torch.tanh(self.raw_mrt_delta)  # [K, 4]
        lam_full = torch.cat([torch.zeros((self.k_channels, 1), device=d_lam.device, dtype=d_lam.dtype), d_lam], dim=1)
        # Transform diff -> Hermite moment space -> scale -> inverse transform
        moments = torch.einsum("mq,btkq->btkm", self.M_herm, diff)
        moments_scaled = moments * lam_full.view(1, 1, self.k_channels, self.q_bins)
        delta_mrt = torch.einsum("qm,btkm->btkq", self.M_inv, moments_scaled)

        # 3. Exact positivity-preserving limiter (guarantees f_post >= eps_perm AND sum_q f_post == 1!)
        # For every bin where delta_mrt < 0, max allowed fraction is (f_bgk - eps_perm) / (-delta_mrt)
        neg_mask = delta_mrt < -1e-12
        safe_denom = torch.where(neg_mask, -delta_mrt, torch.ones_like(delta_mrt))
        ratios = torch.where(neg_mask, torch.clamp(f_bgk - self.eps_perm, min=0.0) / safe_denom, torch.ones_like(delta_mrt))
        alpha_pos = torch.clamp(torch.min(ratios, dim=-1, keepdim=True).values, min=0.0, max=1.0)
        f_post = f_bgk + alpha_pos * delta_mrt
        return f_post

    def forward(
        self,
        stress_bank: torch.Tensor,
        primary_stress: torch.Tensor,
        inc_scale: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal kinetic propagation predicting ``f_obs[t]`` from history ``<= t-1``."""
        bsz, t_len, k_ch = primary_stress.shape
        dx_obs = torch.zeros_like(primary_stress)
        if t_len > 1:
            dx_obs[:, 1:, :] = primary_stress[:, 1:, :] - primary_stress[:, :-1, :]
        u_inc = dx_obs / inc_scale.view(1, 1, k_ch)

        f_obs, e_tail = self.project_to_kinetic(u_inc)  # [B, T, K, 5], [B, T, K]

        # Build strictly causal features at step t from stress_bank[<=t-1] and f_obs[<=t-1]
        kin_feat = torch.cat([stress_bank, f_obs], dim=-1)  # [B, T, K, M + 5]
        h_all = self.ctx_net(kin_feat)  # [B, T, H]

        h_prev = F.pad(h_all[:, :-1, :], (0, 0, 1, 0))
        f_prev = torch.cat([self.w_quad.view(1, 1, 1, self.q_bins).expand(bsz, 1, k_ch, self.q_bins), f_obs[:, :-1, :, :]], dim=1)

        eq_logits = self.eq_head(h_prev).reshape(bsz, t_len, k_ch, self.q_bins) + self.eq_prior.view(1, 1, k_ch, self.q_bins)
        eq_probs = F.softmax(eq_logits, dim=-1)
        f_eq = (1.0 - self.q_bins * self.eps_perm) * eq_probs + self.eps_perm

        f_post = self.mrt_collision(f_prev, f_eq)

        # Exact discrete Boltzmann H-functional (relative entropy D_KL(f_obs || f_post))
        f_post_safe = torch.clamp(f_post, min=1e-7)
        h_div = torch.sum(f_obs * (torch.log(torch.clamp(f_obs, min=1e-7)) - torch.log(f_post_safe)), dim=-1)
        h_div = torch.clamp(h_div, min=0.0)
        return {
            "f_obs": f_obs,
            "f_eq": f_eq,
            "f_post": f_post,
            "h_div": h_div,
            "e_tail": e_tail,
            "score_raw": h_div + e_tail,
        }

    def compute_loss(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact 1-term discrete Boltzmann H-functional objective."""
        return torch.mean(out["h_div"][:, 1:, :])
