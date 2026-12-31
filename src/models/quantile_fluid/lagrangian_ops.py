"""Exact 1D Lagrangian Quantile-Fluid Operators (Benamou-Brenier + Barotropic Thermodynamics).

In 1D Lagrangian mass coordinates u in (0, 1):
  - Fluid parcel position:            Q_t(u) = F_t^{-1}(u)  (monotone Brenier map)
  - Specific volume (1/density):      tau_t(u) = d Q_t(u) / du >= 0
  - Compressible dilatation equation: d/dt log(tau_t + floor) = theta_t(u)  (exact tau > 0, dQ/du >= 0!)
  - Exact W_2^2 kinetic action:       int_0^1 (Q_a(u) - Q_b(u))^2 du
  - Barotropic Helmholtz excess:      f_baro(tau || tau_ref) = tau/tau_ref - 1 - log(tau/tau_ref) >= 0.
"""

from __future__ import annotations

import numpy as np
import torch

DEFAULT_MASS_GRID: tuple[float, ...] = (0.05, 0.1625, 0.275, 0.3875, 0.50, 0.6125, 0.725, 0.8375, 0.95)
MAX_LOG_RATIO: float = 3.0


def extract_quantile_fluid_f64(
    xc: np.ndarray,
    *,
    win: int = 32,
    mass_grid: tuple[float, ...] = DEFAULT_MASS_GRID,
    device: torch.device | str | None = None,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal vectorized Lagrangian quantile map Q_t [T, K, M] and specific volumes tau_t [T, K, M-1]."""
    t_len, k_s = xc.shape
    m_pts = len(mass_grid)
    assert m_pts >= 3 and m_pts % 2 == 1, "mass_grid must have an odd number of points >= 3 (centered on median)"
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    q_out = np.empty((t_len, k_s, m_pts), dtype=np.float64)
    if t_len == 0:
        return q_out, np.empty((0, k_s, m_pts - 1), dtype=np.float64)

    u_arr = np.asarray(mass_grid, dtype=np.float64)
    pos = u_arr * float(win - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, win - 1)
    frac = (pos - lo).astype(np.float32)

    lo_t = torch.from_numpy(lo).to(dev)
    hi_t = torch.from_numpy(hi).to(dev)
    frac_t = torch.from_numpy(frac).view(1, 1, m_pts).to(dev)

    with torch.inference_mode():
        for c0 in range(0, t_len, chunk_size):
            c1 = min(t_len, c0 + chunk_size)
            p0 = c0 - (win - 1)
            if p0 >= 0:
                seg_np = np.ascontiguousarray(xc[p0:c1], dtype=np.float32)
            else:
                pad_block = np.repeat(xc[0:1], -p0, axis=0)
                seg_np = np.ascontiguousarray(np.concatenate([pad_block, xc[0:c1]], axis=0), dtype=np.float32)
            xb = torch.from_numpy(seg_np).to(dev)
            windows = xb.unfold(0, win, 1)  # [n_c, K, win]
            sorted_w, _ = torch.sort(windows, dim=-1)
            q_lo = sorted_w.index_select(-1, lo_t)
            q_hi = sorted_w.index_select(-1, hi_t)
            q_c = q_lo + frac_t * (q_hi - q_lo)
            q_out[c0:c1] = q_c.detach().cpu().numpy().astype(np.float64)

    tau_out = np.maximum(np.diff(q_out, axis=-1), 0.0)
    return q_out, tau_out


def extract_rolling_moments_f64(
    xc: np.ndarray,
    *,
    win: int = 32,
    device: torch.device | str | None = None,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Strictly causal rolling non-fluid summary moments [mean, std, min, max] -> [T, K, 4] float32."""
    t_len, k_s = xc.shape
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    out = np.empty((t_len, k_s, 4), dtype=np.float32)
    if t_len == 0:
        return out
    with torch.inference_mode():
        for c0 in range(0, t_len, chunk_size):
            c1 = min(t_len, c0 + chunk_size)
            p0 = c0 - (win - 1)
            if p0 >= 0:
                seg_np = np.ascontiguousarray(xc[p0:c1], dtype=np.float32)
            else:
                pad_block = np.repeat(xc[0:1], -p0, axis=0)
                seg_np = np.ascontiguousarray(np.concatenate([pad_block, xc[0:c1]], axis=0), dtype=np.float32)
            xb = torch.from_numpy(seg_np).to(dev)
            w = xb.unfold(0, win, 1)  # [n_c, K, win]
            mu = w.mean(dim=-1)
            sd = torch.sqrt(torch.mean((w - mu.unsqueeze(-1)) ** 2, dim=-1) + 1e-12)
            mn = w.min(dim=-1).values
            mx = w.max(dim=-1).values
            out[c0:c1] = torch.stack([mu, sd, mn, mx], dim=-1).detach().cpu().numpy()
    return out


def reconstruct_brenier_quantiles_torch(q_med: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Bijectively integrate median q_med [..., K] and non-negative tau [..., K, M-1] -> Q [..., K, M]."""
    n_int = tau.shape[-1]
    assert n_int % 2 == 0, "Expected even number of intervals M-1 (odd M centered at median)"
    half = n_int // 2
    tau_low = tau[..., :half]
    low_offsets = torch.flip(torch.cumsum(torch.flip(tau_low, dims=[-1]), dim=-1), dims=[-1])
    q_low = q_med.unsqueeze(-1) - low_offsets
    tau_high = tau[..., half:]
    high_offsets = torch.cumsum(tau_high, dim=-1)
    q_high = q_med.unsqueeze(-1) + high_offsets
    return torch.cat([q_low, q_med.unsqueeze(-1), q_high], dim=-1)


def reconstruct_brenier_quantiles_np(q_med: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Float32/64 NumPy exact monotone Brenier quantile integration: (q_med [...,K], tau [...,K,M-1]) -> Q."""
    n_int = tau.shape[-1]
    half = n_int // 2
    low_off = np.cumsum(tau[..., :half][..., ::-1], axis=-1)[..., ::-1]
    high_off = np.cumsum(tau[..., half:], axis=-1)
    return np.concatenate([q_med[..., None] - low_off, q_med[..., None], q_med[..., None] + high_off], axis=-1)


def propagate_dilatation_tau_torch(
    tau_prev: torch.Tensor,
    delta_int_theta: torch.Tensor,
    tau_floor: torch.Tensor,
    max_log_ratio: float = MAX_LOG_RATIO,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Lagrangian compressible continuity step: tilde_tau_hat = (tau_prev + fl) * exp(clamp(int theta)).

    Returns ``(tau_hat >= 0, tilde_tau_hat > 0)`` guaranteeing exact Brenier monotonicity and zero
    identity drift when theta == 0 (tilde_tau_hat == tau_prev + fl identically).
    """
    log_fac = max_log_ratio * torch.tanh(delta_int_theta / max_log_ratio)
    tilde_hat = (tau_prev + tau_floor) * torch.exp(log_fac)
    tau_hat = torch.clamp(tilde_hat - tau_floor, min=0.0)
    return tau_hat, tilde_hat


def propagate_dilatation_tau_np(
    tau_prev: np.ndarray,
    delta_int_theta: np.ndarray,
    tau_floor: np.ndarray,
    max_log_ratio: float = MAX_LOG_RATIO,
) -> np.ndarray:
    """NumPy exact Lagrangian compressible continuity step matching ``propagate_dilatation_tau_torch``."""
    log_fac = max_log_ratio * np.tanh(delta_int_theta / max_log_ratio)
    return np.maximum((tau_prev + tau_floor) * np.exp(log_fac) - tau_floor, 0.0)


def barotropic_free_energy_torch(
    tau_obs: torch.Tensor,
    tau_ref: torch.Tensor,
    tau_floor: torch.Tensor | float = 1e-3,
) -> torch.Tensor:
    """Exact barotropic Helmholtz/Itakura-Saito free-energy excess: ratio - 1 - log(ratio) >= 0."""
    t_o = tau_obs + tau_floor
    t_r = torch.clamp(tau_ref + tau_floor, min=1e-8)
    ratio = torch.clamp(t_o / t_r, min=1e-6, max=1e6)
    return ratio - 1.0 - torch.log(ratio)


def barotropic_free_energy_np(
    tau_obs: np.ndarray,
    tau_ref: np.ndarray,
    tau_floor: np.ndarray | float = 1e-3,
) -> np.ndarray:
    """Exact float64 barotropic Helmholtz/Itakura-Saito free-energy excess: ratio - 1 - log(ratio) >= 0."""
    t_o = tau_obs + tau_floor
    t_r = tau_ref + tau_floor
    ratio = np.clip(t_o / t_r, 1e-6, 1e6)
    return ratio - 1.0 - np.log(ratio)
