"""Model 2: SpectralNSOperatorAD — Galilean-Invariant Subgrid-Eddy Spectral Navier-Stokes Operator.

Operates strictly on trailing 64-step windows via exact Fourier orthogonal decomposition
(`x = x_dc + x_osc`), applying a Cayley-orthogonal unitary Fourier Neural Operator with
exact Navier-Stokes viscous damping `exp(-nu * omega^2)` to contiguous subgrid eddy closure
of `x_osc` and a compact bottleneck equilibrium closure to `x_dc`.
"""

from __future__ import annotations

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

EDDY_LEN = 8


class SpectralNSBlock(nn.Module):
    """Cayley-orthogonal unitary frequency mixing + Navier-Stokes viscous damping `exp(-nu w^2)`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.skew_raw = nn.Parameter(0.05 * torch.randn(self.d_model, self.d_model))
        self.phase_slope = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.raw_nu = nn.Parameter(torch.full((1, 1, self.d_model), -1.0))
        self.norm = nn.LayerNorm(self.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )

    def cayley_orthogonal(self) -> torch.Tensor:
        """Exact orthogonal matrix `U = (I + S)^{-1}(I - S)` with `U^T U = I` structurally."""
        s_mat = 0.5 * (self.skew_raw - self.skew_raw.T)
        eye = torch.eye(self.d_model, device=s_mat.device, dtype=s_mat.dtype)
        return torch.linalg.solve(eye + s_mat, eye - s_mat)

    @property
    def viscosity(self) -> torch.Tensor:
        return F.softplus(self.raw_nu) + 1e-3

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s_len = h.shape[1]
        u_hat = torch.fft.rfft(h, dim=1)
        f_bins = u_hat.shape[1]
        omega = torch.linspace(0.0, 1.0, f_bins, device=h.device, dtype=h.dtype).view(1, f_bins, 1)

        u_orth = self.cayley_orthogonal()
        re_rot = u_hat.real @ u_orth.T
        im_rot = u_hat.imag @ u_orth.T

        ang = self.phase_slope * omega
        c_ph, s_ph = torch.cos(ang), torch.sin(ang)
        visc = torch.exp(-self.viscosity * (omega ** 2))
        re_out = (re_rot * c_ph - im_rot * s_ph) * visc
        im_out = (re_rot * s_ph + im_rot * c_ph) * visc

        h_spec = torch.fft.irfft(torch.complex(re_out, im_out), n=s_len, dim=1)
        return h + h_spec + self.mlp(self.norm(h))


class SpectralNSOperatorAD(nn.Module):
    """Galilean-invariant viscous spectral Navier-Stokes LES eddy closure + steady-state DC closure."""

    mean: torch.Tensor
    std: torch.Tensor
    eval_eps: torch.Tensor

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.s_len = int(s_len)
        self.d_model = int(d_model)
        d_bot = min(16, max(4, self.k_ch))

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        gen = torch.Generator().manual_seed(0)
        self.register_buffer("eval_eps", torch.randn((1, self.s_len, self.k_ch), generator=gen), persistent=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.k_ch))
        self.in_proj = nn.Linear(self.k_ch + 1, self.d_model)
        self.blocks = nn.ModuleList([SpectralNSBlock(self.d_model) for _ in range(2)])
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_head = nn.Sequential(nn.Linear(self.d_model, d_bot), nn.SiLU(), nn.Linear(d_bot, self.k_ch))

        d_dc = max(2, min(12, (self.k_ch + 1) // 2))
        self.dc_net = nn.Sequential(nn.Linear(self.k_ch, d_dc), nn.SiLU(), nn.Linear(d_dc, self.k_ch))

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def _split_galilean(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = (x_cur - self.mean) / self.std
        x_dc = x_norm.mean(dim=1, keepdim=True)
        return x_norm, x_dc, x_norm - x_dc

    def _forward_osc(self, x_osc_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(torch.cat([x_osc_in, obs_mask], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_head(self.out_norm(h))
        return out - out.mean(dim=1, keepdim=True)

    @staticmethod
    def _h1_enstrophy_loss(err_osc: torch.Tensor) -> torch.Tensor:
        s_len = err_osc.shape[1]
        fft = torch.fft.rfft(err_osc, dim=1) / float(max(s_len, 1))
        omega = torch.linspace(0.0, 1.0, fft.shape[1], device=err_osc.device, dtype=err_osc.dtype).view(1, -1, 1)
        return torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2))

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        """Strictly 2-term Parseval objective on contiguous 8-step eddy masking + vorticity noise."""
        x_norm, x_dc, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        dev = x_osc.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))

        starts = torch.randint(0, max(1, s_len - eddy + 1), (bsz, 1), device=dev, generator=rng)
        t_idx = torch.arange(s_len, device=dev).view(1, s_len)
        obs_mask = ((t_idx < starts) | (t_idx >= starts + eddy)).float().unsqueeze(-1)

        eps = torch.randn(x_osc.shape, device=dev, dtype=x_osc.dtype, generator=rng)
        x_in = obs_mask * (x_osc + 0.25 * eps) + (1.0 - obs_mask) * self.mask_token
        x_hat_osc = self._forward_osc(x_in, obs_mask)

        eps_dc = torch.randn(x_dc.shape, device=dev, dtype=x_dc.dtype, generator=rng)
        x_hat_dc = self.dc_net(x_dc + 0.15 * eps_dc)

        l_l2 = F.mse_loss(x_hat_dc + x_hat_osc, x_norm)
        l_h1 = self._h1_enstrophy_loss(x_hat_osc - x_osc)
        return l_l2 + 0.5 * l_h1

    def _eval_eddy_residuals(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, x_dc, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        dev = x_osc.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))

        # Batched deterministic evaluation: [trailing-8 eddy closure, full-window antithetic denoising]
        m_tail = torch.ones((bsz, s_len, 1), device=dev, dtype=x_osc.dtype)
        m_tail[:, -eddy:, :] = 0.0
        m_full = torch.ones((bsz, s_len, 1), device=dev, dtype=x_osc.dtype)
        noise = 0.25 * self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)

        x_in = torch.cat([
            m_tail * x_osc + (1.0 - m_tail) * self.mask_token,
            x_osc + noise,
            x_osc - noise,
        ], dim=0)
        m_in = torch.cat([m_tail, m_full, m_full], dim=0)
        p_tail, p_pos, p_neg = self._forward_osc(x_in, m_in).chunk(3, dim=0)

        e_tail = p_tail[:, -eddy:, :] - x_osc[:, -eddy:, :]
        e_full = 0.5 * (p_pos + p_neg) - x_osc
        e_dc = self.dc_net(x_dc) - x_dc
        return e_tail, e_full, e_dc, x_dc

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        e_tail, e_full, e_dc, _ = self._eval_eddy_residuals(x_cur)
        return 0.5 * torch.mean(e_tail ** 2) + 0.5 * torch.mean(e_full ** 2) + torch.mean(e_dc ** 2) + 0.5 * self._h1_enstrophy_loss(e_full)

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single batched pass returning Galilean-invariant eddy `shock` and full closure `state`."""
        e_tail, e_full, e_dc, x_dc = self._eval_eddy_residuals(x_cur)
        fft = torch.fft.rfft(e_tail, dim=1) / float(max(e_tail.shape[1], 1))
        omega = torch.linspace(0.0, 1.0, fft.shape[1], device=e_tail.device, dtype=e_tail.dtype).view(1, -1, 1)
        h1_tail = torch.sqrt(torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2), dim=(1, 2)) + 1e-8)
        shock = 0.5 * rms_norm(e_tail, dim=-1).mean(dim=1) + 0.5 * h1_tail

        st_osc = rms_norm(e_full, dim=-1).mean(dim=1)
        st_dc = torch.sqrt(torch.mean(e_dc ** 2, dim=(1, 2)) + 0.25 * torch.mean(x_dc ** 2, dim=(1, 2)) + 1e-8)
        state = 0.5 * st_osc + 0.5 * st_dc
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
    """Train SpectralNSOperatorAD on trailing 64-step windows and extract `(shock, state)`."""
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")
    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = SpectralNSOperatorAD(int(k_ch), s_len=tr_sub.shape[1]).to(device)
    model.set_scaler(mean_tr, std_tr)
    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"SpectralNSOperatorAD parameter count {n_params} exceeds 500_000 limit.")

    train_fluid_model(model, tr_sub, val_sub, seed=int(seed), device=device)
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
    """Standard candidate contract returning `SpectralNS_Max` and `SpectralNS_Sum`."""
    ext = fit_and_extract_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch, seed, device)
    obs, n_cal_w = ext["obs"], int(ext["n_cal_w"])
    s_max = TailMatchedUnion(fusion="max").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    s_sum = TailMatchedUnion(fusion="sum").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    return (
        {
            "SpectralNS_Max": score_split_blocks(s_max, obs["va"], obs["te"], n_cal_w),
            "SpectralNS_Sum": score_split_blocks(s_sum, obs["va"], obs["te"], n_cal_w),
        },
        {"n_params": float(ext["n_params"])},
    )
