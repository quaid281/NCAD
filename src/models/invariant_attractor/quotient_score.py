"""Window-centered multiscale temporal encoder, denoising score MLP, and damped ZCA head.

Implements ``window_center`` (backward-compatible alias ``galilean_window_center``) for exact
float64 within-window mean subtraction, ``QuotientMultiscaleEncoder`` (compact causal dilated
Conv1d encoder lifted onto ``S^{d-1}``), ``DenoisingScoreMLP`` & ``QuotientScoreAttractor``
(multi-scale denoising score matching), and ``QuotientGaussianControl`` (closed-form damped
Mahalanobis/ZCA or ridge precision head deployed by ``QuotientZCA``).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._jepa_utils import carry_forward_missing
from src.models.invariant_attractor._hardening import QuotientGaussianControl, safe_rms as _safe_rms

DEFAULT_WIN_LEN: int = 64
DEFAULT_LATENT_DIM: int = 32
DEFAULT_HIDDEN_DIM: int = 32
DEFAULT_SCORE_HIDDEN: int = 64
DEFAULT_SIGMA_MIN: float = 0.05
DEFAULT_SIGMA_MAX: float = 0.30
POOL_MODES: dict[str, int] = {"full7": 7, "no_tail_tv": 4, "deep_only": 3, "last_only": 1}


def window_center(
    windows: torch.Tensor, win_len: Optional[int] = None, center: bool = True, *, strict_win_len: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center causal windows ``(B, W, K)`` in float64 using strictly within-window samples.

    Missing readings are carried forward inside the window; ``center=False`` keeps raw levels.
    Raises ``ValueError`` if ``windows.shape[1] < win_len`` (or ``!= win_len`` when ``strict_win_len``).
    """
    if windows.ndim != 3 or windows.shape[1] == 0 or windows.shape[2] == 0:
        raise ValueError(f"Expected non-empty 3D windows (B, W, K), got shape {tuple(windows.shape)}.")
    if win_len is not None:
        w_req = int(win_len)
        if windows.shape[1] < w_req or (strict_win_len and windows.shape[1] != w_req):
            raise ValueError(f"Expected window length {w_req}, got {windows.shape[1]}.")
        if windows.shape[1] > w_req:
            windows = windows[:, -w_req:, :]
    x64 = carry_forward_missing(windows.to(torch.float64), dim=1, backfill=True)
    mu64 = x64.mean(dim=1, keepdim=True)
    return (x64 - mu64 if center else x64).to(windows.dtype), mu64.squeeze(1)


# Backward-compatible export name preserved for existing scripts and tests.
galilean_window_center = window_center


def vicreg_var_cov_loss(u: torch.Tensor, eps: float = 1e-4, *, var_weight: float = 1.0, cov_weight: float = 0.04) -> torch.Tensor:
    """Variance-covariance anti-collapse regularizer (Bardes et al., 2022)."""
    if u.ndim != 2 or u.shape[0] < 2:
        return u.new_zeros(())
    u_c = u - u.mean(dim=0, keepdim=True)
    std = torch.sqrt(u_c.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (u_c.T @ u_c) / float(max(u_c.shape[0] - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag * off_diag).sum() / float(max(u_c.shape[1], 1))
    return float(var_weight) * var_loss + float(cov_weight) * cov_loss


class CausalDilatedDSBlock(nn.Module):
    """Pre-Norm strictly causal depthwise-separable dilated Conv1d residual block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (int(kernel_size) - 1) * int(dilation)
        self.norm = nn.LayerNorm(channels)
        self.dw_conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, groups=channels)
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        if xt.numel() > 0 and float(xt.detach().abs().amax().item()) > 1e16:
            xt = xt / xt.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        h = self.norm(xt).transpose(1, 2)
        h = F.gelu(self.dw_conv(F.pad(h, (self.pad, 0))))
        return x + self.pw_conv(h)


class QuotientMultiscaleEncoder(nn.Module):
    """Compact causal dilated Conv1d encoder mapping centered windows to ``S^{d-1}``."""

    def __init__(
        self, input_dim: int, latent_dim: int = DEFAULT_LATENT_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dilations: tuple[int, ...] = (1, 4, 16), center: bool = True, pool_mode: str = "full7",
    ) -> None:
        super().__init__()
        if input_dim < 1 or latent_dim < 2:
            raise ValueError(f"Invalid dims input_dim={input_dim}, latent_dim={latent_dim}.")
        if pool_mode not in POOL_MODES:
            raise ValueError(f"Unknown pool_mode={pool_mode!r}; expected one of {tuple(POOL_MODES)}.")
        self.input_dim, self.latent_dim, self.hidden_dim, self.center = int(input_dim), int(latent_dim), int(hidden_dim), bool(center)
        self.pool_mode = str(pool_mode)
        self.in_proj = nn.Conv1d(self.input_dim, self.hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([CausalDilatedDSBlock(self.hidden_dim, 3, d) for d in dilations])
        self.readout = nn.Linear(POOL_MODES[self.pool_mode] * self.hidden_dim, self.latent_dim - 1)
        self.register_buffer("u_mean", torch.zeros(self.latent_dim - 1))
        self.register_buffer("u_rms", torch.tensor(1.0))
        self.register_buffer("scale_fitted", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def _pool_multiscale(h0: torch.Tensor, h_deep: torch.Tensor, pool_mode: str = "full7") -> torch.Tensor:
        if pool_mode == "last_only":
            return torch.nan_to_num(h_deep[:, :, -1])
        t_len = h0.shape[-1]
        rms_d = _safe_rms(h_deep)
        tv_d = torch.mean(torch.abs(h_deep[:, :, 1:] - h_deep[:, :, :-1]), dim=-1) if t_len > 1 else torch.zeros_like(rms_d)
        if pool_mode == "deep_only":
            return torch.nan_to_num(torch.cat([h_deep[:, :, -1], rms_d, tv_d], dim=-1))
        rms0 = _safe_rms(h0)
        if pool_mode == "no_tail_tv":
            return torch.nan_to_num(torch.cat([h0[:, :, -1], rms0, h_deep[:, :, -1], rms_d], dim=-1))
        if pool_mode != "full7":
            raise ValueError(f"Unknown pool_mode={pool_mode!r}; expected one of {tuple(POOL_MODES)}.")
        tail0 = _safe_rms(h0[:, :, -min(8, t_len) :])
        tv0 = torch.mean(torch.abs(h0[:, :, 1:] - h0[:, :, :-1]), dim=-1) if t_len > 1 else torch.zeros_like(rms0)
        return torch.nan_to_num(torch.cat([h0[:, :, -1], tail0, rms0, tv0, h_deep[:, :, -1], rms_d, tv_d], dim=-1))

    def encode_raw(self, x_tilde: torch.Tensor) -> torch.Tensor:
        """Map centered windows ``(B, W, K)`` to pre-sphere coordinates ``u in R^{d-1}``."""
        h0 = self.in_proj(x_tilde.to(dtype=self.in_proj.weight.dtype).transpose(1, 2))
        h = h0
        for blk in self.blocks:
            h = blk(h)
        return self.readout(self._pool_multiscale(h0, h, self.pool_mode))

    def lift_to_sphere(self, u: torch.Tensor) -> torch.Tensor:
        """Bijective inverse-gnomonic lift ``u in R^{d-1} -> z in S^{d-1}`` (float64-safe norm)."""
        u64 = (u.to(torch.float64) - self.u_mean.to(torch.float64)) / self.u_rms.to(torch.float64)
        anchor = torch.full((u.shape[0], 1), math.sqrt(float(self.latent_dim - 1)), dtype=torch.float64, device=u.device)
        return F.normalize(torch.cat([u64, anchor], dim=-1), p=2, dim=-1, eps=1e-6).to(u.dtype)

    @torch.no_grad()
    def fit_lift_scale(self, u_tr: torch.Tensor) -> None:
        """Fit training-only mean and scalar RMS (avoids amplifying dormant coordinates)."""
        u64 = u_tr.detach().to(torch.float64)
        mean = u64.mean(dim=0)
        rms = torch.sqrt(torch.mean((u64 - mean) ** 2) + 1e-4)
        self.u_mean.copy_(mean.to(self.u_mean.dtype))
        self.u_rms.copy_(rms.to(self.u_rms.dtype))
        self.scale_fitted.fill_(True)

    def fit_stage1(
        self, tr_t: torch.Tensor, np_rng: np.random.Generator, *, win_len: int, epochs: int, batch_size: int,
        var_weight: float = 1.0, cov_weight: float = 0.04,
    ) -> torch.Tensor:
        """Train on VICReg terms (skip when ``epochs=0``), freeze the lift scale, return ``z_tr``."""
        w_dtype = self.in_proj.weight.dtype
        if int(epochs) > 0 and len(tr_t) >= 4 and (var_weight > 0.0 or cov_weight > 0.0):
            enc_opt = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-2)
            self.train()
            for _ in range(int(epochs)):
                perm = torch.from_numpy(np_rng.permutation(len(tr_t))).to(tr_t.device)
                for i in range(0, len(perm), batch_size):
                    idx = perm[i : i + batch_size]
                    if len(idx) < 2:
                        continue
                    xt, _ = window_center(tr_t[idx], win_len=win_len, center=self.center)
                    loss = vicreg_var_cov_loss(self.encode_raw(xt.to(w_dtype)), var_weight=float(var_weight), cov_weight=float(cov_weight))
                    if torch.isfinite(loss):
                        enc_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                        enc_opt.step()
        self.eval()
        with torch.inference_mode():
            u_tr = torch.cat([self.encode_raw(window_center(tr_t[i : i + 512], win_len, self.center)[0].to(w_dtype)) for i in range(0, len(tr_t), 512)], dim=0)
            self.fit_lift_scale(u_tr)
            return self.lift_to_sphere(u_tr).detach()

    @torch.inference_mode()
    def encode_windows(
        self, windows: np.ndarray, win_len: int = DEFAULT_WIN_LEN, batch_size: int = 1024, *, strict_win_len: bool = False
    ) -> torch.Tensor:
        """Encode causal numpy windows ``(N, W, K)`` to host-memory ``z in S^{d-1}`` via float64 centering."""
        self.eval()
        arr = np.asarray(windows)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D windows (N, W, K), got shape {arr.shape}.")
        if arr.shape[1] < int(win_len) or (strict_win_len and arr.shape[1] != int(win_len)):
            raise ValueError(f"Expected window length {int(win_len)}, got {arr.shape[1]}.")
        if len(arr) == 0:
            return torch.empty((0, self.latent_dim), dtype=self.in_proj.weight.dtype)
        dev, w_dtype = self.u_mean.device, self.in_proj.weight.dtype
        chunks = []
        for i in range(0, len(arr), batch_size):
            xb64 = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float64))
            xt, _ = window_center(xb64, win_len=win_len, center=self.center, strict_win_len=strict_win_len)
            chunks.append(self.lift_to_sphere(self.encode_raw(xt.to(device=dev, dtype=w_dtype))).cpu())
        return torch.cat(chunks, dim=0)

    def forward(self, windows: torch.Tensor, win_len: Optional[int] = DEFAULT_WIN_LEN) -> torch.Tensor:
        x_tilde, _ = window_center(windows, win_len=win_len, center=self.center)
        return self.lift_to_sphere(self.encode_raw(x_tilde.to(dtype=self.in_proj.weight.dtype)))


class DenoisingScoreMLP(nn.Module):
    """Compact 2-hidden-layer SiLU MLP predicting scaled score ``sigma * s_phi(z, sigma)``."""

    def __init__(
        self, latent_dim: int = DEFAULT_LATENT_DIM, hidden_dim: int = DEFAULT_SCORE_HIDDEN,
        sigma_min: float = DEFAULT_SIGMA_MIN, sigma_max: float = DEFAULT_SIGMA_MAX,
    ) -> None:
        super().__init__()
        if not (0.0 < sigma_min < sigma_max):
            raise ValueError(f"Expected 0 < sigma_min < sigma_max, got ({sigma_min}, {sigma_max}).")
        self.latent_dim, self.sigma_min, self.sigma_max = int(latent_dim), float(sigma_min), float(sigma_max)
        self.log_min, self.log_max = math.log(self.sigma_min), math.log(self.sigma_max)
        self.log_mid = 0.5 * (self.log_min + self.log_max)
        self.log_half = max(0.5 * (self.log_max - self.log_min), 1e-6)
        self.fc1 = nn.Linear(self.latent_dim + 1, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.out = nn.Linear(int(hidden_dim), self.latent_dim)

    def predict_scaled_score(self, z: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        s_feat = (torch.log(sigma) - self.log_mid) / self.log_half
        h = F.silu(self.fc2(F.silu(self.fc1(torch.cat([z, s_feat], dim=-1)))))
        return self.out(h)

    def score(self, z: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.predict_scaled_score(z, sigma) / sigma

    def dsm_loss(self, z: torch.Tensor, rng: Optional[torch.Generator] = None) -> torch.Tensor:
        """Single-term Multi-Scale Denoising Score Matching objective on nominal latents."""
        u = torch.rand((z.shape[0], 1), device=z.device, dtype=z.dtype, generator=rng)
        sigma = torch.exp(self.log_min + u * (self.log_max - self.log_min))
        eps = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
        return F.mse_loss(self.predict_scaled_score(z + sigma * eps, sigma), -eps)


class QuotientScoreAttractor(nn.Module):
    """Window-centered multiscale encoder with a denoising score MLP scored by ``||s_phi(z_t, sigma_min)||_2``."""

    def __init__(
        self, input_dim: int, win_len: int = DEFAULT_WIN_LEN, latent_dim: int = DEFAULT_LATENT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM, score_hidden: int = DEFAULT_SCORE_HIDDEN,
        sigma_min: float = DEFAULT_SIGMA_MIN, sigma_max: float = DEFAULT_SIGMA_MAX, center: bool = True,
        pool_mode: str = "full7",
    ) -> None:
        super().__init__()
        self.win_len, self.latent_dim, self.center, self.pool_mode = int(win_len), int(latent_dim), bool(center), str(pool_mode)
        self.encoder = QuotientMultiscaleEncoder(input_dim, latent_dim, hidden_dim, center=self.center, pool_mode=self.pool_mode)
        self.score_net = DenoisingScoreMLP(latent_dim, score_hidden, sigma_min, sigma_max)

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def encoder_params(self) -> int:
        return int(sum(p.numel() for p in self.encoder.parameters()))

    def encode_windows(self, windows: np.ndarray, batch_size: int = 1024) -> torch.Tensor:
        """Encode causal numpy windows ``(N, W, K)`` to ``z in S^{d-1}``."""
        return self.encoder.encode_windows(windows, self.win_len, batch_size)

    def score_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Deployment anomaly score: denoising score norm ``||s_phi(z, sigma_min)||_2``."""
        sigma = torch.full((z.shape[0], 1), self.score_net.sigma_min, dtype=z.dtype, device=z.device)
        return torch.linalg.norm(self.score_net.score(z, sigma), dim=-1)

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Score causal numpy windows ``(N, W, K)`` with zero post-hoc transforms."""
        z = self.encode_windows(windows, batch_size=batch_size).to(next(self.parameters()).device)
        if len(z) == 0:
            return np.empty(0, dtype=np.float32)
        return self.score_latents(z).detach().cpu().numpy().astype(np.float32)

    def fit_nominal(
        self, tr_windows: np.ndarray, val_windows: Optional[np.ndarray] = None, *, seed: int = 42,
        vicreg_epochs: int = 6, dsm_epochs: int = 60, batch_size: int = 128, lr: float = 2e-3, patience: int = 12,
        var_weight: float = 1.0, cov_weight: float = 0.04,
    ) -> "QuotientScoreAttractor":
        """Fit anti-collapsed encoder (optional VICReg) and DSM score MLP strictly on ``X_tr``."""
        device = next(self.parameters()).device
        arr = np.asarray(tr_windows)
        if arr.ndim != 3 or arr.shape[1] < self.win_len:
            raise ValueError(f"Expected 3D windows with length >= {self.win_len}, got shape {arr.shape}.")
        tr_t = torch.from_numpy(np.ascontiguousarray(arr[:, -self.win_len :, :], dtype=np.float64)).to(device)
        bs = min(int(batch_size), max(8, len(tr_t)))
        rng, np_rng = torch.Generator(device=device).manual_seed(int(seed)), np.random.default_rng(int(seed))
        z_tr = self.encoder.fit_stage1(tr_t, np_rng, win_len=self.win_len, epochs=vicreg_epochs, batch_size=bs, var_weight=var_weight, cov_weight=cov_weight)
        z_val = self.encode_windows(val_windows, batch_size=512).to(device) if (val_windows is not None and len(val_windows) > 0) else None
        opt = torch.optim.AdamW(self.score_net.parameters(), lr=float(lr), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(dsm_epochs), 1), eta_min=1e-4)
        best_loss, no_imp = float("inf"), 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.score_net.state_dict().items()}
        for ep in range(1, int(dsm_epochs) + 1):
            self.score_net.train()
            perm = torch.from_numpy(np_rng.permutation(len(z_tr))).to(device)
            ep_tot, ep_n = 0.0, 0
            for i in range(0, len(perm), bs):
                zb = z_tr[perm[i : i + bs]]
                loss = self.score_net.dsm_loss(zb, rng=rng)
                if torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.score_net.parameters(), 1.0)
                    opt.step()
                    ep_tot += float(loss.detach().cpu().item()) * len(zb)
                    ep_n += len(zb)
            sched.step()
            if z_val is not None:
                self.score_net.eval()
                val_rng = torch.Generator(device=device).manual_seed(int(seed) + 7919)
                with torch.inference_mode():
                    v_loss = float(self.score_net.dsm_loss(z_val, rng=val_rng).detach().cpu().item())
            else:
                v_loss = ep_tot / float(max(ep_n, 1))
            if ep == 1 or v_loss < best_loss - 1e-4:
                best_loss, no_imp = v_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.score_net.state_dict().items()}
            else:
                no_imp += 1
            if no_imp >= int(patience):
                break
        self.score_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        self.eval()
        return self


__all__ = [
    "CausalDilatedDSBlock", "DEFAULT_HIDDEN_DIM", "DEFAULT_LATENT_DIM", "DEFAULT_SCORE_HIDDEN",
    "DEFAULT_SIGMA_MAX", "DEFAULT_SIGMA_MIN", "DEFAULT_WIN_LEN", "DenoisingScoreMLP",
    "POOL_MODES", "QuotientGaussianControl", "QuotientMultiscaleEncoder", "QuotientScoreAttractor",
    "galilean_window_center", "vicreg_var_cov_loss", "window_center",
]
