"""Fluid V3.1 Box 1 (Galilean Trailing Parcels), Box 2 (EMA Macrostate Encoder), and SingleZCAScorer.

Strictly zero `src.scoring` imports. Pure FP32 GPU hot loops with FP64 prefix-frame centering.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WINDOW_LEN, D_LAT, FILTERS, READOUT_HIDDEN = 320, 32, 40, 56
HORIZONS: tuple[int, ...] = (8, 24, 64)
EMA_DECAY = 0.996
STEM_RESIDUAL_SCALE = 0.1
CENTROID_MOMENTUM = 0.05
STD_FLOOR = 0.25
SALIENCY_TAU = 0.5
SALIENCY_ALPHA = 0.5


def compute_safe_scaler(tr_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map constant-in-train channels (`sd < 1e-6`) to unit scale and floor tiny std at 0.25."""
    tr64 = np.asarray(tr_sub, dtype=np.float64)
    mean_tr = np.mean(tr64, axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.std(tr64, axis=(0, 1), keepdims=True)
    std_tr = np.where(sd < 1e-6, 1.0, np.maximum(sd, STD_FLOOR)).astype(np.float32)
    return mean_tr, std_tr


def slice_trailing(windows: np.ndarray, s_len: int = WINDOW_LEN) -> np.ndarray:
    """Return zero-copy trailing `min(s_len, W)` view from `(N, W, K)` windows."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows `(N, W, K)`, got shape {windows.shape}.")
    s_eff = min(int(s_len), int(windows.shape[1]))
    return windows[:, -s_eff:, :]


def stride_cap(windows: np.ndarray, cap: int) -> np.ndarray:
    """Deterministically subsample windows evenly to at most `cap` rows."""
    if len(windows) <= cap:
        return windows
    idx = np.linspace(0, len(windows) - 1, int(cap), dtype=np.int64)
    return windows[idx]


def resolve_horizons(s_len: int, base_horizons: tuple[int, ...] = HORIZONS) -> tuple[tuple[int, ...], int]:
    """Resolve trailing horizons and common prefix context length `C_eff` for window length `s_len`."""
    s_int = int(s_len)
    if s_int < 12:
        raise ValueError(f"Window length {s_int} is too short; need >= 12 steps.")
    if s_int >= 96 and max(base_horizons) < s_int - 16:
        horizons = tuple(int(h) for h in base_horizons)
    else:
        h_max = max(4, min(max(base_horizons), s_int // 4))
        h_mid = max(2, min(h_max - 1, (3 * h_max) // 8))
        h_min = max(1, min(h_mid - 1, h_max // 8))
        horizons = (h_min, h_mid, h_max)
    return horizons, s_int - max(horizons)


def galilean_trailing_parcels(
    x_win: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
    horizons: tuple[int, ...] = HORIZONS, centered: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Box 1: Zero-delay trailing parcels `tgt_h = x[:, S-h:S]` with FP64 Galilean prefix frame."""
    s_len = int(x_win.shape[1])
    c_eff = s_len - max(horizons)
    if c_eff <= 0:
        raise ValueError(f"Window length {s_len} must exceed max horizon {max(horizons)}.")
    x64, std64, mean64 = x_win.to(torch.float64), std.to(torch.float64), mean.to(torch.float64)
    ctx_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    for h in horizons:
        ctx64 = x64[:, s_len - h - c_eff : s_len - h, :]
        tgt64 = x64[:, s_len - h : s_len, :]
        ref64 = ctx64.mean(dim=1, keepdim=True) if centered else mean64
        ctx_list.append(((ctx64 - ref64) / std64).to(dtype=x_win.dtype))
        tgt_list.append(((tgt64 - ref64) / std64).to(dtype=x_win.dtype))
    return torch.stack(ctx_list, dim=1), tgt_list


class CausalDilatedBlock(nn.Module):
    """Horizon-adaptive depthwise-separable causal dilated TCN residual block (`k = 5`)."""

    def __init__(self, filters: int, dilation: int) -> None:
        super().__init__()
        self.filters, self.dilation = int(filters), int(dilation)
        self.norm = nn.LayerNorm(self.filters)
        self.dw = nn.Conv1d(self.filters, self.filters, kernel_size=5, groups=self.filters)
        self.pw = nn.Conv1d(self.filters, self.filters, kernel_size=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        eff_d = min(self.dilation, max(1, int(h.shape[1]) // 8))
        u = self.norm(h).transpose(1, 2)
        u = F.conv1d(F.pad(u, (4 * eff_d, 0)), self.dw.weight, self.dw.bias, dilation=eff_d, groups=self.filters)
        return h + self.pw(F.gelu(u)).transpose(1, 2)


class GalileanParcelEncoder(nn.Module):
    """Box 2: Compact causal macrostate encoder mapping any parcel `(B, L, K)` onto sphere `S^{d-1}`."""

    centroid: torch.Tensor
    centroid_ready: torch.Tensor

    def __init__(
        self, k_ch: int, d_lat: int = D_LAT, filters: int = FILTERS, readout_hidden: int = READOUT_HIDDEN,
    ) -> None:
        super().__init__()
        self.k_ch, self.d_lat, self.filters = int(k_ch), int(d_lat), int(filters)
        self.dw_stem = nn.Conv1d(self.k_ch, self.k_ch, kernel_size=3, groups=self.k_ch) if self.k_ch > 1 else None
        self.in_proj = nn.Conv1d(self.k_ch, self.filters, kernel_size=1)
        self.blocks = nn.ModuleList([CausalDilatedBlock(self.filters, d) for d in (1, 2, 4)])
        self.readout = nn.Sequential(
            nn.Linear(6 * self.filters, int(readout_hidden)),
            nn.LayerNorm(int(readout_hidden)),
            nn.GELU(),
            nn.Linear(int(readout_hidden), self.d_lat),
        )
        self.register_buffer("centroid", torch.zeros(1, self.d_lat, dtype=torch.float32))
        self.register_buffer("centroid_ready", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor, *, update_centroid: bool = False) -> torch.Tensor:
        """Encode `(B, L, K)` parcel onto unit-variance sphere with length-invariant centroid order."""
        u = x.transpose(1, 2)
        if self.dw_stem is not None:
            u = u + STEM_RESIDUAL_SCALE * F.silu(self.dw_stem(F.pad(u, (2, 0))))
        h = self.in_proj(u).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)

        last, h_max, h_mean = h[:, -1, :], h.max(dim=1).values, h.mean(dim=1)
        h_std = torch.sqrt(h.var(dim=1, unbiased=False) + 1e-6)
        h_log_e = torch.log1p(torch.mean(h * h, dim=1))
        h_tv1 = torch.abs(h[:, 1:, :] - h[:, :-1, :]).mean(dim=1) if h.shape[1] > 1 else torch.zeros_like(last)

        raw = self.readout(torch.cat([last, h_max, h_mean, h_std, h_log_e, h_tv1], dim=-1))
        z0 = F.layer_norm(raw, (self.d_lat,), eps=1e-5)
        if self.training and update_centroid:
            with torch.no_grad():
                b_mean = z0.detach().mean(dim=0, keepdim=True)
                if int(self.centroid_ready.item()) == 0:
                    self.centroid.copy_(b_mean)
                    self.centroid_ready.fill_(1)
                else:
                    self.centroid.lerp_(b_mean, CENTROID_MOMENTUM)
        return F.layer_norm(z0 - self.centroid, (self.d_lat,), eps=1e-5)


def whitening_defect_loss(z: torch.Tensor) -> torch.Tensor:
    """Exact Frobenius orthonormality defect `||Cov(z) - I_d||_F^2 / d` on batch `z`."""
    flat = z.reshape(-1, z.shape[-1])
    n_obs, d_lat = int(flat.shape[0]), int(flat.shape[1])
    if n_obs <= 1:
        return flat.new_tensor(0.0)
    zc = flat - flat.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(n_obs)
    return ((cov - torch.eye(d_lat, device=flat.device, dtype=flat.dtype)) ** 2).sum() / float(d_lat)


def von_neumann_entropy_loss(z: torch.Tensor) -> torch.Tensor:
    """2024 NeurIPS Diff-eRank/KLE differentiable Von Neumann spectral entropy deficit in `[0, 1]`."""
    flat = z.reshape(-1, z.shape[-1])
    n_obs, d_lat = int(flat.shape[0]), int(flat.shape[1])
    if n_obs <= 1:
        return flat.new_tensor(0.0)
    zc = flat - flat.mean(dim=0, keepdim=True)
    eye = torch.eye(d_lat, device=flat.device, dtype=flat.dtype)
    cov = (zc.T @ zc) / float(n_obs) + 1e-4 * eye
    cov = 0.5 * (cov + cov.T)
    rho = cov / cov.trace().clamp_min(1e-6)
    evals = torch.linalg.eigvalsh(rho).clamp_min(1e-8)
    h_vn = -(evals * torch.log(evals)).sum()
    log_d = math.log(float(d_lat))
    return ((log_d - h_vn) / max(log_d, 1e-6)).clamp_min(0.0)


def saliency_rms(u: np.ndarray, tau: float = SALIENCY_TAU, alpha: float = SALIENCY_ALPHA) -> np.ndarray:
    """Degree-1 homogeneous `alpha * L2_rms + (1 - alpha) * softmax_rms` pooling."""
    u64 = np.asarray(u, dtype=np.float64)
    sq = u64 * u64
    rms = np.sqrt(np.mean(sq, axis=-1) + 1e-8)
    logits = (np.abs(u64) / np.maximum(rms[:, None], 1e-8)) / float(tau)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    w = np.exp(logits)
    w = w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
    sm_rms = np.sqrt(np.sum(w * sq, axis=-1) + 1e-8)
    return (float(alpha) * rms + (1.0 - float(alpha)) * sm_rms).astype(np.float32)


def analytical_lw_cov(xc: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form Ledoit-Wolf shrinkage covariance (`lam_lw in [0.05, 1.0]`, 0 tuned constants)."""
    n_obs, dim = xc.shape
    if n_obs <= 1:
        return np.eye(dim, dtype=np.float64), 1.0
    s_mat = (xc.T @ xc) / float(n_obs)
    s_mat = 0.5 * (s_mat + s_mat.T)
    mu_tr = max(float(np.trace(s_mat)) / float(dim), 1e-6)
    target = mu_tr * np.eye(dim, dtype=np.float64)
    delta2 = float(np.sum((s_mat - target) ** 2))
    if delta2 <= 1e-12:
        return target, 1.0
    row_sq = np.sum(xc * xc, axis=1)
    s_frob2 = float(np.sum(s_mat * s_mat))
    b2_bar = max(float(np.mean(row_sq * row_sq) - s_frob2) / float(n_obs), 0.0)
    lam_lw = float(np.clip(min(b2_bar, delta2) / delta2, 0.05, 1.0))
    return (1.0 - lam_lw) * s_mat + lam_lw * target, lam_lw


class SingleZCAScorer:
    """Single post-hoc mechanism: per-horizon `DxD` analytical Ledoit-Wolf ZCA + `X_q` variance floor.

    Free scalar constants (2 <= 4 cap): `tau` (softmax temp), `alpha` (L2/softmax blend).
    Zero shrinkage constants (`lam_lw` is analytical Ledoit-Wolf in `[0.05, 1.0]`), zero `X_cal` leakage.
    """

    def __init__(self, tau: float = SALIENCY_TAU, alpha: float = SALIENCY_ALPHA) -> None:
        self.tau, self.alpha = float(tau), float(alpha)
        self.mu_: np.ndarray | None = None
        self.w_zca_: np.ndarray | None = None
        self.prec_med_: np.ndarray | None = None
        self.lw_lambdas_: list[float] = []

    def _prep_3d(self, resid: np.ndarray, prec_scale: np.ndarray | None) -> np.ndarray:
        r64 = np.asarray(resid, dtype=np.float64)
        if r64.ndim == 2:
            r64 = r64[:, None, :]
        if prec_scale is not None:
            p64 = np.asarray(prec_scale, dtype=np.float64)
            if p64.ndim == 2:
                p64 = p64[:, None, :]
            if self.prec_med_ is not None:
                p64 = p64 / self.prec_med_
            r64 = r64 * p64
        return r64

    def fit(
        self,
        tr_resid: np.ndarray,
        prec_tr: np.ndarray | None = None,
        *,
        q_resid: np.ndarray | None = None,
        prec_q: np.ndarray | None = None,
    ) -> "SingleZCAScorer":
        if len(tr_resid) == 0:
            raise ValueError("Cannot fit SingleZCAScorer on empty nominal residuals.")
        if prec_tr is not None:
            p64 = np.asarray(prec_tr, dtype=np.float64)
            if p64.ndim == 2:
                p64 = p64[:, None, :]
            self.prec_med_ = np.maximum(np.median(p64, axis=0, keepdims=True), 1e-4)
        else:
            self.prec_med_ = None

        r_tr = self._prep_3d(tr_resid, prec_tr)
        r_q = self._prep_3d(q_resid, prec_q) if (q_resid is not None and len(q_resid) > 0) else None
        _, n_h, dim = r_tr.shape

        mus = np.zeros((n_h, dim), dtype=np.float64)
        w_blocks = np.zeros((n_h, dim, dim), dtype=np.float64)
        self.lw_lambdas_ = []
        for h in range(n_h):
            xh = r_tr[:, h, :]
            mu_h = np.mean(xh, axis=0)
            xc = xh - mu_h
            cov_h, lam_h = analytical_lw_cov(xc)
            self.lw_lambdas_.append(lam_h)
            if r_q is not None:
                var_tr = np.mean(xc * xc, axis=0)
                var_q = np.mean((r_q[:, h, :] - mu_h) ** 2, axis=0)
                cov_h = cov_h + np.diag(np.maximum(0.0, var_q - var_tr))
            cov_h = 0.5 * (cov_h + cov_h.T)
            avg_var = max(float(np.trace(cov_h)) / float(dim), 1e-6)
            evals, evecs = np.linalg.eigh(cov_h)
            evals = np.maximum(evals, 1e-5 * avg_var)
            mus[h] = mu_h
            w_blocks[h] = (evecs / np.sqrt(evals)[None, :]) @ evecs.T

        self.mu_, self.w_zca_ = mus, w_blocks
        return self

    def score(self, resid: np.ndarray, prec_scale: np.ndarray | None = None) -> np.ndarray:
        if len(resid) == 0:
            return np.empty(0, dtype=np.float32)
        if self.mu_ is None or self.w_zca_ is None:
            raise RuntimeError("SingleZCAScorer must be fit() before score().")
        r3 = self._prep_3d(resid, prec_scale)
        centered = r3 - self.mu_[None, :, :]
        whitened = np.einsum("nmd,mde->nme", centered, self.w_zca_).reshape(len(r3), -1)
        return saliency_rms(whitened, tau=self.tau, alpha=self.alpha)


__all__ = [
    "CENTROID_MOMENTUM", "CausalDilatedBlock", "D_LAT", "EMA_DECAY", "FILTERS",
    "GalileanParcelEncoder", "HORIZONS", "READOUT_HIDDEN", "SALIENCY_ALPHA",
    "SALIENCY_TAU", "STD_FLOOR", "STEM_RESIDUAL_SCALE", "SingleZCAScorer",
    "WINDOW_LEN", "analytical_lw_cov", "compute_safe_scaler",
    "galilean_trailing_parcels", "resolve_horizons", "saliency_rms",
    "slice_trailing", "stride_cap", "von_neumann_entropy_loss",
    "whitening_defect_loss",
]
