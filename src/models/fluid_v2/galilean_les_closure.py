"""Fluid V2 Candidate 2A: GalileanLESClosure — Large-Eddy Simulation Neural SGS Closure.

Grounded in Large-Eddy Simulation (LES) subgrid-scale (SGS) closure theory (Germano 1992;
Kochkov et al. PNAS 2021), modeling smooth multi-scale continuum observables rather than
noisy pointwise telemetry:

  1. Exact Galilean-Invariant Multi-Scale Subgrid Continuum Tensor T^SGS(t) across
     three causal filter scales ell in (8, 24, 64):
       - Float64 anchor subtraction x_rel = (x64 - x64[:, :1, :]) / std64 -> FP32 hot loops
       - Log-TKE: 0.5 * log(Boxcar_ell(u'_ell^2) + 0.01) (two-sided surge + flatline)
       - Log-Strain Enstrophy / TV1: log(Boxcar_ell(|dx_rel|) + 0.01)
       - Resolved Local Drift: u_bar_{max(2, ell//2)}(t) - u_bar_ell(t - max(2, ell//2))
       - Cross-channel Reynolds shear & antisymmetric vorticity in an orthonormal SVD basis
         Q in R^{K x r} (r = min(K, 8), identity when K <= 8), compressed via asinh.
  2. Strictly Causal Neural Viscous LES Closure Operator (~30k-61k params, < 100k cap):
       - Maps past continuum fields up to t - ell to predicted T^SGS_ell(t) (0.0 target leakage)
       - 2-block causal dilated depthwise-separable TCN + Cayley-Crouzeix contractive mixing
         W = (I + S + D)^{-1}(I - S - D) (eval-cached) + causal viscous rFFT spectral damping
         derived from exp(-nu * omega^2) (eval-cached)
       - Strictly 1-term multi-scale SmoothL1 closure loss (zero auxiliary penalty soup).
  3. Single Post-Hoc Mechanism (zero src.scoring imports, <= 4 free scalar constants):
       - Signed ridge-regularized shrinkage ZCA covariance whitener fit on disjoint nominal
         val_mon_w (X_sel; falls back to tr_sub only if len(val_mon_w) < 64)
       - Degree-1 homogeneous parameter-free softmax saliency norm (0.5 * L2 + 0.5 * d_sal).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard training schedule & architectural specifications
WINDOW_LEN: int = 320
LES_SCALES: tuple[int, ...] = (8, 24, 64)
MAX_SHEAR_RANK: int = 8
VISCOUS_KERNEL_LEN: int = 32
MAX_TRAIN_WINDOWS: int = 2048
MAX_ZCA_WINDOWS: int = 4096
MAX_BATCH_SIZE: int = 128
INFER_BATCH_SIZE: int = 2048
TRAIN_EPOCHS: int = 12
TRAIN_PATIENCE: int = 4
TARGET_PARAMS: int = 65_000
MAX_PARAMS: int = 100_000
VALID_ABLATIONS: tuple[str, ...] = ("full", "zero_pred", "plain_mlp", "no_shear")

# Free scalar hyperparameters (strictly 4 <= 4 cap)
SGS_LOG_EPS: float = 0.01
SHRINK_LAMBDA: float = 0.15
SALIENCY_TAU: float = 0.5
SALIENCY_ALPHA: float = 0.5


def _stride_cap(arr: np.ndarray, max_n: int = MAX_TRAIN_WINDOWS) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return arr[idx]


def slice_trailing(windows: np.ndarray, s_len: int = WINDOW_LEN) -> np.ndarray:
    """Slice trailing `min(s_len, W)` steps as contiguous floating-point windows."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows `(N, W, K)`, got shape {windows.shape}.")
    s_eff = min(int(s_len), int(windows.shape[1]))
    out_dtype = np.float64 if windows.dtype == np.float64 else np.float32
    return np.ascontiguousarray(windows[:, -s_eff:, :], dtype=out_dtype)


def compute_safe_scaler(tr_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map constant-in-train channels (`sd < 1e-6`) to unit scale and floor tiny std at 0.05."""
    tr64 = np.asarray(tr_sub, dtype=np.float64)
    mean_tr = np.mean(tr64, axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.std(tr64, axis=(0, 1), keepdims=True)
    std_tr = np.where(sd < 1e-6, 1.0, np.maximum(sd, 0.05)).astype(np.float32)
    return mean_tr, std_tr


def _causal_boxcar_mean(x: torch.Tensor, win: int) -> torch.Tensor:
    """Strictly causal trailing `win`-step moving average along time dim=1 (zero lookahead).

    Uses `F.avg_pool1d` with causal left-padding instead of `cumsum` subtraction to avoid
    FP32 catastrophic cancellation after distant transient spikes.
    """
    if win <= 1:
        return x
    s_len = int(x.shape[1])
    win_eff = min(int(win), s_len)
    if win_eff <= 1:
        return x
    x_t = x.transpose(1, 2)
    pooled = F.avg_pool1d(F.pad(x_t, (win_eff - 1, 0)), kernel_size=win_eff, stride=1)
    counts = torch.arange(1, s_len + 1, device=x.device, dtype=x.dtype).clamp(max=float(win_eff))
    pooled = pooled * (float(win_eff) / counts).view(1, 1, s_len)
    return pooled.transpose(1, 2)


def _resolve_scales(s_len: int, scales: tuple[int, ...] = LES_SCALES) -> tuple[int, ...]:
    """Return strictly increasing causal LES filter scales compatible with `s_len`."""
    if s_len >= max(scales) + 16:
        return tuple(int(s) for s in scales)
    s_max = max(4, (s_len // 2) - 2)
    s_mid = max(3, min(s_max - 1, s_len // 4))
    s_fast = max(2, min(s_mid - 1, s_len // 10))
    return (s_fast, s_mid, s_max)


def _choose_d_model(d_tot: int) -> int:
    """Select latent width keeping total parameters in ~30k-65k and strictly < 100k."""
    for d in (48, 40, 32, 24, 16):
        est = 12 * d * d + (2 * d_tot + 31) * d + 2 * d_tot
        if est <= TARGET_PARAMS:
            return d
    for d in (16, 12, 8):
        est = 12 * d * d + (2 * d_tot + 31) * d + 2 * d_tot
        if est < MAX_PARAMS:
            return d
    return 8


def _saliency_rms(
    e: torch.Tensor,
    tau_s: float = SALIENCY_TAU,
    alpha: float = SALIENCY_ALPHA,
) -> torch.Tensor:
    """Degree-1 homogeneous peak-weighted softmax saliency RMS over `(B, D)` whitened residuals."""
    e2 = e * e
    rms = torch.sqrt(torch.clamp(e2.mean(dim=-1), min=1e-12))
    mag_norm = torch.abs(e) / (rms.unsqueeze(-1) + 1e-6)
    w = torch.softmax(mag_norm / max(float(tau_s), 1e-4), dim=-1)
    sal_rms = torch.sqrt(torch.clamp(torch.sum(w * e2, dim=-1), min=1e-12))
    return (1.0 - alpha) * rms + alpha * sal_rms


class CayleyCrouzeixOperator(nn.Module):
    """Structurally contractive Cayley-Crouzeix mixer `W = (I + S + D)^{-1}(I - S - D)`.

    Caches `W` during `eval()` and invalidates automatically on `train()`, `_apply()`,
    and `_load_from_state_dict()`.
    """

    def __init__(self, dim: int, damping_floor: float = 1e-2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.damping_floor = float(damping_floor)
        self.skew_raw = nn.Parameter(0.05 * torch.randn(self.dim, self.dim))
        self.d_raw = nn.Parameter(torch.full((self.dim,), -2.0))
        self.bias = nn.Parameter(torch.zeros(self.dim))
        self._cached_w: torch.Tensor | None = None

    def _invalidate_cache(self) -> None:
        self._cached_w = None

    def train(self, mode: bool = True) -> "CayleyCrouzeixOperator":
        self._invalidate_cache()
        return super().train(mode)

    def _apply(self, fn: Any) -> "CayleyCrouzeixOperator":
        self._invalidate_cache()
        return super()._apply(fn)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def matrix(self) -> torch.Tensor:
        """Construct strictly contractive operator `W` (`||W||_2 < 1`, `rho(W) < 1`)."""
        if not self.training and self._cached_w is not None:
            return self._cached_w
        s_mat = 0.5 * (self.skew_raw - self.skew_raw.T)
        d_mat = torch.diag(F.softplus(self.d_raw) + self.damping_floor)
        eye = torch.eye(self.dim, device=s_mat.device, dtype=s_mat.dtype)
        g_mat = s_mat + d_mat
        w = torch.linalg.solve(eye + g_mat, eye - g_mat)
        if not self.training:
            self._cached_w = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.matrix(), self.bias)


class CausalViscousSpectralFilter(nn.Module):
    """Strictly causal temporal viscous rFFT filter derived from `exp(-nu * omega^2)`.

    Synthesizes the one-sided causal heat kernel from `irfft(exp(-nu * omega^2))` over lags
    `tau in [0, kernel_len - 1]`, normalizes to unit L^1 gain (exact contractivity), and
    applies exact causal depthwise convolution (mathematically identical to zero-padded
    rFFT convolution with bitwise 0.0 future leakage).
    """

    omega_sq: torch.Tensor

    def __init__(self, dim: int, kernel_len: int = VISCOUS_KERNEL_LEN, nu_floor: float = 1e-3) -> None:
        super().__init__()
        self.dim = int(dim)
        self.kernel_len = int(kernel_len)
        self.nu_floor = float(nu_floor)
        self.nu_raw = nn.Parameter(torch.linspace(-4.0, 1.0, self.dim, dtype=torch.float32))
        omega = torch.linspace(0.0, math.pi, self.kernel_len + 1, dtype=torch.float32)
        self.register_buffer("omega_sq", omega * omega)
        self._cached_weight: torch.Tensor | None = None

    def _invalidate_cache(self) -> None:
        self._cached_weight = None

    def train(self, mode: bool = True) -> "CausalViscousSpectralFilter":
        self._invalidate_cache()
        return super().train(mode)

    def _apply(self, fn: Any) -> "CausalViscousSpectralFilter":
        self._invalidate_cache()
        return super()._apply(fn)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def causal_kernel(self) -> torch.Tensor:
        """Return strictly non-negative, unit-sum causal viscous kernel `(D, kernel_len)`."""
        nu = F.softplus(self.nu_raw) + self.nu_floor
        spec = torch.exp(-nu.unsqueeze(-1) * self.omega_sq.to(dtype=nu.dtype).unsqueeze(0))
        imp = torch.fft.irfft(spec, n=2 * self.kernel_len, dim=-1)[:, : self.kernel_len]
        k_pos = F.relu(imp)
        return k_pos / (k_pos.sum(dim=-1, keepdim=True) + 1e-8)

    def _conv_weight(self) -> torch.Tensor:
        if not self.training and self._cached_weight is not None:
            return self._cached_weight
        w = self.causal_kernel().flip(-1).unsqueeze(1).contiguous()
        if not self.training:
            self._cached_weight = w.detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        y_t = F.conv1d(F.pad(x_t, (self.kernel_len - 1, 0)), self._conv_weight(), groups=self.dim)
        return y_t.transpose(1, 2)


class ViscousLESBlock(nn.Module):
    """Causal dilated depthwise-separable TCN + Cayley-Crouzeix mixer + viscous rFFT filter."""

    def __init__(self, d_model: int, dilation: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.dilation = int(dilation)
        self.pad = 4 * self.dilation

        self.norm1 = nn.LayerNorm(self.d_model)
        self.dw_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=5,
            dilation=self.dilation,
            groups=self.d_model,
        )
        self.pw_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=1)
        self.cayley = CayleyCrouzeixOperator(self.d_model)
        self.viscous = CausalViscousSpectralFilter(self.d_model)

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.SiLU(),
            nn.Linear(2 * self.d_model, self.d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm1(h).transpose(1, 2)
        u = self.dw_conv(F.pad(u, (self.pad, 0)))
        u = self.pw_conv(F.silu(u)).transpose(1, 2)
        u = self.viscous(self.cayley(F.silu(u)))
        h = h + u
        return h + self.ffn(self.norm2(h))


class CausalPlainBlock(nn.Module):
    """Capacity-matched plain causal conv/MLP block for `plain_mlp` knockout ablation."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=2)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.SiLU(),
            nn.Linear(2 * self.d_model, self.d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm1(h).transpose(1, 2)
        u = self.conv(F.pad(u, (1, 0))).transpose(1, 2)
        h = h + F.silu(u)
        return h + self.ffn(self.norm2(h))


class GalileanLESClosure(nn.Module):
    """Galilean-invariant Large-Eddy Simulation neural subgrid-scale closure detector."""

    mean: torch.Tensor
    std: torch.Tensor
    shear_basis: torch.Tensor
    pair_i: torch.Tensor
    pair_j: torch.Tensor
    sgs_mean: torch.Tensor
    sgs_std: torch.Tensor
    zca_mu: torch.Tensor
    zca_mat: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        s_len: int = WINDOW_LEN,
        d_model: int | None = None,
        scales: tuple[int, ...] = LES_SCALES,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
        self.k_ch = int(k_ch)
        self.s_len = int(s_len)
        self.ablation = ablation
        self.scales = _resolve_scales(self.s_len, scales)
        self.max_scale = max(self.scales)
        self.min_scale = min(self.scales)
        self.warmup = min(self.max_scale, max(1, (self.s_len - self.max_scale) // 2))

        self.use_shear = bool(self.k_ch > 1 and ablation != "no_shear")
        self.shear_rank = min(self.k_ch, MAX_SHEAR_RANK) if self.use_shear else 0
        self.n_pairs = (self.shear_rank * (self.shear_rank - 1)) // 2 if self.use_shear else 0
        self.d_scale = 3 * self.k_ch + 2 * self.n_pairs
        self.d_tot = len(self.scales) * self.d_scale
        self.d_model = 0 if ablation == "zero_pred" else int(_choose_d_model(self.d_tot) if d_model is None else d_model)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch, dtype=torch.float32))
        self.register_buffer("std", torch.ones(1, 1, self.k_ch, dtype=torch.float32))
        if self.use_shear:
            eye_q = torch.eye(self.k_ch, self.shear_rank, dtype=torch.float32)
            tri = torch.triu_indices(self.shear_rank, self.shear_rank, offset=1)
            self.register_buffer("shear_basis", eye_q)
            self.register_buffer("pair_i", tri[0])
            self.register_buffer("pair_j", tri[1])
        else:
            self.register_buffer("shear_basis", torch.empty(self.k_ch, 0, dtype=torch.float32))
            self.register_buffer("pair_i", torch.empty(0, dtype=torch.long))
            self.register_buffer("pair_j", torch.empty(0, dtype=torch.long))

        self.register_buffer("sgs_mean", torch.zeros(1, 1, self.d_tot, dtype=torch.float32))
        self.register_buffer("sgs_std", torch.ones(1, 1, self.d_tot, dtype=torch.float32))
        self.register_buffer("zca_mu", torch.zeros(self.d_tot, dtype=torch.float32))
        self.register_buffer("zca_mat", torch.eye(self.d_tot, dtype=torch.float32))

        if ablation == "zero_pred":
            self.stem = None
            self.blocks = nn.ModuleList()
            self.out_norm = None
            self.scale_heads = nn.ModuleList()
        else:
            self.stem = nn.Linear(self.d_tot, self.d_model)
            if ablation == "plain_mlp":
                self.blocks = nn.ModuleList([CausalPlainBlock(self.d_model), CausalPlainBlock(self.d_model)])
            else:
                self.blocks = nn.ModuleList([
                    ViscousLESBlock(self.d_model, dilation=1),
                    ViscousLESBlock(self.d_model, dilation=8),
                ])
            self.out_norm = nn.LayerNorm(self.d_model)
            self.scale_heads = nn.ModuleList([
                nn.Linear(self.d_model, self.d_scale) for _ in self.scales
            ])

    def set_scaler(self, mean_tr: np.ndarray, std_tr: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean_tr, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std_tr, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def extract_x_rel(self, x_win: torch.Tensor) -> torch.Tensor:
        """Exact Galilean anchor subtraction in FP64, immediately cast to FP32 for GPU hot loops."""
        x64 = x_win.to(dtype=torch.float64)
        std64 = self.std.to(dtype=torch.float64)
        return ((x64 - x64[:, :1, :]) / std64).to(dtype=torch.float32)

    def compute_raw_sgs(self, x_win: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal, exact Galilean-invariant 3-scale SGS continuum tensor `(B, S, D_tot)`."""
        x_rel = self.extract_x_rel(x_win)
        s_len = int(x_rel.shape[1])
        dx_rel = torch.zeros_like(x_rel)
        if s_len > 1:
            dx_rel[:, 1:, :] = x_rel[:, 1:, :] - x_rel[:, :-1, :]
        abs_dx = torch.abs(dx_rel)
        dx_proj = dx_rel @ self.shear_basis if self.use_shear else None

        scale_tensors: list[torch.Tensor] = []
        for ell in self.scales:
            u_bar = _causal_boxcar_mean(x_rel, ell)
            u_prime = x_rel - u_bar
            tke_var = _causal_boxcar_mean(u_prime * u_prime, ell).clamp_min(0.0)
            log_tke = 0.5 * torch.log(tke_var + SGS_LOG_EPS)

            tv1_mean = _causal_boxcar_mean(abs_dx, ell).clamp_min(0.0)
            log_tv1 = torch.log(tv1_mean + SGS_LOG_EPS)

            h_lag = max(2, ell // 2)
            u_fast = _causal_boxcar_mean(x_rel, h_lag)
            if s_len > h_lag:
                u_lag = F.pad(u_bar[:, :-h_lag, :], (0, 0, h_lag, 0))
            else:
                u_lag = torch.zeros_like(u_bar)
            drift = u_fast - u_lag

            parts = [log_tke, log_tv1, drift]
            if self.use_shear and dx_proj is not None:
                u_proj = u_prime @ self.shear_basis
                ua = u_proj[..., self.pair_i]
                ub = u_proj[..., self.pair_j]
                va = dx_proj[..., self.pair_i]
                vb = dx_proj[..., self.pair_j]
                shear = torch.asinh(_causal_boxcar_mean(ua * ub, ell))
                vort = torch.asinh(_causal_boxcar_mean(ua * vb - ub * va, ell))
                parts.extend([shear, vort])
            scale_tensors.append(torch.cat(parts, dim=-1))
        return torch.cat(scale_tensors, dim=-1)

    def compute_standardized_sgs(self, x_win: torch.Tensor) -> torch.Tensor:
        raw = self.compute_raw_sgs(x_win)
        return (raw - self.sgs_mean) / self.sgs_std

    @torch.inference_mode()
    def fit_continuum_stats(
        self,
        tr_sub: np.ndarray,
        device: torch.device,
        batch_size: int = INFER_BATCH_SIZE,
    ) -> None:
        """Fit orthonormal shear basis `Q` (when K > 8) and nominal SGS standardization strictly on `X_fit`."""
        self.eval()
        if self.use_shear:
            if self.k_ch <= MAX_SHEAR_RANK:
                q_mat = torch.eye(self.k_ch, self.shear_rank, dtype=torch.float32, device=device)
            else:
                tr64 = np.asarray(tr_sub, dtype=np.float64)
                std64 = self.std.detach().cpu().numpy().astype(np.float64)
                dx = np.diff(tr64, axis=1) / std64
                dx_flat = dx.reshape(-1, self.k_ch)
                if len(dx_flat) > 65_536:
                    idx = np.linspace(0, len(dx_flat) - 1, 65_536, dtype=np.int64)
                    dx_flat = dx_flat[idx]
                cov_inc = (dx_flat.T @ dx_flat) / float(max(len(dx_flat), 1))
                cov_inc = 0.5 * (cov_inc + cov_inc.T)
                _, evecs = np.linalg.eigh(cov_inc)
                q_np = np.ascontiguousarray(evecs[:, -self.shear_rank :][:, ::-1])
                # Deterministic sign convention: largest-magnitude entry per column is positive
                for col in range(q_np.shape[1]):
                    pivot = int(np.argmax(np.abs(q_np[:, col])))
                    if q_np[pivot, col] < 0.0:
                        q_np[:, col] = -q_np[:, col]
                q_mat = torch.from_numpy(q_np.astype(np.float32)).to(device)
            self.shear_basis.copy_(q_mat)

        sum_t = torch.zeros(self.d_tot, dtype=torch.float64, device=device)
        sum_t2 = torch.zeros(self.d_tot, dtype=torch.float64, device=device)
        count = 0
        for i in range(0, len(tr_sub), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).to(device)
            raw = self.compute_raw_sgs(xb)
            w_eff = min(self.warmup, max(0, int(raw.shape[1]) - 1))
            sl = raw[:, w_eff:, :].reshape(-1, self.d_tot).to(dtype=torch.float64)
            sum_t += sl.sum(dim=0)
            sum_t2 += (sl * sl).sum(dim=0)
            count += int(sl.shape[0])

        if count > 0:
            mu = sum_t / float(count)
            var = torch.clamp(sum_t2 / float(count) - mu * mu, min=0.0)
            sd = torch.sqrt(var)
            safe_sd = torch.where(sd < 1e-6, torch.ones_like(sd), torch.clamp(sd, min=0.05))
            self.sgs_mean.copy_(mu.to(dtype=torch.float32).view(1, 1, self.d_tot))
            self.sgs_std.copy_(safe_sd.to(dtype=torch.float32).view(1, 1, self.d_tot))

    def _encode_causal_backbone(self, t_sgs_prefix: torch.Tensor) -> torch.Tensor:
        assert self.stem is not None and self.out_norm is not None
        h = self.stem(torch.asinh(t_sgs_prefix))
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    def forward_closure(self, x_win: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Predict multi-scale SGS tensors from strictly past continuum states (`t - ell`)."""
        t_sgs = self.compute_standardized_sgs(x_win)
        s_len = int(t_sgs.shape[1])
        eff_warmup = min(self.warmup, max(0, s_len - self.max_scale - 1))

        if self.ablation == "zero_pred":
            preds, targets = [], []
            for si, ell in enumerate(self.scales):
                start = eff_warmup + ell
                tgt = t_sgs[:, start:, si * self.d_scale : (si + 1) * self.d_scale]
                preds.append(torch.zeros_like(tgt))
                targets.append(tgt)
            return preds, targets

        h_all = self._encode_causal_backbone(t_sgs[:, : s_len - self.min_scale, :])
        preds, targets = [], []
        for si, ell in enumerate(self.scales):
            start = eff_warmup + ell
            h_past = h_all[:, eff_warmup : s_len - ell, :]
            tgt = t_sgs[:, start:, si * self.d_scale : (si + 1) * self.d_scale]
            preds.append(self.scale_heads[si](h_past))
            targets.append(tgt)
        return preds, targets

    def compute_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        """Strictly 1-term multi-scale SmoothL1 SGS closure loss (zero auxiliary penalties)."""
        preds, targets = self.forward_closure(x_win)
        losses = [F.smooth_l1_loss(p, t) for p, t in zip(preds, targets)]
        return torch.stack(losses).mean()

    def val_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(x_win)

    def predict_last(self, x_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pred_last, tgt_last)` at final timestep `t = S - 1`, each `(B, D_tot)`."""
        t_sgs = self.compute_standardized_sgs(x_win)
        tgt_last = t_sgs[:, -1, :]
        if self.ablation == "zero_pred":
            return torch.zeros_like(tgt_last), tgt_last

        s_len = int(t_sgs.shape[1])
        h_all = self._encode_causal_backbone(t_sgs[:, : s_len - self.min_scale, :])
        pred_parts: list[torch.Tensor] = []
        for si, ell in enumerate(self.scales):
            h_past = h_all[:, s_len - 1 - ell, :]
            pred_parts.append(self.scale_heads[si](h_past))
        return torch.cat(pred_parts, dim=-1), tgt_last

    def extract_signed_residual(self, x_win: torch.Tensor) -> torch.Tensor:
        """Extract final-timestep (`t = S - 1`) signed closure residual `(B, D_tot)` across all 3 scales."""
        pred_last, tgt_last = self.predict_last(x_win)
        return tgt_last - pred_last

    @torch.inference_mode()
    def fit_whitener(
        self,
        zca_sub: np.ndarray,
        device: torch.device,
        batch_size: int = INFER_BATCH_SIZE,
    ) -> None:
        """Fit ONE ridge-regularized shrinkage signed ZCA whitener on disjoint nominal `X_sel`."""
        self.eval()
        sum_r = torch.zeros(self.d_tot, dtype=torch.float64, device=device)
        sum_rr = torch.zeros(self.d_tot, self.d_tot, dtype=torch.float64, device=device)
        count = 0

        for i in range(0, len(zca_sub), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(zca_sub[i : i + batch_size])).to(device)
            r = self.extract_signed_residual(xb).to(dtype=torch.float64)
            sum_r += r.sum(dim=0)
            sum_rr += r.T @ r
            count += int(r.shape[0])

        if count <= 1:
            self.zca_mu.zero_()
            self.zca_mat.copy_(torch.eye(self.d_tot, dtype=torch.float32, device=device))
            return

        mu = sum_r / float(count)
        cov = sum_rr / float(count) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        ref_var = max(float(torch.diagonal(cov).mean().item()), 1e-4)
        eye = torch.eye(self.d_tot, dtype=torch.float64, device=device)
        cov_reg = (1.0 - SHRINK_LAMBDA) * cov + SHRINK_LAMBDA * ref_var * eye

        evals, evecs = torch.linalg.eigh(cov_reg)
        evals_safe = torch.clamp(evals, min=1e-6)
        p_mat = (evecs * torch.rsqrt(evals_safe).unsqueeze(0)) @ evecs.T
        self.zca_mu.copy_(mu.to(dtype=torch.float32))
        self.zca_mat.copy_(p_mat.to(dtype=torch.float32))

    def score_batch(self, x_win: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal signed-ZCA + softmax-saliency anomaly score `(B,)`."""
        r = self.extract_signed_residual(x_win)
        z = (r - self.zca_mu) @ self.zca_mat
        return _saliency_rms(z)


def _train_model(
    model: GalileanLESClosure,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    """AdamW + cosine annealing loop with host-CPU best-checkpoint snapshot."""
    if sum(p.numel() for p in model.parameters()) == 0:
        return
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub)).to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub)).to(device)
    bs = min(MAX_BATCH_SIZE, max(16, len(tr_t) // 8)) if len(tr_t) >= 32 else max(1, len(tr_t))

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    np_rng = np.random.default_rng(int(seed))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np_rng.permutation(len(tr_t))).to(device)
        for i in range(0, len(perm), bs):
            xb = tr_t[perm[i : i + bs]]
            loss = model.compute_loss(xb)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        tot_loss, n_val = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_t), MAX_BATCH_SIZE):
                vb = val_t[i : i + MAX_BATCH_SIZE]
                vl = model.val_loss(vb)
                tot_loss += float(vl.detach().cpu().item()) * len(vb)
                n_val += len(vb)
        v_metric = tot_loss / max(n_val, 1)
        if ep == 1 or v_metric < best_val - 1e-4:
            best_val = v_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if patience > 0 and ep >= 5 and no_imp >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


@torch.inference_mode()
def _score_windows(
    model: GalileanLESClosure,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = INFER_BATCH_SIZE,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    model.eval()
    bufs: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).to(device)
        sc = model.score_batch(xb).detach().cpu().numpy().astype(np.float32)
        bufs.append(sc)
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
    """Unified Fluid-V2 contract returning `(va_scores, te_scores)` and metadata."""
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    zca_src = val_mon_w if len(val_mon_w) >= 64 else tr_sub
    zca_sub = slice_trailing(_stride_cap(zca_src, MAX_ZCA_WINDOWS), WINDOW_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = GalileanLESClosure(k_ch=int(k_ch), s_len=int(tr_sub.shape[1]), ablation=ablation).to(device)
    model.set_scaler(mean_tr, std_tr)
    model.fit_continuum_stats(tr_sub, device=device)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params >= MAX_PARAMS:
        raise RuntimeError(f"GalileanLESClosure parameter count {n_params} violates < {MAX_PARAMS} limit.")

    _train_model(model, tr_sub, val_sub, seed=int(seed), device=device)
    model.fit_whitener(zca_sub, device=device)

    va_w = slice_trailing(post_w[int(sp["offset_va"]) :], WINDOW_LEN)
    te_s_w = slice_trailing(te_w, WINDOW_LEN)
    va_scores = _score_windows(model, va_w, device=device)
    te_scores = _score_windows(model, te_s_w, device=device)

    key = "GalileanLESClosure" if ablation == "full" else f"GalileanLESClosure_{ablation}"
    del model
    return {key: (va_scores, te_scores)}, {"n_params": float(n_params)}


__all__ = [
    "CausalPlainBlock",
    "CausalViscousSpectralFilter",
    "CayleyCrouzeixOperator",
    "GalileanLESClosure",
    "INFER_BATCH_SIZE",
    "LES_SCALES",
    "MAX_PARAMS",
    "MAX_SHEAR_RANK",
    "SALIENCY_ALPHA",
    "SALIENCY_TAU",
    "SGS_LOG_EPS",
    "SHRINK_LAMBDA",
    "VALID_ABLATIONS",
    "VISCOUS_KERNEL_LEN",
    "ViscousLESBlock",
    "WINDOW_LEN",
    "compute_safe_scaler",
    "fit_and_score_stream",
    "slice_trailing",
]
