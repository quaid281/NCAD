"""Input validation, non-finite/overflow guards, per-sensor/constant checks, and atomic I/O."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src.models._jepa_utils import carry_forward_missing, resolvent_precision, symmetric_sqrt_precision

# Numerical overflow guards derived directly from IEEE-754 float32 limits (max ~3.4e38, sqrt ~1.84e19).
RAW_FINITE_LIMIT: float = 1e30
CENTERED_SAFE_LIMIT: float = 1e18
DEFAULT_ALARM_FLOOR: float = 1e6
DEFAULT_CONST_TOL: float = 1e-8
DEFAULT_SD_FLOOR: float = 1e-2
VALID_NAN_POLICIES: tuple[str, ...] = ("carry_forward", "alarm", "raise")
VALID_PRECISION_MODES: tuple[str, ...] = ("resolvent", "ridge")


def validate_windows(
    windows: np.ndarray,
    *,
    win_len: int,
    input_dim: int,
    allow_empty: bool = True,
) -> np.ndarray:
    """Validate 3D causal windows ``(N, W, K)`` against exact ``win_len`` and ``input_dim``."""
    arr = np.asarray(windows)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, W, K), got {arr.ndim}D array with shape {arr.shape}.")
    if arr.shape[1] != int(win_len):
        raise ValueError(f"Expected window length {int(win_len)}, got {arr.shape[1]}.")
    if arr.shape[2] != int(input_dim):
        raise ValueError(f"Expected {int(input_dim)} channels, got {arr.shape[2]}.")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError("Expected at least one training window, got 0.")
    return arr


def validate_training_finite(windows64: np.ndarray) -> None:
    """Fail closed if training windows contain NaN, Inf, or float32-overflowing fill values."""
    if not bool(np.all(np.isfinite(windows64))):
        raise ValueError("Training windows contain non-finite values (NaN or Inf).")
    if bool(np.any(np.abs(windows64) >= RAW_FINITE_LIMIT)):
        raise ValueError(
            f"Training windows contain extreme fill/overflow values (|x| >= {RAW_FINITE_LIMIT:.0e})."
        )


def fit_channel_scaler_f64(
    windows64: np.ndarray, *, const_tol: float = DEFAULT_CONST_TOL, sd_floor: float = DEFAULT_SD_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact two-pass float64 channel mean and std strictly on nominal training windows."""
    mu = np.mean(windows64, axis=(0, 1), dtype=np.float64)
    centered = windows64 - mu[None, None, :]
    sd_raw = np.sqrt(np.mean(centered * centered, axis=(0, 1), dtype=np.float64))
    sd = np.where(sd_raw < float(const_tol), 1.0, np.maximum(sd_raw, float(sd_floor)))
    return mu.astype(np.float64), sd.astype(np.float64)


def fit_constant_channel_stats_f64(
    windows64: np.ndarray, *, const_tol: float = DEFAULT_CONST_TOL
) -> tuple[np.ndarray, np.ndarray]:
    """Identify zero-variance training channels and record their exact float64 constant values."""
    mu = np.mean(windows64, axis=(0, 1), dtype=np.float64)
    centered = windows64 - mu[None, None, :]
    sd_raw = np.sqrt(np.mean(centered * centered, axis=(0, 1), dtype=np.float64))
    mask = sd_raw < float(const_tol)
    return mask.astype(bool), mu.astype(np.float64)


def fit_per_sensor_scales_f64(
    x_centered64: np.ndarray, const_mask: np.ndarray
) -> np.ndarray:
    """Fit scale-free active-channel centered-residual RMS strictly on nominal training windows."""
    k_ch = int(x_centered64.shape[2])
    rms = np.sqrt(np.mean(x_centered64 * x_centered64, axis=(0, 1), dtype=np.float64))
    active = ~const_mask
    if not bool(np.any(active)):
        return np.ones(k_ch, dtype=np.float64)
    pos_active = rms[active & (rms > 0.0)]
    med = float(np.median(pos_active)) if len(pos_active) > 0 else 1.0
    floor = max(DEFAULT_SD_FLOOR * med, 1e-12)
    return np.where(active, np.maximum(rms, floor), 1.0).astype(np.float64)


def prepare_window_batch_f64(
    batch: np.ndarray,
    *,
    nan_policy: str,
    center: bool,
    channel_mean: Optional[np.ndarray] = None,
    channel_std: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sanitize a window batch in float64 without float32 pre-truncation.

    Returns ``(safe_raw64, model_input64, centered64, alarm_mask)`` where:
      - ``safe_raw64`` has isolated NaNs carried forward under ``carry_forward`` and alarmed rows zeroed;
      - ``model_input64`` is optionally scaled and centered (if ``center=True``) in float64;
      - ``centered64`` is always mean-centered in float64 (for shift-invariant per-sensor checks);
      - ``alarm_mask`` marks windows with overflow, ``±Inf``, all-NaN channels, or (under ``alarm``) any NaN.
    """
    raw64 = np.ascontiguousarray(batch, dtype=np.float64)
    has_nan = np.isnan(raw64)
    has_inf = np.isinf(raw64)
    finite_mask = ~(has_nan | has_inf)
    has_extreme_raw = np.where(finite_mask, np.abs(raw64) >= RAW_FINITE_LIMIT, False)
    all_nan_ch = np.all(has_nan, axis=1)  # (B, K)

    if nan_policy == "raise":
        if bool(np.any(has_nan | has_inf | has_extreme_raw)):
            raise ValueError("Input windows contain NaN, Inf, or overflowing fill values.")
        alarm_mask = np.zeros(len(raw64), dtype=bool)
    elif nan_policy == "alarm":
        alarm_mask = np.any(has_nan | has_inf | has_extreme_raw, axis=(1, 2))
    elif nan_policy == "carry_forward":
        alarm_mask = np.any(has_inf | has_extreme_raw, axis=(1, 2)) | np.any(all_nan_ch, axis=1)
    else:
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected one of {VALID_NAN_POLICIES}.")

    safe_raw64 = raw64.copy()
    if bool(np.any(alarm_mask)):
        safe_raw64[alarm_mask] = 0.0
    if bool(np.any(np.isnan(safe_raw64))):
        filled = carry_forward_missing(torch.from_numpy(safe_raw64), dim=1, backfill=True)
        safe_raw64 = filled.numpy()

    if channel_mean is not None and channel_std is not None:
        scaled64 = (safe_raw64 - channel_mean[None, None, :]) / channel_std[None, None, :]
    else:
        scaled64 = safe_raw64

    centered64 = scaled64 - np.mean(scaled64, axis=1, keepdims=True)
    model_input64 = centered64 if center else scaled64

    overflow_after = np.any(
        (~np.isfinite(model_input64))
        | (np.abs(model_input64) > CENTERED_SAFE_LIMIT)
        | (~np.isfinite(centered64))
        | (np.abs(centered64) > CENTERED_SAFE_LIMIT),
        axis=(1, 2),
    )
    if bool(np.any(overflow_after)):
        if nan_policy == "raise":
            raise ValueError("Centered or scaled window values overflow safe float32 range.")
        alarm_mask = alarm_mask | overflow_after
        safe_raw64[overflow_after] = 0.0
        centered64[overflow_after] = 0.0
        model_input64[overflow_after] = 0.0

    return safe_raw64, model_input64, centered64, alarm_mask


def compute_per_sensor_linf(
    centered64: np.ndarray, const_mask: np.ndarray, sensor_scale: np.ndarray
) -> np.ndarray:
    """Compute causal trailing-step L_inf centered residual across active channels."""
    active = ~const_mask
    if len(centered64) == 0:
        return np.empty(0, dtype=np.float64)
    if not bool(np.any(active)):
        return np.zeros(len(centered64), dtype=np.float64)
    tail = np.abs(centered64[:, -1, active]) / sensor_scale[None, active]
    return np.max(tail, axis=-1).astype(np.float64, copy=False)


def compute_const_channel_dev(
    safe_raw64: np.ndarray, const_mask: np.ndarray, const_values: np.ndarray
) -> np.ndarray:
    """Compute causal trailing-step max absolute deviation on zero-variance training channels."""
    if len(safe_raw64) == 0:
        return np.empty(0, dtype=np.float64)
    if not bool(np.any(const_mask)):
        return np.zeros(len(safe_raw64), dtype=np.float64)
    dev = np.abs(safe_raw64[:, -1, const_mask] - const_values[None, const_mask])
    return np.max(dev, axis=-1).astype(np.float64, copy=False)


def safe_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Overflow-safe RMS along the final axis (bitwise identical to sqrt(mean(x^2)+eps) for |x|<=1)."""
    scale = x.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(scale > 1.0, scale, torch.ones_like(scale))
    safe_sq = safe.squeeze(-1)
    scaled = x / safe
    return safe_sq * torch.sqrt(torch.mean(scaled * scaled, dim=-1) + eps / (safe_sq * safe_sq))


class QuotientGaussianControl:
    """Closed-form damped Mahalanobis/ZCA or ridge precision head on unit-sphere latents."""

    def __init__(self, reg: float = 1e-3, *, precision_mode: str = "resolvent") -> None:
        if float(reg) <= 0.0 or not math.isfinite(float(reg)):
            raise ValueError(f"reg must be finite and positive, got {reg!r}.")
        if precision_mode not in VALID_PRECISION_MODES:
            raise ValueError(f"Unknown precision_mode={precision_mode!r}; expected one of {VALID_PRECISION_MODES}.")
        self.reg, self.precision_mode = float(reg), str(precision_mode)
        self.n_damped_axes_: int = 0
        self.z_bar_: Optional[torch.Tensor] = None
        self.omega_sqrt_: Optional[torch.Tensor] = None

    @property
    def score_ceiling(self) -> float:
        """Exact upper bound of the quadratic distance on the unit sphere ``S^{d-1}``."""
        return (1.0 if self.precision_mode == "resolvent" else 2.0) / math.sqrt(self.reg)

    def fit_latents(self, z_tr: torch.Tensor) -> "QuotientGaussianControl":
        if z_tr.ndim != 2 or z_tr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D latents (N, D), got shape {tuple(z_tr.shape)}.")
        z64 = z_tr.detach().to(device="cpu", dtype=torch.float64)
        mean = z64.mean(dim=0)
        zc = z64 - mean
        cov = (zc.T @ zc) / float(max(len(zc) - 1, 1))
        evals, evecs = torch.linalg.eigh(0.5 * (cov + cov.T))
        self.z_bar_ = mean
        self.n_damped_axes_ = int((evals < self.reg).sum())
        if self.precision_mode == "resolvent":
            self.omega_sqrt_ = symmetric_sqrt_precision(resolvent_precision(cov, u=self.reg))
        else:
            self.omega_sqrt_ = evecs @ torch.diag_embed(torch.rsqrt(torch.clamp(evals, min=0.0) + self.reg)) @ evecs.T
        return self

    def score_latents(self, z: torch.Tensor) -> np.ndarray:
        if self.z_bar_ is None or self.omega_sqrt_ is None:
            raise RuntimeError("QuotientGaussianControl must be fitted before scoring.")
        if len(z) == 0:
            return np.empty(0, dtype=np.float32)
        z64 = z.detach().to(device="cpu", dtype=torch.float64)
        return torch.linalg.norm((z64 - self.z_bar_) @ self.omega_sqrt_, dim=-1).numpy().astype(np.float32)


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a PyTorch checkpoint via a PID-scoped temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


__all__ = [
    "CENTERED_SAFE_LIMIT",
    "DEFAULT_ALARM_FLOOR",
    "DEFAULT_CONST_TOL",
    "DEFAULT_SD_FLOOR",
    "QuotientGaussianControl",
    "RAW_FINITE_LIMIT",
    "VALID_NAN_POLICIES",
    "VALID_PRECISION_MODES",
    "atomic_torch_save",
    "compute_const_channel_dev",
    "compute_per_sensor_linf",
    "fit_channel_scaler_f64",
    "fit_constant_channel_stats_f64",
    "fit_per_sensor_scales_f64",
    "prepare_window_batch_f64",
    "safe_rms",
    "validate_training_finite",
    "validate_windows",
]
