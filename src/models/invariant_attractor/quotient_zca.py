"""Quotient-ZCA detector: window-centered multiscale Conv1d encoder + closed-form ZCA/ridge head.

Fits a compact causal dilated Conv1d encoder (with optional VICReg variance-covariance
conditioning or ``epochs=0`` untrained random projection) and a closed-form damped
Mahalanobis/ZCA (``resolvent``) or ridge (``ridge``) latent distance head strictly on nominal
windows ``(N, W, K)``. Preserves float64 precision through optional channel scaling and
within-window centering, guards against overflow/non-finite fill values, supports opt-in
per-sensor ``L_inf`` centered residual and constant-channel flip checks, empirical quantile
cutoff calibration, and atomic ``save``/``load`` serialization.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src.models.invariant_attractor._hardening import (
    DEFAULT_ALARM_FLOOR,
    DEFAULT_CONST_TOL,
    RAW_FINITE_LIMIT,
    VALID_NAN_POLICIES,
    VALID_PRECISION_MODES,
    atomic_torch_save,
    compute_const_channel_dev,
    compute_per_sensor_linf,
    fit_channel_scaler_f64,
    fit_constant_channel_stats_f64,
    fit_per_sensor_scales_f64,
    prepare_window_batch_f64,
    validate_training_finite,
    validate_windows,
)
from src.models.invariant_attractor.quotient_score import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LATENT_DIM,
    DEFAULT_WIN_LEN,
    POOL_MODES,
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
)

CHECKPOINT_FORMAT_VERSION: int = 1


class QuotientZCA:
    """Standalone window-centered multiscale Conv1d + damped Mahalanobis/ZCA detector."""

    def __init__(
        self,
        input_dim: int,
        win_len: int = DEFAULT_WIN_LEN,
        reg: float = 1e-3,
        center: bool = True,
        *,
        pool_mode: str = "full7",
        latent_dim: int = DEFAULT_LATENT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        precision_mode: str = "resolvent",
        scale_inputs: bool = False,
        nan_policy: str = "carry_forward",
        alarm_score: Optional[float] = None,
        detect_constant_channels: bool = False,
        const_tol: float = DEFAULT_CONST_TOL,
        per_sensor_check: bool = False,
    ) -> None:
        if int(input_dim) < 1 or int(win_len) < 1:
            raise ValueError(f"Expected positive input_dim and win_len, got ({input_dim}, {win_len}).")
        if pool_mode not in POOL_MODES:
            raise ValueError(f"Unknown pool_mode={pool_mode!r}; expected one of {tuple(POOL_MODES)}.")
        if precision_mode not in VALID_PRECISION_MODES:
            raise ValueError(f"Unknown precision_mode={precision_mode!r}; expected one of {VALID_PRECISION_MODES}.")
        if nan_policy not in VALID_NAN_POLICIES:
            raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected one of {VALID_NAN_POLICIES}.")
        if float(const_tol) < 0.0 or not math.isfinite(float(const_tol)):
            raise ValueError(f"const_tol must be finite and >= 0, got {const_tol!r}.")
        if alarm_score is not None and (math.isnan(float(alarm_score)) or float(alarm_score) <= 0.0):
            raise ValueError(f"alarm_score must be positive (finite or +inf), got {alarm_score!r}.")

        self.input_dim: int = int(input_dim)
        self.win_len: int = int(win_len)
        self.reg: float = float(reg)
        self.center: bool = bool(center)
        self.pool_mode: str = str(pool_mode)
        self.latent_dim: int = int(latent_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.precision_mode: str = str(precision_mode)
        self.scale_inputs: bool = bool(scale_inputs)
        self.nan_policy: str = str(nan_policy)
        self.alarm_score: Optional[float] = None if alarm_score is None else float(alarm_score)
        self.detect_constant_channels: bool = bool(detect_constant_channels)
        self.const_tol: float = float(const_tol)
        self.per_sensor_check: bool = bool(per_sensor_check)

        self.memory = QuotientGaussianControl(reg=self.reg, precision_mode=self.precision_mode)
        self.encoder: Optional[QuotientMultiscaleEncoder] = None
        self.channel_mean_: Optional[np.ndarray] = None
        self.channel_std_: Optional[np.ndarray] = None
        self.const_channel_mask_: Optional[np.ndarray] = None
        self.const_channel_values_: Optional[np.ndarray] = None
        self.sensor_scale_: Optional[np.ndarray] = None
        self.tr_score_max_: float = 0.0
        self.latent_mu_: float = 0.0
        self.latent_sd_: float = 1.0
        self.sensor_mu_: float = 0.0
        self.sensor_sd_: float = 1.0
        self.threshold_: Optional[float] = None
        self.calibration_quantile_: Optional[float] = None

    @property
    def window_size(self) -> int:
        return self.win_len

    @property
    def is_fitted(self) -> bool:
        return self.encoder is not None and self.memory.omega_sqrt_ is not None

    @property
    def n_params(self) -> int:
        return 0 if self.encoder is None else int(sum(p.numel() for p in self.encoder.parameters()))

    @property
    def n_damped_axes(self) -> int:
        """Latent axes whose training variance falls below ``reg``."""
        return self.memory.n_damped_axes_

    @property
    def alarm_sentinel(self) -> float:
        """High alarm score returned for overflow, ``±Inf``, all-NaN, or policy-flagged windows."""
        if self.alarm_score is not None:
            return float(self.alarm_score)
        base = max(
            DEFAULT_ALARM_FLOOR,
            100.0 * self.memory.score_ceiling,
            100.0 * float(self.tr_score_max_),
            100.0 * float(self.threshold_ or 0.0),
        )
        return float(min(base, RAW_FINITE_LIMIT))

    def _const_alarm_base(self) -> float:
        return float(max(self.memory.score_ceiling, float(self.tr_score_max_), float(self.threshold_ or 0.0))) + 1.0

    def fit(
        self,
        tr_windows: np.ndarray,
        *,
        seed: int = 42,
        epochs: int = 6,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        cal_windows: Optional[np.ndarray] = None,
        calibrate_quantile: Optional[float] = None,
    ) -> "QuotientZCA":
        """Fit encoder (``epochs=0`` for untrained projection) and closed-form head on nominal ``X_tr``."""
        if int(epochs) < 0:
            raise ValueError(f"epochs must be >= 0, got {epochs}.")
        arr = validate_windows(tr_windows, win_len=self.win_len, input_dim=self.input_dim, allow_empty=False)
        raw64 = np.ascontiguousarray(arr, dtype=np.float64)
        validate_training_finite(raw64)

        self.const_channel_mask_, self.const_channel_values_ = fit_constant_channel_stats_f64(
            raw64, const_tol=self.const_tol
        )
        if self.scale_inputs:
            self.channel_mean_, self.channel_std_ = fit_channel_scaler_f64(raw64, const_tol=self.const_tol)
            scaled64 = (raw64 - self.channel_mean_[None, None, :]) / self.channel_std_[None, None, :]
        else:
            self.channel_mean_, self.channel_std_ = None, None
            scaled64 = raw64

        centered64 = scaled64 - np.mean(scaled64, axis=1, keepdims=True)
        self.sensor_scale_ = fit_per_sensor_scales_f64(centered64, self.const_channel_mask_)

        dev = device or torch.device("cpu")
        torch.manual_seed(int(seed))
        encoder = QuotientMultiscaleEncoder(
            self.input_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            center=self.center,
            pool_mode=self.pool_mode,
        ).to(dev)
        tr_t = torch.from_numpy(scaled64).to(dev)
        encoder.fit_stage1(
            tr_t,
            np.random.default_rng(int(seed)),
            win_len=self.win_len,
            epochs=int(epochs),
            batch_size=min(int(batch_size), max(8, len(scaled64))),
        )
        self.encoder = encoder
        z_tr = encoder.encode_windows(scaled64, self.win_len, strict_win_len=True)
        self.memory.fit_latents(z_tr)

        lat_tr = self.memory.score_latents(z_tr).astype(np.float64)
        self.tr_score_max_ = float(np.max(lat_tr)) if len(lat_tr) else 0.0
        self.latent_mu_ = float(np.mean(lat_tr)) if len(lat_tr) else 0.0
        self.latent_sd_ = float(max(np.std(lat_tr), 1e-6)) if len(lat_tr) else 1.0

        sens_tr = compute_per_sensor_linf(centered64, self.const_channel_mask_, self.sensor_scale_)
        self.sensor_mu_ = float(np.mean(sens_tr)) if len(sens_tr) else 0.0
        self.sensor_sd_ = float(np.std(sens_tr)) if len(sens_tr) else 0.0

        self.threshold_ = None
        self.calibration_quantile_ = None
        if cal_windows is not None:
            self.calibrate(cal_windows, quantile=0.995 if calibrate_quantile is None else float(calibrate_quantile))
        elif calibrate_quantile is not None:
            self.calibrate(arr, quantile=float(calibrate_quantile))
        return self

    def calibrate(self, cal_windows: np.ndarray, *, quantile: float = 0.995, batch_size: int = 1024) -> float:
        """Calibrate an empirical quantile decision cutoff on nominal calibration windows."""
        if not self.is_fitted:
            raise RuntimeError("QuotientZCA must be fitted before calibration.")
        if not (0.0 < float(quantile) < 1.0):
            raise ValueError(f"quantile must be in (0, 1), got {quantile!r}.")
        arr = validate_windows(cal_windows, win_len=self.win_len, input_dim=self.input_dim, allow_empty=False)
        comps = self.score_components(arr, batch_size=batch_size)
        scores = comps["score"].astype(np.float64)
        if bool(np.any(comps["alarm_mask"])) or not bool(np.all(np.isfinite(scores))):
            raise ValueError("Calibration windows contain non-finite, overflowing, or alarmed values.")
        self.threshold_ = float(np.quantile(scores, float(quantile)))
        self.calibration_quantile_ = float(quantile)
        return self.threshold_

    @torch.inference_mode()
    def score_components(self, windows: np.ndarray, batch_size: int = 1024) -> dict[str, np.ndarray]:
        """Score causal windows and return latent, per-sensor, constant-channel, and combined arrays."""
        if not self.is_fitted or self.encoder is None:
            raise RuntimeError("QuotientZCA must be fitted before scoring.")
        arr = validate_windows(windows, win_len=self.win_len, input_dim=self.input_dim, allow_empty=True)
        n = int(len(arr))
        if n == 0:
            empty_f = np.empty(0, dtype=np.float32)
            return {
                "latent": empty_f.copy(),
                "per_sensor": empty_f.copy(),
                "constant_channel": empty_f.copy(),
                "alarm_mask": np.empty(0, dtype=bool),
                "score": empty_f.copy(),
            }

        self.encoder.eval()
        dev = self.encoder.u_mean.device
        w_dtype = self.encoder.in_proj.weight.dtype
        const_mask = self.const_channel_mask_ if self.const_channel_mask_ is not None else np.zeros(self.input_dim, dtype=bool)
        const_vals = self.const_channel_values_ if self.const_channel_values_ is not None else np.zeros(self.input_dim, dtype=np.float64)
        sens_scale = self.sensor_scale_ if self.sensor_scale_ is not None else np.ones(self.input_dim, dtype=np.float64)

        latent_out = np.empty(n, dtype=np.float64)
        sensor_out = np.empty(n, dtype=np.float64)
        const_out = np.empty(n, dtype=np.float64)
        alarm_out = np.zeros(n, dtype=bool)

        for i in range(0, n, int(batch_size)):
            sl = slice(i, min(i + int(batch_size), n))
            safe_raw64, model_in64, centered64, alarm_b = prepare_window_batch_f64(
                arr[sl],
                nan_policy=self.nan_policy,
                center=self.center,
                channel_mean=self.channel_mean_,
                channel_std=self.channel_std_,
            )
            xb = torch.from_numpy(np.ascontiguousarray(model_in64, dtype=np.float32)).to(device=dev, dtype=w_dtype)
            z_b = self.encoder.lift_to_sphere(self.encoder.encode_raw(xb)).cpu()
            lat_b = self.memory.score_latents(z_b).astype(np.float64)

            nonfinite_b = ~np.isfinite(lat_b)
            if bool(np.any(nonfinite_b)):
                if self.nan_policy == "raise":
                    raise ValueError("Model produced non-finite anomaly scores.")
                alarm_b = alarm_b | nonfinite_b
                lat_b[nonfinite_b] = 0.0

            latent_out[sl] = lat_b
            sensor_out[sl] = compute_per_sensor_linf(centered64, const_mask, sens_scale)
            const_out[sl] = compute_const_channel_dev(safe_raw64, const_mask, const_vals)
            alarm_out[sl] = alarm_b

        combined = latent_out.copy()
        if self.per_sensor_check and self.sensor_sd_ > 1e-8:
            sensor_matched = self.latent_mu_ + self.latent_sd_ * (sensor_out - self.sensor_mu_) / self.sensor_sd_
            combined = np.maximum(combined, sensor_matched)
        if self.detect_constant_channels and bool(np.any(const_mask)):
            const_base = self._const_alarm_base()
            const_elevated = np.where(const_out > self.const_tol, const_base + const_out, 0.0)
            combined = np.maximum(combined, const_elevated)

        bad_final = alarm_out | (~np.isfinite(combined))
        if bool(np.any(bad_final)):
            if self.nan_policy == "raise":
                raise ValueError("Encountered non-finite or overflowing score.")
            combined[bad_final] = self.alarm_sentinel

        return {
            "latent": latent_out.astype(np.float32),
            "per_sensor": sensor_out.astype(np.float32),
            "constant_channel": const_out.astype(np.float32),
            "alarm_mask": bad_final,
            "score": combined.astype(np.float32),
        }

    def score_windows(self, windows: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Score causal windows ``(N, W, K)``; never silently returns ``NaN``."""
        return self.score_components(windows, batch_size=batch_size)["score"]

    def predict(
        self, windows: np.ndarray, *, threshold: Optional[float] = None, batch_size: int = 1024
    ) -> np.ndarray:
        """Return binary anomaly predictions ``0``/``1`` against the calibrated or supplied cutoff."""
        tau = self.threshold_ if threshold is None else float(threshold)
        if tau is None:
            raise RuntimeError("No threshold calibrated; call calibrate() or pass threshold=...")
        return (self.score_windows(windows, batch_size=batch_size) > float(tau)).astype(np.int8)

    def save(self, path: str | Path) -> Path:
        """Atomically serialize weights, config, scaler, precision memory, and calibrated cutoff."""
        if not self.is_fitted or self.encoder is None:
            raise RuntimeError("QuotientZCA must be fitted before saving.")
        assert self.memory.z_bar_ is not None and self.memory.omega_sqrt_ is not None
        payload: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "config": {
                "input_dim": self.input_dim,
                "win_len": self.win_len,
                "reg": self.reg,
                "center": self.center,
                "pool_mode": self.pool_mode,
                "latent_dim": self.latent_dim,
                "hidden_dim": self.hidden_dim,
                "precision_mode": self.precision_mode,
                "scale_inputs": self.scale_inputs,
                "nan_policy": self.nan_policy,
                "alarm_score": self.alarm_score,
                "detect_constant_channels": self.detect_constant_channels,
                "const_tol": self.const_tol,
                "per_sensor_check": self.per_sensor_check,
            },
            "encoder_state_dict": {k: v.detach().cpu().clone() for k, v in self.encoder.state_dict().items()},
            "memory": {
                "reg": self.memory.reg,
                "precision_mode": self.memory.precision_mode,
                "n_damped_axes_": self.memory.n_damped_axes_,
                "z_bar_": self.memory.z_bar_.detach().cpu().clone(),
                "omega_sqrt_": self.memory.omega_sqrt_.detach().cpu().clone(),
            },
            "stats": {
                "channel_mean_": None if self.channel_mean_ is None else torch.from_numpy(self.channel_mean_.copy()),
                "channel_std_": None if self.channel_std_ is None else torch.from_numpy(self.channel_std_.copy()),
                "const_channel_mask_": None if self.const_channel_mask_ is None else torch.from_numpy(self.const_channel_mask_.copy()),
                "const_channel_values_": None if self.const_channel_values_ is None else torch.from_numpy(self.const_channel_values_.copy()),
                "sensor_scale_": None if self.sensor_scale_ is None else torch.from_numpy(self.sensor_scale_.copy()),
                "tr_score_max_": self.tr_score_max_,
                "latent_mu_": self.latent_mu_,
                "latent_sd_": self.latent_sd_,
                "sensor_mu_": self.sensor_mu_,
                "sensor_sd_": self.sensor_sd_,
                "threshold_": self.threshold_,
                "calibration_quantile_": self.calibration_quantile_,
            },
        }
        return atomic_torch_save(payload, path)

    @classmethod
    def load(cls, path: str | Path, *, device: Optional[torch.device] = None) -> "QuotientZCA":
        """Load a serialized ``QuotientZCA`` checkpoint safely (``weights_only=True``)."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        if int(ckpt.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"Unsupported QuotientZCA checkpoint version: {ckpt.get('format_version')!r}.")
        cfg = ckpt["config"]
        det = cls(
            input_dim=cfg["input_dim"],
            win_len=cfg["win_len"],
            reg=cfg["reg"],
            center=cfg["center"],
            pool_mode=cfg["pool_mode"],
            latent_dim=cfg["latent_dim"],
            hidden_dim=cfg["hidden_dim"],
            precision_mode=cfg["precision_mode"],
            scale_inputs=cfg["scale_inputs"],
            nan_policy=cfg["nan_policy"],
            alarm_score=cfg["alarm_score"],
            detect_constant_channels=cfg["detect_constant_channels"],
            const_tol=cfg["const_tol"],
            per_sensor_check=cfg["per_sensor_check"],
        )
        dev = device or torch.device("cpu")
        enc = QuotientMultiscaleEncoder(
            det.input_dim,
            latent_dim=det.latent_dim,
            hidden_dim=det.hidden_dim,
            center=det.center,
            pool_mode=det.pool_mode,
        ).to(dev)
        enc.load_state_dict({k: v.to(dev) for k, v in ckpt["encoder_state_dict"].items()})
        enc.eval()
        det.encoder = enc

        mem = ckpt["memory"]
        det.memory.n_damped_axes_ = int(mem["n_damped_axes_"])
        det.memory.z_bar_ = mem["z_bar_"].to(device="cpu", dtype=torch.float64)
        det.memory.omega_sqrt_ = mem["omega_sqrt_"].to(device="cpu", dtype=torch.float64)

        st = ckpt["stats"]
        det.channel_mean_ = None if st["channel_mean_"] is None else st["channel_mean_"].numpy().astype(np.float64)
        det.channel_std_ = None if st["channel_std_"] is None else st["channel_std_"].numpy().astype(np.float64)
        det.const_channel_mask_ = None if st["const_channel_mask_"] is None else st["const_channel_mask_"].numpy().astype(bool)
        det.const_channel_values_ = None if st["const_channel_values_"] is None else st["const_channel_values_"].numpy().astype(np.float64)
        det.sensor_scale_ = None if st["sensor_scale_"] is None else st["sensor_scale_"].numpy().astype(np.float64)
        det.tr_score_max_ = float(st["tr_score_max_"])
        det.latent_mu_ = float(st["latent_mu_"])
        det.latent_sd_ = float(st["latent_sd_"])
        det.sensor_mu_ = float(st["sensor_mu_"])
        det.sensor_sd_ = float(st["sensor_sd_"])
        det.threshold_ = None if st["threshold_"] is None else float(st["threshold_"])
        det.calibration_quantile_ = None if st["calibration_quantile_"] is None else float(st["calibration_quantile_"])
        return det


__all__ = ["CHECKPOINT_FORMAT_VERSION", "QuotientZCA"]
