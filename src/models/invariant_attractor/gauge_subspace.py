"""Cross-channel window-mean PCA orthogonal residual monitor and parameter-free fusion.

Implements ``GaugeSubspaceLevel`` (orthogonal window-mean residual ``||(I - P_drift)(mu_W - mu_bar)||_2``
standardized on ``X_q``, short-circuiting to 0 when ``K <= 1``), ``TwoTimescaleInvariantFusion``
(parameter-free ``X_q``-standardized ``max`` or positive-excess ``rms``), and
``local_centered_multilag_residual`` (backward-compatible alias ``local_galilean_multilag_residual``:
0-epoch, 0-param window-centered multi-lag difference residual on ``W=64``).
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from src.models.invariant_attractor.quotient_score import DEFAULT_WIN_LEN

DEFAULT_VAR_THRESHOLD: float = 0.95
DEFAULT_MAX_RANK_FRAC: float = 0.50


def _window_means_f64(windows: np.ndarray, win_len: int = DEFAULT_WIN_LEN) -> np.ndarray:
    """Compute exact float64 window means ``mu_W in R^{N x K}`` over trailing ``win_len`` steps."""
    arr = np.asarray(windows)
    if arr.ndim != 3 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(f"Expected non-empty 3D windows (N, W, K), got shape {arr.shape}.")
    if arr.shape[1] > int(win_len):
        arr = arr[:, -int(win_len) :, :]
    return np.mean(arr.astype(np.float64, copy=False), axis=1)


class GaugeSubspaceLevel:
    """Cross-channel window-mean PCA orthogonal residual monitor invariant to low-rank drift.

    Free scalar parameters (2 <= 4 cap): ``var_threshold`` (0.95) and ``max_rank_frac`` (0.50).
    """

    def __init__(
        self,
        win_len: int = DEFAULT_WIN_LEN,
        var_threshold: float = DEFAULT_VAR_THRESHOLD,
        max_rank_frac: float = DEFAULT_MAX_RANK_FRAC,
        include_common_mode: bool = True,
    ) -> None:
        if not (0.0 < var_threshold <= 1.0) or not (0.0 < max_rank_frac <= 1.0):
            raise ValueError(f"Invalid var_threshold={var_threshold}, max_rank_frac={max_rank_frac}.")
        self.win_len, self.var_threshold = int(win_len), float(var_threshold)
        self.max_rank_frac, self.include_common_mode = float(max_rank_frac), bool(include_common_mode)
        self.k_channels_: int = 0
        self.active_: bool = False
        self.rank_: int = 0
        self.mu_bar_: Optional[np.ndarray] = None
        self.drift_basis_: Optional[np.ndarray] = None
        self.q_mean_: float = 0.0
        self.q_std_: float = 1.0
        self.q_fitted_: bool = False

    @property
    def is_active(self) -> bool:
        return bool(self.active_)

    def fit(self, tr_windows: np.ndarray, q_windows: Optional[np.ndarray] = None) -> "GaugeSubspaceLevel":
        """Fit low-rank nominal drift subspace on ``X_tr`` and optional ``X_q`` standardization."""
        mu_tr = _window_means_f64(tr_windows, win_len=self.win_len)
        n_tr, k_ch = mu_tr.shape
        self.k_channels_ = int(k_ch)
        self.mu_bar_ = np.mean(mu_tr, axis=0)
        self.q_mean_, self.q_std_, self.q_fitted_ = 0.0, 1.0, False

        if k_ch <= 1:
            self.active_, self.rank_ = False, 0
            self.drift_basis_ = np.zeros((k_ch, 0), dtype=np.float64)
            return self

        self.active_ = True
        max_rank = min(k_ch - 1, max(1, int(k_ch * self.max_rank_frac)))
        centered = mu_tr - self.mu_bar_[None, :]
        basis_cols: list[np.ndarray] = []

        if self.include_common_mode:
            q0 = np.full(k_ch, 1.0 / np.sqrt(float(k_ch)), dtype=np.float64)
            basis_cols.append(q0)
            rem = centered - np.outer(centered @ q0, q0)
        else:
            rem = centered

        slots_left = max_rank - len(basis_cols)
        if slots_left > 0 and n_tr >= 2:
            _, svals, vt = np.linalg.svd(rem, full_matrices=False)
            var_rem = svals ** 2
            tot_var = float(np.sum(var_rem))
            if tot_var > 1e-18:
                n_need = int(np.searchsorted(np.cumsum(var_rem) / tot_var, self.var_threshold) + 1)
                n_take = min(slots_left, n_need, int(np.sum(var_rem > 1e-18)))
                for j in range(n_take):
                    v = vt[j].copy()
                    for b in basis_cols:
                        v = v - float(np.dot(v, b)) * b
                    norm_v = float(np.linalg.norm(v))
                    if norm_v > 1e-12:
                        basis_cols.append(v / norm_v)

        self.drift_basis_ = np.stack(basis_cols, axis=1) if basis_cols else np.zeros((k_ch, 0), dtype=np.float64)
        self.rank_ = int(self.drift_basis_.shape[1])
        if q_windows is not None and len(q_windows) > 0:
            self.fit_q_norm(q_windows)
        return self

    def raw_residual(self, windows: np.ndarray, *, return_f64: bool = False) -> np.ndarray:
        """Compute exact float64 orthogonal level residual ``||(I - P_drift)(mu_W - mu_bar)||_2``."""
        if self.mu_bar_ is None or self.drift_basis_ is None:
            raise RuntimeError("GaugeSubspaceLevel must be fitted before scoring.")
        if len(windows) == 0:
            return np.empty(0, dtype=np.float64 if return_f64 else np.float32)
        if not self.active_:
            return np.zeros(len(windows), dtype=np.float64 if return_f64 else np.float32)
        diff = _window_means_f64(windows, win_len=self.win_len) - self.mu_bar_[None, :]
        orth = diff - (diff @ self.drift_basis_) @ self.drift_basis_.T if self.rank_ > 0 else diff
        res = np.linalg.norm(orth, axis=-1)
        return res if return_f64 else res.astype(np.float32)

    def fit_q_norm(self, q_windows: np.ndarray) -> "GaugeSubspaceLevel":
        """Fit ``X_q`` standardization mean/std on nominal post-training calibration block."""
        if not self.active_ or len(q_windows) == 0:
            self.q_mean_, self.q_std_, self.q_fitted_ = 0.0, 1.0, True
            return self
        rq = self.raw_residual(q_windows, return_f64=True)
        self.q_mean_, self.q_std_, self.q_fitted_ = float(np.mean(rq)), float(max(np.std(rq), 1e-6)), True
        return self

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        """Return ``X_q``-standardized orthogonal residual (0.0 when ``K <= 1``)."""
        if len(windows) == 0:
            return np.empty(0, dtype=np.float32)
        if not self.active_:
            return np.zeros(len(windows), dtype=np.float32)
        raw = self.raw_residual(windows, return_f64=True)
        return (((raw - self.q_mean_) / self.q_std_) if self.q_fitted_ else raw).astype(np.float32)


class TwoTimescaleInvariantFusion:
    """Parameter-free ``X_q``-standardized score fusion (``max`` or positive-excess ``rms``)."""

    def __init__(self, mode: str = "max") -> None:
        if mode not in ("max", "rms"):
            raise ValueError(f"Unsupported fusion mode={mode!r}; expected 'max' or 'rms'.")
        self.mode = mode
        self.keys_: list[str] = []
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.active_keys_: list[str] = []

    def fit(self, q_scores: Mapping[str, np.ndarray]) -> "TwoTimescaleInvariantFusion":
        if not q_scores:
            raise ValueError("q_scores must contain at least one score stream.")
        self.keys_, self.active_keys_ = list(q_scores.keys()), []
        self.means_.clear()
        self.stds_.clear()
        for k in self.keys_:
            arr = np.asarray(q_scores[k], dtype=np.float64).reshape(-1)
            if len(arr) == 0:
                raise ValueError(f"Empty X_q score array for stream '{k}'.")
            self.means_[k], self.stds_[k] = float(np.mean(arr)), float(np.std(arr))
            if self.stds_[k] > 1e-8:
                self.active_keys_.append(k)
        if not self.active_keys_:
            self.active_keys_ = [self.keys_[0]]
            self.stds_[self.keys_[0]] = 1.0
        return self

    def fuse(self, scores: Mapping[str, np.ndarray]) -> np.ndarray:
        if not self.active_keys_:
            raise RuntimeError("TwoTimescaleInvariantFusion must be fitted before fusing.")
        mat = np.stack(
            [(np.asarray(scores[k], dtype=np.float64).reshape(-1) - self.means_[k]) / self.stds_[k]
             for k in self.active_keys_],
            axis=0,
        )
        if self.mode == "max":
            return np.max(mat, axis=0).astype(np.float32)
        pos = np.maximum(mat, 0.0)
        return np.sqrt(np.mean(pos * pos, axis=0)).astype(np.float32)


def local_centered_multilag_residual(
    windows: np.ndarray,
    *,
    win_len: int = DEFAULT_WIN_LEN,
    lags: tuple[int, ...] = (1, 4, 16),
    scale_rms: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 0-epoch, 0-param window-centered multi-lag difference residual on ``W=64``."""
    arr = np.asarray(windows)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, W, K), got shape {arr.shape}.")
    w_eff = min(int(win_len), int(arr.shape[1]))
    x64 = arr[:, -w_eff:, :].astype(np.float64, copy=False)
    xc = x64 - np.mean(x64, axis=1, keepdims=True)
    valid_lags = tuple(d for d in lags if d < w_eff) or (1,)

    if scale_rms is None:
        scale_rms = np.asarray(
            [float(np.sqrt(np.mean((((xc[:, d:, :] - xc[:, :-d, :]) / float(d))[:, -min(16, w_eff - d) :, :]) ** 2) + 1e-6))
             for d in valid_lags],
            dtype=np.float64,
        )

    parts = []
    for li, d in enumerate(valid_lags):
        tail = ((xc[:, d:, :] - xc[:, :-d, :]) / float(d))[:, -min(4, w_eff - d) :, :] / float(scale_rms[li])
        parts.append(np.mean(np.sqrt(np.mean(tail * tail, axis=-1) + 1e-8), axis=-1))
    return np.mean(np.stack(parts, axis=0), axis=0).astype(np.float32), scale_rms


# Backward-compatible export name preserved for existing scripts and tests.
local_galilean_multilag_residual = local_centered_multilag_residual


__all__ = [
    "DEFAULT_MAX_RANK_FRAC", "DEFAULT_VAR_THRESHOLD",
    "GaugeSubspaceLevel", "TwoTimescaleInvariantFusion",
    "local_centered_multilag_residual", "local_galilean_multilag_residual",
]
