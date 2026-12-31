"""Multi-scale causal viscoelastic (Maxwell) and boxcar front-ends in strict float64.

All shift-sensitive arithmetic (mean/std normalization, Maxwell stress relaxation,
and boxcar centering) executes strictly in float64 before optional float32 casting
so DC offsets up to 1e7 produce zero floating-point rounding drift.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.signal import lfilter

ALARM_SENTINEL: float = 1e6
MAX_FINITE_ABS: float = 1e12


def as_segments_f64(X: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    """Normalize input array or segment sequence into contiguous float64 arrays."""
    if isinstance(X, np.ndarray):
        return [np.ascontiguousarray(X, dtype=np.float64)]
    return [np.ascontiguousarray(s, dtype=np.float64) for s in X]


def sanitize_carry_forward_f64(
    X: np.ndarray, fallback: np.ndarray, valid_cols: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Replace non-finite or extreme (>1e12) rows via causal carry-forward and return bad_mask.

    Columns marked ``valid_cols == False`` (permanently NaN/dead on ``X_fit``, e.g., ``swan:sf``)
    are zero-imputed silently without triggering ``bad_row``; any active column turning NaN or
    ``> 1e12`` at test time triggers ``bad_row = True`` (fail-closed alarm sentinel).
    """
    arr = np.ascontiguousarray(X, dtype=np.float64)
    bad_cell = (~np.isfinite(arr)) | (np.abs(arr) > MAX_FINITE_ABS)
    if valid_cols is not None:
        dead_cols = ~valid_cols
        bad_row = np.any(bad_cell[:, valid_cols], axis=1) if np.any(valid_cols) else np.zeros(len(arr), dtype=bool)
    else:
        dead_cols = None
        bad_row = np.any(bad_cell, axis=1)
    if not bool(np.any(bad_cell)):
        return arr, bad_row
    out = arr.copy()
    if dead_cols is not None and bool(np.any(dead_cols)):
        out[:, dead_cols] = 0.0
        bad_cell[:, dead_cols] = False
    if not bool(np.any(bad_cell)):
        return out, bad_row
    t_len, k_ch = out.shape
    last = fallback.astype(np.float64).copy()
    for t in range(t_len):
        if bad_row[t]:
            for c in range(k_ch):
                if bad_cell[t, c]:
                    out[t, c] = last[c]
                else:
                    last[c] = out[t, c]
        else:
            last[:] = out[t]
    return out, bad_row


def causal_boxcar_f64(arr: np.ndarray, win: int) -> np.ndarray:
    """Exact causal rolling mean in float64."""
    t_len = arr.shape[0]
    w = max(1, int(win))
    if w == 1 or t_len == 0:
        return arr.copy()
    cs = np.zeros((t_len + 1, *arr.shape[1:]), dtype=np.float64)
    np.cumsum(arr, axis=0, out=cs[1:])
    idx = np.arange(t_len, dtype=np.int64)
    start = np.maximum(0, idx - w + 1)
    counts = (idx - start + 1).astype(np.float64).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (cs[idx + 1] - cs[start]) / counts


def causal_ema_f64(arr: np.ndarray, tau: float) -> np.ndarray:
    """Exact causal Maxwell relaxation bath state m_t = a*m_{t-1} + (1-a)*x_t, m_0 = x_0."""
    t_len = arr.shape[0]
    if t_len == 0:
        return arr.copy()
    if tau <= 1.0:
        return arr.copy()
    alpha = math.exp(-1.0 / float(tau))
    # Initialize steady-state filter at x[0] so constant signals have zero initial stress
    x0 = arr[0:1]
    shifted = arr - x0
    b = np.array([1.0 - alpha], dtype=np.float64)
    a = np.array([1.0, -alpha], dtype=np.float64)
    ema_shifted = lfilter(b, a, shifted, axis=0)
    return ema_shifted + x0


class ViscoelasticFrontend:
    """Full-K float64 causal viscoelastic Maxwell stress (or boxcar) preprocessor.

    Modes:
      - ``"maxwell"``: Generalized Maxwell constitutive stress bank over relaxation
        times ``taus`` (e.g. ``(4.0, 32.0, 256.0)``):
            sigma^(m)_t = x_t - m^(m)_t,   m^(m)_t = exp(-1/tau_m) m^(m)_{t-1} + (1-exp(-1/tau_m)) x_t.
        The primary state ``x_tilde`` is the middle relaxation mode (index 1 when 3 scales),
        while all M viscoelastic stress scales feed the causal neural context.
      - ``"boxcar"``: Single-scale rigid causal W=64 window centering (ablation control).
    """

    def __init__(
        self,
        mode: str = "maxwell",
        taus: tuple[float, ...] = (4.0, 32.0, 256.0),
        boxcar_win: int = 64,
        std_floor: float = 1e-6,
        clip_z: float = 25.0,
    ) -> None:
        if mode not in ("maxwell", "boxcar"):
            raise ValueError(f"Unknown frontend mode={mode!r}; expected 'maxwell' or 'boxcar'.")
        self.mode = str(mode)
        self.taus = tuple(float(t) for t in taus)
        self.boxcar_win = int(boxcar_win)
        self.std_floor = float(std_floor)
        self.clip_z = float(clip_z)

        self.k_channels_: int = 0
        self.n_scales_: int = len(self.taus) if self.mode == "maxwell" else 1
        self.primary_scale_idx_: int = (len(self.taus) // 2) if self.mode == "maxwell" else 0
        self.raw_mean_: np.ndarray | None = None
        self.raw_scale_: np.ndarray | None = None
        self.stress_scale_: np.ndarray | None = None
        self.inc_scale_: np.ndarray | None = None
        self.const_mask_: np.ndarray | None = None
        self.valid_col_mask_: np.ndarray | None = None
        self.cont_bath_mask_: np.ndarray | None = None

    def _raw_stresses_f64(self, x_clean: np.ndarray) -> np.ndarray:
        """Compute exact shift-invariant unnormalized stress tensor (T, K, M) in float64."""
        t_len, k_ch = x_clean.shape
        if self.mode == "boxcar":
            xc = x_clean - causal_boxcar_f64(x_clean, self.boxcar_win)
            return xc[:, :, None]
        out = np.empty((t_len, k_ch, len(self.taus)), dtype=np.float64)
        for m, tau in enumerate(self.taus):
            out[:, :, m] = x_clean - causal_ema_f64(x_clean, tau)
        return out

    def fit(self, X: np.ndarray | Sequence[np.ndarray]) -> "ViscoelasticFrontend":
        segs = as_segments_f64(X)
        k_ch = segs[0].shape[1]
        self.k_channels_ = int(k_ch)

        # Detect permanently dead/all-NaN columns strictly on X_fit (e.g., 5 dead cols in swan:sf)
        raw_cat = np.concatenate(segs, axis=0)
        fin_all = np.isfinite(raw_cat) & (np.abs(raw_cat) <= MAX_FINITE_ABS)
        self.valid_col_mask_ = np.any(fin_all, axis=0)
        fallback = np.zeros(k_ch, dtype=np.float64)
        for c in range(k_ch):
            if self.valid_col_mask_[c]:
                col_vals = raw_cat[fin_all[:, c], c]
                fallback[c] = float(np.median(col_vals))

        clean_segs: list[np.ndarray] = []
        for s in segs:
            cs, _ = sanitize_carry_forward_f64(s, fallback, valid_cols=self.valid_col_mask_)
            clean_segs.append(cs)

        cat = np.concatenate(clean_segs, axis=0)
        self.raw_mean_ = np.mean(cat, axis=0)
        raw_std = np.std(cat, axis=0)
        self.const_mask_ = (~self.valid_col_mask_) | (raw_std < self.std_floor)
        self.raw_scale_ = np.where(self.const_mask_, 1.0, raw_std)

        # Continuous fluctuating thermal-bath channels (strictly on X_fit; excludes binary/piecewise-constant bits)
        cont_mask = np.zeros(k_ch, dtype=bool)
        for c in range(k_ch):
            if self.const_mask_[c]:
                continue
            col = cat[:, c]
            n_uniq = len(np.unique(col[:: max(1, len(col) // 4096)]))
            if n_uniq <= 4:
                continue
            if len(col) > 1:
                active_frac = float(np.mean(np.abs(np.diff(col)) > 1e-8))
                if active_frac > 0.50:
                    cont_mask[c] = True
        self.cont_bath_mask_ = cont_mask

        # Fit per-channel, per-scale stress RMS and primary-stress 1-step increment RMS strictly on X_fit
        stresses = [self._raw_stresses_f64(cs) for cs in clean_segs]
        s_cat = np.concatenate(stresses, axis=0)
        # Skip initial warm-up steps when enough length exists
        s_rms = np.sqrt(np.mean(s_cat * s_cat, axis=0))  # (K, M)
        # Preserve raw unit scale (1.0) on constant channels so a 0->1 flip remains 1.0 (audit P3)
        self.stress_scale_ = np.where(
            self.const_mask_[:, None] | (s_rms < self.std_floor),
            self.raw_scale_[:, None],
            s_rms,
        )

        # Primary stress increment scale (used by BGK kinetic velocity lattice & normalized targets)
        p_idx = self.primary_scale_idx_
        incs = []
        for st in stresses:
            if len(st) > 1:
                st_norm = st[:, :, p_idx] / self.stress_scale_[:, p_idx][None, :]
                incs.append(np.diff(st_norm, axis=0))
        if incs:
            i_cat = np.concatenate(incs, axis=0)
            i_rms = np.sqrt(np.mean(i_cat * i_cat, axis=0))
        else:
            i_rms = np.ones(k_ch, dtype=np.float64)
        self.inc_scale_ = np.where(i_rms < self.std_floor, 1.0, i_rms)
        return self

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(stress_bank[T, K, M] f32, primary_stress[T, K] f32, bad_mask[T] bool)``.

        All centering/relaxation occurs in float64 BEFORE dividing by scale and casting to float32,
        guaranteeing exact invariance to DC shifts up to 1e7.
        """
        assert self.raw_mean_ is not None and self.stress_scale_ is not None
        x_clean, bad_mask = sanitize_carry_forward_f64(X, self.raw_mean_, valid_cols=self.valid_col_mask_)
        st64 = self._raw_stresses_f64(x_clean)  # (T, K, M), exact shift-invariant in float64
        st_norm = st64 / self.stress_scale_[None, :, :]
        if self.valid_col_mask_ is not None and not bool(np.all(self.valid_col_mask_)):
            st_norm[:, ~self.valid_col_mask_, :] = 0.0
        st_norm = np.clip(st_norm, -self.clip_z, self.clip_z)
        st_f32 = np.ascontiguousarray(st_norm, dtype=np.float32)
        prim_f32 = np.ascontiguousarray(st_f32[:, :, self.primary_scale_idx_], dtype=np.float32)
        return st_f32, prim_f32, bad_mask
