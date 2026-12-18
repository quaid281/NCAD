"""Signed Conformal Leaky Integrate-and-Fire (LIF) slow-ramp detector (Proposal 1).

Decouples transient plateau jumps from ultra-slow continuous ramps without
relying on absolute level predictors:
  1. Applies the 3-scale ANOVA gate (`ICC_tot >= 0.25`, `g_slow > 0.05`,
     optional `DR_macro <= max_macro_drift`) strictly on nominal `X_fit`.
  2. Extracts shift-invariant slow velocity increments `df_t = f_t - f_{t-L}`
     (`L = vel_lag = 64`) on active channels and whitens via resolvent fit on `X_fit`.
  3. Maps whitened velocities to signed conformal ranks `r_t in [-1, 1]` using
     disjoint nominal `(X_sel, X_q)` and accumulates sign-consistent evidence
     via mirrored leaky integrate-and-fire accumulators `M+`, `M-`.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scoring.btsp_monodict import (
    _cross_block_drift_gate,
    _fit_resolvent_whitener,
    compute_anova_slow_gate,
    compute_macro_drift_ratio,
    compute_stream_slow_icc,
)


@njit(cache=True)
def _signed_lif_scan_numba(
    u: np.ndarray,
    gamma: float,
    kappa: float,
) -> np.ndarray:
    """Strictly causal mirrored leaky integrate-and-fire accumulator per channel."""
    n_steps, n_ch = u.shape
    out = np.empty((n_steps, n_ch), dtype=np.float32)
    mp = np.zeros(n_ch, dtype=np.float64)
    mm = np.zeros(n_ch, dtype=np.float64)
    for t in range(n_steps):
        for j in range(n_ch):
            v = u[t, j]
            p = gamma * mp[j] + v - kappa
            if p < 0.0:
                p = 0.0
            m = gamma * mm[j] - v - kappa
            if m < 0.0:
                m = 0.0
            mp[j] = p
            mm[j] = m
            out[t, j] = np.float32(p if p >= m else m)
    return out


def conformal_signed_rank(u_ref_sorted: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Map whitened velocity residuals into `[-1, +1]` via empirical CDF on `(X_sel, X_q)`."""
    n_ref, n_ch = u_ref_sorted.shape
    if n_ref == 0:
        return np.zeros_like(u, dtype=np.float64)
    out = np.empty_like(u, dtype=np.float64)
    inv_n = 1.0 / float(n_ref)
    for j in range(n_ch):
        idx = np.searchsorted(u_ref_sorted[:, j], u[:, j], side="right")
        out[:, j] = 2.0 * (idx * inv_n) - 1.0
    return out


class BTSPSignedIFMemory:
    """ANOVA-gated Signed Conformal LIF memory for slow-ramp anomaly detection."""

    def __init__(
        self,
        context_len: int = 256,
        vel_lag: int = 64,
        gamma: float = 0.999,
        kappa: float = 0.05,
        max_macro_drift: float | None = 0.15,
    ) -> None:
        self.context_len = int(context_len)
        self.vel_lag = int(vel_lag)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.max_macro_drift = float(max_macro_drift) if max_macro_drift is not None else None

        self.eligible_: bool = False
        self.g_slow_: np.ndarray | None = None
        self.icc_c_: np.ndarray | None = None
        self.icc_tot_: float = 0.0
        self.macro_drift_: float = 0.0
        self.act_mask_: np.ndarray | None = None
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None
        self.ref_sorted_: np.ndarray | None = None
        self.ch_scale_: np.ndarray | None = None
        self.w_if_: float = 0.0

    def _set_ineligible(self) -> "BTSPSignedIFMemory":
        self.eligible_ = False
        self.w_if_ = 0.0
        self.act_mask_ = np.zeros(len(self.g_slow_) if self.g_slow_ is not None else 1, dtype=bool)
        self.mu_r_ = None
        self.w_sqrt_ = None
        self.ref_sorted_ = None
        self.ch_scale_ = None
        return self

    def _extract_active(self, wins: np.ndarray) -> np.ndarray:
        assert self.act_mask_ is not None
        mu = wins[:, self.context_len :, :].astype(np.float64, copy=False).mean(axis=1)
        return mu[:, self.act_mask_]

    def _whiten_velocity(self, f_blk: np.ndarray, step: int) -> tuple[np.ndarray, int]:
        assert self.mu_r_ is not None and self.w_sqrt_ is not None
        n_steps = len(f_blk)
        s = max(1, int(round(float(self.vel_lag) / float(step))))
        idx = np.arange(n_steps)
        valid = (idx >= s)[:, None]
        df = f_blk - f_blk[np.maximum(0, idx - s)]
        u = ((df - self.mu_r_[None, :]) @ self.w_sqrt_) * valid
        return u, s

    def _scan_lif(self, u: np.ndarray, warmup: int) -> np.ndarray:
        assert self.ref_sorted_ is not None
        r = conformal_signed_rank(self.ref_sorted_, u)
        r[: min(warmup, len(r))] = 0.0
        return _signed_lif_scan_numba(r, self.gamma, self.kappa)

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
    ) -> "BTSPSignedIFMemory":
        """Fit resolvent velocity whitener on `X_fit` and conformal LIF on `(X_sel, X_q)`."""
        self.g_slow_, self.icc_c_ = compute_anova_slow_gate(
            tr_wins, sel_wins, q_wins, context_len=self.context_len
        )
        k_ch = len(self.g_slow_)
        act = self.g_slow_ > 0.05
        n_act = int(np.sum(act))
        min_act = 2 if k_ch >= 4 else 1
        self.icc_tot_ = compute_stream_slow_icc(tr_wins, context_len=self.context_len)
        self.macro_drift_ = (
            compute_macro_drift_ratio(tr_wins, self.g_slow_, context_len=self.context_len)
            if n_act >= min_act
            else 0.0
        )
        s_tr = max(1, int(round(float(self.vel_lag) / float(tr_step))))
        if (
            self.icc_tot_ < 0.25
            or n_act < min_act
            or float(self.g_slow_.max()) < 0.05
            or (self.max_macro_drift is not None and self.macro_drift_ > self.max_macro_drift)
            or len(tr_wins) <= s_tr + 4
            or min(len(sel_wins), len(q_wins)) <= self.vel_lag + 16
        ):
            return self._set_ineligible()

        self.act_mask_ = act
        f_tr = self._extract_active(tr_wins)
        df_tr = f_tr[s_tr:] - f_tr[:-s_tr]
        self.mu_r_, ws_f32 = _fit_resolvent_whitener(df_tr, np.ones(n_act, dtype=bool))
        self.mu_r_ = self.mu_r_.astype(np.float64)
        self.w_sqrt_ = ws_f32.astype(np.float64)

        u_sel, s_sel_lag = self._whiten_velocity(self._extract_active(sel_wins), step=1)
        u_q, s_q_lag = self._whiten_velocity(self._extract_active(q_wins), step=1)
        u_ref = np.concatenate([u_sel[s_sel_lag:], u_q[s_q_lag:]], axis=0)
        if len(u_ref) < 8:
            return self._set_ineligible()
        self.ref_sorted_ = np.sort(u_ref, axis=0)

        m_sel = self._scan_lif(u_sel, s_sel_lag)
        m_q = self._scan_lif(u_q, s_q_lag)
        m_ref = np.concatenate([m_sel[s_sel_lag:], m_q[s_q_lag:]], axis=0)
        self.ch_scale_ = np.maximum(np.percentile(m_ref, 95.0, axis=0), 1.0).astype(np.float64)

        sc_sel = (m_sel / self.ch_scale_[None, :]).max(axis=1)
        sc_q = (m_q / self.ch_scale_[None, :]).max(axis=1)
        self.w_if_ = _cross_block_drift_gate(sc_sel, sc_q, warmup=self.vel_lag)
        self.eligible_ = True
        return self

    def transform_block(self, wins: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal signed LIF response returning `((N, 1, K_act), (N,))`."""
        if self.g_slow_ is None:
            raise RuntimeError("BTSPSignedIFMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        assert self.act_mask_ is not None
        k_out = max(1, int(np.sum(self.act_mask_)))
        if not self.eligible_ or n_steps == 0:
            return np.zeros((n_steps, 1, k_out), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        assert self.ch_scale_ is not None
        u_blk, s = self._whiten_velocity(self._extract_active(wins), step=step)
        m_blk = self._scan_lif(u_blk, s)
        m_norm = (m_blk / self.ch_scale_[None, :]).astype(np.float32)
        s_peak = np.max(m_norm, axis=1).astype(np.float32)
        return m_norm[:, None, :], s_peak


__all__ = [
    "BTSPSignedIFMemory",
    "conformal_signed_rank",
]
