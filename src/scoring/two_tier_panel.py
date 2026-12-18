"""Two-tier fast/slow relational scoring with bounded-rate slow adaptation.

Separates Tier-1 fast-onset detection (`RelationalTransitionDialPanel`) from
Tier-2 slow cross-window ramp detection so neither tier can hijack the other's
calibration threshold (`tau_fast`, `tau_slow`):
  - Tier 1 preserves clamped local adaptation (`beta = 0.985`, peer attention ON)
    and is calibrated exclusively on `X_cal` fast trailing scores.
  - Tier 2 supports `"static"` (`use_transition=False`) or `"bounded_rate"`
    (`causal_bounded_rate_baseline_shift`), where baseline tracking moves at most
    `r_max = (1 - beta_slow) * rate_mult * tau_drift` per step so plateau jumps
    decay while genuine ramps exceed the rate cap.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    scale_normalized_saliency_rms,
)


@njit(cache=True)
def _bounded_rate_scan_numba(
    d64: np.ndarray,
    init_mu: np.ndarray,
    r_max: np.ndarray,
    one_m_beta: float,
) -> np.ndarray:
    """Strictly causal Numba scan updating slow baseline `b` by at most `r_max` per step."""
    n_steps, n_dials = d64.shape
    out = np.empty((n_steps, n_dials), dtype=np.float32)
    b = init_mu.copy()
    for t in range(n_steps):
        for j in range(n_dials):
            val = d64[t, j]
            excess = val - (b[j] - init_mu[j])
            out[t, j] = np.float32(excess if excess > 0.0 else 0.0)
            step = one_m_beta * (val - b[j])
            lim = r_max[j]
            if step > lim:
                step = lim
            elif step < -lim:
                step = -lim
            b[j] = b[j] + step
    return out


def causal_bounded_rate_baseline_shift(
    d: np.ndarray,
    init_mu: np.ndarray,
    r_max: np.ndarray,
    beta: float = 0.9995,
) -> np.ndarray:
    """Track gradual plateau drift causally with per-step velocity bounded by `r_max`."""
    d64 = np.ascontiguousarray(d, dtype=np.float64)
    if len(d64) == 0:
        return np.empty_like(d64, dtype=np.float32)
    mu0 = np.ascontiguousarray(init_mu, dtype=np.float64)
    rm = np.ascontiguousarray(np.maximum(np.asarray(r_max, dtype=np.float64), 0.0), dtype=np.float64)
    return _bounded_rate_scan_numba(d64, mu0, rm, 1.0 - float(beta))


def _rate_quantile(values: np.ndarray, rate: float) -> float:
    """Empirical calibration quantile matching `_rate_threshold(..., method='higher')`."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 1.0
    if rate <= 0.0:
        return float(np.max(arr)) + 1e-9
    return max(float(np.quantile(arr, 1.0 - float(rate), method="higher")), 1e-4)


class TwoTierRelTransPanel:
    """Independent two-tier RelTrans panel with optional bounded-rate Tier-2 tracking."""

    def __init__(
        self,
        slow_mode: str = "bounded_rate",
        beta_fast: float = 0.985,
        beta_slow: float = 0.9995,
        rate_mult: float = 1.0,
        drift_pct: float = 95.0,
        peer_pct: float = 95.0,
        tau_s: float = 0.5,
        alpha: float = 0.5,
    ) -> None:
        if slow_mode not in ("static", "bounded_rate"):
            raise ValueError(f"Unsupported slow_mode={slow_mode!r}; expected 'static' or 'bounded_rate'.")
        self.slow_mode = slow_mode
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self.rate_mult = float(rate_mult)
        self.drift_pct = float(drift_pct)
        self.peer_pct = float(peer_pct)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)

        self.fast_panel_: RelationalTransitionDialPanel | None = None
        self.slow_panel_: RelationalTransitionDialPanel | None = None
        self.tier2_armed_: bool = False
        self.tau_fast_: float | None = None
        self.tau_slow_: float | None = None

    def fit(
        self,
        sel_fast: np.ndarray,
        q_fast: np.ndarray,
        sel_slow: np.ndarray | None = None,
        q_slow: np.ndarray | None = None,
        tier2_armed: bool = True,
    ) -> "TwoTierRelTransPanel":
        """Fit Tier-1 fast panel and optional Tier-2 slow panel strictly on `(X_sel, X_q)`."""
        self.fast_panel_ = RelationalTransitionDialPanel(
            beta=self.beta_fast,
            drift_pct=self.drift_pct,
            peer_pct=self.peer_pct,
            tau_s=self.tau_s,
            alpha=self.alpha,
            use_transition=True,
            use_peer=True,
            use_drift_damp=True,
        ).fit(sel_fast, q_fast)

        if bool(tier2_armed) and sel_slow is not None and q_slow is not None:
            self.slow_panel_ = RelationalTransitionDialPanel(
                drift_pct=self.drift_pct,
                peer_pct=self.peer_pct,
                tau_s=self.tau_s,
                alpha=self.alpha,
                use_transition=False,
                use_peer=False,
                use_drift_damp=True,
                include_mean_drift=False,
            ).fit(sel_slow, q_slow)
            self.tier2_armed_ = True
        else:
            self.slow_panel_ = None
            self.tier2_armed_ = False

        self.tau_fast_ = None
        self.tau_slow_ = None
        return self

    def _score_slow_windows(self, ew_slow: np.ndarray) -> np.ndarray:
        assert self.slow_panel_ is not None
        if self.slow_mode == "static":
            return self.slow_panel_.score_windows(ew_slow).astype(np.float32)
        d, _ = self.slow_panel_._expand_dials(ew_slow)
        init_mu = self.slow_panel_.init_mu_
        tau_drift = self.slow_panel_.tau_drift_
        r_drift = self.slow_panel_.r_drift_
        tau_peer = self.slow_panel_.tau_peer_
        assert init_mu is not None and tau_drift is not None and r_drift is not None and tau_peer is not None
        r_max = (1.0 - self.beta_slow) * self.rate_mult * tau_drift
        d_adj = causal_bounded_rate_baseline_shift(d, init_mu, r_max=r_max, beta=self.beta_slow).astype(np.float64)
        scaled = (d_adj / tau_peer[None, :]) * r_drift[None, :]
        return scale_normalized_saliency_rms(scaled, tau_s=self.tau_s, alpha=self.alpha).astype(np.float32)

    def score_tiers(
        self,
        ew_fast: np.ndarray,
        ew_slow: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return independent `(s_fast, s_slow)` window scores for Tier 1 and Tier 2."""
        if self.fast_panel_ is None:
            raise RuntimeError("TwoTierRelTransPanel must be fitted before scoring.")
        s_fast = self.fast_panel_.score_windows(ew_fast).astype(np.float32)
        if not self.tier2_armed_ or self.slow_panel_ is None or ew_slow is None:
            return s_fast, None
        return s_fast, self._score_slow_windows(ew_slow)

    def calibrate_from_points(
        self,
        cal_t1_pt: np.ndarray,
        cal_t2_pt: np.ndarray | None = None,
        rate: float = 0.005,
    ) -> tuple[float, float | None]:
        """Calibrate `tau_fast_` and `tau_slow_` independently on nominal `X_cal` points."""
        self.tau_fast_ = _rate_quantile(cal_t1_pt, rate)
        if self.tier2_armed_ and cal_t2_pt is not None:
            self.tau_slow_ = _rate_quantile(cal_t2_pt, rate)
        else:
            self.tau_slow_ = None
        return self.tau_fast_, self.tau_slow_

    def combine_calibrated_streams(
        self,
        t1_pt: np.ndarray,
        t2_pt: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Normalize each point stream by its own `X_cal` threshold and return fusion outputs."""
        if self.tau_fast_ is None:
            raise RuntimeError("calibrate_from_points must be called before combine_calibrated_streams.")
        t1_arr = np.asarray(t1_pt, dtype=np.float32)
        t1_norm = (t1_arr / np.float32(self.tau_fast_)).astype(np.float32)
        t1_alarm = t1_arr > self.tau_fast_

        if self.tier2_armed_ and t2_pt is not None and self.tau_slow_ is not None:
            t2_arr = np.asarray(t2_pt, dtype=np.float32)
            t2_norm = (t2_arr / np.float32(self.tau_slow_)).astype(np.float32)
            t2_alarm = t2_arr > self.tau_slow_
            unified = np.maximum(t1_norm, t2_norm).astype(np.float32)
        else:
            t2_norm = np.zeros_like(t1_norm, dtype=np.float32)
            t2_alarm = np.zeros_like(t1_alarm, dtype=bool)
            unified = t1_norm

        return {
            "t1_norm": t1_norm,
            "t2_norm": t2_norm,
            "t1_alarm": t1_alarm,
            "t2_alarm": t2_alarm,
            "union_alarm": t1_alarm | t2_alarm,
            "unified": unified,
        }


__all__ = [
    "TwoTierRelTransPanel",
    "causal_bounded_rate_baseline_shift",
]
