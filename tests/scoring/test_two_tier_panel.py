"""Unit tests for TwoTierRelTransPanel, bounded-rate baseline shift, and macro-drift gate."""

from __future__ import annotations

import numpy as np

from src.scoring import (
    BTSPStaticDualMemory,
    TwoTierRelTransPanel,
    causal_bounded_rate_baseline_shift,
    compute_macro_drift_ratio,
)


def test_bounded_rate_shift_strict_causality() -> None:
    """Perturbing future steps t >= t0 must never alter earlier outputs [:t0]."""
    rng = np.random.default_rng(42)
    d = rng.uniform(0.1, 1.0, size=(300, 6)).astype(np.float64)
    init_mu = d[:60].mean(axis=0)
    r_max = np.full(6, 0.002, dtype=np.float64)

    out_a = causal_bounded_rate_baseline_shift(d, init_mu, r_max, beta=0.999)
    d_pert = d.copy()
    d_pert[150:] += 25.0
    out_b = causal_bounded_rate_baseline_shift(d_pert, init_mu, r_max, beta=0.999)
    assert np.array_equal(out_a[:150], out_b[:150])


def test_bounded_rate_absorbs_plateau_but_preserves_super_rate_ramp() -> None:
    """A bounded-rate tracker decays a step plateau yet stays elevated on a ramp > r_max."""
    n = 1500
    init_mu = np.zeros(2, dtype=np.float64)
    r_max = np.full(2, 0.002, dtype=np.float64)

    # Channel 0: flat plateau step (level = 1.0 after t=100)
    # Channel 1: sustained ramp at 0.006/step (3x above r_max)
    d = np.zeros((n, 2), dtype=np.float64)
    d[100:, 0] = 1.0
    d[100:, 1] = 0.006 * np.arange(1, n - 99)

    out = causal_bounded_rate_baseline_shift(d, init_mu, r_max, beta=0.995)
    assert out[110, 0] > 0.90
    assert out[-1, 0] < 0.05  # benign plateau absorbed
    assert out[-1, 1] > 4.0   # super-rate ramp remains huge and growing
    assert out[-1, 1] > out[500, 1]


def test_macro_drift_ratio_gates_drifting_streams_cleanly() -> None:
    """DR_macro stays low on stationary slow-cycle plants and disables BTSPStaticDualMemory on drift."""
    rng = np.random.default_rng(7)
    n_fit, n_blk, w_len, k_ch = 400, 820, 320, 4

    def _to_windows(series: np.ndarray, stride: int) -> np.ndarray:
        idx = np.arange(0, len(series) - w_len + 1, stride)
        return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)

    # Stationary slow-cycle regulated plant stream (high ICC_slow, low macro quarter-to-quarter drift)
    t_tot = n_fit * 16 + 4 * n_blk + 2 * w_len
    t_ax = np.arange(t_tot, dtype=np.float64)
    s_stat = np.zeros((t_tot, k_ch), dtype=np.float64)
    for j in range(k_ch):
        phase = 0.6 * j
        s_stat[:, j] = 0.9 * np.sin(2.0 * np.pi * t_ax / 520.0 + phase) + 0.08 * rng.normal(size=t_tot)
    tr_stat = _to_windows(s_stat[: n_fit * 16 + w_len], 16)[:n_fit]
    sel_stat = _to_windows(s_stat[n_fit * 16 : n_fit * 16 + n_blk + w_len], 1)[:n_blk]
    q_stat = _to_windows(s_stat[n_fit * 16 + n_blk : n_fit * 16 + 2 * n_blk + w_len], 1)[:n_blk]

    # Non-stationary drifting stream (ramp regime shift across X_fit -> high DR_macro)
    s_drift = s_stat.copy()
    step_offset = np.linspace(0.0, 4.0, t_tot)[:, None]
    s_drift += step_offset * np.array([[1.0, 1.0, -1.0, 0.5]])
    tr_dr = _to_windows(s_drift[: n_fit * 16 + w_len], 16)[:n_fit]
    sel_dr = _to_windows(s_drift[n_fit * 16 : n_fit * 16 + n_blk + w_len], 1)[:n_blk]
    q_dr = _to_windows(s_drift[n_fit * 16 + n_blk : n_fit * 16 + 2 * n_blk + w_len], 1)[:n_blk]

    dr_stat = compute_macro_drift_ratio(tr_stat, np.ones(k_ch, dtype=np.float32), context_len=256)
    dr_drift = compute_macro_drift_ratio(tr_dr, np.ones(k_ch, dtype=np.float32), context_len=256)
    assert dr_stat < 0.15
    assert dr_drift > 0.40

    m_stat = BTSPStaticDualMemory(context_len=256, max_macro_drift=0.15).fit(
        tr_stat, sel_stat, q_stat, tr_step=16, min_blk_len=n_blk
    )
    m_drift = BTSPStaticDualMemory(context_len=256, max_macro_drift=0.15).fit(
        tr_dr, sel_dr, q_dr, tr_step=16, min_blk_len=n_blk
    )
    assert m_stat.eligible_ is True
    assert m_drift.eligible_ is False and m_drift.w_dual_ == 0.0


def test_two_tier_panel_prevents_tier1_threshold_hijacking() -> None:
    """Scaling slow inputs by 10x must leave Tier-1 threshold/alarms invariant and preserve Tier-2 ratio."""
    rng = np.random.default_rng(123)
    sel_f = rng.normal(0.0, 0.3, size=(120, 3, 16)).astype(np.float32)
    q_f = rng.normal(0.0, 0.3, size=(120, 3, 16)).astype(np.float32)
    cal_f = rng.normal(0.0, 0.3, size=(150, 3, 16)).astype(np.float32)
    te_f = rng.normal(0.0, 0.3, size=(120, 3, 16)).astype(np.float32)

    sel_s = rng.normal(0.0, 0.4, size=(120, 2, 4)).astype(np.float32)
    q_s = rng.normal(0.0, 0.4, size=(120, 2, 4)).astype(np.float32)
    cal_s = (rng.normal(0.0, 0.4, size=(150, 2, 4)) + 3.0).astype(np.float32)
    te_s = (rng.normal(0.0, 0.4, size=(120, 2, 4)) + 4.0).astype(np.float32)

    p1 = TwoTierRelTransPanel(slow_mode="bounded_rate").fit(sel_f, q_f, sel_s, q_s, tier2_armed=True)
    c1_f, c1_s = p1.score_tiers(cal_f, cal_s)
    t1_f, t1_s = p1.score_tiers(te_f, te_s)
    tau_f1, tau_s1 = p1.calibrate_from_points(c1_f, c1_s, rate=0.005)
    out1 = p1.combine_calibrated_streams(t1_f, t1_s)

    # Scale slow block inputs arbitrarily by 10x: Tier-1 threshold & alarms must be untouched
    p2 = TwoTierRelTransPanel(slow_mode="bounded_rate").fit(sel_f, q_f, 10.0 * sel_s, 10.0 * q_s, tier2_armed=True)
    c2_f, c2_s = p2.score_tiers(cal_f, 10.0 * cal_s)
    t2_f, t2_s = p2.score_tiers(te_f, 10.0 * te_s)
    tau_f2, tau_s2 = p2.calibrate_from_points(c2_f, c2_s, rate=0.005)
    out2 = p2.combine_calibrated_streams(t2_f, t2_s)

    assert tau_s1 is not None and tau_s2 is not None
    assert np.isclose(tau_f1, tau_f2, rtol=1e-6)
    assert np.array_equal(out1["t1_alarm"], out2["t1_alarm"])
    assert np.allclose(out1["t2_norm"], out2["t2_norm"], rtol=1e-3, atol=1e-3)
