"""Focused unit tests for Wave 2 experiments (#4 epoch sweep, #5 spectral probe, #8 adaptive thresholds)."""

from __future__ import annotations

import numpy as np
import torch

from scripts.run_btsp_adaptive_thresholds import causal_streaming_thresholds
from scripts.run_btsp_spectral_fault_probe import build_score_filter_matrix, fit_residual_spectrum
from scripts.run_quotient_epoch_sweep import latent_spectral_metrics


def test_latent_spectral_metrics_isotropic_and_rank_deficient() -> None:
    rng = np.random.default_rng(42)
    # Isotropic 8D cloud -> eff_rank close to 8, stable_rank close to 8, 0 damped axes at reg=1e-3
    z_iso = torch.from_numpy(rng.normal(scale=1.0, size=(2000, 8)))
    m_iso = latent_spectral_metrics(z_iso, reg=1e-3)
    assert 7.5 < m_iso["eff_rank_shannon"] <= 8.01
    assert 6.5 < m_iso["stable_rank"] <= 8.01
    assert m_iso["n_damped_axes"] == 0.0

    # Rank-2 subspace in 8D -> eff_rank ~ 2, 6 damped axes
    z_low = torch.zeros((1000, 8), dtype=torch.float64)
    z_low[:, :2] = torch.from_numpy(rng.normal(scale=1.0, size=(1000, 2)))
    m_low = latent_spectral_metrics(z_low, reg=1e-3)
    assert 1.9 < m_low["eff_rank_shannon"] < 2.1
    assert m_low["n_damped_axes"] == 6.0


def test_spectral_score_filters_behavior_on_zero_and_high_variance_modes() -> None:
    rng = np.random.default_rng(7)
    res = np.zeros((500, 4), dtype=np.float64)
    res[:, 1] = rng.normal(scale=0.05, size=500)  # low-variance (< delta)
    res[:, 2] = rng.normal(scale=0.5, size=500)
    res[:, 3] = rng.normal(scale=2.0, size=500)
    # channel 0 is constant (zero variance)
    _, ev, evec, delta = fit_residual_spectrum([res])
    _, g_f0 = build_score_filter_matrix(ev, evec, delta, "resolvent", 0.0)
    _, g_f1 = build_score_filter_matrix(ev, evec, delta, "resolvent", 1.0)
    _, g_inv = build_score_filter_matrix(ev, evec, delta, "inv_sqrt_delta", 0.0)
    _, g_raw = build_score_filter_matrix(ev, evec, delta, "raw", 0.0)

    # Zero-variance mode is muted at F=0, lifted to 0.5/sqrt(delta) at F=1, and 1/sqrt(delta) for InvSqrt
    assert g_f0[0] < 1e-8
    assert np.isclose(g_f1[0], 0.5 / np.sqrt(delta), rtol=1e-6)
    assert np.isclose(g_inv[0], 1.0 / np.sqrt(delta), rtol=1e-6)
    assert np.allclose(g_raw, 1.0)


def test_causal_streaming_thresholds_no_lookahead_and_sub_one_tracking() -> None:
    """Verify both StreamingQuantileCalibrator traps are fixed: strict t-1 lag and sub-1.0 threshold."""
    rng = np.random.default_rng(0)
    cal = rng.uniform(0.05, 0.25, size=500)
    base = rng.uniform(0.05, 0.25, size=200)
    spike = base.copy()
    spike[50] = 100.0  # massive spike at t=50

    thr_base, _ = causal_streaming_thresholds(cal, base, q=0.005, window_size=500, step=1, gated=False)
    thr_spike, _ = causal_streaming_thresholds(cal, spike, q=0.005, window_size=500, step=1, gated=False)

    # Trap 2 fixed: thresholds track sub-1.0 scores rather than clamping at 1.0
    assert float(np.max(thr_base)) < 0.30
    # Trap 1 fixed: threshold at t=50 (and all t<=50) MUST NOT see spike[50]!
    np.testing.assert_array_equal(thr_spike[:51], thr_base[:51])
    # And the spike at t=50 is strictly detected against theta_{49}
    assert spike[50] > thr_spike[50]
