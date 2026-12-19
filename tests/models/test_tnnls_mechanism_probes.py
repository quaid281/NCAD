"""Unit tests for IEEE TNNLS reviewer mechanism probes (Issues 1, 2, 4 & Priorities 2-5)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models before scripts.* to avoid circular imports.
from src.models.ca_neural_btsp import _ca_btsp_rollout_numba
from src.models.neural_btsp import _btsp_rollout_numba

from scripts.run_tnnls_mechanism_probes import (
    _aba_metrics,
    _analytic_counterexample,
    _build_aba_episode,
    _cancellation_stats,
    _eval_gate,
    _run_spike_corruption_probe,
    _v1_probe_rollout_numba,
    _v2_probe_rollout_numba,
    run_part3_ramp_saturation,
)


def test_probe_rollouts_match_production_numba_exact() -> None:
    """Verify probe Numba rollouts match production V1/V2 kernels bit-for-bit."""
    rng = np.random.default_rng(42)
    n_steps, k_ch, d_ca3, w_max = 80, 5, 8, 2.5
    ye = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    yb = rng.normal(0.0, 0.4, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.3, size=(n_steps, k_ch, d_ca3))
    lam_d = np.full(k_ch, 0.90)
    lam_p, rho = 0.92, 0.002
    lam_e = np.full(d_ca3, 0.80)

    de1, vd1, dp1, mw1, mg1 = _btsp_rollout_numba(
        ye, yb, phi, lam_d, lam_p, lam_e, 0.12, 0.45, rho, w_max, True
    )
    de1_p, vd1_p, dp1_p, mix1_p, dy1_p, mw1_p, mg1_p, _ = _v1_probe_rollout_numba(
        ye, yb, phi, lam_d, lam_p, lam_e, 0.12, 0.45, rho, w_max, True, 4.0, 0, 0.5
    )
    np.testing.assert_allclose(de1_p, de1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vd1_p, vd1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp1_p, dp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose((ye - yb), dp1_p + dy1_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mw1_p, mw1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mg1_p, mg1, rtol=1e-12, atol=1e-12)
    # Exact somatic mix reconstruction
    d_st = ye - yb
    np.testing.assert_allclose(
        de1_p, (1.0 - mix1_p[:, None]) * d_st + mix1_p[:, None] * dp1_p, rtol=1e-12, atol=1e-12
    )

    eta_v = np.linspace(0.05, 0.25, k_ch)
    theta_v = np.linspace(0.20, 0.60, k_ch)
    de2, vd2, dp2, mw2, mg2 = _ca_btsp_rollout_numba(
        ye, yb, phi, lam_d, lam_p, lam_e, eta_v, theta_v, rho, w_max, True
    )
    de2_p, vd2_p, dp2_p, mix2_p, mw2_p, mg2_p = _v2_probe_rollout_numba(
        ye, yb, phi, lam_d, lam_p, lam_e, eta_v, theta_v, rho, w_max, True, 4.0, 0, np.full(k_ch, 0.5)
    )
    np.testing.assert_allclose(de2_p, de2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vd2_p, vd2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp2_p, dp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mw2_p, mw2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mg2_p, mg2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(de2_p, (1.0 - mix2_p) * d_st + mix2_p * dp2_p, rtol=1e-12, atol=1e-12)


def test_analytic_counterexample_and_cancellation_audit() -> None:
    """Verify exact d_st=+2, d_pl=-2 cancellation vs. energy-mix & hard-argmin preservation."""
    ce = _analytic_counterexample()
    sc = ce["scalar_exact"]
    np.testing.assert_allclose(sc["gamma"], 0.5, atol=1e-12)
    np.testing.assert_allclose(sc["d_eff"], 0.0, atol=1e-12)
    np.testing.assert_allclose(sc["signed_rel_energy_attenuation"], 1.0, atol=1e-12)
    np.testing.assert_allclose(sc["energy_mix_score"], 2.0, atol=1e-12)
    np.testing.assert_allclose(sc["energy_mix_rel_attenuation"], 0.0, atol=1e-12)
    np.testing.assert_allclose(sc["hard_argmin_norm"], 2.0, atol=1e-12)
    np.testing.assert_allclose(sc["hard_argmin_rel_attenuation"], 0.0, atol=1e-12)

    # Verify cancellation statistics on synthetic 4-step matrix (2 aligned, 2 opposite-sign)
    d_st = np.array([[2.0, 1.0], [1.0, 1.0], [2.0, -2.0], [3.0, -3.0]])
    d_pl = np.array([[2.0, 1.0], [0.5, 0.5], [-2.0, 2.0], [-3.0, 3.0]])
    n_st = np.sum(d_st * d_st, axis=1, keepdims=True)
    n_pl = np.sum(d_pl * d_pl, axis=1, keepdims=True)
    g = 1.0 / (1.0 + np.exp(-np.clip(6.0 * (n_st - n_pl), -40.0, 40.0)))
    d_eff = (1.0 - g) * d_st + g * d_pl
    st_aligned = _cancellation_stats(d_st, d_pl, d_eff, np.array([True, True, False, False]))
    st_opp = _cancellation_stats(d_st, d_pl, d_eff, np.array([False, False, True, True]))
    assert st_aligned["cancel_elem_rate"] == 0.0
    assert st_aligned["vec_atten_max"] == 0.0
    np.testing.assert_allclose(st_opp["cancel_elem_rate"], 1.0, atol=1e-12)
    np.testing.assert_allclose(st_opp["vec_atten_max"], 1.0, atol=1e-12)


def test_extended_ramp_saturation_and_threshold_gap() -> None:
    """Verify Issue 1: pre-sat tracking, bounded saturation, asymptotic slope->mu_dot, and alarm gap."""
    res = run_part3_ramp_saturation()
    assert res["horizon"] == 6000
    np.testing.assert_allclose(res["dy_cap"], 3.75, atol=1e-12)
    for rs in res["rate_summaries"]:
        # Strict Milstein bound
        assert rs["max_abs_w"] < 2.5
        assert rs["dy_end"] < rs["dy_cap_theoretical"]
        # Pre-saturation strong absorption, post-saturation exact slope recovery -> 1.0 * mu_dot
        assert rs["pre_slope_ratio_to_mudot"] < 0.25
        assert rs["post_inst_slope_ratio_to_mudot"] > 0.97
        assert rs["dy_end_frac_cap"] > 0.98

    # Verify threshold-vs-alarm crossing gap diverges in opposite directions for low vs. high sigma_nom
    cross = {(r["mu_dot"], r["sigma_nom"]): r for r in res["threshold_vs_alarm_crossings"]}
    low_sig = cross[(0.0025, 0.02)]
    high_sig = cross[(0.0025, 0.40)]
    assert low_sig["gap_clean_alarm_minus_plat"] is not None
    assert high_sig["gap_clean_alarm_minus_plat"] is not None
    assert low_sig["gap_clean_alarm_minus_plat"] < 0  # Low-noise whitened alarm fires before theta_plat
    assert high_sig["gap_clean_alarm_minus_plat"] > 0  # High-noise whitened alarm fires after theta_plat


def test_soft_gate_leakage_vs_hard_zero_deadzone() -> None:
    """Verify Issue 4: soft sigmoid leaks on sub-threshold spikes while hard deadzone gives zero drift."""
    theta = 0.55
    g0_soft = _eval_gate(0.0, theta, 4.0, 0, 0.5)
    g0_hard = _eval_gate(0.0, theta, 4.0, 1, 0.5)
    assert g0_soft > 0.09
    assert g0_hard == 0.0
    assert _eval_gate(theta, theta, 4.0, 1, 0.5) == 0.0
    assert _eval_gate(theta + 0.5, theta, 4.0, 1, 0.5) > 0.9

    probe = _run_spike_corruption_probe()
    sp = probe["isolated_spikes_only"]
    assert sp["soft_sigmoid"]["max_vd_rms"] < theta
    assert sp["soft_sigmoid"]["max_abs_w"] > 1e-3  # Soft leakage causes nonzero weight drift
    assert sp["hard_deadzone"]["max_abs_w"] == 0.0  # Exact zero deadzone prevents sub-threshold drift
    assert sp["shifted_sigmoid"]["max_abs_w"] < sp["soft_sigmoid"]["max_abs_w"]
    # Both still adapt strongly on sustained benign shift
    sh = probe["spikes_then_sustained_shift"]
    assert sh["hard_deadzone"]["late_shift_reduction_pct"] > 50.0
    assert sh["soft_sigmoid"]["late_shift_reduction_pct"] > 50.0


def test_aba_episode_structure_and_metrics() -> None:
    """Verify deterministic K=8 A->B->A->Fault builder and metric boundaries."""
    ep1 = _build_aba_episode(0)
    ep2 = _build_aba_episode(0)
    assert ep1["te"].shape == (4000, 1, 8)
    assert ep1["tr"].shape == (2400, 1, 8)
    np.testing.assert_array_equal(ep1["te"], ep2["te"])
    assert np.all(np.isfinite(ep1["te"]))

    # Synthetic perfect-score signal: zero on A, spikes at B onset then settles, zero on Return A, alarms on faults
    sc = np.zeros(4000, dtype=np.float64)
    sc[800:830] = 2.0
    sc[3105:3350] = 3.0
    sc[3552:3750] = 5.0
    met = _aba_metrics(sc, tau=1.0)
    assert met["regime_a0_fpr"] == 0.0
    assert met["regime_b_adapt_settled20"] == 30.0
    assert met["return_a_burst100_fpr"] == 0.0
    assert met["fault_event_recall"] == 1.0
    np.testing.assert_allclose(met["fault_mod_delay"], 5.0)
    np.testing.assert_allclose(met["fault_sharp_delay"], 2.0)


def test_mechanism_script_loc_hygiene() -> None:
    """Enforce [INV-800LOC] ceiling on scripts/run_tnnls_mechanism_probes.py."""
    script_path = ROOT / "scripts" / "run_tnnls_mechanism_probes.py"
    n_lines = len(script_path.read_text(encoding="utf-8").splitlines())
    assert n_lines <= 800, f"Script exceeded 800 LOC ceiling: {n_lines}"
