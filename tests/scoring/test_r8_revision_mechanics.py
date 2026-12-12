"""Mathematical verification tests for R8 relational-transition theory and MSPC controls."""

from __future__ import annotations

import math

import numpy as np

from scripts.tnnls_revision.r8_revision.mspc_and_calib import (
    calibration_length_sweep,
    calibration_reliability_metrics,
    fit_eval_mspc_controls,
    whitened_magnitude_correlation_stats,
)
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    causal_clamped_baseline_shift,
    fit_cross_dial_attention,
)


def test_radial_shock_magnitude_coupling_survives_zca_whitening() -> None:
    """Verify multiplicative radial shocks yield zero linear corr yet positive magnitude corr."""
    rng = np.random.default_rng(42)
    n_t, n_ch = 4000, 32
    u = rng.standard_normal((n_t, n_ch))
    # Independent heavy-tailed common radial volatility factor R_t
    r_shock = 0.5 + rng.exponential(scale=1.0, size=(n_t, 1))
    e = r_shock * u
    e3 = e[:, None, :]

    corr_stats = whitened_magnitude_correlation_stats(e3)
    # Off-diagonal signed correlation is near zero, while magnitude correlation is strongly positive
    assert corr_stats["signed_abs_corr_mean"] < 0.03
    assert corr_stats["mag_corr_mean"] > 0.10
    assert corr_stats["mag_pos_frac"] > 0.95

    # Peer attention suppresses common-mode shock variance while keeping sparse fault separability
    d = np.abs(e)
    w = fit_cross_dial_attention(d)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    res_peer = d - d @ w.T
    assert float(np.var(res_peer[:, 0])) < 0.70 * float(np.var(d[:, 0]))

    # Sparse fault delta on monitor 0 with delta_0 > sum_k W_{0k} delta_k improves SNR
    delta = np.zeros(n_ch)
    delta[0] = 3.0
    snr_raw = delta[0] / float(np.std(d[:, 0]))
    snr_peer = (delta[0] - float(w[0] @ delta)) / float(np.std(res_peer[:, 0]))
    assert snr_peer > 1.15 * snr_raw


def test_clamped_baseline_exact_non_absorption_bound() -> None:
    """Verify exact analytical trajectory and non-absorption for super-guard sustained faults."""
    n_t, d_dim = 400, 4
    beta = 0.985
    b0 = np.array([1.0, 1.0, 1.0, 1.0])
    tau = np.array([1.8, 1.8, 1.8, 1.8])
    delta_cap = tau[0] - b0[0]  # 0.8

    # Monitor 0: sub-guard step (+0.5 < 0.8); Monitor 1: super-guard step (+2.5 > 0.8)
    d = np.tile(b0, (n_t, 1))
    d[:, 0] += 0.5
    d[:, 1] += 2.5

    out = causal_clamped_baseline_shift(d, b0, tau, beta=beta)
    t_grid = np.arange(n_t, dtype=np.float64)
    expected_0 = b0[0] + 0.5 - 0.5 * (1.0 - beta ** t_grid)
    expected_1 = b0[1] + 2.5 - delta_cap * (1.0 - beta ** t_grid)

    assert np.allclose(out[:, 0], expected_0, atol=1e-6)
    assert np.allclose(out[:, 1], expected_1, atol=1e-6)
    # Super-guard sustained fault remains strictly above baseline by at least Delta - Delta_cap
    assert float(out[-1, 1] - b0[1]) >= 2.5 - delta_cap - 1e-6
    # Sub-guard excess above baseline decays with time constant -1 / ln(beta)
    assert float(out[-1, 0] - b0[0]) < 0.01


def test_mspc_controls_causality_and_calib_reliability() -> None:
    """Verify strict causality of MSPC controls and finite calibration reliability metrics."""
    rng = np.random.default_rng(7)
    n_sel, n_q, n_va, n_te, m_h, d_dim = 300, 300, 900, 600, 3, 32
    sel_ew = rng.standard_normal((n_sel, m_h, d_dim)).astype(np.float32)
    q_ew = rng.standard_normal((n_q, m_h, d_dim)).astype(np.float32)
    va_ew = rng.standard_normal((n_va, m_h, d_dim)).astype(np.float32)
    te_ew = rng.standard_normal((n_te, m_h, d_dim)).astype(np.float32)
    n_cal_w = n_va // 2

    res1 = fit_eval_mspc_controls(sel_ew, q_ew, va_ew, te_ew, n_cal_w)
    te_ew_mod = te_ew.copy()
    te_ew_mod[200:] += 5.0
    res2 = fit_eval_mspc_controls(sel_ew, q_ew, va_ew, te_ew_mod, n_cal_w)

    for k in res1:
        v1, t1 = res1[k]
        v2, t2 = res2[k]
        assert v1.shape == (n_va,) and t1.shape == (n_te,)
        assert np.all(np.isfinite(v1)) and np.all(np.isfinite(t1))
        assert np.allclose(v1, v2, atol=1e-6)
        assert np.allclose(t1[:200], t2[:200], atol=1e-6)

    # Verify panel + reliability helpers
    panel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    p_va = np.concatenate([panel.score_windows(va_ew[:n_cal_w]), panel.score_windows(va_ew[n_cal_w:])])
    p_te = panel.score_windows(te_ew_mod)
    y_tl = np.zeros(n_te, dtype=int)
    y_tl[200:260] = 1
    rel_rows = calibration_reliability_metrics(
        {"stream": "synth"}, "RelTrans", p_va[:n_cal_w], p_va[n_cal_w + 64 :], p_te, y_tl, [(200, 260)], 42, n_boot=50
    )
    assert len(rel_rows) == 4
    assert all(math.isfinite(r["hw95_rel"]) and math.isfinite(r["event_recall"]) for r in rel_rows)

    sweep_rows = calibration_length_sweep(
        {"stream": "synth"}, "RelTrans", rng.standard_normal(1200), seed=42, lengths=(250, 500), n_trials=10, n_boot=40
    )
    assert len(sweep_rows) == 2
    assert sweep_rows[1]["stat_hw95_med"] <= sweep_rows[0]["stat_hw95_med"] + 0.15


def test_pca_linpred_gpu_matches_cpu_reference() -> None:
    """Verify F.conv1d PCA-LinPred-LN matches train_model CPU reference to <1e-4."""
    import torch
    from scripts.run_multiseed_heldout_benchmark import train_model
    from scripts.tnnls_revision.r8_revision.run_prospective_external_baselines import fit_eval_pca_linpred_gpu
    from src.data.data_loader import DataLoader

    rng = np.random.default_rng(11)
    tr = rng.standard_normal((1500, 4)).astype(np.float32)
    va = rng.standard_normal((500, 4)).astype(np.float32)
    te = rng.standard_normal((500, 4)).astype(np.float32)
    tr_w = DataLoader.create_windows(tr, 320, step=1, copy=False)
    va_w = DataLoader.create_windows(va, 320, step=1, copy=False)
    te_w = DataLoader.create_windows(te, 320, step=1, copy=False)

    ref_fn = train_model("PCA-LinPred-LN", tr_w, 4, torch.device("cpu"), 1)
    ref_va = ref_fn(va_w)
    ref_te = ref_fn(te_w)
    gpu_va, gpu_te = fit_eval_pca_linpred_gpu(tr_w, va_w, te_w, torch.device("cpu"))
    assert np.allclose(gpu_va, ref_va, atol=1e-4, rtol=1e-4)
    assert np.allclose(gpu_te, ref_te, atol=1e-4, rtol=1e-4)


def test_ncad_encode_no_traj_matches_forward() -> None:
    """Verify _ncad_encode_no_traj matches HybridTCNEncoder.forward to <1e-5."""
    import torch
    from src.config import CSMConfig
    from src.engine.builder import build_encoder
    from scripts.tnnls_revision.r8_revision.run_prospective_external_baselines import _ncad_encode_no_traj

    torch.manual_seed(42)
    cfg = CSMConfig(model_type="ncad", context_size=256, suspect_size=64, latent_dim=32)
    model = build_encoder(cfg, input_dim=4, device=torch.device("cpu"))
    model.eval()
    x = torch.randn(8, 320, 4)
    with torch.inference_mode():
        ref = model(x)
        fast = _ncad_encode_no_traj(model, x, use_bf16_blocks=False)
    assert torch.allclose(ref, fast, atol=1e-5)
