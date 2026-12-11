"""Unit tests for the 128-dial Relational-Transition & Selective-SSM scoring panels."""
from __future__ import annotations

import numpy as np

from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    SelectiveSSMRelDialPanel,
    causal_clamped_baseline_shift,
    scale_normalized_saliency_rms,
    selective_ssm_baseline_shift,
)


def _scalar_clamped_loop(d: np.ndarray, init_mean: np.ndarray, clamp_tau: np.ndarray, beta: float) -> np.ndarray:
    d64 = np.asarray(d, dtype=np.float64)
    tau = np.asarray(clamp_tau, dtype=np.float64)
    base = np.minimum(np.asarray(init_mean, dtype=np.float64).copy(), tau)
    ref = base.copy()
    out = np.empty_like(d64, dtype=np.float64)
    for t in range(len(d64)):
        x_t = d64[t]
        out[t] = np.maximum(0.0, x_t - (base - ref))
        base = beta * base + (1.0 - beta) * np.minimum(x_t, tau)
    return out.astype(np.float32)


def _scalar_ssm_loop(
    d: np.ndarray, init_mu: np.ndarray, gate_thr: np.ndarray, betas: tuple[float, ...], gamma: float
) -> np.ndarray:
    d64 = np.asarray(d, dtype=np.float64)
    mu0 = np.asarray(init_mu, dtype=np.float64)
    thr = np.asarray(gate_thr, dtype=np.float64)
    h_states = np.repeat(mu0[None, :], len(betas), axis=0)
    one_m = np.array([1.0 - float(b) for b in betas], dtype=np.float64)[:, None]
    out = np.empty_like(d64, dtype=np.float64)
    for t in range(len(d64)):
        x_t = d64[t]
        out[t] = np.maximum(0.0, x_t - (h_states.mean(axis=0) - mu0))
        excess = np.maximum(0.0, x_t - thr)
        decay_gate = np.exp(np.clip(-gamma * (excess ** 2), -50.0, 0.0))
        delta = one_m * decay_gate[None, :]
        h_states = (1.0 - delta) * h_states + delta * x_t[None, :]
    return out.astype(np.float32)


def test_lfilter_exact_parity_with_scalar_recurrence() -> None:
    rng = np.random.default_rng(42)
    d = np.abs(rng.normal(0.6, 0.5, size=(512, 128)))
    init_mu = rng.uniform(0.2, 0.9, size=(128,))
    tau = rng.uniform(0.5, 1.8, size=(128,))
    ref = _scalar_clamped_loop(d, init_mu, tau, beta=0.985)
    fast = causal_clamped_baseline_shift(d, init_mu, tau, beta=0.985)
    assert np.allclose(fast, ref, atol=1e-6)


def test_selective_ssm_chunked_scan_parity_with_scalar_recurrence() -> None:
    rng = np.random.default_rng(43)
    d = np.abs(rng.normal(0.5, 0.4, size=(5000, 32)))
    init_mu = rng.uniform(0.2, 0.7, size=(32,))
    thr = rng.uniform(0.7, 1.4, size=(32,))
    ref = _scalar_ssm_loop(d, init_mu, thr, betas=(0.992, 0.999), gamma=2.0)
    fast = selective_ssm_baseline_shift(d, init_mu, thr, betas=(0.992, 0.999), gamma=2.0)
    assert np.allclose(fast, ref, atol=1e-5)


def test_strict_causality_no_future_leakage() -> None:
    rng = np.random.default_rng(7)
    sel_ew = rng.normal(0.0, 0.8, size=(120, 3, 32)).astype(np.float32)
    q_ew = rng.normal(0.0, 0.8, size=(150, 3, 32)).astype(np.float32)
    te_base = rng.normal(0.0, 0.8, size=(100, 3, 32)).astype(np.float32)
    te_pert = te_base.copy()
    te_pert[55:, :, :2] += 25.0

    for panel in (
        RelationalTransitionDialPanel().fit(sel_ew, q_ew),
        SelectiveSSMRelDialPanel(peer_weight=0.5).fit(sel_ew, q_ew),
        SelectiveSSMRelDialPanel(peer_weight=0.0).fit(sel_ew, q_ew),
    ):
        s_a = panel.score_windows(te_base)
        s_b = panel.score_windows(te_pert)
        assert np.allclose(s_a[:55], s_b[:55], atol=1e-7), "Future perturbation leaked into earlier scores"
        assert float(np.max(s_b[55:])) > float(np.max(s_a[55:])) + 1.0


def test_clamp_and_selective_ssm_freeze_against_large_spikes() -> None:
    d = np.full((60, 128), 0.5, dtype=np.float64)
    d[20:40, :10] = 50.0
    init_mu = np.full(128, 0.5)
    tau = np.full(128, 1.0)

    adj_clamped = causal_clamped_baseline_shift(d, init_mu, tau, beta=0.985)
    adj_ssm = selective_ssm_baseline_shift(d, init_mu, tau, betas=(0.95, 0.99), gamma=2.0)

    assert np.all(adj_clamped[45:, :10] >= 0.35), "Clamped baseline over-adapted during +50 spike"
    assert np.allclose(adj_ssm[45:, :10], 0.5, atol=1e-3), "Selective SSM failed to freeze during +50 spike"


def test_scale_normalized_saliency_degree1_homogeneity() -> None:
    rng = np.random.default_rng(19)
    e = rng.normal(0.0, 1.2, size=(64, 128)).astype(np.float64)
    s1 = scale_normalized_saliency_rms(e, tau_s=0.5, alpha=0.5)
    for c in (0.1, 3.7, 42.0):
        sc = scale_normalized_saliency_rms(c * e, tau_s=0.5, alpha=0.5)
        assert np.allclose(sc, c * s1, rtol=1e-5, atol=1e-5)


def test_peer_attention_suppresses_coupled_shift_and_preserves_peer_break() -> None:
    rng = np.random.default_rng(31)
    # Two horizons/coordinates strongly co-move during nominal operation
    sel_ew = rng.normal(0.0, 0.2, size=(300, 3, 32)).astype(np.float32)
    q_ew = rng.normal(0.0, 0.2, size=(300, 3, 32)).astype(np.float32)
    shared_a = rng.uniform(0.0, 2.0, size=(300, 1)).astype(np.float32)
    shared_b = rng.uniform(0.0, 2.0, size=(300, 1)).astype(np.float32)
    for ew, sh in ((sel_ew, shared_a), (q_ew, shared_b)):
        ew[:, :, 0] += sh
        ew[:, :, 1] += sh

    panel = RelationalTransitionDialPanel(use_transition=False).fit(sel_ew, q_ew)
    # Test: first half coupled jump (both 0 & 1 move together); second half peer-breaking (only 0 moves)
    te = np.zeros((40, 3, 32), dtype=np.float32)
    te[:20, :, 0] = 3.0
    te[:20, :, 1] = 3.0
    te[20:, :, 0] = 3.0
    scores = panel.score_windows(te)
    assert float(scores[25]) > float(scores[5]) + 1.5


def test_disjoint_fit_independent_of_calibration_block() -> None:
    rng = np.random.default_rng(99)
    sel_ew = rng.normal(0.0, 0.8, size=(120, 3, 32)).astype(np.float32)
    q_ew = rng.normal(0.0, 0.8, size=(120, 3, 32)).astype(np.float32)
    te_ew = rng.normal(0.0, 0.8, size=(80, 3, 32)).astype(np.float32)

    p1 = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    p2 = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    assert np.array_equal(p1.w_peer_, p2.w_peer_)
    assert np.array_equal(p1.tau_peer_, p2.tau_peer_)
    assert np.array_equal(p1.score_windows(te_ew), p2.score_windows(te_ew))


def test_ablation_flags_behavior() -> None:
    rng = np.random.default_rng(15)
    sel_ew = rng.normal(0.0, 0.9, size=(100, 3, 32)).astype(np.float32)
    q_ew = rng.normal(0.0, 1.5, size=(100, 3, 32)).astype(np.float32)
    te_ew = rng.normal(0.0, 0.9, size=(60, 3, 32)).astype(np.float32)

    p_no_damp = RelationalTransitionDialPanel(use_drift_damp=False).fit(sel_ew, q_ew)
    assert np.allclose(p_no_damp.r_drift_, 1.0)
    p_no_peer = RelationalTransitionDialPanel(use_peer=False).fit(sel_ew, q_ew)
    assert np.allclose(p_no_peer.w_peer_, 0.0)
    p_no_trans = RelationalTransitionDialPanel(use_transition=False).fit(sel_ew, q_ew)
    for p in (p_no_damp, p_no_peer, p_no_trans):
        s = p.score_windows(te_ew)
        assert s.shape == (60,) and np.all(np.isfinite(s))


def test_constant_zero_variance_dial_safety() -> None:
    rng = np.random.default_rng(11)
    sel_ew = rng.normal(0.0, 1.0, size=(80, 3, 32)).astype(np.float32)
    q_ew = rng.normal(0.0, 1.0, size=(90, 3, 32)).astype(np.float32)
    te_ew = rng.normal(0.0, 1.0, size=(70, 3, 32)).astype(np.float32)
    for arr in (sel_ew, q_ew, te_ew):
        arr[:, :, 0] = 0.0
        arr[:, :, 5] = 0.25

    for panel in (
        RelationalTransitionDialPanel().fit(sel_ew, q_ew),
        SelectiveSSMRelDialPanel(peer_weight=0.5).fit(sel_ew, q_ew),
    ):
        scores = panel.score_windows(te_ew)
        assert scores.shape == (70,)
        assert np.all(np.isfinite(scores))
