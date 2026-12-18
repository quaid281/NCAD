"""CPU unit tests for ANOVA slow gate, BTSPMonoDictMemory, and BTSPStaticDualMemory."""

from __future__ import annotations

import numpy as np

from src.scoring import BTSPMonoDictMemory, BTSPStaticDualMemory, compute_anova_slow_gate


def _make_coupled_slow_windows(
    n_win: int,
    modes: np.ndarray,
    context_len: int = 32,
    horizon: int = 8,
    noise: float = 0.04,
    seed: int = 0,
) -> np.ndarray:
    """Create coupled slow-level windows [N, W, K] across discrete regime weights."""
    rng = np.random.default_rng(seed)
    basis = np.array(
        [
            [1.0, 0.5, -0.5, 0.0],
            [0.0, 1.0, 0.5, -0.5],
            [-0.5, 0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )  # (3 modes, 4 channels)
    lvl = modes @ basis
    return (lvl[:, None, :] + rng.normal(0.0, noise, size=(n_win, context_len + horizon, 4))).astype(
        np.float32
    )


def test_anova_slow_gate_separates_slow_from_fast_oscillation() -> None:
    """ANOVA slow gate stays ~1.0 on slow drifts and 0.0 on fast oscillatory channels."""
    rng = np.random.default_rng(7)
    n_tr, w_len = 120, 40
    # Channel 0: slow AR drift; Channel 1: high-frequency intra-window oscillation with ~0 window mean.
    t_ax = np.linspace(0.0, 8.0 * np.pi, w_len)[None, :]
    x_tr = np.zeros((n_tr, w_len, 2), dtype=np.float32)
    lvl = 0.0
    for i in range(n_tr):
        lvl = 0.96 * lvl + float(rng.normal(0.0, 0.12))
        x_tr[i, :, 0] = lvl + rng.normal(0.0, 0.02, size=w_len)
        x_tr[i, :, 1] = 2.0 * np.sin(t_ax[0] + float(rng.uniform(0, 2 * np.pi)))

    x_sel = x_tr.copy()
    x_q = x_tr.copy()
    g_slow, icc_c = compute_anova_slow_gate(x_tr, x_sel, x_q, context_len=32)
    assert icc_c[0] > 0.70 and g_slow[0] > 0.85
    assert icc_c[1] < 0.10 and g_slow[1] == 0.0


def test_monodict_and_static_dual_strict_causality() -> None:
    """Mutating future windows t >= 50 must leave outputs at t < 50 identically unchanged."""
    rng = np.random.default_rng(11)
    m_tr = rng.uniform(-1.0, 1.0, size=(120, 3))
    m_sel = rng.uniform(-1.0, 1.0, size=(100, 3))
    m_q = rng.uniform(-1.0, 1.0, size=(100, 3))
    w_tr = _make_coupled_slow_windows(120, m_tr, seed=1)
    w_sel = _make_coupled_slow_windows(100, m_sel, seed=2)
    w_q = _make_coupled_slow_windows(100, m_q, seed=3)

    md = BTSPMonoDictMemory(context_len=32, n_atoms=32, k_sparse=3, n_iter=15).fit(w_tr, w_sel, w_q)
    sd = BTSPStaticDualMemory(context_len=32, lags=(8, 16)).fit(w_tr, w_sel, w_q, tr_step=2)

    m_te = rng.uniform(-0.8, 0.8, size=(100, 3))
    w_te = _make_coupled_slow_windows(100, m_te, seed=4)
    w_mut = w_te.copy()
    w_mut[50:] += 25.0

    ew_d0, s_d0 = md.transform_block(w_te)
    ew_d1, s_d1 = md.transform_block(w_mut)
    np.testing.assert_allclose(ew_d0[:50], ew_d1[:50], atol=1e-6)
    np.testing.assert_allclose(s_d0[:50], s_d1[:50], atol=1e-6)

    ew_s0, s_s0 = sd.transform_block(w_te, step=1)
    ew_s1, s_s1 = sd.transform_block(w_mut, step=1)
    np.testing.assert_allclose(ew_s0[:50], ew_s1[:50], atol=1e-6)
    np.testing.assert_allclose(s_s0[:50], s_s1[:50], atol=1e-6)


def test_monodict_compositional_capacity_vs_coupling_and_ramp_faults() -> None:
    """MonoDict stays calm on unseen 2-mode compositions but spikes on broken coupling and OOD ramps."""
    rng = np.random.default_rng(21)
    # Train only on single pure modes (never combined together).
    pure_idx = rng.integers(0, 3, size=180)
    m_tr = np.eye(3)[pure_idx] * rng.uniform(0.6, 1.0, size=(180, 1))
    m_sel = np.eye(3)[rng.integers(0, 3, size=120)] * 0.8
    m_q = np.eye(3)[rng.integers(0, 3, size=120)] * 0.8

    w_tr = _make_coupled_slow_windows(180, m_tr, noise=0.02, seed=22)
    w_sel = _make_coupled_slow_windows(120, m_sel, noise=0.02, seed=23)
    w_q = _make_coupled_slow_windows(120, m_q, noise=0.02, seed=24)

    md = BTSPMonoDictMemory(context_len=32, n_atoms=32, k_sparse=3, n_iter=20).fit(w_tr, w_sel, w_q)
    assert md.eligible_ and md.w_dict_ > 0.7

    # Unseen valid composition inside nominal bounds (0.5 * mode0 + 0.5 * mode1).
    m_comp = np.tile(np.array([0.5, 0.5, 0.0]), (60, 1))
    w_comp = _make_coupled_slow_windows(60, m_comp, noise=0.02, seed=25)
    _, s_comp = md.transform_block(w_comp)

    # Orthogonal fault breaking physical channel coupling (Lev_fault style).
    w_brk = w_comp.copy()
    w_brk[:, :, 0] += 2.5
    w_brk[:, :, 1] -= 2.5
    _, s_brk = md.transform_block(w_brk)

    # Out-of-cone thermal ramp scaling up along a valid direction (Temp_fault style).
    w_ramp = w_comp.copy() * 4.5
    _, s_ramp = md.transform_block(w_ramp)

    assert float(np.mean(s_brk)) > 3.0 * max(float(np.mean(s_comp)), 1e-3)
    assert float(np.mean(s_ramp)) > 3.0 * max(float(np.mean(s_comp)), 1e-3)


def test_static_dual_active_on_ar_and_zero_on_oscillatory_streams() -> None:
    """StaticDual activates cleanly on slow AR series and zeros fast oscillatory series."""
    rng = np.random.default_rng(31)
    w_len = 40

    def _ar(n_win: int, stride: int) -> np.ndarray:
        x = np.zeros((n_win, w_len, 2), dtype=np.float32)
        lvl = 0.0
        for idx in range(n_win * stride):
            lvl = 0.96 * lvl + float(rng.normal(0.0, 0.14))
            if idx % stride == 0:
                x[idx // stride] = lvl + rng.normal(0.0, 0.02, size=(w_len, 2))
        return x

    w_tr, w_sel, w_q = _ar(200, 2), _ar(240, 1), _ar(240, 1)
    sd = BTSPStaticDualMemory(context_len=32, lags=(8, 16)).fit(w_tr, w_sel, w_q, tr_step=2)
    assert sd.eligible_ and sd.w_dual_ > 0.2
    ew, s_ar = sd.transform_block(w_q, step=1)
    assert ew.shape == (len(w_q), 2, 2) and np.all(np.isfinite(s_ar))

    # Pure high-frequency oscillations with zero slow drift -> ineligible & exact zeros.
    t_ax = np.linspace(0.0, 8.0 * np.pi, w_len)[None, :, None]
    w_osc = (2.0 * np.sin(t_ax + rng.uniform(0.0, 2.0 * np.pi, size=(120, 1, 2)))).astype(np.float32)
    sd_osc = BTSPStaticDualMemory(context_len=32, lags=(8, 16)).fit(w_osc, w_osc, w_osc, tr_step=2)
    assert not sd_osc.eligible_ and sd_osc.w_dual_ == 0.0
    ew_o, s_o = sd_osc.transform_block(w_osc, step=1)
    assert np.all(ew_o == 0.0) and np.all(s_o == 0.0)
