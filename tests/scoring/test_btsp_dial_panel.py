"""Unit tests for Stage-4 BTSP dial panel mathematical invariants."""

from __future__ import annotations

import numpy as np

from src.scoring.btsp_dial_panel import BTSPDialPanel, olm_localization_brake
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def _make_nominal_pair(seed: int = 42, n_a: int = 300, n_b: int = 300, m_h: int = 3, d_dim: int = 16):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_a, m_h, d_dim)).astype(np.float32)
    b = rng.standard_normal((n_b, m_h, d_dim)).astype(np.float32)
    return a, b


def test_btsp_strict_causality() -> None:
    """All three BTSP configurations must be strictly causal and finite."""
    sel_ew, q_ew = _make_nominal_pair(seed=11)
    rng = np.random.default_rng(12)
    te_ew = rng.standard_normal((400, 3, 16)).astype(np.float32)
    te_mod = te_ew.copy()
    te_mod[200:] += 10.0

    configs = [
        {"use_olm_brake": True, "use_peer_plasticity": True, "use_anchor_memory": False},
        {"use_olm_brake": True, "use_peer_plasticity": False, "use_anchor_memory": True},
        {"use_olm_brake": True, "use_peer_plasticity": True, "use_anchor_memory": True},
    ]
    for cfg in configs:
        panel = BTSPDialPanel(**cfg).fit(sel_ew, q_ew)
        s1 = panel.score_windows(te_ew)
        s2 = panel.score_windows(te_mod)
        assert s1.shape == (400,)
        assert np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))
        assert np.allclose(s1[:200], s2[:200], atol=1e-6)


def test_btsp_reduces_to_reltrans_when_disabled() -> None:
    """Disabling all three BTSP mechanisms recovers RelationalTransitionDialPanel exactly."""
    sel_ew, q_ew = _make_nominal_pair(seed=21)
    rng = np.random.default_rng(22)
    te_ew = rng.standard_normal((350, 3, 16)).astype(np.float32)

    ref = RelationalTransitionDialPanel().fit(sel_ew, q_ew).score_windows(te_ew)
    btsp_off = (
        BTSPDialPanel(use_olm_brake=False, use_peer_plasticity=False, use_anchor_memory=False)
        .fit(sel_ew, q_ew)
        .score_windows(te_ew)
    )
    assert np.allclose(btsp_off, ref, atol=1e-5)


def test_btsp_peer_weights_self_bounded_and_row_stochastic() -> None:
    """Bidirectional peer affinities stay in [0, 1] with zero diagonal and stochastic rows."""
    sel_ew, q_ew = _make_nominal_pair(seed=31, n_a=350, n_b=350, d_dim=16)
    rng = np.random.default_rng(32)
    te_ew = rng.standard_normal((500, 3, 16)).astype(np.float32)
    # Introduce strong correlated broad regime shift so peer weights adapt across blocks
    shock = rng.standard_normal((250, 3, 1)).astype(np.float32)
    te_ew[250:, :, :8] = 1.5 * shock + 0.2 * te_ew[250:, :, :8]

    panel = BTSPDialPanel(use_olm_brake=True, use_peer_plasticity=True, use_anchor_memory=False).fit(sel_ew, q_ew)
    scores = panel.score_windows(te_ew)
    assert np.all(np.isfinite(scores))
    assert panel.last_a_peer_ is not None and panel.last_w_peer_ is not None

    a_mat = panel.last_a_peer_
    w_mat = panel.last_w_peer_
    assert float(np.min(a_mat)) >= 0.0 and float(np.max(a_mat)) <= 1.0
    assert np.allclose(np.diag(a_mat), 0.0, atol=1e-12)
    assert np.allclose(np.diag(w_mat), 0.0, atol=1e-12)

    row_sums = w_mat.sum(axis=1)
    assert np.all(np.isclose(row_sums, 0.0, atol=1e-6) | np.isclose(row_sums, 1.0, atol=1e-6))
    # Verify OLM brake drops strictly below 1 on localized high-surprise vector
    u_sparse = np.zeros(64, dtype=np.float64)
    u_sparse[0] = 6.0
    assert olm_localization_brake(u_sparse, score_val=8.0, s_ref=1.0, gamma_olm=1.5) < 0.05


def test_olm_brake_reduces_localized_fault_absorption() -> None:
    """OLM localization brake prevents baseline absorption on sustained sparse faults."""
    sel_ew, q_ew = _make_nominal_pair(seed=41, n_a=300, n_b=300, m_h=3, d_dim=16)
    rng = np.random.default_rng(42)
    te_ew = 0.4 * rng.standard_normal((500, 3, 16)).astype(np.float32)
    # Sustained localized fault on 1 latent coordinate across horizons for L=400 steps
    te_ew[100:, :, 0] += 8.0

    ref_s = RelationalTransitionDialPanel().fit(sel_ew, q_ew).score_windows(te_ew)
    olm_s = (
        BTSPDialPanel(use_olm_brake=True, use_peer_plasticity=False, use_anchor_memory=False)
        .fit(sel_ew, q_ew)
        .score_windows(te_ew)
    )
    assert float(np.mean(olm_s[300:])) > float(np.mean(ref_s[300:])) + 0.5


def test_anchor_memory_faster_returning_regime_recovery() -> None:
    """Sparse anchor memory reduces transient excess upon returning to a previously seen regime."""
    rng = np.random.default_rng(51)
    # Mode A has elevated nominal spread; Mode B drops spread; then stream returns to Mode A
    sel_ew = (1.2 * rng.standard_normal((300, 3, 16))).astype(np.float32)
    q_ew = (1.2 * rng.standard_normal((300, 3, 16))).astype(np.float32)

    te_ew = np.empty((500, 3, 16), dtype=np.float32)
    te_ew[:80] = (1.2 * rng.standard_normal((80, 3, 16))).astype(np.float32)
    te_ew[80:330] = (0.15 * rng.standard_normal((250, 3, 16))).astype(np.float32)
    te_ew[330:] = (1.2 * rng.standard_normal((170, 3, 16))).astype(np.float32)

    ref_s = RelationalTransitionDialPanel().fit(sel_ew, q_ew).score_windows(te_ew)
    anc_s = (
        BTSPDialPanel(use_olm_brake=True, use_peer_plasticity=False, use_anchor_memory=True)
        .fit(sel_ew, q_ew)
        .score_windows(te_ew)
    )
    # Immediately after returning to Mode A (steps 330..390), anchor re-instantiation lowers transient excess
    assert float(np.mean(anc_s[330:390])) < float(np.mean(ref_s[330:390]))


def test_anchor_memory_consolidates_broad_regime_not_fault() -> None:
    """Broad calm regime shift consolidates a new anchor, while sparse localized fault does not."""
    sel_ew, q_ew = _make_nominal_pair(seed=61, n_a=300, n_b=300, m_h=3, d_dim=16)
    rng = np.random.default_rng(62)

    # Broad calm shift (+1.5 across all monitors for 240 steps) -> consolidates >= 2 anchors
    te_broad = rng.standard_normal((320, 3, 16)).astype(np.float32)
    te_broad[80:] = 1.5 + 0.3 * rng.standard_normal((240, 3, 16)).astype(np.float32)
    p_broad = BTSPDialPanel(use_olm_brake=True, use_peer_plasticity=False, use_anchor_memory=True).fit(sel_ew, q_ew)
    s_broad = p_broad.score_windows(te_broad)
    assert np.all(np.isfinite(s_broad))
    assert p_broad.last_n_anchors_ >= 2

    # Sustained sparse localized fault (+12.0 on 1 coordinate for 240 steps) -> never consolidates fault
    te_fault = rng.standard_normal((320, 3, 16)).astype(np.float32)
    te_fault[80:, :, 0] += 12.0
    p_fault = BTSPDialPanel(use_olm_brake=True, use_peer_plasticity=False, use_anchor_memory=True).fit(sel_ew, q_ew)
    s_fault = p_fault.score_windows(te_fault)
    assert np.all(np.isfinite(s_fault))
    assert p_fault.last_n_anchors_ == 1
