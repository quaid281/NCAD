"""Unit tests for DualTimescaleRelTransPanel."""

from __future__ import annotations

import numpy as np

from src.scoring.relational_dial_panel import DualTimescaleRelTransPanel, RelationalTransitionDialPanel


def test_dual_panel_exact_fallback_identity() -> None:
    """With slow_weight=0 or ew_slow=None, DualTimescaleRelTransPanel matches normalized RelTrans."""
    rng = np.random.default_rng(42)
    sel_f = rng.normal(scale=0.5, size=(120, 3, 8))
    q_f = rng.normal(scale=0.5, size=(120, 3, 8))
    te_f = rng.normal(scale=0.5, size=(160, 3, 8))
    sel_s = rng.normal(scale=0.5, size=(120, 2, 4))
    q_s = rng.normal(scale=0.5, size=(120, 2, 4))

    ref = RelationalTransitionDialPanel(use_transition=True, use_peer=True, use_drift_damp=True).fit(sel_f, q_f)
    ref_cat = np.concatenate([ref.score_windows(sel_f), ref.score_windows(q_f)], axis=0)
    scale_ref = max(float(np.percentile(ref_cat, 99.0)), 1e-4)
    expected = (ref.score_windows(te_f).astype(np.float64) / scale_ref).astype(np.float32)

    d_none = DualTimescaleRelTransPanel().fit(sel_f, q_f, None, None, slow_weight=1.0)
    assert np.allclose(d_none.score_windows(te_f), expected, atol=1e-6)

    d_zero = DualTimescaleRelTransPanel().fit(sel_f, q_f, sel_s, q_s, slow_weight=0.0)
    assert np.allclose(d_zero.score_windows(te_f, sel_s), expected, atol=1e-6)


def test_dual_panel_non_adaptation_on_sustained_ramp() -> None:
    """DualTimescaleRelTransPanel sustains elevation over a 600-step ramp instead of decaying."""
    rng = np.random.default_rng(11)
    sel_f = rng.normal(scale=0.3, size=(200, 3, 8))
    q_f = rng.normal(scale=0.3, size=(200, 3, 8))
    sel_s = rng.normal(scale=0.3, size=(200, 2, 4))
    q_s = rng.normal(scale=0.3, size=(200, 2, 4))

    te_f = rng.normal(scale=0.3, size=(800, 3, 8))
    te_s = rng.normal(scale=0.3, size=(800, 2, 4))
    # Sustained progressive ramp starting at t=200 on slow residual channel 0
    te_s[200:, :, 0] += np.linspace(0.5, 4.0, 600)[:, None]

    # Standard fast-adapting RelTrans on te_s decays during sustained elevation; Dual preserves it!
    dual = DualTimescaleRelTransPanel().fit(sel_f, q_f, sel_s, q_s, slow_weight=1.0)
    sc_dual = dual.score_windows(te_f, te_s)
    early_nom = float(np.mean(sc_dual[20:180]))
    mid_ramp = float(np.mean(sc_dual[300:450]))
    late_ramp = float(np.mean(sc_dual[650:800]))

    assert late_ramp > mid_ramp > 3.0 * (early_nom + 0.05)
