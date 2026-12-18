"""Unit tests for BTSPUnifiedSlowMemory and classical process-monitoring baselines."""

from __future__ import annotations

import numpy as np

from src.scoring import (
    AdaptiveEWMAPCABaseline,
    BTSPUnifiedSlowMemory,
    MultivariateCUSUMBaseline,
    MultivariateEWMABaseline,
    OnlineLOONLMSBaseline,
    OnlineLOORLSBaseline,
    PCASPEBaseline,
)


def _make_wins(series: np.ndarray, stride: int, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _stationary_plant(seed: int = 5, t_tot: int = 12000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_ax = np.arange(t_tot, dtype=np.float64)
    c1 = 1.2 * np.sin(2.0 * np.pi * t_ax / 520.0)
    c2 = 0.8 * np.cos(2.0 * np.pi * t_ax / 410.0)
    s = np.stack([c1 + c2, c1 - c2, 0.7 * c1, -0.7 * c2, c1, c2], axis=1)
    return s + 0.04 * rng.normal(size=(t_tot, 6))


def _switching_plant(seed: int = 11, t_tot: int = 12000, jump: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = np.zeros((t_tot, 6), dtype=np.float64)
    for start in range(0, t_tot, 700):
        end = min(t_tot, start + 700)
        if (start // 700) % 2 == 1:
            s[start:end] = jump
    return s + 0.04 * rng.normal(size=(t_tot, 6))


def test_unified_memory_routes_all_four_regimes_and_is_causal() -> None:
    """Verify fast_only, stationary_ramp, regime_switch, and unbounded_drift routing + causality."""
    rng = np.random.default_rng(1)
    fast = rng.normal(0.0, 1.0, size=(10000, 6))
    u_fast = BTSPUnifiedSlowMemory(context_len=256).fit(
        _make_wins(fast[:6800], 16), _make_wins(fast[6400:7600], 1), _make_wins(fast[7600:8800], 1)
    )
    assert u_fast.regime_ == "fast_only" and not u_fast.armed_
    _, z_fast = u_fast.transform_block(_make_wins(fast[8800:9600], 1))
    assert np.all(z_fast == 0.0)

    s_stat = _stationary_plant()
    u_ramp = BTSPUnifiedSlowMemory(context_len=256).fit(
        _make_wins(s_stat[:6800], 16), _make_wins(s_stat[6400:7800], 1), _make_wins(s_stat[7800:9200], 1)
    )
    assert u_ramp.regime_ == "stationary_ramp" and u_ramp.armed_
    te_r = _make_wins(s_stat[9200:], 1)[:900]
    te_r_pert = te_r.copy(); te_r_pert[450:] += 10.0
    assert np.array_equal(u_ramp.transform_block(te_r)[1][:450], u_ramp.transform_block(te_r_pert)[1][:450])

    s_sw = _switching_plant(jump=1.8)
    s_sw[4500:6800] += 1.8
    u_sw = BTSPUnifiedSlowMemory(context_len=256, ramp_max_drift=0.15, switch_max_drift=1.5).fit(
        _make_wins(s_sw[:6800], 16), _make_wins(s_sw[6400:7800], 1), _make_wins(s_sw[7800:9200], 1)
    )
    assert u_sw.regime_ == "regime_switch" and u_sw.armed_
    te_s = _make_wins(s_sw[9200:], 1)[:900]
    te_s_pert = te_s.copy(); te_s_pert[450:] += 10.0
    assert np.array_equal(u_sw.transform_block(te_s)[1][:450], u_sw.transform_block(te_s_pert)[1][:450])

    u_unb = BTSPUnifiedSlowMemory(
        context_len=256, ramp_max_drift=0.10, switch_max_drift=0.5 * u_sw.macro_drift_
    ).fit(_make_wins(s_sw[:6800], 16), _make_wins(s_sw[6400:7800], 1), _make_wins(s_sw[7800:9200], 1))
    assert u_unb.regime_ == "unbounded_drift" and not u_unb.armed_
    assert np.all(u_unb.transform_block(te_r)[1] == 0.0)


def test_classical_slow_baselines_causality_and_ramp_sensitivity() -> None:
    """MCUSUM, MEWMA, and PCA_SPE are strictly causal and detect slow broken ramps."""
    s = _stationary_plant(seed=17, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    base_tail = s[8000:10400].copy()
    ramp = base_tail.copy()
    ramp[700:, 0] += np.linspace(0.0, 6.0, len(ramp) - 700)
    nom_w = _make_wins(base_tail, 1)
    ramp_w = _make_wins(ramp, 1)
    pert_w = ramp_w.copy(); pert_w[600:] += 20.0

    for cls in (MultivariateCUSUMBaseline, MultivariateEWMABaseline, PCASPEBaseline):
        m = cls().fit(tr_w)
        sc_nom = m.score_windows(nom_w)
        sc_ramp = m.score_windows(ramp_w)
        sc_pert = m.score_windows(pert_w)
        assert np.array_equal(sc_ramp[:600], sc_pert[:600])
        assert float(np.mean(sc_ramp[-300:])) > 3.0 * max(float(np.mean(sc_nom)), 1e-6)


def test_online_adaptive_baselines_causality_and_univariate_support() -> None:
    """OnlineLOONLMS, OnlineLOORLS, and AdaptiveEWMAPCA are strictly causal for K>=2 and K=1."""
    s = _stationary_plant(seed=23, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)
    te_w = _make_wins(s[9200:], 1)[:600]
    pert_w = te_w.copy()
    pert_w[280:] += 15.0

    for cls in (OnlineLOONLMSBaseline, OnlineLOORLSBaseline, AdaptiveEWMAPCABaseline):
        m = cls().fit(tr_w, sel_w, q_w)
        sc_a = m.score_windows(te_w)
        sc_b = m.score_windows(pert_w)
        assert len(sc_a) == len(te_w) and np.all(np.isfinite(sc_a))
        assert np.array_equal(sc_a[:280], sc_b[:280])

    # Univariate K=1 check
    rng = np.random.default_rng(31)
    s1 = (np.sin(2.0 * np.pi * np.arange(3600) / 140.0) + 0.05 * rng.normal(size=3600))[:, None]
    tr1, sel1, q1, te1 = _make_wins(s1[:1800], 8), _make_wins(s1[1500:2300], 1), _make_wins(s1[2000:2800], 1), _make_wins(s1[2600:], 1)[:300]
    pert1 = te1.copy()
    pert1[140:] += 10.0
    for cls in (OnlineLOONLMSBaseline, OnlineLOORLSBaseline, AdaptiveEWMAPCABaseline):
        m1 = cls().fit(tr1, sel1, q1)
        sc1_a = m1.score_windows(te1)
        sc1_b = m1.score_windows(pert1)
        assert len(sc1_a) == len(te1) and np.all(np.isfinite(sc1_a))
        assert np.array_equal(sc1_a[:140], sc1_b[:140])
