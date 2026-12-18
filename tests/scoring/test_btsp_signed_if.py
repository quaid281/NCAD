"""Unit tests for Proposal 1 BTSPSignedIFMemory."""

from __future__ import annotations

import numpy as np

from src.scoring import BTSPSignedIFMemory


def _make_windows(series: np.ndarray, stride: int, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _stationary_plant(seed: int = 7, t_tot: int = 12000, k_ch: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_ax = np.arange(t_tot, dtype=np.float64)
    s = np.zeros((t_tot, k_ch), dtype=np.float64)
    for j in range(k_ch):
        s[:, j] = 0.9 * np.sin(2.0 * np.pi * t_ax / 520.0 + 0.6 * j) + 0.08 * rng.normal(size=t_tot)
    return s


def test_signed_if_strict_causality() -> None:
    """Perturbing test windows at t >= t0 must never alter earlier outputs [:t0]."""
    s = _stationary_plant(seed=11, t_tot=11000)
    tr_w = _make_windows(s[: 400 * 16 + 320], 16)[:400]
    sel_w = _make_windows(s[6400:7600], 1)[:800]
    q_w = _make_windows(s[7600:8800], 1)[:800]
    te_w = _make_windows(s[8800:], 1)[:1200]

    mem = BTSPSignedIFMemory(context_len=256, vel_lag=64, gamma=0.999, kappa=0.05).fit(tr_w, sel_w, q_w)
    assert mem.eligible_ is True

    _, s_a = mem.transform_block(te_w, step=1)
    te_pert = te_w.copy()
    te_pert[500:] += 20.0
    _, s_b = mem.transform_block(te_pert, step=1)
    assert np.array_equal(s_a[:500], s_b[:500])


def test_signed_if_plateau_decays_while_ramp_charges() -> None:
    """A flat step shift pulses and drains, whereas a tiny sustained ramp charges high."""
    s = _stationary_plant(seed=23, t_tot=13000)
    tr_w = _make_windows(s[: 400 * 16 + 320], 16)[:400]
    sel_w = _make_windows(s[6400:7600], 1)[:800]
    q_w = _make_windows(s[7600:8800], 1)[:800]

    mem = BTSPSignedIFMemory(context_len=256, vel_lag=64, gamma=0.999, kappa=0.05).fit(tr_w, sel_w, q_w)
    assert mem.eligible_ is True

    n_te = 2600
    s_nom_raw = s[8800 : 8800 + n_te + 320].copy()
    nom_w = _make_windows(s_nom_raw, 1)[:n_te]
    _, sc_nom = mem.transform_block(nom_w, step=1)

    s_step_raw = s_nom_raw.copy()
    s_step_raw[520:, 0] += 10.0  # step occurring after window 200's target slice starts
    step_w = _make_windows(s_step_raw, 1)[:n_te]
    _, sc_step = mem.transform_block(step_w, step=1)

    s_ramp_raw = s_nom_raw.copy()
    ramp = np.zeros(len(s_ramp_raw), dtype=np.float64)
    ramp[520:] = 0.004 * np.arange(1, len(s_ramp_raw) - 520 + 1)
    s_ramp_raw[:, 0] += ramp
    ramp_w = _make_windows(s_ramp_raw, 1)[:n_te]
    _, sc_ramp = mem.transform_block(ramp_w, step=1)

    peak_step = float(np.max(sc_step[180:700]))
    step_excess_end = float(np.mean(np.abs(sc_step[-300:] - sc_nom[-300:])))
    assert peak_step > 1.0
    assert step_excess_end < 0.10 * peak_step
    assert float(sc_ramp[-1]) > 2.0 * float(np.percentile(sc_nom, 95))
    assert float(sc_ramp[-1]) > 2.5 * float(sc_step[-1])


def test_signed_if_3scale_anova_gating() -> None:
    """Disables cleanly on fast noise (ICC_tot < 0.25) and drifting X_fit (DR_macro > 0.15)."""
    rng = np.random.default_rng(5)
    fast = rng.normal(0.0, 1.0, size=(10000, 4))
    mem_fast = BTSPSignedIFMemory(context_len=256, max_macro_drift=0.15).fit(
        _make_windows(fast[:6800], 16)[:400],
        _make_windows(fast[6800:7600], 1)[:400],
        _make_windows(fast[7600:8400], 1)[:400],
    )
    assert mem_fast.eligible_ is False and mem_fast.w_if_ == 0.0
    out_t, out_s = mem_fast.transform_block(_make_windows(fast[8400:9000], 1)[:100])
    assert np.all(out_t == 0.0) and np.all(out_s == 0.0)

    s_dr = _stationary_plant(seed=17, t_tot=10000)
    s_dr += np.linspace(0.0, 4.0, len(s_dr))[:, None] * np.array([[1.0, 1.0, -1.0, 0.5]])
    mem_dr = BTSPSignedIFMemory(context_len=256, max_macro_drift=0.15).fit(
        _make_windows(s_dr[:6800], 16)[:400],
        _make_windows(s_dr[6800:8000], 1)[:800],
        _make_windows(s_dr[8000:9200], 1)[:800],
    )
    assert mem_dr.eligible_ is False and mem_dr.w_if_ == 0.0
