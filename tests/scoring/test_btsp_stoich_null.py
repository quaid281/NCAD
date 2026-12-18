"""Unit tests for Proposal 2 BTSPStoichNullIFMemory."""

from __future__ import annotations

import numpy as np

from src.scoring import BTSPStoichNullIFMemory


def _make_wins(series: np.ndarray, stride: int, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _coupled_load_plant(seed: int = 19, t_tot: int = 13000) -> np.ndarray:
    """Stationary 6-channel plant: strong shared load factor + orthogonal loop dynamics."""
    rng = np.random.default_rng(seed)
    t_ax = np.arange(t_tot, dtype=np.float64)
    load = 1.6 * np.sin(2.0 * np.pi * t_ax / 520.0)
    m1 = 0.55 * np.sin(2.0 * np.pi * t_ax / 410.0 + 0.8)
    m2 = 0.50 * np.cos(2.0 * np.pi * t_ax / 340.0 + 1.4)
    v_load = np.ones(6, dtype=np.float64) / np.sqrt(6.0)
    v_orth1 = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0]) / np.sqrt(2.0)
    v_orth2 = np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0]) / np.sqrt(2.0)
    v_orth3 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, -1.0]) / np.sqrt(2.0)
    m3 = 0.45 * np.sin(2.0 * np.pi * t_ax / 610.0 + 2.1)
    s = (
        load[:, None] * v_load[None, :]
        + m1[:, None] * v_orth1[None, :]
        + m2[:, None] * v_orth2[None, :]
        + m3[:, None] * v_orth3[None, :]
        + 0.05 * rng.normal(size=(t_tot, 6))
    )
    return s


def test_stoich_null_strict_causality() -> None:
    """Perturbing future windows at t >= t0 must never alter earlier outputs [:t0]."""
    s = _coupled_load_plant(seed=7, t_tot=11000)
    mem = BTSPStoichNullIFMemory(context_len=256).fit(
        _make_wins(s[:6800], 16)[:400],
        _make_wins(s[6400:7600], 1)[:800],
        _make_wins(s[7600:8800], 1)[:800],
    )
    assert mem.eligible_ is True and mem.used_null_space_ is True
    te_w = _make_wins(s[8800:], 1)[:1200]
    _, s_a = mem.transform_block(te_w, step=1)
    te_pert = te_w.copy()
    te_pert[500:] += 15.0
    _, s_b = mem.transform_block(te_pert, step=1)
    assert np.array_equal(s_a[:500], s_b[:500])


def test_stoich_null_rejects_common_mode_load_and_detects_conservation_break() -> None:
    """Equal-norm ramp orthogonal to load subspace scores strongly while load ramp stays quiet."""
    s = _coupled_load_plant(seed=19, t_tot=13000)
    mem = BTSPStoichNullIFMemory(context_len=256, max_top1_var=0.80).fit(
        _make_wins(s[:6800], 16)[:400],
        _make_wins(s[6400:7600], 1)[:800],
        _make_wins(s[7600:8800], 1)[:800],
    )
    assert mem.eligible_ is True and mem.used_null_space_ is True

    n_te = 2600
    s_base = s[8800 : 8800 + n_te + 320].copy()
    ramp_mag = np.zeros(len(s_base), dtype=np.float64)
    ramp_mag[520:] = 0.005 * np.arange(1, len(s_base) - 520 + 1)

    v_load = np.ones(6, dtype=np.float64) / np.sqrt(6.0)
    v_break = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 0.0]) / 2.0
    _, sc_load = mem.transform_block(_make_wins(s_base + ramp_mag[:, None] * v_load[None, :], 1)[:n_te], step=1)
    _, sc_break = mem.transform_block(_make_wins(s_base + ramp_mag[:, None] * v_break[None, :], 1)[:n_te], step=1)

    assert float(np.mean(sc_break[-500:])) > 1.5 * float(np.mean(sc_load[-500:]))


def test_stoich_null_rank1_fallback_and_anova_gating() -> None:
    """Rank-1 streams trigger fallback under max_top1_var=0.80; noise/drift disable cleanly."""
    rng = np.random.default_rng(13)
    t_tot = 10000
    t_ax = np.arange(t_tot, dtype=np.float64)
    shared = 1.5 * np.sin(2.0 * np.pi * t_ax / 520.0)
    s_rank1 = np.stack([shared + 0.05 * rng.normal(size=t_tot) for _ in range(6)], axis=1)
    tr1 = _make_wins(s_rank1[:6800], 16)[:400]
    sel1 = _make_wins(s_rank1[6400:7600], 1)[:800]
    q1 = _make_wins(s_rank1[7600:8800], 1)[:800]

    mem_adapt = BTSPStoichNullIFMemory(context_len=256, max_top1_var=0.80).fit(tr1, sel1, q1)
    mem_pure = BTSPStoichNullIFMemory(context_len=256, max_top1_var=None).fit(tr1, sel1, q1)
    assert mem_adapt.eligible_ is True and mem_adapt.top1_var_ > 0.90
    assert mem_adapt.used_null_space_ is False
    assert mem_pure.eligible_ is True and mem_pure.used_null_space_ is True

    fast = rng.normal(0.0, 1.0, size=(10000, 6))
    mem_fast = BTSPStoichNullIFMemory(context_len=256, max_macro_drift=0.15).fit(
        _make_wins(fast[:6800], 16)[:400],
        _make_wins(fast[6800:7600], 1)[:400],
        _make_wins(fast[7600:8400], 1)[:400],
    )
    assert mem_fast.eligible_ is False and mem_fast.w_if_ == 0.0
    out_t, out_s = mem_fast.transform_block(_make_wins(fast[8400:9000], 1)[:100])
    assert np.all(out_t == 0.0) and np.all(out_s == 0.0)

    s_dr = _coupled_load_plant(seed=31, t_tot=10000)
    s_dr += np.linspace(0.0, 4.0, t_tot)[:, None]
    mem_dr = BTSPStoichNullIFMemory(context_len=256, max_macro_drift=0.15).fit(
        _make_wins(s_dr[:6800], 16)[:400],
        _make_wins(s_dr[6800:8000], 1)[:800],
        _make_wins(s_dr[8000:9200], 1)[:800],
    )
    assert mem_dr.eligible_ is False and mem_dr.w_if_ == 0.0
