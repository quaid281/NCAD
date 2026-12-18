"""Unit tests for Proposal 3 BTSPEpisodicEscapeMemory."""

from __future__ import annotations

import numpy as np

from src.scoring import BTSPEpisodicEscapeMemory


def _make_wins(series: np.ndarray, stride: int, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _regime_switching_plant(seed: int = 23, t_tot: int = 12000) -> np.ndarray:
    """Two-plateau switching plant with intra-block slow dynamics (ICC_tot >= 0.25)."""
    rng = np.random.default_rng(seed)
    s = np.zeros((t_tot, 6), dtype=np.float64)
    block = 700
    for start in range(0, t_tot, block):
        end = min(t_tot, start + block)
        regime = (start // block) % 2
        level = 2.0 if regime == 1 else 0.0
        s[start:end, :] = level
    s += 0.03 * rng.normal(size=(t_tot, 6))
    return s


def test_episodic_escape_strict_causality() -> None:
    """Perturbing future windows at t >= t0 leaves earlier outputs [:t0] bit-for-bit identical."""
    s = _regime_switching_plant(seed=7, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)
    te_w = _make_wins(s[9200:], 1)[:1200]
    te_pert = te_w.copy()
    te_pert[600:] += 8.0

    for use_brake in (False, True):
        mem = BTSPEpisodicEscapeMemory(
            context_len=256, consolidate=True, use_lif_brake=use_brake, l_conf=128
        ).fit(tr_w, sel_w, q_w, tr_step=16)
        assert mem.eligible_ is True
        _, s_a = mem.transform_block(te_w, step=1)
        _, s_b = mem.transform_block(te_pert, step=1)
        assert np.array_equal(s_a[:600], s_b[:600])


def test_settled_plateau_consolidation_decays_escape() -> None:
    """Shifting to a new settled nominal plateau consolidates and decays false alarms."""
    s = _regime_switching_plant(seed=11, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)

    rng = np.random.default_rng(99)
    new_plateau = np.full((2400, 6), 5.0, dtype=np.float64) + 0.03 * rng.normal(size=(2400, 6))
    te_w = _make_wins(new_plateau, 1)

    mem_stat = BTSPEpisodicEscapeMemory(context_len=256, consolidate=False, l_conf=128).fit(
        tr_w, sel_w, q_w, tr_step=16
    )
    mem_rep = BTSPEpisodicEscapeMemory(context_len=256, consolidate=True, l_conf=128).fit(
        tr_w, sel_w, q_w, tr_step=16
    )
    _, sc_stat = mem_stat.transform_block(te_w, step=1)
    _, sc_rep = mem_rep.transform_block(te_w, step=1)

    assert mem_stat.last_n_added_ == 0
    assert mem_rep.last_n_added_ >= 1
    assert float(np.mean(sc_rep[-400:])) < 0.25 * float(np.mean(sc_stat[-400:]))


def test_recurring_regime_memory_recall() -> None:
    """Revisiting an already memorized nominal plateau produces near-zero escape vs. novel jump."""
    s = _regime_switching_plant(seed=17, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)
    mem = BTSPEpisodicEscapeMemory(context_len=256, consolidate=False, l_conf=128).fit(
        tr_w, sel_w, q_w, tr_step=16
    )

    rng = np.random.default_rng(5)
    revisit = np.full((700, 6), 2.0, dtype=np.float64) + 0.03 * rng.normal(size=(700, 6))
    novel = np.full((700, 6), 6.0, dtype=np.float64) + 0.03 * rng.normal(size=(700, 6))
    _, sc_rev = mem.transform_block(_make_wins(revisit, 1), step=1)
    _, sc_nov = mem.transform_block(_make_wins(novel, 1), step=1)
    assert float(np.mean(sc_rev)) < 0.1 * float(np.mean(sc_nov))


def test_lif_brake_protects_sustained_ramp_from_consolidation() -> None:
    """Signed-LIF consolidation brake stops steady slow ramps from being absorbed."""
    s = _regime_switching_plant(seed=29, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)

    mem_unbraked = BTSPEpisodicEscapeMemory(
        context_len=256, consolidate=True, use_lif_brake=False, l_conf=128
    ).fit(tr_w, sel_w, q_w, tr_step=16)
    mem_braked = BTSPEpisodicEscapeMemory(
        context_len=256, consolidate=True, use_lif_brake=True, brake_q=0.90, l_conf=128
    ).fit(tr_w, sel_w, q_w, tr_step=16)

    rng = np.random.default_rng(3)
    t_ramp = 2400
    ramp = np.zeros((t_ramp, 6), dtype=np.float64)
    ramp[200:, 0] = np.linspace(0.0, 5.0, t_ramp - 200)
    ramp += 0.02 * rng.normal(size=(t_ramp, 6))
    te_w = _make_wins(ramp, 1)

    _, sc_unb = mem_unbraked.transform_block(te_w, step=1)
    _, sc_brk = mem_braked.transform_block(te_w, step=1)
    assert mem_braked.last_n_added_ <= mem_unbraked.last_n_added_
    assert float(np.mean(sc_brk[-400:])) > float(np.mean(sc_unb[-400:]))


def test_episodic_ineligible_and_block_independence() -> None:
    """White-noise stream disables cleanly; online replay does not mutate fit bank across blocks."""
    rng = np.random.default_rng(37)
    fast = rng.normal(0.0, 1.0, size=(10000, 6))
    mem_fast = BTSPEpisodicEscapeMemory(context_len=256).fit(
        _make_wins(fast[:6800], 16),
        _make_wins(fast[6400:7600], 1),
        _make_wins(fast[7600:8800], 1),
        tr_step=16,
    )
    assert mem_fast.eligible_ is False and mem_fast.w_ep_ == 0.0
    out_t, out_s = mem_fast.transform_block(_make_wins(fast[8800:9600], 1), step=1)
    assert np.all(out_t == 0.0) and np.all(out_s == 0.0)

    s = _regime_switching_plant(seed=41, t_tot=12000)
    mem = BTSPEpisodicEscapeMemory(context_len=256, consolidate=True, l_conf=128).fit(
        _make_wins(s[:6800], 16),
        _make_wins(s[6400:7800], 1),
        _make_wins(s[7800:9200], 1),
        tr_step=16,
    )
    assert mem.bank_init_ is not None
    bank_before = mem.bank_init_.copy()
    shifted = _make_wins(np.full((2200, 6), 5.0, dtype=np.float64), 1)
    mem.transform_block(shifted, step=1)
    assert np.array_equal(mem.bank_init_, bank_before)
    _, sc1 = mem.transform_block(shifted[:600], step=1)
    _, sc2 = mem.transform_block(shifted[:600], step=1)
    assert np.array_equal(sc1, sc2)


def test_ring_buffer_handles_more_shifts_than_capacity() -> None:
    """Ring-buffer eviction adapts past max_online while preserving base m0 prototypes."""
    s = _regime_switching_plant(seed=43, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)

    rng = np.random.default_rng(77)
    segs = [
        np.full((600, 6), 4.0 * k, dtype=np.float64) + 0.02 * rng.normal(size=(600, 6))
        for k in range(1, 7)
    ]
    te_w = _make_wins(np.concatenate(segs, axis=0), 1)

    mem_cap = BTSPEpisodicEscapeMemory(
        context_len=256, max_online=4, l_conf=64, consolidate=True, ring_buffer=False
    ).fit(tr_w, sel_w, q_w, tr_step=16)
    mem_ring = BTSPEpisodicEscapeMemory(
        context_len=256, max_online=4, l_conf=64, consolidate=True, ring_buffer=True
    ).fit(tr_w, sel_w, q_w, tr_step=16)
    assert mem_ring.bank_init_ is not None
    bank_before = mem_ring.bank_init_.copy()

    _, sc_cap = mem_cap.transform_block(te_w, step=1)
    _, sc_ring = mem_ring.transform_block(te_w, step=1)
    assert mem_cap.last_n_added_ == 4
    assert mem_ring.last_n_added_ > 4
    assert float(np.mean(sc_ring[-200:])) < 0.25 * float(np.mean(sc_cap[-200:]))
    assert np.array_equal(mem_ring.bank_init_, bank_before)


def test_relative_settledness_consolidates_noisier_plateau() -> None:
    """Relative settledness adapts on shifted plateaus whose intra-plateau noise > base settle_thr."""
    s = _regime_switching_plant(seed=51, t_tot=12000)
    tr_w = _make_wins(s[:6800], 16)
    sel_w = _make_wins(s[6400:7800], 1)
    q_w = _make_wins(s[7800:9200], 1)

    rng = np.random.default_rng(101)
    noisy_plateau = np.full((1800, 6), 14.0, dtype=np.float64) + 0.35 * rng.normal(size=(1800, 6))
    te_w = _make_wins(noisy_plateau, 1)

    mem_strict = BTSPEpisodicEscapeMemory(
        context_len=256, l_conf=64, consolidate=True, rel_settle_frac=0.0
    ).fit(tr_w, sel_w, q_w, tr_step=16)
    mem_rel = BTSPEpisodicEscapeMemory(
        context_len=256, l_conf=64, consolidate=True, rel_settle_frac=0.35
    ).fit(tr_w, sel_w, q_w, tr_step=16)

    _, sc_strict = mem_strict.transform_block(te_w, step=1)
    _, sc_rel = mem_rel.transform_block(te_w, step=1)
    assert mem_strict.last_n_added_ == 0
    assert mem_rel.last_n_added_ >= 1
    assert float(np.mean(sc_rel[-250:])) < 0.25 * float(np.mean(sc_strict[-250:]))

    te_pert = te_w.copy()
    te_pert[500:] += 20.0
    _, sc_rel_pert = mem_rel.transform_block(te_pert, step=1)
    assert np.array_equal(sc_rel[:500], sc_rel_pert[:500])
