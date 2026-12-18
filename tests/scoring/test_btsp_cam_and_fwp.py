"""CPU unit tests for BTSPContentAddressableMemory and BTSPDeltaFWPMemory."""

from __future__ import annotations

import numpy as np

from src.scoring import BTSPContentAddressableMemory, BTSPDeltaFWPMemory
from src.scoring.btsp_cam_memory import _btsp_cam_build_and_query_numba


def _make_multiregime_windows(
    regimes: list[tuple[int, float]],
    n_channels: int = 3,
    context_len: int = 32,
    horizon: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic (z_ctx, wins) spanning stationary regime segments."""
    rng = np.random.default_rng(seed)
    w_len = context_len + horizon
    wins_list = []
    z_list = []
    for n_win, level in regimes:
        t = np.linspace(0.0, 6.0 * np.pi, n_win)[:, None]
        base = level + 0.15 * np.sin(t)
        noise_w = rng.normal(0.0, 0.05, size=(n_win, w_len, n_channels))
        wins = base[:, None, :] + noise_w
        z = np.repeat(base, 8, axis=1)[:, :8] + rng.normal(0.0, 0.05, size=(n_win, 8))
        wins_list.append(wins.astype(np.float32))
        z_list.append(z.astype(np.float32))
    return np.concatenate(z_list, axis=0), np.concatenate(wins_list, axis=0)


def test_cam_and_fwp_strict_causality() -> None:
    """Mutating future steps t >= 60 must not change outputs for t < 60."""
    z_tr, w_tr = _make_multiregime_windows([(60, 0.0)], seed=1)
    z_sel, w_sel = _make_multiregime_windows([(80, 0.0)], seed=2)
    z_q, w_q = _make_multiregime_windows([(80, 0.0)], seed=3)

    cam = BTSPContentAddressableMemory(context_len=32, d_in=64, k_active=8, m_mem=128)
    cam.fit(z_tr, w_tr, z_sel, w_sel, z_q, w_q, tr_step=4)

    fwp = BTSPDeltaFWPMemory(context_len=32, lags=(8, 16))
    fwp.fit(w_tr, w_sel, w_q, tr_step=4)

    z_te, w_te = _make_multiregime_windows([(120, 0.0)], seed=4)
    z_mut = z_te.copy()
    w_mut = w_te.copy()
    z_mut[60:] += 50.0
    w_mut[60:] += 50.0

    d_ref, pi_ref = cam.score_block(z_te, w_te, step=1)
    d_mut, pi_mut = cam.score_block(z_mut, w_mut, step=1)
    np.testing.assert_allclose(d_ref[:60], d_mut[:60], atol=1e-6)
    np.testing.assert_allclose(pi_ref[:60], pi_mut[:60], atol=1e-6)

    ew_ref, s_ref, pf_ref = fwp.transform_block(w_te, step=1)
    ew_mut, s_mut, pf_mut = fwp.transform_block(w_mut, step=1)
    np.testing.assert_allclose(ew_ref[:60], ew_mut[:60], atol=1e-6)
    np.testing.assert_allclose(s_ref[:60], s_mut[:60], atol=1e-6)
    np.testing.assert_allclose(pf_ref[:60], pf_mut[:60], atol=1e-6)


def test_cam_multiregime_capacity_vs_ramp() -> None:
    """CAM stays calm across multiple familiar regimes and spikes on OOD drift."""
    z_tr, w_tr = _make_multiregime_windows([(60, 0.0), (60, 4.0), (60, -4.0)], seed=10)
    z_sel, w_sel = _make_multiregime_windows([(80, 0.0), (80, 4.0), (80, -4.0)], seed=11)
    z_q, w_q = _make_multiregime_windows([(80, -4.0), (80, 0.0), (80, 4.0)], seed=12)

    cam = BTSPContentAddressableMemory(
        context_len=32, d_in=128, k_active=14, m_mem=256, tau_et=6.0
    )
    cam.fit(z_tr, w_tr, z_sel, w_sel, z_q, w_q, tr_step=4)

    z_nom, w_nom = _make_multiregime_windows([(80, 4.0), (80, -4.0), (80, 0.0)], seed=13)
    d_nom, pi_nom = cam.score_block(z_nom, w_nom, step=1)

    z_ood, w_ood = _make_multiregime_windows([(80, 12.0)], seed=14)
    d_ood, pi_ood = cam.score_block(z_ood, w_ood, step=1)

    assert cam.w_cam_gate_ > 0.7
    assert np.mean(pi_nom[20:]) > 0.7
    assert np.mean(d_ood[20:]) > 2.5 * max(float(np.mean(d_nom[20:])), 1e-4)
    assert np.min(pi_ood[20:]) < 0.25


def test_cam_wu_maass_binary_sparsity_and_repulsion() -> None:
    """W_cam stays strictly {0,1} sparse <= k_active and applies repulsion on collision."""
    z_tr, w_tr = _make_multiregime_windows([(30, 0.0), (30, 3.0)], seed=21)
    z_sel, w_sel = _make_multiregime_windows([(40, 0.0), (40, 3.0)], seed=22)
    z_q, w_q = _make_multiregime_windows([(40, 3.0), (40, 0.0)], seed=23)

    cam = BTSPContentAddressableMemory(context_len=32, d_in=128, k_active=14, m_mem=64)
    cam.fit(z_tr, w_tr, z_sel, w_sel, z_q, w_q, tr_step=4)
    assert 1 <= cam.n_proto_ <= cam.m_mem
    active_w = cam.w_cam_[: cam.n_proto_]
    assert set(np.unique(active_w).tolist()).issubset({0, 1})
    assert np.all(active_w.sum(axis=1) <= cam.k_active)

    # Direct Wu-Maass collision check: code 2 shares >= 50% bits with code 0, disjoint from code 1.
    d_in, k_act = 64, 10
    codes = np.zeros((3, d_in), dtype=np.uint8)
    codes[0, :10] = 1
    codes[1, 30:40] = 1
    codes[2, :6] = 1
    codes[2, 50:54] = 1  # 6/10 overlap with row 0, top-2 distance > 0.72 -> triggers recruit + repulsion
    w_cam = np.zeros((8, d_in), dtype=np.uint8)
    rw = np.zeros(8, dtype=np.int32)
    _, n_proto = _btsp_cam_build_and_query_numba(codes, w_cam, rw, 0, k_act, 0.72, 2, True)
    assert n_proto == 3
    assert rw[0] < k_act
    assert rw[0] == int(w_cam[0].sum())


def test_delta_fwp_boundedness_and_plasticity_brake() -> None:
    """Delta FWP adapts mildly to benign shifts, bounds W_t, and brakes on large OOD shifts."""
    rng = np.random.default_rng(30)
    w_len = 40

    def _ar_stream(n_win: int, shift: float, stride: int = 1) -> np.ndarray:
        n_raw = n_win * stride
        x = np.zeros((n_win, w_len, 2), dtype=np.float32)
        lvl = shift
        for idx in range(n_raw):
            lvl = 0.96 * lvl + 0.04 * shift + float(rng.normal(0.0, 0.12))
            if idx % stride == 0:
                x[idx // stride] = lvl + rng.normal(0.0, 0.02, size=(w_len, 2))
        return x

    w_tr = _ar_stream(200, 0.0, stride=2)
    w_sel = _ar_stream(240, 0.0, stride=1)
    w_q = _ar_stream(240, 0.0, stride=1)
    fwp = BTSPDeltaFWPMemory(context_len=32, lags=(8, 16), eta=0.04, lam_decay=5e-4)
    fwp.fit(w_tr, w_sel, w_q, tr_step=2)
    assert fwp.eligible_
    assert fwp.w_fwp_ > 0.1

    # Mild shift adapts down over time while keeping W_t strictly finite/bounded.
    w_mild = _ar_stream(260, 0.8, stride=1)
    _, _, s_mild, _, w_finals = fwp._scan_internal(w_mild, step=1)
    for wf in w_finals:
        assert np.all(np.isfinite(wf))
        assert float(np.linalg.norm(wf)) < 50.0
    assert float(np.mean(s_mild[-60:])) < float(np.mean(s_mild[20:60]))

    # Large sustained OOD fault brakes plasticity (pi -> 0) so fast weights do not absorb it.
    w_fault = _ar_stream(120, 15.0, stride=1)
    _, _, s_fault, pi_fault, _ = fwp._scan_internal(w_fault, step=1)
    assert float(np.mean(pi_fault[24:])) < 0.05
    assert float(np.max(s_fault[16:])) > 1.5 * fwp.lag_models_[0].s_gate


def test_delta_fwp_zero_ext_gate_freezes_weights() -> None:
    """When ext_gate == 0.0, Delta-Rule FWP preserves W_t == W_0 identically."""
    _, w_tr = _make_multiregime_windows([(80, 0.0)], seed=40)
    _, w_sel = _make_multiregime_windows([(90, 0.0)], seed=41)
    _, w_q = _make_multiregime_windows([(90, 0.0)], seed=42)

    fwp = BTSPDeltaFWPMemory(context_len=32, lags=(8, 16), eta=0.05, lam_decay=1e-3)
    fwp.fit(w_tr, w_sel, w_q, tr_step=2)
    assert fwp.eligible_

    _, w_ood = _make_multiregime_windows([(100, 5.0)], seed=43)
    zero_gate = np.zeros(len(w_ood), dtype=np.float32)
    _, _, _, pi_trace, w_finals = fwp._scan_internal(w_ood, step=1, ext_gate=zero_gate)
    for wf, w0 in zip(w_finals, fwp.w0_list_):
        np.testing.assert_array_equal(wf, w0)
    assert np.all(pi_trace == 0.0)
