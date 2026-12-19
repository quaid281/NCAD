"""Unit tests for IEEE TNNLS reviewer control models in ``tnnls_revision_controls.py``."""

from __future__ import annotations

import numpy as np
import torch

from src.models import (
    BoundedDeltaFWP,
    BoundedRefNLMS,
    SinglePopPlasticBTSP,
    TwoPopNeuralBTSPModel,
)
from src.models.online_adaptive_baselines import _delta_fwp_rollout_numba, _to_asinh
from src.models.tnnls_revision_controls import (
    _bounded_delta_fwp_rollout_jit,
    _bounded_delta_fwp_rollout_numba,
    _bounded_ref_nlms_numba,
    _single_pop_btsp_rollout_jit,
    _single_pop_btsp_rollout_numba,
)


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 64) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _synth_multivar(n: int = 900, k_ch: int = 5, seed: int = 13) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    u1 = np.sin(2.0 * np.pi * t / 75.0)
    u2 = np.cos(2.0 * np.pi * t / 55.0)
    cols = [u1, u2, 0.8 * u1 - 0.5 * u2, np.sin(u1 + u2), 0.6 * u1 * u2, -0.7 * u2 + 0.3 * u1]
    return np.stack(cols[:k_ch], axis=1) + 0.05 * rng.normal(size=(n, k_ch))


def test_jit_and_numba_parity_for_bounded_fwp_and_single_pop() -> None:
    """TorchScript and Numba kernels must match for BoundedDeltaFWP and SinglePopPlasticBTSP."""
    rng = np.random.default_rng(19)
    n_steps, k_ch, d_ca3, w_max = 70, 5, 10, 2.5
    y_e = rng.normal(0.0, 1.5, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.7, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.8, size=(n_steps, k_ch, d_ca3))

    # BoundedDeltaFWP parity (include large spikes so clipping actively triggers)
    y_e_sp = y_e.copy()
    y_e_sp[15:35] += 50.0
    dp_j, mw_j = _bounded_delta_fwp_rollout_jit(
        torch.from_numpy(y_e_sp).unsqueeze(0),
        torch.from_numpy(y_b).unsqueeze(0),
        torch.from_numpy(phi).unsqueeze(0),
        torch.tensor(0.45, dtype=torch.float64),
        torch.tensor(0.005, dtype=torch.float64),
        w_max,
    )
    dp_n, mw_n = _bounded_delta_fwp_rollout_numba(y_e_sp, y_b, phi, 0.45, 0.005, w_max)
    np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_j.item()) - mw_n) < 1e-4
    assert mw_n <= w_max + 1e-12

    # SinglePopPlasticBTSP parity
    w_init = rng.normal(0.0, 0.4, size=(k_ch, d_ca3))
    b_init = rng.normal(0.0, 0.2, size=(k_ch,))
    lam_d = rng.uniform(0.80, 0.94, size=(k_ch,))
    lam_e = rng.uniform(0.70, 0.90, size=(d_ca3,))
    de_j, vd_j, mw_sj, mg_j, dr_j = _single_pop_btsp_rollout_jit(
        torch.from_numpy(y_e_sp).unsqueeze(0),
        torch.from_numpy(phi).unsqueeze(0),
        torch.from_numpy(w_init),
        torch.from_numpy(b_init),
        torch.from_numpy(lam_d),
        torch.tensor(0.91, dtype=torch.float64),
        torch.from_numpy(lam_e),
        torch.tensor(0.25, dtype=torch.float64),
        torch.tensor(0.30, dtype=torch.float64),
        torch.tensor(0.006, dtype=torch.float64),
        w_max,
        True,
    )
    de_n, vd_n, mw_sn, mg_n, dr_n = _single_pop_btsp_rollout_numba(
        y_e_sp, phi, w_init, b_init, lam_d, 0.91, lam_e, 0.25, 0.30, 0.006, w_max, True
    )
    np.testing.assert_allclose(de_j[0].numpy(), de_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vd_j[0].numpy(), vd_n, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_sj.item()) - mw_sn) < 1e-4
    assert abs(float(mg_j.item()) - mg_n) < 1e-4
    assert abs(float(dr_j.item()) - dr_n) < 1e-4
    assert mw_sn <= w_max + 1e-12 and dr_n > 0.1


def test_exact_weight_bounds_under_extreme_shocks() -> None:
    """All three controls enforce exact weight bounds under 1e4 shocks while unbounded FWP exceeds w_max."""
    rng = np.random.default_rng(29)
    n_steps, k_ch, d_ca3, w_max = 120, 6, 12, 2.5
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_e[20:95] += 1.0e4
    y_b = np.zeros_like(y_e)
    phi = rng.normal(0.0, 0.9, size=(n_steps, k_ch, d_ca3))

    # BoundedDeltaFWP stays <= w_max while unbounded DeltaFWP blows past w_max
    dp_b, mw_b = _bounded_delta_fwp_rollout_numba(y_e, y_b, phi, 0.4, 0.002, w_max)
    _, mw_u = _delta_fwp_rollout_numba(y_e, y_b, phi, 0.4, 0.002)
    assert np.all(np.isfinite(dp_b))
    assert mw_b <= w_max + 1e-12
    assert mw_u > w_max * 10.0

    # BoundedRefNLMS stays <= w_max under 1e4 shocks with and without competition
    w_base = rng.normal(0.0, 0.3, size=(k_ch, k_ch))
    np.fill_diagonal(w_base, 0.0)
    b_base = np.zeros(k_ch, dtype=np.float64)
    for use_comp in (True, False):
        de_r, dp_r, mw_r = _bounded_ref_nlms_numba(y_e, w_base, b_base, 0.30, w_max, use_comp)
        assert np.all(np.isfinite(de_r)) and np.all(np.isfinite(dp_r))
        assert mw_r <= w_max + 1e-12

    # SinglePopPlasticBTSP stays <= w_bound under 1e4 shocks
    w_init = rng.normal(0.0, 0.3, size=(k_ch, d_ca3))
    b_init = np.zeros(k_ch, dtype=np.float64)
    de_s, vd_s, mw_s, _, dr_s = _single_pop_btsp_rollout_numba(
        y_e, phi, w_init, b_init, np.full(k_ch, 0.9), 0.92, np.full(d_ca3, 0.85), 0.5, 0.1, 0.002, w_max, True
    )
    assert np.all(np.isfinite(de_s)) and np.all(np.isfinite(vd_s))
    assert mw_s <= w_max + 1e-12
    assert dr_s > 0.5


def test_zero_self_leakage_and_strict_causality_multivar_and_uni() -> None:
    """Verify exact zero self-leakage and strict causality across K=5 and K=1."""
    dev = torch.device("cpu")
    s = _synth_multivar(950, k_ch=5, seed=31)
    tr_w, sel_w, q_w = _make_wins(s[:400], 8), _make_wins(s[320:560], 1), _make_wins(s[500:720], 1)
    te_w = _make_wins(s[660:], 1)[:200]
    te_pert = te_w.copy()
    te_pert[90:] += 12.0

    # Zero self-leakage on BoundedRefNLMS (both competition flags)
    for use_comp in (True, False):
        m_nlms = BoundedRefNLMS(input_dim=5, w_max=2.5, use_competition=use_comp)
        m_nlms.fit(tr_w, sel_w, q_w)
        assert m_nlms.w_base_ is not None and np.all(np.diag(m_nlms.w_base_) == 0.0)
        y_seq = _to_asinh(sel_w[:, -1, :], m_nlms.x_mu_, m_nlms.x_sd_)  # type: ignore[arg-type]
        de0, dp0, _ = m_nlms._run_both_residuals(y_seq, m_nlms.selected_hp_)
        y_p = y_seq.copy()
        y_p[35, 2] += 4.25
        de1, dp1, _ = m_nlms._run_both_residuals(y_p, m_nlms.selected_hp_)
        assert abs((dp1[35, 2] - dp0[35, 2]) - 4.25) < 1e-12
        if not use_comp:
            assert abs((de1[35, 2] - de0[35, 2]) - 4.25) < 1e-12
        sa, info_a = m_nlms.score_block(te_w)
        sb, _ = m_nlms.score_block(te_pert)
        assert np.all(np.isfinite(sa)) and info_a["max_abs_w"] <= 2.5 + 1e-12
        assert np.array_equal(sa[:90], sb[:90])

    # Shared Phase-1 checkpoint parity + zero self-leakage Jacobian + strict causality for neural controls
    p1_src = TwoPopNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12)
    p1_src.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=5, p2_epochs=5, seed=42)

    m_fwp = BoundedDeltaFWP(input_dim=5, d_node=8, d_ca3=12, w_max=2.5)
    m_fwp.fit_two_phase(tr_w, sel_w, q_w, dev, p2_epochs=6, seed=42, phase1_source=p1_src)

    m_sp = SinglePopPlasticBTSP(input_dim=5, d_node=8, d_ca3=12, w_max=2.5)
    m_sp.fit_two_phase(tr_w, sel_w, q_w, dev, p2_epochs=6, seed=42, phase1_source=p1_src)

    for m in (m_fwp, m_sp):
        assert torch.equal(m.backbone.w_base, p1_src.w_base)
        assert torch.equal(m.backbone.ch_emb, p1_src.ch_emb)
        x = torch.randn(2, 10, 5, requires_grad=True)
        _, _, phi = m.backbone.encode_ca3(x)
        for k in range(5):
            gk = torch.autograd.grad(phi[:, :, k, :].sum(), x, retain_graph=True)[0]
            assert float(gk[:, :, k].abs().max().item()) < 1e-12
        sa, info_a = m.score_block(te_w)
        sb, _ = m.score_block(te_pert)
        assert np.all(np.isfinite(sa)) and np.array_equal(sa[:90], sb[:90])
        assert info_a["max_abs_w"] <= m.w_max + 1e-6 if isinstance(m, BoundedDeltaFWP) else info_a["max_abs_w"] <= m.w_bound_ + 1e-6

    assert m_sp.param_count() == int(sum(p.numel() for p in p1_src.parameters()))
    assert m_fwp.param_count() == m_fwp.phase1_param_count()

    # Univariate K=1 strict causality & finite stability
    rng = np.random.default_rng(43)
    t_ax = np.arange(900, dtype=np.float64)
    s1 = (np.sin(2.0 * np.pi * t_ax / 70.0) + 0.05 * rng.normal(size=900))[:, None]
    tr1, sel1, q1 = _make_wins(s1[:380], 8), _make_wins(s1[310:530], 1), _make_wins(s1[480:690], 1)
    te1 = _make_wins(s1[630:], 1)[:180]
    te1_pert = te1.copy()
    te1_pert[85:] += 9.0

    p1_u = TwoPopNeuralBTSPModel(input_dim=1, d_node=8, d_ca3=12)
    p1_u.fit_two_phase(tr1, sel1, q1, dev, p1_epochs=4, p2_epochs=1, seed=42)
    for m1 in (
        BoundedRefNLMS(1, w_max=2.5, use_competition=True),
        BoundedDeltaFWP(1, d_node=8, d_ca3=12, w_max=2.5),
        SinglePopPlasticBTSP(1, d_node=8, d_ca3=12, w_max=2.5),
    ):
        if isinstance(m1, BoundedRefNLMS):
            m1.fit(tr1, sel1, q1)
        else:
            m1.fit_two_phase(tr1, sel1, q1, dev, p2_epochs=4, seed=42, phase1_source=p1_u)
        s1a, _ = m1.score_block(te1)
        s1b, _ = m1.score_block(te1_pert)
        assert len(s1a) == len(te1) and np.all(np.isfinite(s1a))
        assert np.array_equal(s1a[:85], s1b[:85])


def test_single_pop_genuinely_mutates_and_forgets_w_base() -> None:
    """SinglePopPlasticBTSP has no frozen y_base fallback: W(t) decays toward 0 and forgets Regime A."""
    rng = np.random.default_rng(53)
    k_ch, d_ca3, w_max = 4, 8, 2.5
    w_init = np.full((k_ch, d_ca3), 0.8, dtype=np.float64)
    b_init = np.full(k_ch, 0.5, dtype=np.float64)

    # 1. Pure decay test: with zero presynaptic drive (phi=0) and y_ec3=b(t) matching or zero drive,
    #    setting y_ec3=0, phi=0 causes b(t) to decay toward 0 and W(t) to decay strictly toward 0 via (1-rho)^t.
    n_steps = 250
    phi_zero = np.zeros((n_steps, k_ch, d_ca3), dtype=np.float64)
    y_zero = np.zeros((n_steps, k_ch), dtype=np.float64)
    rho = 0.02
    _, _, _, _, drift_pl = _single_pop_btsp_rollout_numba(
        y_zero, phi_zero, w_init, b_init, np.full(k_ch, 0.5), 0.5, np.full(d_ca3, 0.5), 0.2, 0.0, rho, w_max, True
    )
    _, _, _, _, drift_nopl = _single_pop_btsp_rollout_numba(
        y_zero, phi_zero, w_init, b_init, np.full(k_ch, 0.5), 0.5, np.full(d_ca3, 0.5), 0.2, 0.0, rho, w_max, False
    )
    assert drift_nopl == 0.0
    # After 245 steps at rho=0.02, (1-0.02)^245 < 0.01, so W(T) decayed almost completely to 0 -> drift ~ ||W_0, b_0||_F
    init_norm = float(np.sqrt(np.sum(w_init ** 2) + np.sum(b_init ** 2)))
    assert drift_pl > 0.90 * init_norm

    # 2. Regime A -> B -> A forgetting test: after adapting to shifted Regime B, returning to Regime A
    #    yields a much larger immediate residual than frozen W_base (proving W_base was overwritten).
    phi_a = rng.normal(0.0, 0.6, size=(200, k_ch, d_ca3))
    y_a = np.einsum("kd,tkd->tk", w_init, phi_a) + b_init[None, :]
    phi_b = rng.normal(0.0, 0.6, size=(400, k_ch, d_ca3))
    y_b = -np.einsum("kd,tkd->tk", w_init, phi_b) - b_init[None, :] + 1.5
    phi_ret = rng.normal(0.0, 0.6, size=(50, k_ch, d_ca3))
    y_ret = np.einsum("kd,tkd->tk", w_init, phi_ret) + b_init[None, :]

    phi_seq = np.concatenate([phi_a, phi_b, phi_ret], axis=0)
    y_seq = np.concatenate([y_a, y_b, y_ret], axis=0)
    de_sp, _, _, _, drift_aba = _single_pop_btsp_rollout_numba(
        y_seq, phi_seq, w_init, b_init, np.full(k_ch, 0.85), 0.85, np.full(d_ca3, 0.8), 0.4, 0.1, 0.0005, w_max, True
    )
    assert drift_aba > 1.0
    # At t=0..4, W(0)=W_base matches Regime A identically; during initial Regime A residual remains tiny
    assert float(np.mean(de_sp[:5] ** 2)) < 1e-24
    assert float(np.mean(de_sp[:100] ** 2)) < 0.05
    # Immediately upon returning to Regime A (steps 600..610), sole store was overwritten by B -> large residual burst!
    assert float(np.mean(de_sp[600:610] ** 2)) > 1.0
