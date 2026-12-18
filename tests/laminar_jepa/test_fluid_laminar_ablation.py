"""Unit tests for Fluid-Dynamics Laminar-JEPA ablation modules (Ideas 1, 2, 3)."""

from __future__ import annotations

import numpy as np
import torch

from src.config import CSMConfig
from src.models.fluid_laminar_jepa import (
    DissipativeFlowPredictor,
    FluidFlowLaminarJEPAModel,
    build_fluid_laminar_model,
)
from src.scoring.fluid_monitors import (
    CrossScaleCascadeMonitor,
    LocalReynoldsMonitor,
    LocalReynoldsPanel,
    ReynoldsSPDMonitor,
    compute_dyadic_shell_energies,
)
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def test_dissipative_flow_viscous_spd_and_contractivity() -> None:
    torch.manual_seed(42)
    pred = DissipativeFlowPredictor(latent_dim=8, hidden_dim=16, num_horizons=3, nu_min=0.05)

    d_mat = pred.viscous_matrix()
    assert torch.allclose(d_mat, d_mat.T, atol=1e-6)
    evals = torch.linalg.eigvalsh(d_mat)
    assert float(evals.min().item()) >= 0.05 - 1e-6

    s_mat = pred.circulation_matrix()
    assert torch.allclose(s_mat + s_mat.T, torch.zeros_like(s_mat), atol=1e-6)

    diag = pred.spectral_diagnostics()
    assert diag["visc_min"] >= 0.05 - 1e-6
    assert diag["contraction_max"] < 1.0


def test_fluid_flow_model_forward_grad_and_diagnostics() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cpu")
    model = build_fluid_laminar_model(input_dim=6, variant="FluidFlow_JEPA", device=dev, latent_dim=8, predictor_hidden_dim=16)
    assert isinstance(model, FluidFlowLaminarJEPAModel)

    ctx = torch.randn(4, 32, 6)
    tgt = torch.randn(4, 16, 6)
    z_ctx, z_tgt, z_pred, z_sub_pred, z_sub_tgt = model.forward(ctx, tgt)
    assert z_ctx.shape == (4, 8)
    assert z_tgt is not None and z_tgt.shape == (4, 8)
    assert z_pred.shape == (4, 8)
    assert z_sub_pred.shape == (4, 3, 8)
    assert z_sub_tgt is not None and z_sub_tgt.shape == (4, 3, 8)

    loss, metrics = model.compute_objective(ctx, tgt, CSMConfig())
    assert torch.isfinite(loss)
    assert np.isfinite(metrics["loss"])
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.predictor.parameters())
    assert has_grad

    win = np.random.randn(10, 48, 6).astype(np.float32)
    model.fit_resolvent_whitening(win, context_len=32, batch_size=5)
    diag = model.extract_flow_diagnostics(win, context_len=32, batch_size=5)
    assert diag["raw"].shape == (10, 3, 8)
    assert diag["white"].shape == (10, 3, 8)
    assert diag["visc_energy"].shape == (10,)
    assert diag["adv_energy"].shape == (10,)
    assert diag["ftle"].shape == (10,)
    for arr in diag.values():
        assert np.all(np.isfinite(arr))


def test_local_reynolds_positivity_and_causality() -> None:
    rng = np.random.default_rng(42)
    n_ref, n_test, m_cnt, dim = 60, 40, 3, 8
    ref_a = 0.2 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    ref_b = 0.2 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    diag_a = {
        "visc_energy": 0.5 + 0.05 * rng.random(n_ref).astype(np.float32),
        "ftle": 0.1 * rng.standard_normal(n_ref).astype(np.float32),
    }
    diag_b = {
        "visc_energy": 0.5 + 0.05 * rng.random(n_ref).astype(np.float32),
        "ftle": 0.1 * rng.standard_normal(n_ref).astype(np.float32),
    }

    te_ew = 0.2 * rng.standard_normal((n_test, m_cnt, dim)).astype(np.float32)
    diag_te = {
        "visc_energy": 0.5 + 0.05 * rng.random(n_test).astype(np.float32),
        "ftle": 0.1 * rng.standard_normal(n_test).astype(np.float32),
    }
    te_ew_pert = te_ew.copy()
    te_ew_pert[20:] += 5.0
    diag_pert = {k: v.copy() for k, v in diag_te.items()}
    diag_pert["ftle"][20:] += 3.0

    for clamp in (False, True):
        mon = LocalReynoldsMonitor(causal_clamp=clamp).fit(ref_a, ref_b, diag_a, diag_b)
        s0 = mon.score_windows(te_ew, diag_te)
        s1 = mon.score_windows(te_ew_pert, diag_pert)
        assert s0.shape == (n_test,)
        assert np.all(np.isfinite(s0)) and np.all(s0 >= 0.0)
        assert np.allclose(s0[:20], s1[:20], atol=1e-6)
        assert np.mean(s1[20:]) > np.mean(s0[20:])


def test_cross_scale_cascade_separates_impulse_from_ramp_and_causality() -> None:
    rng = np.random.default_rng(42)
    n_ref, n_test, m_cnt, dim = 80, 40, 3, 8
    ref_a = 0.15 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    ref_b = 0.15 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    win_a = 0.15 * rng.standard_normal((n_ref, 32, 4)).astype(np.float32)
    win_b = 0.15 * rng.standard_normal((n_ref, 32, 4)).astype(np.float32)
    sh_a = compute_dyadic_shell_energies(win_a, device=torch.device("cpu"))
    sh_b = compute_dyadic_shell_energies(win_b, device=torch.device("cpu"))

    # Fine-horizon / high-frequency impulse vs coherent coarse drift
    ew_fine = 0.15 * rng.standard_normal((n_test, m_cnt, dim)).astype(np.float32)
    ew_fine[20:, 0, :] += 2.5
    win_fine = 0.15 * rng.standard_normal((n_test, 32, 4)).astype(np.float32)
    win_fine[20:, ::2, :] += 3.0
    win_fine[20:, 1::2, :] -= 3.0
    sh_fine = compute_dyadic_shell_energies(win_fine, device=torch.device("cpu"))

    ew_coarse = ew_fine.copy()
    ew_coarse[20:, 0, :] = 0.15 * rng.standard_normal((20, dim)).astype(np.float32)
    ew_coarse[20:, 2, :] += 2.5
    win_coarse = 0.15 * rng.standard_normal((n_test, 32, 4)).astype(np.float32)
    win_coarse[20:] += np.linspace(0.0, 2.5, 32, dtype=np.float32)[None, :, None]
    sh_coarse = compute_dyadic_shell_energies(win_coarse, device=torch.device("cpu"))

    for mode in ("pure_ratio", "flux_energy", "cascade_reltrans"):
        mon = CrossScaleCascadeMonitor(mode=mode).fit(ref_a, ref_b, sh_a, sh_b)
        s_fine = mon.score_windows(ew_fine, sh_fine)
        s_coarse = mon.score_windows(ew_coarse, sh_coarse)
        assert np.all(np.isfinite(s_fine)) and np.all(np.isfinite(s_coarse))
        # Causality: prefix before t=20 unaffected by perturbation at t>=20
        ew_base = ew_fine.copy()
        ew_base[20:] = 0.15 * rng.standard_normal((20, m_cnt, dim)).astype(np.float32)
        sh_base = compute_dyadic_shell_energies(0.15 * rng.standard_normal((n_test, 32, 4)).astype(np.float32), device=torch.device("cpu"))
        ew_base[:20] = ew_fine[:20]
        sh_base[:20] = sh_fine[:20]
        s_base = mon.score_windows(ew_base, sh_base)
        assert np.allclose(s_fine[:20], s_base[:20], atol=1e-5)
        if mode in ("pure_ratio", "flux_energy"):
            assert float(np.mean(s_fine[20:])) > float(np.mean(s_coarse[20:]))


def test_reynolds_spd_pythagorean_bw_and_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    n_ref, n_test, m_cnt, dim = 80, 40, 3, 8
    ref_a = 0.25 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    ref_b = 0.25 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    te_ew = 0.25 * rng.standard_normal((n_test, m_cnt, dim)).astype(np.float32)

    mon = ReynoldsSPDMonitor(mode="log_euc_clamped", ridge=0.1, device=torch.device("cpu")).fit(ref_a, ref_b)
    dec = mon.decompose_log_euc(te_ew, static=False)
    assert np.allclose(dec["total"] ** 2, dec["iso"] ** 2 + dec["dev"] ** 2, atol=1e-4, rtol=1e-4)

    # Exact isotropic scaling invariance on R -> c * R (using static logm decomposition with tiny ridge)
    mon_iso = ReynoldsSPDMonitor(mode="log_euc_static", ridge=1e-6, device=torch.device("cpu")).fit(ref_a, ref_b)
    r_base = mon_iso._sliding_reynolds_cov(te_ew)
    l_base = mon_iso._mats_to_vec(mon_iso._batched_spd_logm(r_base)).astype(np.float64)
    l_scaled = mon_iso._mats_to_vec(mon_iso._batched_spd_logm(2.0 * r_base)).astype(np.float64)
    assert mon_iso.l0_vec_ is not None and mon_iso.diag_mask_ is not None
    d_base = l_base - mon_iso.l0_vec_[None, :]
    d_scaled = l_scaled - mon_iso.l0_vec_[None, :]
    tot_b = np.linalg.norm(d_base, axis=1)
    iso_b = np.abs(d_base[:, mon_iso.diag_mask_].sum(axis=1)) / np.sqrt(float(dim))
    dev_b = np.sqrt(np.maximum(0.0, tot_b ** 2 - iso_b ** 2))
    tot_s = np.linalg.norm(d_scaled, axis=1)
    iso_s = np.abs(d_scaled[:, mon_iso.diag_mask_].sum(axis=1)) / np.sqrt(float(dim))
    dev_s = np.sqrt(np.maximum(0.0, tot_s ** 2 - iso_s ** 2))
    assert np.allclose(dev_b, dev_s, atol=1e-4)

    # Bures-Wasserstein non-negativity and identity check
    mon_bw = ReynoldsSPDMonitor(mode="bures_wass", ridge=0.1, device=torch.device("cpu")).fit(ref_a, ref_b)
    assert mon_bw.r0_ is not None
    d_bw_self = mon_bw._batched_bures_wasserstein(np.repeat(mon_bw.r0_[None, :, :], 4, axis=0))
    assert np.all(d_bw_self < 1e-4)
    s_bw = mon_bw.score_windows(te_ew)
    assert np.all(np.isfinite(s_bw)) and np.all(s_bw >= 0.0)

    # Strict causality for clamped log-Euclidean
    te_pert = te_ew.copy()
    te_pert[20:] += 4.0
    s_c0 = mon.score_windows(te_ew)
    s_c1 = mon.score_windows(te_pert)
    assert np.allclose(s_c0[:20], s_c1[:20], atol=1e-5)
    assert float(np.mean(s_c1[20:])) > float(np.mean(s_c0[20:]))


def test_local_reynolds_panel_invariance_and_causality() -> None:
    rng = np.random.default_rng(42)
    n_ref, n_test, m_cnt, dim = 60, 40, 3, 8
    ref_a = 0.2 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    ref_b = 0.2 * rng.standard_normal((n_ref, m_cnt, dim)).astype(np.float32)
    te_ew = 0.2 * rng.standard_normal((n_test, m_cnt, dim)).astype(np.float32)

    const_v = 0.5
    diag_const_a = {"visc_energy": np.full(n_ref, const_v, dtype=np.float32), "ftle": np.zeros(n_ref, dtype=np.float32)}
    diag_const_b = {"visc_energy": np.full(n_ref, const_v, dtype=np.float32), "ftle": np.zeros(n_ref, dtype=np.float32)}
    diag_const_te = {"visc_energy": np.full(n_test, const_v, dtype=np.float32), "ftle": np.zeros(n_test, dtype=np.float32)}

    re_panel = LocalReynoldsPanel().fit(ref_a, ref_b, diag_const_a, diag_const_b)
    rel_panel = RelationalTransitionDialPanel().fit(ref_a, ref_b)
    s_re = re_panel.score_windows(te_ew, diag_const_te)
    s_rel = rel_panel.score_windows(te_ew)
    assert np.all(np.isfinite(s_re)) and np.all(s_re >= 0.0)
    assert np.allclose(s_re, s_rel, atol=1e-5)

    # Strict causality: perturbing t >= 20 leaves t < 20 untouched
    te_pert = te_ew.copy()
    te_pert[20:] += 3.5
    diag_pert = {k: v.copy() for k, v in diag_const_te.items()}
    diag_pert["ftle"][20:] += 2.0
    diag_pert["visc_energy"][20:] *= 0.1
    s_pert = re_panel.score_windows(te_pert, diag_pert)
    assert np.allclose(s_re[:20], s_pert[:20], atol=1e-6)
    assert float(np.mean(s_pert[20:])) > float(np.mean(s_re[20:]))

    # Higher FTLE or lower viscous damping amplifies score on an elevated residual
    te_elev = te_ew.copy()
    te_elev[20:] += 1.5
    s_elev_base = re_panel.score_windows(te_elev, diag_const_te)
    diag_ftle = {k: v.copy() for k, v in diag_const_te.items()}
    diag_ftle["ftle"][20:] = 1.5
    s_elev_ftle = re_panel.score_windows(te_elev, diag_ftle)
    assert float(np.mean(s_elev_ftle[20:])) > float(np.mean(s_elev_base[20:]))

    diag_lowv = {k: v.copy() for k, v in diag_const_te.items()}
    diag_lowv["visc_energy"][20:] = 0.05
    s_elev_lowv = re_panel.score_windows(te_elev, diag_lowv)
    assert float(np.mean(s_elev_lowv[20:])) > float(np.mean(s_elev_base[20:]))
