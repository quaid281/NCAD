"""Mathematical & invariance tests for Proposal 1 v3 (Helmholtz-Decoupled Dilatation + Bulk Barotropic Energy)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.models.open_fluid.visco_frontend import ALARM_SENTINEL
from src.models.quantile_fluid import (
    BrenierContinuityNet,
    QuantileFluidProbeSuite,
    UnconstrainedQuantileNet,
    barotropic_free_energy_np,
    barotropic_free_energy_torch,
    propagate_dilatation_tau_np,
    propagate_dilatation_tau_torch,
    reconstruct_brenier_quantiles_torch,
)


def test_brenier_dilatation_monotonicity_and_zero_init_continuity() -> None:
    """Dilatation continuity must guarantee exact dQ/du >= 0 and exact identity tau_hat == tau_prev at theta == 0."""
    torch.manual_seed(42)
    tau_prev = torch.rand(2, 10, 4, 8) + 1e-4
    tau_fl = torch.full((1, 1, 4, 1), 1e-3)
    # Zero dilatation -> exact identity continuity (fixes v1 Bug #1!)
    tau_0, _ = propagate_dilatation_tau_torch(tau_prev, torch.zeros_like(tau_prev), tau_fl)
    assert float(torch.max(torch.abs(tau_0 - tau_prev)).item()) < 1e-6

    # Arbitrary large negative/positive dilatation -> strictly non-negative tau_hat and monotone Q_hat
    net = BrenierContinuityNet(k_s=4, n_int=8, hidden=16)
    with torch.no_grad():
        net.head_theta.weight.normal_(0.0, 5.0)
    _, _, theta = net(torch.randn(2, 10, 12), torch.randn(2, 10, 4))
    assert float(torch.max(torch.abs(theta)).item()) <= 0.5 + 1e-6
    tau_hat, tilde_hat = propagate_dilatation_tau_torch(tau_prev, 10.0 * theta, tau_fl)
    assert torch.all(tau_hat >= 0.0) and torch.all(tilde_hat > 0.0)
    q_rec = reconstruct_brenier_quantiles_torch(torch.randn(2, 10, 4), tau_hat)
    assert torch.all(q_rec[..., 1:] - q_rec[..., :-1] >= -1e-6)

    # Barotropic Helmholtz free energy: exact 0 at equilibrium, blows up for both compression & rarefaction
    eq = np.array([1.0, 1.0, 1.0])
    obs = np.array([1.0, 0.01, 20.0])
    f_b = barotropic_free_energy_np(obs, eq, tau_floor=1e-6)
    assert abs(f_b[0]) < 1e-12 and f_b[1] > 3.5 and f_b[2] > 15.0

    # Torch vs NumPy dilatation step exact float32 parity
    tau_hat_np = propagate_dilatation_tau_np(
        tau_prev.numpy(), (10.0 * theta).detach().numpy(), tau_fl.numpy()
    )
    assert np.allclose(tau_hat.detach().numpy(), tau_hat_np, rtol=1e-5, atol=1e-6)


def test_helmholtz_advection_dilatation_decoupling_and_param_parity() -> None:
    """Verify exact d(L_baro)/d(adv_params) == 0 and parameter parity with UnconstrainedQuantileNet."""
    for k in (1, 10, 60):
        p_bren = sum(p.numel() for p in BrenierContinuityNet(k, 8, hidden=48).parameters())
        p_sq = sum(p.numel() for p in UnconstrainedQuantileNet(k, 9, hidden=48).parameters())
        assert p_bren <= p_sq, f"Brenier ({p_bren}) exceeded StripQ ({p_sq}) at K={k}"

    torch.manual_seed(42)
    b, t_len, k_s, n_int = 2, 20, 4, 8
    net = BrenierContinuityNet(k_s=k_s, n_int=n_int, hidden=16)
    with torch.no_grad():
        for hd in (net.head_front, net.head_med, net.head_theta):
            hd.weight.normal_(0.0, 0.2)
    feat = torch.randn(b, t_len, 3 * k_s)
    x_raw = torch.randn(b, t_len, k_s)
    tau_obs = torch.rand(b, t_len, k_s, n_int) + 0.05
    tau_fl = torch.full((1, 1, k_s, 1), 0.01)

    gf, gm, th = net(feat, x_raw)
    int_th = torch.zeros_like(th)
    int_th[:, 1:] = torch.cumsum(th[:, :-1], dim=1)
    _, tilde_hat = propagate_dilatation_tau_torch(tau_obs[:, :-4], int_th[:, 4:] - int_th[:, :-4], tau_fl)
    l_baro = barotropic_free_energy_torch(tau_obs[:, 4:] + tau_fl, tilde_hat, tau_floor=0.0).mean()

    adv_params = list(net.adv_conv1.parameters()) + list(net.adv_conv2.parameters()) + list(net.head_front.parameters()) + list(net.head_med.parameters())
    dil_params = list(net.dil_conv1.parameters()) + list(net.dil_conv2.parameters()) + list(net.head_theta.parameters())
    g_adv = torch.autograd.grad(l_baro, adv_params, allow_unused=True, retain_graph=True)
    g_dil = torch.autograd.grad(l_baro, dil_params, retain_graph=True)
    assert all(g is None for g in g_adv), "Barotropic loss leaked gradients into advection trunk!"
    assert sum(float(g.abs().sum().item()) for g in g_dil) > 0.0
    g_front = torch.autograd.grad((gf ** 2).mean() + (gm ** 2).mean(), adv_params)
    assert sum(float(g.abs().sum().item()) for g in g_front) > 0.0


def test_scale_free_slow_fluid_freeze_detection() -> None:
    """Scale-free barotropic mask must catch BOTH shocks AND slow smooth GHL-like freezes (med_tot ~ 5e-4!)."""
    rng = np.random.default_rng(7)
    t_fit, t_te, k_ch = 900, 600, 5
    t_arr = np.arange(t_fit + t_te, dtype=np.float64)
    # Channel 0: fast continuous oscillation; Channel 1: VERY slow smooth GHL-like fluid (spread < 1e-3 over W=32!)
    fast = np.sin(0.11 * t_arr) + rng.normal(0.0, 0.35, t_fit + t_te)
    slow = np.sin(0.002 * t_arr) + rng.normal(0.0, 2e-4, t_fit + t_te)
    rest = rng.normal(0.0, 0.5, (t_fit + t_te, k_ch - 2))
    base = np.column_stack([fast, slow, rest])
    x_fit = base[:t_fit].copy()
    x_te = base[t_fit:].copy()

    # Anomaly 1: +6sigma shock on fast channel 0
    x_te[160:190, 0] += 6.0
    # Anomaly 2: complete freeze on slow GHL-like channel 1
    x_te[360:480, 1] = x_te[359, 1]

    suite = QuantileFluidProbeSuite(
        fluid_win=24, center_win=32, horizons=(1, 8, 32), hidden=24, epochs=5, batch_size=32, max_train_chunks=96, seed=42, device="cpu"
    ).fit(x_fit)
    assert suite.cont_fluid_mask_ is not None and bool(suite.cont_fluid_mask_[1]), "Slow continuous channel was masked out!"
    arms = suite.score_all_arms(x_te)
    s_coupled = arms["BrenierDilat_Coupled"]

    nom_mask = np.zeros(t_te, dtype=bool)
    nom_mask[80:145] = True
    nom_mask[220:330] = True
    nom_mask[520:590] = True
    sh_idx = np.concatenate([np.where(nom_mask)[0], np.arange(160, 190)])
    sh_y = np.concatenate([np.zeros(nom_mask.sum()), np.ones(30)])
    fr_idx = np.concatenate([np.where(nom_mask)[0], np.arange(385, 480)])
    fr_y = np.concatenate([np.zeros(nom_mask.sum()), np.ones(95)])

    shock_auc = float(roc_auc_score(sh_y, s_coupled[sh_idx]))
    freeze_auc = float(roc_auc_score(fr_y, s_coupled[fr_idx]))
    assert shock_auc > 0.90, f"Shock AUROC={shock_auc}"
    assert freeze_auc > 0.90, f"Slow GHL-like freeze AUROC={freeze_auc}"


def test_strict_causality_offset_invariance_dead_col_and_nan_guard() -> None:
    """Verify exact causality (<1e-5), +1e7 float64 offset invariance (<1e-3), dead-NaN mask, and active NaN/1e37 guard."""
    rng = np.random.default_rng(42)
    t_fit, t_te, k_ch = 360, 220, 6
    x_fit = np.cumsum(rng.normal(0.0, 0.2, (t_fit, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_fit, k_ch))
    x_te = np.cumsum(rng.normal(0.0, 0.2, (t_te, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_te, k_ch))
    x_fit[:, 5] = np.nan
    x_te[:, 5] = np.nan

    suite = QuantileFluidProbeSuite(
        fluid_win=24, center_win=32, horizons=(1, 8, 32), hidden=16, epochs=3, batch_size=32, max_train_chunks=48, seed=42, device="cpu"
    ).fit(x_fit)

    a0 = suite.score_all_arms(x_te)
    t_cut = 120
    x_mod = x_te.copy()
    x_mod[t_cut:, :5] += 50.0
    a_mod = suite.score_all_arms(x_mod)

    x_sh = x_te.copy()
    x_sh[:, :5] += 1e7
    a_sh = suite.score_all_arms(x_sh)

    x_bad = x_te.copy()
    x_bad[70, 0] = np.nan
    x_bad[100, 1] = 1e37
    a_bad = suite.score_all_arms(x_bad)

    for name in QuantileFluidProbeSuite.ARM_NAMES:
        s0 = a0[name]
        assert np.all(np.isfinite(s0)) and float(np.max(s0)) < ALARM_SENTINEL * 0.1
        c_diff = float(np.max(np.abs(s0[:t_cut] - a_mod[name][:t_cut])))
        assert c_diff < 1e-5, f"{name} causality diff={c_diff}"
        sh_diff = float(np.max(np.abs(s0 - a_sh[name])))
        assert sh_diff < 1e-3, f"{name} +1e7 offset diff={sh_diff}"
        assert a_bad[name][70] >= ALARM_SENTINEL * 0.99
        assert a_bad[name][100] >= ALARM_SENTINEL * 0.99
