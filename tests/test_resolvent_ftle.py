"""Exact autograd verification, Cauchy-Stokes/Ducros/Non-Normal identities, and causality tests."""

from __future__ import annotations

import numpy as np
import torch

from src.models.open_fluid.visco_frontend import ALARM_SENTINEL
from src.models.resolvent_ftle import (
    ResolventFTLEProbeSuite,
    UnconstrainedFlowConvWithJacobian,
)


def test_analytic_jacobian_matches_autograd_exact() -> None:
    """Analytic vectorized d g_t / d x_t must match torch.autograd.functional.jacobian to <1e-5."""
    torch.manual_seed(42)
    k_s, t_len = 7, 24
    net = UnconstrainedFlowConvWithJacobian(k_s, hidden=16, zero_init=False).eval()
    x = torch.randn(1, t_len, k_s, dtype=torch.float32)
    g, j_analytic = net.forward_with_jacobian(x)

    # Check 5 distinct timesteps across the sequence against exact autograd Jacobian
    for t_idx in (0, 5, 11, 17, 23):
        def _fn(xt_vec: torch.Tensor) -> torch.Tensor:
            x_mod = x.clone()
            x_mod[0, t_idx, :] = xt_vec
            return net(x_mod)[0, t_idx, :]

        j_auto = torch.autograd.functional.jacobian(_fn, x[0, t_idx, :].detach().clone())
        err = float(torch.max(torch.abs(j_analytic[0, t_idx] - j_auto)).item())
        assert err < 1e-5, f"t={t_idx}: analytic vs autograd Jacobian error={err}"


def test_cauchy_stokes_ducros_and_nonnormal_identities() -> None:
    """Verify exact Ducros [0, 1] limits and non-normal transient growth abscissa > 0."""
    # 1. Pure rotation (skew): dilatation == 0, Ducros == 0, non-normality == 0, abscissa == 0
    rot = np.array([[0.0, -2.0], [2.0, 0.0]])
    s_r = 0.5 * (rot + rot.T)
    om_r = 0.5 * (rot - rot.T)
    tr_r = np.trace(rot)
    duc_r = (tr_r**2) / (tr_r**2 + np.sum(om_r**2) + 1e-12)
    comm_r = np.linalg.norm(rot @ rot.T - rot.T @ rot, "fro")
    assert abs(duc_r) < 1e-12 and comm_r < 1e-12 and abs(np.linalg.eigvalsh(s_r)[-1]) < 1e-12

    # 2. Pure isotropic expansion: Ducros -> 1, non-normality == 0
    exp_m = 3.0 * np.eye(4)
    om_e = 0.5 * (exp_m - exp_m.T)
    tr_e = np.trace(exp_m)
    duc_e = (tr_e**2) / (tr_e**2 + np.sum(om_e**2) + 1e-12)
    assert abs(duc_e - 1.0) < 1e-9

    # 3. Canonical non-normal open shear operator: eigenvalues (-1, -1) < 0 yet numerical abscissa > 0!
    shear = np.array([[-1.0, 6.0], [0.0, -1.0]])
    eigs = np.linalg.eigvals(shear)
    assert np.all(np.real(eigs) < 0.0)
    s_s = 0.5 * (shear + shear.T)
    absc_s = float(np.linalg.eigvalsh(s_s)[-1])
    comm_s = float(np.linalg.norm(shear @ shear.T - shear.T @ shear, "fro"))
    assert absc_s == 2.0 and comm_s > 0.0


def test_strict_causality_offset_invariance_and_nan_guard() -> None:
    """Verify 0.0 causality diff, +1e7 float64 DC-offset invariance, dead-col mask, and 1e37/NaN guard."""
    rng = np.random.default_rng(42)
    t_fit, t_te, k_ch = 320, 200, 7
    x_fit = np.cumsum(rng.normal(0.0, 0.2, size=(t_fit, k_ch)), axis=0) + rng.normal(0.0, 1.0, size=(t_fit, k_ch))
    x_te = np.cumsum(rng.normal(0.0, 0.2, size=(t_te, k_ch)), axis=0) + rng.normal(0.0, 1.0, size=(t_te, k_ch))
    # Col 6 permanently dead NaN (like swan:sf)
    x_fit[:, 6] = np.nan
    x_te[:, 6] = np.nan

    suite = ResolventFTLEProbeSuite(
        hidden=16, epochs=3, batch_size=32, max_train_chunks=64, seed=42, device="cpu"
    ).fit(x_fit)

    arms_orig, _ = suite.score_all_arms(x_te)
    t_cut = 110
    x_mod = x_te.copy()
    x_mod[t_cut:, :6] += 40.0
    arms_mod, _ = suite.score_all_arms(x_mod)

    x_shift = x_te.copy()
    x_shift[:, :6] += 1e7
    arms_shift, _ = suite.score_all_arms(x_shift)

    x_bad = x_te.copy()
    x_bad[60, 0] = np.nan
    x_bad[90, 1] = 1e37
    arms_bad, _ = suite.score_all_arms(x_bad)

    for name in ResolventFTLEProbeSuite.ARM_NAMES:
        s0 = arms_orig[name]
        assert np.all(np.isfinite(s0)) and float(np.max(s0)) < ALARM_SENTINEL * 0.1
        c_diff = float(np.max(np.abs(s0[:t_cut] - arms_mod[name][:t_cut])))
        assert c_diff < 1e-5, f"{name} causality diff={c_diff}"
        sh_diff = float(np.max(np.abs(s0 - arms_shift[name])))
        assert sh_diff < 1e-3, f"{name} +1e7 offset diff={sh_diff}"
        assert arms_bad[name][60] >= ALARM_SENTINEL * 0.99
        assert arms_bad[name][90] >= ALARM_SENTINEL * 0.99


def test_sliding_linear_sornette_matches_exact_reference() -> None:
    """Batched O(1)-RAM Sornette solver must match exact window-by-window linear solve to <1e-10."""
    from src.models.resolvent_ftle.invariants import sliding_linear_nonnormal_sornette

    rng = np.random.default_rng(7)
    xc = rng.normal(0.0, 1.0, size=(90, 5))
    win, ridge = 16, 1e-2
    got = sliding_linear_nonnormal_sornette(xc, win=win, ridge=ridge)
    eye = np.eye(5) * ridge
    for t in (1, 15, 16, 40, 89):
        s0 = max(0, t - win)
        xw = xc[s0:t]
        dxw = xc[s0 + 1 : t + 1] - xc[s0:t]
        cnt = float(t - s0)
        a_t = np.linalg.solve(((xw.T @ xw) / cnt + eye).T, ((dxw.T @ xw) / cnt).T).T
        comm = a_t @ a_t.T - a_t.T @ a_t
        nn = np.sqrt(np.linalg.norm(comm, "fro") + 1e-12) / (np.linalg.norm(a_t, "fro") + 1e-4)
        absc = float(np.linalg.eigvalsh(0.5 * (a_t + a_t.T))[-1])
        ref = float(nn + max(absc, 0.0))
        assert abs(got[t] - ref) < 1e-10, f"t={t}: got={got[t]} ref={ref}"
