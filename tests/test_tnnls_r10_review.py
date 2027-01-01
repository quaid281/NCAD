"""Unit tests for TNNLS Major-Revision (R10) mathematical invariants and causality.

Verifies four core review invariants cleanly and deterministically:
  1. Exact regime-return residual suppression bound ``max_c |c|/(1 + exp(6 c^2))``
     to 1e-12 precision and rollout compliance in both TorchScript and Numba kernels.
  2. Eligibility-trace ablation (``lam_e = 0``) exact instantaneous-feature behavior,
     JIT-vs-Numba parity, and strict prefix causality.
  3. Empirical conformal tail-probability estimator ``p_{t,G} = (1 + #{S_ref >= S_t})/(n + 1)``
     with exact tie conservativeness, strict positivity, single-type collapse, and causality.
  4. Unified exact full-sweep ``exact_pauc_er`` vs. 12-point ``FPR_GRID`` trapezoidal pAUC
     consistency, analytical accuracy, monotonicity, and sub-grid jump sensitivity.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize
import torch

# Preserve canonical package initialization order before scripts.* imports.
import src.models  # noqa: F401
from src.models.ca_neural_btsp import _ca_btsp_rollout_jit, _ca_btsp_rollout_numba

from scripts.alien_cmd.ablate_scoring_dev19 import (
    empirical_upper_pvals,
    fit_all_scoring_heads,
    partition_fiber_base,
    score_all_heads,
)
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er

_TRAPZ = getattr(np, "trapezoid", np.trapz)

EXACT_U_STAR = 0.7388350311316078
EXACT_C_STAR = 0.3509119146670115
EXACT_RETURN_BOUND = 0.1134354145817685


def _grid12_pauc_er(
    scores: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    max_fpr: float,
) -> float:
    """Reference 12-point FPR_GRID trapezoidal pAUC_ER matching common_r6.py."""
    s = np.asarray(scores, dtype=np.float64)
    nom = s[y_tl == 0]
    peaks = np.array([float(np.max(s[a:b])) for a, b in segs], dtype=np.float64)
    xs = [0.0]
    ys = [0.0]
    for f in FPR_GRID:
        if f > max_fpr + 1e-12:
            break
        th = float(np.quantile(nom, 1.0 - f, method="higher"))
        xs.append(float(f))
        ys.append(float(np.mean(peaks > th)))
    return float(_TRAPZ(np.asarray(ys), np.asarray(xs)) / max_fpr)


# ---------------------------------------------------------------------------
# 1. Exact Regime-Return Suppression Bound (max_c |c| / (1 + exp(6 c^2)))
# ---------------------------------------------------------------------------


def test_exact_regime_return_bound_analytical_and_numerical() -> None:
    """Verify exact maximizer and value of max_c |c| / (1 + exp(6 c^2)) to 1e-12."""
    # Unique positive root u* of (2 u - 1) exp(u) = 1
    u_star = optimize.brentq(
        lambda u: (2.0 * u - 1.0) * math.exp(u) - 1.0,
        0.5,
        2.0,
        xtol=1e-15,
        rtol=1e-15,
    )
    c_star = math.sqrt(u_star / 6.0)
    f_val = lambda c: abs(c) / (1.0 + math.exp(6.0 * c * c))
    bound = f_val(c_star)

    # First-order optimality residual at c*
    deriv_at_c = (1.0 + math.exp(6.0 * c_star**2) - 12.0 * (c_star**2) * math.exp(6.0 * c_star**2)) / (
        (1.0 + math.exp(6.0 * c_star**2)) ** 2
    )
    assert abs(deriv_at_c) < 1e-14

    # Algebraic simplification: c* * (2 u* - 1) / (2 u*)
    bound_closed = c_star * (2.0 * u_star - 1.0) / (2.0 * u_star)
    assert abs(bound - bound_closed) < 1e-15
    assert abs(u_star - EXACT_U_STAR) < 1e-12
    assert abs(c_star - EXACT_C_STAR) < 1e-12
    assert abs(bound - EXACT_RETURN_BOUND) < 1e-12

    # Independent bounded scalar minimization confirms global maximum (f(c) to 1e-12; c* to sqrt(eps) ~ 1e-8)
    opt = optimize.minimize_scalar(lambda c: -f_val(c), bounds=(0.0, 10.0), method="bounded", options={"xatol": 1e-14})
    assert abs(opt.x - c_star) < 1e-8
    assert abs(-opt.fun - bound) < 1e-12

    # Dense grid check over negative, near-zero, optimal, and large offsets
    c_grid = np.concatenate([
        np.linspace(-20.0, 20.0, 20001),
        np.array([-c_star, c_star, -1e-6, 0.0, 1e-6, 62.5, -62.5]),
    ])
    vals = np.abs(c_grid) / (1.0 + np.exp(np.minimum(6.0 * c_grid * c_grid, 700.0)))
    assert float(np.max(vals)) <= bound + 1e-15
    assert abs(float(np.max(vals)) - bound) < 1e-12


def test_ca_rollout_respects_regime_return_bound_on_exact_return() -> None:
    """When returning to Regime A (d_st == 0), both JIT and Numba obey |d_eff| <= bound."""
    rng = np.random.default_rng(42)
    n_adapt, n_ret, k_ch, d_ca3 = 80, 40, 4, 6
    n_steps = n_adapt + n_ret

    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3)).astype(np.float64)
    y_base = np.zeros((n_steps, k_ch), dtype=np.float64)
    y_ec3 = np.zeros((n_steps, k_ch), dtype=np.float64)
    # Regime B shift during [0, n_adapt), then exact return to Regime A (d_st == 0)
    shifts = np.array([0.4, -1.2, 2.5, -0.35], dtype=np.float64)
    y_ec3[:n_adapt] = shifts[None, :]

    lam_d = np.full(k_ch, 0.5, dtype=np.float64)
    lam_p = 0.4
    lam_e = np.full(d_ca3, 0.3, dtype=np.float64)
    eta = np.full(k_ch, 0.8, dtype=np.float64)
    theta = np.full(k_ch, 0.1, dtype=np.float64)
    rho = 0.001
    w_max = 2.5

    d_eff_nb, _, d_pl_nb, max_w_nb, _ = _ca_btsp_rollout_numba(
        y_ec3, y_base, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True
    )
    d_eff_jit, _, d_pl_jit, max_w_jit, _ = _ca_btsp_rollout_jit(
        torch.from_numpy(y_ec3).unsqueeze(0),
        torch.from_numpy(y_base).unsqueeze(0),
        torch.from_numpy(phi).unsqueeze(0),
        torch.from_numpy(lam_d),
        torch.tensor(lam_p, dtype=torch.float64),
        torch.from_numpy(lam_e),
        torch.from_numpy(eta),
        torch.from_numpy(theta),
        torch.tensor(rho, dtype=torch.float64),
        w_max,
        True,
    )
    d_eff_jit_np = d_eff_jit[0].numpy()
    d_pl_jit_np = d_pl_jit[0].numpy()

    # Confirm plastic weights genuinely adapted during Regime B (non-zero c on return)
    assert max_w_nb > 0.05
    assert abs(max_w_nb - float(max_w_jit.item())) < 1e-12
    assert float(np.max(np.abs(d_eff_nb - d_eff_jit_np))) < 1e-12
    assert float(np.max(np.abs(d_pl_nb[n_adapt:]))) > 0.05

    # On every Regime-A return step (d_st == 0), |d_eff| must be strictly bounded by EXACT_RETURN_BOUND
    ret_eff_nb = np.abs(d_eff_nb[n_adapt:])
    ret_eff_jit = np.abs(d_eff_jit_np[n_adapt:])
    assert float(np.max(ret_eff_nb)) <= EXACT_RETURN_BOUND + 1e-12
    assert float(np.max(ret_eff_jit)) <= EXACT_RETURN_BOUND + 1e-12

    # Verify exact analytical identity d_eff = d_pl / (1 + exp(6 d_pl^2)) at return steps
    expected_ret = d_pl_nb[n_adapt:] / (1.0 + np.exp(6.0 * d_pl_nb[n_adapt:] ** 2))
    assert float(np.max(np.abs(d_eff_nb[n_adapt:] - expected_ret))) < 1e-12


# ---------------------------------------------------------------------------
# 2. Eligibility-Trace Ablation (lam_e = 0) & Strict Causality
# ---------------------------------------------------------------------------


def test_lam_e_zero_is_instantaneous_and_strictly_causal() -> None:
    """When lam_e == 0.0, e_{t,k} = phi_{t,k} with zero memory of prior phi; lam_e > 0 retains history."""
    rng = np.random.default_rng(123)
    n_steps, k_ch, d_ca3 = 32, 3, 5
    t_impulse = 10

    phi_a = rng.normal(0.0, 0.7, size=(n_steps, k_ch, d_ca3)).astype(np.float64)
    phi_b = phi_a.copy()
    # Perturb presynaptic features strictly BEFORE t_impulse while d_st == 0 (so W=0, b=0 up to t_impulse)
    phi_b[:t_impulse] += 3.5

    y_base = np.zeros((n_steps, k_ch), dtype=np.float64)
    y_ec3 = np.zeros((n_steps, k_ch), dtype=np.float64)
    y_ec3[t_impulse:] = 1.8  # Error activates only starting at t_impulse

    lam_d = np.full(k_ch, 0.4, dtype=np.float64)
    lam_p = 0.5
    eta = np.full(k_ch, 0.6, dtype=np.float64)
    theta = np.full(k_ch, 0.2, dtype=np.float64)
    rho = 0.002
    w_max = 2.5

    lam_e_zero = np.zeros(d_ca3, dtype=np.float64)
    d_eff_a0, _, d_pl_a0, _, _ = _ca_btsp_rollout_numba(
        y_ec3, y_base, phi_a, lam_d, lam_p, lam_e_zero, eta, theta, rho, w_max, True
    )
    d_eff_b0, _, d_pl_b0, _, _ = _ca_btsp_rollout_numba(
        y_ec3, y_base, phi_b, lam_d, lam_p, lam_e_zero, eta, theta, rho, w_max, True
    )
    # With lam_e == 0, historical phi[:t_impulse] cannot leak into e[t_impulse:] -> exact 0.0 diff
    assert float(np.max(np.abs(d_eff_a0 - d_eff_b0))) == 0.0
    assert float(np.max(np.abs(d_pl_a0 - d_pl_b0))) == 0.0

    # Verify TorchScript parity under lam_e == 0
    d_eff_j0, _, d_pl_j0, _, _ = _ca_btsp_rollout_jit(
        torch.from_numpy(y_ec3).unsqueeze(0),
        torch.from_numpy(y_base).unsqueeze(0),
        torch.from_numpy(phi_a).unsqueeze(0),
        torch.from_numpy(lam_d),
        torch.tensor(lam_p, dtype=torch.float64),
        torch.from_numpy(lam_e_zero),
        torch.from_numpy(eta),
        torch.from_numpy(theta),
        torch.tensor(rho, dtype=torch.float64),
        w_max,
        True,
    )
    assert float(np.max(np.abs(d_eff_a0 - d_eff_j0[0].numpy()))) < 1e-12
    assert float(np.max(np.abs(d_pl_a0 - d_pl_j0[0].numpy()))) < 1e-12

    # Contrast: with lam_e > 0, historical phi[:t_impulse] persists in e[t_impulse] and changes d_pl
    lam_e_pos = np.full(d_ca3, 0.85, dtype=np.float64)
    _, _, d_pl_ap, _, _ = _ca_btsp_rollout_numba(
        y_ec3, y_base, phi_a, lam_d, lam_p, lam_e_pos, eta, theta, rho, w_max, True
    )
    _, _, d_pl_bp, _, _ = _ca_btsp_rollout_numba(
        y_ec3, y_base, phi_b, lam_d, lam_p, lam_e_pos, eta, theta, rho, w_max, True
    )
    assert float(np.max(np.abs(d_pl_ap - d_pl_bp))) > 1e-3

    # Strict prefix causality under lam_e == 0: +100 perturbation after t0 gives exact 0.0 prefix diff
    t0 = 15
    y_pert = y_ec3.copy()
    phi_pert = phi_a.copy()
    y_pert[t0 + 1 :] += 100.0
    phi_pert[t0 + 1 :] += 100.0
    d_eff_p0, _, d_pl_p0, _, _ = _ca_btsp_rollout_numba(
        y_pert, y_base, phi_pert, lam_d, lam_p, lam_e_zero, eta, theta, rho, w_max, True
    )
    assert float(np.max(np.abs(d_eff_a0[: t0 + 1] - d_eff_p0[: t0 + 1]))) == 0.0
    assert float(np.max(np.abs(d_pl_a0[: t0 + 1] - d_pl_p0[: t0 + 1]))) == 0.0


# ---------------------------------------------------------------------------
# 3. Empirical Tail-Probability Estimator p_{t,G} = (1 + count(>=)) / (n + 1)
# ---------------------------------------------------------------------------


def test_empirical_upper_pvals_exact_formula_with_ties() -> None:
    """Verify exact (1 + #{S_ref >= S_t}) / (n + 1) with duplicate clusters and strict bounds."""
    s_ref = np.array([0.0, 1.0, 1.0, 1.0, 2.5, 4.0, 4.0, 10.0], dtype=np.float64)
    s_ref_sorted = np.sort(s_ref)
    n = len(s_ref_sorted)

    queries = np.array([-5.0, 0.0, 0.5, 1.0, 1.0 + 1e-9, 2.5, 4.0, 10.0, 10.0 + 1e-9, 1e6], dtype=np.float64)
    got = empirical_upper_pvals(s_ref_sorted, queries)

    # Brute-force reference directly implementing p = (1 + sum(s_ref >= q)) / (n + 1)
    expected = np.array([(1.0 + float(np.sum(s_ref >= q))) / float(n + 1) for q in queries], dtype=np.float64)
    assert np.allclose(got, expected, rtol=0.0, atol=1e-15)

    # Explicit tie checks:
    # q == 1.0 ties all three 1.0s plus {2.5, 4.0, 4.0, 10.0} -> count = 7 -> p = 8/9
    assert got[3] == pytest.approx(8.0 / 9.0, abs=1e-15)
    # q just above 1.0 excludes all three 1.0s -> count = 4 -> p = 5/9 < 8/9 (conservative tie handling)
    assert got[4] == pytest.approx(5.0 / 9.0, abs=1e-15)
    assert got[3] > got[4]
    # q > max(s_ref) achieves exact strict lower bound 1/(n+1) > 0
    assert got[-1] == pytest.approx(1.0 / (n + 1), abs=1e-15)
    assert np.all((got >= 1.0 / (n + 1) - 1e-15) & (got <= 1.0 + 1e-15))


def test_fcf_single_type_collapse_and_causality() -> None:
    """Verify Fiber-Cauchy-Fisher reduces identically to CauchyNLL on single-type streams and is causal."""
    rng = np.random.default_rng(7)
    t_tr, t_ref, t_te = 160, 100, 80

    # Pure continuous stream -> |B| == 0 -> exact collapse to CauchyNLL
    x_tr_c = rng.normal(0.0, 1.0, (t_tr, 5))
    x_sel_c, x_q_c, x_te_c = rng.normal(0.0, 1.0, (t_ref, 5)), rng.normal(0.0, 1.0, (t_ref, 5)), rng.normal(0.0, 1.0, (t_te, 5))
    r_sel_c, r_q_c, r_te_c = rng.normal(0.0, 0.3, (t_ref, 5)), rng.normal(0.0, 0.3, (t_ref, 5)), rng.normal(0.0, 0.3, (t_te, 5))
    f_idx, b_idx = partition_fiber_base(x_tr_c)
    assert len(f_idx) == 5 and len(b_idx) == 0
    st_c, _ = fit_all_scoring_heads(x_tr_c, x_sel_c, x_q_c, r_sel_c, r_q_c)
    sc_c, _ = score_all_heads(x_te_c, r_te_c, st_c)
    assert float(np.max(np.abs(sc_c["Fiber-Cauchy-Fisher"] - sc_c["CauchyNLL"]))) == 0.0

    # Mixed stream (3 continuous + 3 binary) -> finite non-negative Fisher scores & exact 0.0 prefix causality
    def _mix(n: int) -> np.ndarray:
        return np.concatenate([rng.normal(0.0, 1.0, (n, 3)), rng.integers(0, 2, (n, 3)).astype(np.float64)], axis=1)

    x_tr_m, x_sel_m, x_q_m, x_te_m = _mix(t_tr), _mix(t_ref), _mix(t_ref), _mix(t_te)
    r_sel_m, r_q_m, r_te_m = rng.normal(0.0, 0.3, (t_ref, 6)), rng.normal(0.0, 0.3, (t_ref, 6)), rng.normal(0.0, 0.3, (t_te, 6))
    f_m, b_m = partition_fiber_base(x_tr_m)
    assert np.array_equal(f_m, np.array([0, 1, 2])) and np.array_equal(b_m, np.array([3, 4, 5]))
    st_m, _ = fit_all_scoring_heads(x_tr_m, x_sel_m, x_q_m, r_sel_m, r_q_m)
    sc_orig, _ = score_all_heads(x_te_m, r_te_m, st_m)
    assert np.all(np.isfinite(sc_orig["Fiber-Cauchy-Fisher"])) and float(np.min(sc_orig["Fiber-Cauchy-Fisher"])) >= 0.0

    t0 = 40
    x_pert, r_pert = x_te_m.copy(), r_te_m.copy()
    x_pert[t0 + 1 :] += 100.0
    r_pert[t0 + 1 :] += 100.0
    sc_pert, _ = score_all_heads(x_pert, r_pert, st_m)
    assert float(np.max(np.abs(sc_orig["Fiber-Cauchy-Fisher"][: t0 + 1] - sc_pert["Fiber-Cauchy-Fisher"][: t0 + 1]))) == 0.0


# ---------------------------------------------------------------------------
# 4. Unified exact_pauc_er vs. 12-Point FPR_GRID Behavior
# ---------------------------------------------------------------------------


def test_exact_pauc_er_analytical_monotonicity_and_grid12_comparison() -> None:
    """Verify exact_pauc_er closed-form area, monotone invariance, and sub-grid vs. grid-12 delta."""
    # 1,000 nominal points evenly spaced in (0, 1], plus 2 anomaly events of length 5
    n_nom = 1000
    nom_scores = np.arange(1, n_nom + 1, dtype=np.float64) / float(n_nom)
    # Event 1 peak = 0.9905 -> caught once FPR >= 10/1000 = 0.010 (10 nominal points strictly > 0.9905? Wait: 0.991..1.000 = 10 pts)
    # Event 2 peak = 0.9705 -> caught once FPR >= 30/1000 = 0.030 (30 nominal points strictly > 0.9705: 0.971..1.000)
    ev1 = np.full(5, 0.9905, dtype=np.float64)
    ev2 = np.full(5, 0.9705, dtype=np.float64)
    scores = np.concatenate([nom_scores, ev1, ev2])
    y_tl = np.concatenate([np.zeros(n_nom, dtype=np.int8), np.ones(10, dtype=np.int8)])
    segs = [(n_nom, n_nom + 5), (n_nom + 5, n_nom + 10)]

    exact = exact_pauc_er(scores, y_tl, segs, max_fprs=(0.05, 0.01))
    grid05 = _grid12_pauc_er(scores, y_tl, segs, max_fpr=0.05)
    grid01 = _grid12_pauc_er(scores, y_tl, segs, max_fpr=0.01)

    # Exact area: ER jumps 0 -> 0.5 at FPR=0.010 (step at [0.010, 0.010] with right-limit 0.5)
    # Wait: in exact_pauc_er, u_desc includes 0.9905 (fp=10/1000=0.010, hit=0) and 0.9900 (fp=10/1000=0.010, hit=1/2=0.5),
    # so on [0.010, 0.030] ER=0.5, on [0.030, 0.050] ER=1.0 -> area = 0.5*0.02 + 1.0*0.02 = 0.03 -> pAUC@5% = 0.03/0.05 = 0.60!
    assert exact["exact_pauc_05"] == pytest.approx(0.60, abs=1e-12)
    assert exact["exact_pauc_01"] == pytest.approx(0.0, abs=1e-12)

    # Because 0.010 and 0.030 lie ON FPR_GRID, 12-point grid has linear ramps over [0.0075, 0.01] and [0.02, 0.03]:
    # grid05 integrates linear interpolation across grid nodes whereas exact_pauc_er captures exact step jumps.
    assert abs(exact["exact_pauc_05"] - grid05) < 0.08

    # Strictly monotone transformation invariance
    exact_exp = exact_pauc_er(np.exp(2.0 * scores), y_tl, segs, max_fprs=(0.05, 0.01))
    assert exact_exp["exact_pauc_05"] == pytest.approx(exact["exact_pauc_05"], abs=1e-12)
    assert exact_exp["exact_pauc_01"] == pytest.approx(exact["exact_pauc_01"], abs=1e-12)

    # Monotonicity: raising Event 1 above ALL nominal points (caught at FPR=0) increases both pAUC@5% and pAUC@1%
    scores_up = scores.copy()
    scores_up[n_nom : n_nom + 5] = 2.0
    exact_up = exact_pauc_er(scores_up, y_tl, segs, max_fprs=(0.05, 0.01))
    assert exact_up["exact_pauc_01"] == pytest.approx(0.50, abs=1e-12)
    assert exact_up["exact_pauc_05"] == pytest.approx(0.70, abs=1e-12)
    assert exact_up["exact_pauc_05"] > exact["exact_pauc_05"]
    assert exact_up["exact_pauc_01"] > exact["exact_pauc_01"]

    # Sub-grid jump test: event caught at FPR = 0.0005 (< smallest FPR_GRID node 0.001)
    n_nom2 = 2000
    nom2 = np.arange(1, n_nom2 + 1, dtype=np.float64) / float(n_nom2)
    scores2 = np.concatenate([nom2, np.full(5, 0.99975, dtype=np.float64)])  # 1 nominal point > 0.99975 -> FPR = 0.0005
    y2 = np.concatenate([np.zeros(n_nom2, dtype=np.int8), np.ones(5, dtype=np.int8)])
    segs2 = [(n_nom2, n_nom2 + 5)]
    ex2 = exact_pauc_er(scores2, y2, segs2, max_fprs=(0.01,))["exact_pauc_01"]
    gr2 = _grid12_pauc_er(scores2, y2, segs2, max_fpr=0.01)
    # Exact area = (0.01 - 0.0005) / 0.01 = 0.95; grid12 sees ER=0 at 0 and ER=1 at 0.001 -> trapezoid loses 0.0005 -> 0.95!
    assert ex2 == pytest.approx(0.95, abs=1e-12)
    # Now put jump at FPR = 0.0001 (1/10000) -> exact=0.99, while grid12 linearly ramps over [0, 0.001] -> 0.95 (underestimates by 0.04)
    n_nom3 = 10000
    nom3 = np.arange(1, n_nom3 + 1, dtype=np.float64) / float(n_nom3)
    scores3 = np.concatenate([nom3, np.full(5, 0.99995, dtype=np.float64)])
    y3 = np.concatenate([np.zeros(n_nom3, dtype=np.int8), np.ones(5, dtype=np.int8)])
    segs3 = [(n_nom3, n_nom3 + 5)]
    ex3 = exact_pauc_er(scores3, y3, segs3, max_fprs=(0.01,))["exact_pauc_01"]
    gr3 = _grid12_pauc_er(scores3, y3, segs3, max_fpr=0.01)
    assert ex3 == pytest.approx(0.99, abs=1e-12)
    assert gr3 == pytest.approx(0.95, abs=1e-12)
    assert ex3 - gr3 == pytest.approx(0.04, abs=1e-12)

    # Constant-score tie behavior: exact_pauc_er linearly interpolates the ROC diagonal (0,0)->(1,1)
    # giving a/2 = 0.025 at a=0.05, whereas strict `>` on FPR_GRID yields 0.0; randomized jitter stays in [0, 1].
    s_const = np.ones(205, dtype=np.float64)
    y_const = np.concatenate([np.zeros(200, dtype=np.int8), np.ones(5, dtype=np.int8)])
    ex_tie = exact_pauc_er(s_const, y_const, [(200, 205)], max_fprs=(0.05,), randomized_ties=False)["exact_pauc_05"]
    gr_tie = _grid12_pauc_er(s_const, y_const, [(200, 205)], max_fpr=0.05)
    ex_rand = exact_pauc_er(s_const, y_const, [(200, 205)], max_fprs=(0.05,), randomized_ties=True, seed=42)["exact_pauc_05_rand"]
    assert ex_tie == pytest.approx(0.025, abs=1e-12)
    assert gr_tie == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= ex_rand <= 1.0
