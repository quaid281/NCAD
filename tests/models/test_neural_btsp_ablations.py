"""Unit tests for TwoPopNeuralBTSPModel standalone component ablations."""

from __future__ import annotations

import numpy as np
import torch

from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _btsp_rollout_numba,
    _uni_ema_traces_jit,
    _uni_ema_traces_numba,
)
from src.models.neural_btsp_ablations import (
    ABLATION_VARIANTS,
    AblationNeuralBTSPModel,
    LinearLOONeuralBTSPModel,
    _btsp_ablation_rollout_jit,
    _btsp_ablation_rollout_numba,
    fit_all_ablation_variants,
)


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 64) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def test_jit_and_numba_ablation_rollout_parity() -> None:
    """TorchScript and Numba ablation kernels match across all ablation flags."""
    rng = np.random.default_rng(17)
    n_steps, k_ch, d_ca3 = 60, 5, 10
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.7, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3))
    lam_d = rng.uniform(0.80, 0.95, size=(k_ch,))
    lam_p = 0.92
    lam_e = rng.uniform(0.70, 0.90, size=(d_ca3,))
    eta, theta, rho, w_max = 0.14, 0.35, 0.005, 2.5

    configs = [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ]
    for pl_only, no_gate, unb_lms in configs:
        de_j, vd_j, dp_j, mw_j, mg_j = _btsp_ablation_rollout_jit(
            torch.from_numpy(y_e).unsqueeze(0),
            torch.from_numpy(y_b).unsqueeze(0),
            torch.from_numpy(phi).unsqueeze(0),
            torch.from_numpy(lam_d),
            torch.tensor(lam_p, dtype=torch.float64),
            torch.from_numpy(lam_e),
            torch.tensor(eta, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
            torch.tensor(rho, dtype=torch.float64),
            w_max,
            True,
            pl_only,
            no_gate,
            unb_lms,
        )
        de_n, vd_n, dp_n, mw_n, mg_n = _btsp_ablation_rollout_numba(
            y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, pl_only, no_gate, unb_lms
        )
        np.testing.assert_allclose(de_j[0].numpy(), de_n, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(vd_j[0].numpy(), vd_n, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-4, atol=1e-4)
        assert abs(float(mw_j.item()) - mw_n) < 1e-4
        assert abs(float(mg_j.item()) - mg_n) < 1e-4
        if not (pl_only or no_gate or unb_lms):
            de_0, vd_0, dp_0, mw_0, mg_0 = _btsp_rollout_numba(
                y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True
            )
            np.testing.assert_allclose(de_n, de_0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(vd_n, vd_0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(dp_n, dp_0, rtol=1e-12, atol=1e-12)
            assert abs(mw_n - mw_0) < 1e-12 and abs(mg_n - mg_0) < 1e-12


def test_exact_mechanism_isolation_and_unbounded_shocks() -> None:
    """Verify PlasticOnly, NoPlateauGate, NoPlasticity, and UnboundedLMS isolation."""
    rng = np.random.default_rng(23)
    n_steps, k_ch, d_ca3, w_max = 120, 6, 12, 2.5
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.5, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.8, size=(n_steps, k_ch, d_ca3))
    lam_d = np.full(k_ch, 0.9)
    lam_e = np.full(d_ca3, 0.85)

    # PlasticOnly: d_eff == d_pl identically even when d_st != d_pl
    de_po, _, dp_po, _, _ = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, 0.92, lam_e, 0.25, 0.1, 0.002, w_max, True, True, False, False
    )
    np.testing.assert_allclose(de_po, dp_po, rtol=1e-12, atol=1e-12)

    # NoPlateauGate: g_plat == 1.0 identically even with huge theta=100.0
    _, _, _, _, mg_full = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, 0.92, lam_e, 0.25, 100.0, 0.002, w_max, True, False, False, False
    )
    _, _, _, _, mg_ng = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, 0.92, lam_e, 0.25, 100.0, 0.002, w_max, True, False, True, False
    )
    assert mg_full < 1e-6
    assert abs(mg_ng - 1.0) < 1e-12

    # NoPlasticity: zero weight updates, d_eff == d_pl == y_e - y_b
    de_np, _, dp_np, mw_np, mg_np = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, 0.92, lam_e, 0.0, 0.1, 0.002, w_max, False, False, False, False
    )
    assert mw_np == 0.0 and mg_np == 0.0
    np.testing.assert_allclose(de_np, y_e - y_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp_np, y_e - y_b, rtol=1e-12, atol=1e-12)

    # UnboundedLMS exceeds w_max under 1e4 shocks while Full stays <= w_max
    y_shock = y_e.copy()
    y_shock[20:90] += 1.0e4
    de_f, _, _, mw_f, _ = _btsp_ablation_rollout_numba(
        y_shock, y_b, phi, lam_d, 0.92, lam_e, 0.5, 0.1, 0.002, w_max, True, False, False, False
    )
    de_u, _, _, mw_u, _ = _btsp_ablation_rollout_numba(
        y_shock, y_b, phi, lam_d, 0.92, lam_e, 0.5, 0.1, 0.002, w_max, True, False, False, True
    )
    assert mw_f <= w_max + 1e-6
    assert mw_u > w_max * 10.0
    assert np.all(np.isfinite(de_f)) and np.all(np.isfinite(de_u))


def test_linear_loo_zero_self_leakage_and_univariate_causality() -> None:
    """LinearLOO has exact zero self-leakage Jacobian (<1e-12) for K>=2 and K=1 causality."""
    torch.manual_seed(31)
    model = LinearLOONeuralBTSPModel(input_dim=6, d_ca3=12)
    x = torch.randn(2, 10, 6, requires_grad=True)
    _, yb, phi = model.encode_ca3(x)
    for k in range(6):
        grad_phi = torch.autograd.grad(phi[:, :, k, :].sum(), x, retain_graph=True)[0]
        grad_yb = torch.autograd.grad(yb[:, :, k].sum(), x, retain_graph=True)[0]
        assert float(grad_phi[:, :, k].abs().max().item()) < 1e-12
        assert float(grad_yb[:, :, k].abs().max().item()) < 1e-12
        other = [j for j in range(6) if j != k]
        assert float(grad_phi[:, :, other].abs().max().item()) > 1e-5

    # Univariate K=1 linear projection of 2-timescale causal EMA traces
    m1 = LinearLOONeuralBTSPModel(input_dim=1, d_ca3=12)
    x1 = torch.randn(1, 30, 1, requires_grad=True)
    _, _, phi1 = m1.encode_ca3(x1)
    grad_t10 = torch.autograd.grad(phi1[:, 10, :, :].sum(), x1)[0]
    assert float(grad_t10[:, 10:, :].abs().max().item()) < 1e-12
    assert float(grad_t10[:, :10, :].abs().max().item()) > 1e-6

    rng = np.random.default_rng(37)
    y_uni = rng.normal(0.0, 1.0, size=(120, 1))
    lams = torch.sigmoid(m1.logit_lam_uni).detach()  # type: ignore[arg-type]
    tr_j = _uni_ema_traces_jit(torch.from_numpy(y_uni).unsqueeze(0), lams)[0].numpy()
    tr_n = _uni_ema_traces_numba(y_uni, float(lams[0].item()), float(lams[1].item()))
    np.testing.assert_allclose(tr_j, tr_n, rtol=1e-5, atol=1e-5)


def test_shared_phase1_checkpoint_fixed_biophys_and_causality() -> None:
    """Variants 1-5 & 7 share exact Phase-1 weights; FixedBiophys freezes biophys; all strict causal."""
    rng = np.random.default_rng(41)
    t_ax = np.arange(900, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 80.0 + k * 0.5) for k in range(5)], axis=1) + 0.05 * rng.normal(
        size=(900, 5)
    )
    tr_w = _make_wins(s[:350], stride=4)
    sel_w = _make_wins(s[280:520], stride=1)
    q_w = _make_wins(s[450:680], stride=1)
    te_w = _make_wins(s[620:], stride=1)
    te_pert = te_w.copy()
    te_pert[90:] += 11.0

    dev = torch.device("cpu")
    models = fit_all_ablation_variants(
        tr_w, sel_w, q_w, dev, d_node=8, d_ca3=12, p1_epochs=5, p2_epochs=5, seed=42
    )
    assert set(models.keys()) == set(ABLATION_VARIANTS)

    full_m = models["Full"]
    assert isinstance(full_m, AblationNeuralBTSPModel)
    p1_keys = ("ch_emb", "mix_w", "w_base", "b_base")
    for v in ("NoPlasticity", "PlasticOnly", "NoPlateauGate", "UnboundedLMS", "FixedBiophys"):
        m = models[v]
        assert isinstance(m, AblationNeuralBTSPModel)
        for k in p1_keys:
            assert torch.equal(getattr(m, k), getattr(full_m, k)), f"Phase-1 mismatch on {v}.{k}"
        np.testing.assert_array_equal(m.x_mu_, full_m.x_mu_)  # type: ignore[arg-type]
        np.testing.assert_array_equal(m.x_sd_, full_m.x_sd_)  # type: ignore[arg-type]

    # FixedBiophys keeps exact initial biophysical params while Full updates them
    fix_m = models["FixedBiophys"]
    assert abs(float(fix_m.raw_eta.item()) - 0.08) < 1e-6
    assert abs(float(fix_m.raw_theta.item()) - (-0.3)) < 1e-6
    assert abs(float(fix_m.logit_lam_p.item()) - 2.6) < 1e-6
    assert (
        abs(float(full_m.raw_eta.item()) - 0.08) > 1e-4
        or abs(float(full_m.raw_theta.item()) - (-0.3)) > 1e-4
    )

    # Strict causality across all 7 variants
    for v in ABLATION_VARIANTS:
        sa, info_a = models[v].score_block(te_w)
        sb, _ = models[v].score_block(te_pert)
        assert len(sa) == len(te_w) and np.all(np.isfinite(sa))
        assert np.array_equal(sa[:90], sb[:90]), f"Causality violation in {v}"
        if v != "UnboundedLMS":
            assert info_a["max_abs_w"] <= 2.5 + 1e-6

    # K=1 smoke check for all 7 variants
    s1 = (np.sin(2 * np.pi * t_ax / 80.0) + 0.05 * rng.normal(size=900))[:, None]
    m1_all = fit_all_ablation_variants(
        _make_wins(s1[:350], stride=4),
        _make_wins(s1[280:520], stride=1),
        _make_wins(s1[450:680], stride=1),
        dev,
        d_node=8,
        d_ca3=12,
        p1_epochs=3,
        p2_epochs=3,
        seed=42,
    )
    te1 = _make_wins(s1[620:], stride=1)
    for v in ABLATION_VARIANTS:
        sc1, _ = m1_all[v].score_block(te1)
        assert len(sc1) == len(te1) and np.all(np.isfinite(sc1))
