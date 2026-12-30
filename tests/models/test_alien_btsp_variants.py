"""Unit tests for Alien-Space strictly causal Neural BTSP variants.

Covers all four variants (CauchyGateBTSP, NatGradBTSP, CauchyNatGradBTSP,
CauchyStudentTBTSP) on:
  1. Strict causality (+100 future perturbation -> exact 0.0 score & residual diff).
  2. Structural weight bounds (|W|, |b| <= w_max under extreme spikes).
  3. Redescending Cauchy influence vanishing (|psi(d)| -> 0 as |d| -> inf) & fault non-absorption.
  4. Strict SPD and bounded trace preservation of Sherman-Morrison metric P_t.
  5. Positive finite variance trace, fault non-inflation, and hijacker saturation under Student-t.
  6. TorchScript-vs-Numba numerical parity (< 1e-11 float64, < 1e-4 float32).
  7. Shared Phase-1 checkpoint parity & full fit_two_phase / score_block smoke tests (K=5 and K=1).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.alien_btsp_variants import (
    CauchyGateBTSP,
    CauchyNatGradBTSP,
    CauchyStudentTBTSP,
    NatGradBTSP,
    _alien_btsp_rollout_jit,
    _alien_btsp_rollout_numba,
    cauchy_influence,
)
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel

ALL_VARIANTS = [CauchyGateBTSP, NatGradBTSP, CauchyNatGradBTSP, CauchyStudentTBTSP]


def _make_synthetic_windows(n_steps: int, k_ch: int, seed: int = 42, win: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0 * np.pi, n_steps, dtype=np.float32)
    base = np.sin(t)[:, None] * np.linspace(0.5, 1.5, k_ch, dtype=np.float32)[None, :]
    x = base + 0.15 * rng.normal(size=(n_steps, k_ch)).astype(np.float32)
    wins = np.zeros((n_steps, win, k_ch), dtype=np.float32)
    for i in range(n_steps):
        s = max(0, i - win + 1)
        seg = x[s : i + 1]
        wins[i, win - len(seg) :] = seg
    return wins


def _sample_rollout_inputs(
    n_steps: int = 48, k_ch: int = 4, d_ca3: int = 8, seed: int = 7, scale: float = 1.2
) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(seed)
    return {
        "y": rng.normal(scale=scale, size=(n_steps, k_ch)).astype(np.float64),
        "yb": rng.normal(scale=0.3, size=(n_steps, k_ch)).astype(np.float64),
        "phi": rng.normal(scale=0.6, size=(n_steps, k_ch, d_ca3)).astype(np.float64),
        "lam_d": np.linspace(0.55, 0.75, k_ch, dtype=np.float64),
        "lam_p": 0.65,
        "lam_e": np.linspace(0.45, 0.80, d_ca3, dtype=np.float64),
        "eta": np.linspace(0.25, 0.60, k_ch, dtype=np.float64),
        "theta": np.linspace(0.15, 0.35, k_ch, dtype=np.float64),
        "c_scale": np.linspace(0.80, 1.40, k_ch, dtype=np.float64),
        "rho": 0.004,
        "beta": 0.97,
        "sig_nom_sq": np.linspace(0.15, 0.45, k_ch, dtype=np.float64),
        "alpha_var": 0.02,
        "nu": 3.5,
        "w_max": 2.5,
    }


@pytest.mark.parametrize(
    "flags",
    [
        (True, False, False),   # CauchyGateBTSP
        (False, True, False),   # NatGradBTSP
        (True, True, False),    # CauchyNatGradBTSP
        (True, False, True),    # CauchyStudentTBTSP
    ],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_torchscript_numba_parity(flags: tuple[bool, bool, bool], dtype: torch.dtype) -> None:
    """TorchScript BPTT kernel and Numba inference kernel must match within tolerance."""
    use_cauchy, use_natgrad, use_student_t = flags
    inp = _sample_rollout_inputs(n_steps=45, k_ch=4, d_ca3=8, seed=19, scale=1.5)

    def _to_t(v: np.ndarray | float) -> torch.Tensor:
        return torch.tensor(v, dtype=dtype)

    y_j = _to_t(inp["y"]).unsqueeze(0)
    yb_j = _to_t(inp["yb"]).unsqueeze(0)
    ph_j = _to_t(inp["phi"]).unsqueeze(0)
    de_j, vd_j, dp_j, sc_j, s2_j, pm_j, mw_j, mg_j = _alien_btsp_rollout_jit(
        y_j, yb_j, ph_j,
        _to_t(inp["lam_d"]), _to_t(inp["lam_p"]), _to_t(inp["lam_e"]),
        _to_t(inp["eta"]), _to_t(inp["theta"]), _to_t(inp["c_scale"]),
        _to_t(inp["rho"]), _to_t(inp["beta"]), _to_t(inp["sig_nom_sq"]),
        _to_t(inp["alpha_var"]), _to_t(inp["nu"]),
        float(inp["w_max"]), True, use_cauchy, use_natgrad, use_student_t,
    )

    de_n, vd_n, dp_n, sc_n, s2_n, pm_n, mw_n, mg_n = _alien_btsp_rollout_numba(
        inp["y"], inp["yb"], inp["phi"],  # type: ignore[arg-type]
        inp["lam_d"], float(inp["lam_p"]), inp["lam_e"],  # type: ignore[arg-type]
        inp["eta"], inp["theta"], inp["c_scale"],  # type: ignore[arg-type]
        float(inp["rho"]), float(inp["beta"]), inp["sig_nom_sq"],  # type: ignore[arg-type]
        float(inp["alpha_var"]), float(inp["nu"]),
        float(inp["w_max"]), True, use_cauchy, use_natgrad, use_student_t,
    )

    tol = 1e-11 if dtype == torch.float64 else 1e-4
    np.testing.assert_allclose(de_n, de_j[0].numpy(), atol=tol, rtol=tol)
    np.testing.assert_allclose(vd_n, vd_j[0].numpy(), atol=tol, rtol=tol)
    np.testing.assert_allclose(dp_n, dp_j[0].numpy(), atol=tol, rtol=tol)
    assert abs(mw_n - float(mw_j.item())) <= tol
    assert abs(mg_n - float(mg_j.item())) <= tol
    if use_natgrad:
        np.testing.assert_allclose(pm_n, pm_j[0].numpy(), atol=tol, rtol=tol)
    if use_student_t:
        np.testing.assert_allclose(sc_n, sc_j[0].numpy(), atol=tol, rtol=tol)
        np.testing.assert_allclose(s2_n, s2_j[0].numpy(), atol=tol, rtol=tol)


def test_cauchy_redescending_vanishing_and_fault_non_absorption() -> None:
    """Verify exact peak at |d|=c, vanishing |psi(d)| -> 0 as |d| -> inf, and fault non-absorption."""
    c = torch.tensor(2.0, dtype=torch.float64)
    d_grid = torch.tensor([0.0, 1.0, 2.0, 10.0, 100.0, 1e4, -1e4], dtype=torch.float64)
    psi, w = cauchy_influence(d_grid, c)

    assert float(psi[0]) == pytest.approx(0.0, abs=1e-15)
    assert float(psi[2]) == pytest.approx(float(c) / 2.0, rel=1e-12)
    assert float(psi[3].abs()) < float(psi[2].abs())
    assert float(psi[4].abs()) < 0.05
    assert float(psi[5].abs()) < 5e-4
    assert float(psi[6]) == pytest.approx(-float(psi[5]), rel=1e-12)
    assert float(w[5]) < 1e-7

    # Rollout comparison: mild persistent drift adapts strongly, huge fault is NOT absorbed
    n_steps, k_ch, d_ca3 = 60, 3, 6
    rng = np.random.default_rng(12)
    phi = rng.normal(scale=0.5, size=(n_steps, k_ch, d_ca3)).astype(np.float64)
    yb = np.zeros((n_steps, k_ch), dtype=np.float64)
    ld, le = np.full(k_ch, 0.6), np.full(d_ca3, 0.6)
    eta, theta, c_sc = np.full(k_ch, 0.5), np.full(k_ch, 0.2), np.full(k_ch, 1.0)
    sig2 = np.ones(k_ch, dtype=np.float64)

    y_mild = np.full((n_steps, k_ch), 1.0, dtype=np.float64)
    _, _, dp_mild, _, _, _, mw_mild, mg_mild = _alien_btsp_rollout_numba(
        y_mild, yb, phi, ld, 0.6, le, eta, theta, c_sc, 0.002, 0.98, sig2, 0.01, 3.0, 2.5,
        True, True, False, False,
    )
    y_huge = np.full((n_steps, k_ch), 200.0, dtype=np.float64)
    _, _, dp_huge, _, _, _, mw_huge, mg_huge = _alien_btsp_rollout_numba(
        y_huge, yb, phi, ld, 0.6, le, eta, theta, c_sc, 0.002, 0.98, sig2, 0.01, 3.0, 2.5,
        True, True, False, False,
    )
    y_extreme = np.full((n_steps, k_ch), 2000.0, dtype=np.float64)
    _, _, dp_ext, _, _, _, mw_ext, mg_ext = _alien_btsp_rollout_numba(
        y_extreme, yb, phi, ld, 0.6, le, eta, theta, c_sc, 0.002, 0.98, sig2, 0.01, 3.0, 2.5,
        True, True, False, False,
    )
    # Compare against monotone plateau drive (use_cauchy=False) on the same +200 fault
    _, _, _, _, _, _, mw_mono, _ = _alien_btsp_rollout_numba(
        y_huge, yb, phi, ld, 0.6, le, eta, theta, c_sc, 0.002, 0.98, sig2, 0.01, 3.0, 2.5,
        True, False, False, False,
    )
    # Mild drift reduces plastic error substantially and moves weights
    assert np.mean(np.abs(dp_mild[-10:])) < 0.4 * np.mean(np.abs(y_mild[-10:]))
    assert mw_mild > 0.2
    # Huge faults suppress the Cauchy gate and vanish O(1/|d|) instead of saturating w_max
    assert mg_huge < 1e-4 and mg_ext < 1e-6
    assert mw_mono > 2.4  # monotone plateau saturates near w_max=2.5
    assert mw_huge < 0.25 * mw_mild and mw_ext < 0.15 * mw_huge
    assert np.mean(np.abs(dp_huge[-10:])) > 0.99 * 200.0
    assert np.mean(np.abs(dp_ext[-10:])) > 0.999 * 2000.0


@pytest.mark.parametrize("use_cauchy", [False, True])
def test_natgrad_spd_preservation_and_bounded_trace(use_cauchy: bool) -> None:
    """P_t must remain symmetric, strictly SPD (eigvalsh > 0), and trace-bounded under adversarial inputs."""
    n_steps, k_ch, d_ca3 = 300, 3, 24
    rng = np.random.default_rng(101)
    # Rank-1 degenerate phi (only dim 0 active -> 23 unobserved directions!) + huge spikes
    phi = np.zeros((n_steps, k_ch, d_ca3), dtype=np.float64)
    phi[:, :, 0] = rng.normal(scale=1.0, size=(n_steps, k_ch))
    phi[100:120, :, 0] = 500.0  # extreme burst along active direction
    phi[150:200, :, :] = 0.0    # prolonged zero input (tests 1/beta blow-up guard)
    y = rng.normal(scale=2.0, size=(n_steps, k_ch)).astype(np.float64)
    yb = np.zeros_like(y)
    ld, le = np.full(k_ch, 0.6), np.full(d_ca3, 0.6)
    eta, theta, c_sc = np.full(k_ch, 0.4), np.full(k_ch, 0.2), np.full(k_ch, 1.5)
    sig2 = np.ones(k_ch, dtype=np.float64)

    for check_len in (25, 130, 210, n_steps):
        _, _, _, _, _, p_mat, mw, _ = _alien_btsp_rollout_numba(
            y[:check_len], yb[:check_len], phi[:check_len], ld, 0.6, le, eta, theta, c_sc,
            0.003, 0.92, sig2, 0.01, 3.0, 2.5, True, use_cauchy, True, False,
        )
        assert np.all(np.isfinite(p_mat))
        assert np.max(np.abs(p_mat - p_mat.T)) < 1e-12
        eigs = np.linalg.eigvalsh(p_mat)
        assert float(eigs.min()) >= 9e-4, f"P_t lost strict SPD at T={check_len}: min eig={eigs.min()}"
        assert float(np.trace(p_mat)) <= 2.0 * d_ca3 + d_ca3 * 1e-3 + 1e-6
        assert mw <= 2.5 + 1e-12


@pytest.mark.parametrize("flags", [(True, False, False), (False, True, False), (True, True, False), (True, False, True)])
def test_bounded_weights_under_extreme_spikes(flags: tuple[bool, bool, bool]) -> None:
    """All four variants must strictly satisfy |W|, |b| <= w_max under extreme 1e3 spikes."""
    use_cauchy, use_natgrad, use_student_t = flags
    inp = _sample_rollout_inputs(n_steps=50, k_ch=4, d_ca3=10, seed=55, scale=1e3)
    w_max = 2.0
    _, _, _, _, _, _, mw_n, _ = _alien_btsp_rollout_numba(
        inp["y"], inp["yb"], inp["phi"],  # type: ignore[arg-type]
        inp["lam_d"], float(inp["lam_p"]), inp["lam_e"],  # type: ignore[arg-type]
        np.full(4, 0.95), np.full(4, 0.01), inp["c_scale"],  # type: ignore[arg-type]
        0.001, 0.95, inp["sig_nom_sq"], 0.03, 3.0, w_max,  # type: ignore[arg-type]
        True, use_cauchy, use_natgrad, use_student_t,
    )
    assert np.isfinite(mw_n) and mw_n <= w_max + 1e-12


def test_student_t_variance_bounds_causality_and_hijacker_saturation() -> None:
    """Verify positive finite variance trace, fault non-inflation, post-score update, and hijacker saturation."""
    n_steps, k_ch, d_ca3 = 80, 10, 8
    rng = np.random.default_rng(77)
    y = rng.normal(scale=0.3, size=(n_steps, k_ch)).astype(np.float64)
    yb = np.zeros_like(y)
    phi = rng.normal(scale=0.4, size=(n_steps, k_ch, d_ca3)).astype(np.float64)
    # Inject a massive sustained fault on channel 0 for steps 30..60
    y_fault = y.copy()
    y_fault[30:60, 0] = 250.0

    ld, le = np.full(k_ch, 0.6), np.full(d_ca3, 0.6)
    eta, theta = np.full(k_ch, 0.3), np.full(k_ch, 0.2)
    sig_nom_sq = np.full(k_ch, 0.1, dtype=np.float64)
    c_scale = np.full(k_ch, 2.0 * np.sqrt(0.1), dtype=np.float64)
    alpha_var, nu = 0.03, 3.0

    _, _, _, sc_f, s2_f, _, _, _ = _alien_btsp_rollout_numba(
        y_fault, yb, phi, ld, 0.6, le, eta, theta, c_scale, 0.002, 0.98, sig_nom_sq, alpha_var, nu, 2.5,
        True, True, False, True,
    )
    assert np.all(np.isfinite(sc_f)) and np.all(sc_f >= 0.0)
    assert np.all(np.isfinite(s2_f))
    assert np.all(s2_f >= sig_nom_sq[None, :] - 1e-12)
    upper_bound = np.maximum(sig_nom_sq, c_scale ** 2)
    assert np.all(s2_f <= upper_bound[None, :] + 1e-12)

    # Fault non-inflation: channel 0 variance barely moves during the +250 fault
    assert float(s2_f[59, 0] - s2_f[30, 0]) < 1e-4

    # Strict post-score update causality: perturbing step t=30 must NOT change sigma2[30]
    y_pert = y.copy()
    y_pert[30, 0] += 100.0
    _, _, _, _, s2_base, _, _, _ = _alien_btsp_rollout_numba(
        y, yb, phi, ld, 0.6, le, eta, theta, c_scale, 0.002, 0.98, sig_nom_sq, alpha_var, nu, 2.5,
        True, True, False, True,
    )
    _, _, _, _, s2_pert, _, _, _ = _alien_btsp_rollout_numba(
        y_pert, yb, phi, ld, 0.6, le, eta, theta, c_scale, 0.002, 0.98, sig_nom_sq, alpha_var, nu, 2.5,
        True, True, False, True,
    )
    np.testing.assert_array_equal(s2_base[:31], s2_pert[:31])

    # Hijacker saturation: 10x single-channel outlier grows logarithmically, and 5 coherent faults beat 1 hijacker
    def _st_score(d_vec: np.ndarray) -> float:
        return float(np.sum(np.log1p((d_vec ** 2) / (nu * 1.0))))

    d_hi_100 = np.zeros(k_ch); d_hi_100[0] = 100.0
    d_hi_1000 = np.zeros(k_ch); d_hi_1000[0] = 1000.0
    d_coherent = np.zeros(k_ch); d_coherent[:5] = 5.0
    assert _st_score(d_hi_1000) / _st_score(d_hi_100) < 2.0  # vs 10.0x for L2
    assert _st_score(d_coherent) > _st_score(d_hi_100)       # coherent 5-ch fault outranks 1 hijacker


@pytest.mark.parametrize("k_ch", [5, 1])
def test_shared_phase1_checkpoint_causality_and_smoke(k_ch: int) -> None:
    """All 4 variants share identical Phase-1 weights, pass strict +100 causality, and score cleanly."""
    dev = torch.device("cpu")
    tr_w = _make_synthetic_windows(64, k_ch, seed=1)
    sel_w = _make_synthetic_windows(48, k_ch, seed=2)
    q_w = _make_synthetic_windows(48, k_ch, seed=3)
    te_w = _make_synthetic_windows(40, k_ch, seed=4)

    # Fit canonical CA-NeuralBTSP once
    ca_ref = CellAutonomousNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=8, w_max=2.5)
    tel_ref = ca_ref.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=3, p2_epochs=3, seed=42)

    for idx, cls in enumerate(ALL_VARIANTS):
        model = cls(input_dim=k_ch, d_node=8, d_ca3=8, w_max=2.5)
        with pytest.raises(RuntimeError):
            model.score_block(te_w)

        # Alternate passing CA-NeuralBTSP directly vs .backbone to verify both checkpoint APIs
        src = ca_ref if idx % 2 == 0 else ca_ref.backbone
        tel = model.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=3, p2_epochs=4, seed=42, phase1_source=src)
        assert tel["p1_val_mse"] == pytest.approx(tel_ref["p1_val_mse"], rel=1e-12)
        np.testing.assert_array_equal(model.backbone.x_mu_, ca_ref.backbone.x_mu_)
        np.testing.assert_array_equal(model.backbone.x_sd_, ca_ref.backbone.x_sd_)
        for k_name, v_ref in ca_ref.backbone.state_dict().items():
            torch.testing.assert_close(model.backbone.state_dict()[k_name], v_ref, atol=0.0, rtol=0.0)

        if cls is CauchyStudentTBTSP:
            assert model._whiten_pl is None and model._whiten_nopl is None
            assert float(model.raw_nu.item()) != pytest.approx(1.5, abs=1e-9)  # type: ignore[union-attr]
        if cls in (CauchyGateBTSP, CauchyNatGradBTSP, CauchyStudentTBTSP):
            assert float(model.raw_c.item()) != pytest.approx(2.0, abs=1e-9)   # type: ignore[union-attr]
            assert model.raw_theta is None and model.logit_lam_d is None
        if cls in (NatGradBTSP, CauchyNatGradBTSP):
            assert float(model.logit_beta.item()) != pytest.approx(2.2, abs=1e-9)  # type: ignore[union-attr]

        # Empty block handling
        sc_empty, info_empty = model.score_block(te_w[:0])
        assert sc_empty.shape == (0,) and info_empty["max_abs_w"] == 0.0

        # Strict causality: +100 perturbation after t0=19 must produce EXACT 0.0 diff on [:20]
        t0 = 19
        te_pert = te_w.copy()
        te_pert[t0 + 1 :] += 100.0
        for plastic in (True, False):
            sc_a, info_a = model.score_block(te_w, enable_plasticity=plastic)
            sc_b, _ = model.score_block(te_pert, enable_plasticity=plastic)
            assert sc_a.shape == (len(te_w),) and sc_a.dtype == np.float32
            assert np.all(np.isfinite(sc_a))
            assert info_a["max_abs_w"] <= model.w_max + 1e-12
            if cls in (NatGradBTSP, CauchyNatGradBTSP):
                assert info_a["min_eig_p"] > 0.0
            np.testing.assert_array_equal(sc_a[: t0 + 1], sc_b[: t0 + 1])

        # Missing-reading (NaN) handling stays finite
        te_nan = te_w.copy()
        te_nan[5:8, -1, 0] = np.nan
        sc_nan, info_nan = model.score_block(te_nan, enable_plasticity=True)
        assert np.all(np.isfinite(sc_nan)) and info_nan["missing_rate"] > 0.0
