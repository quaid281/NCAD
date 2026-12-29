"""Unit tests verifying Tier 1 audit fixes across Neural BTSP models and ablations."""

from __future__ import annotations

import numpy as np
import torch

from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _btsp_rollout_jit, _btsp_rollout_numba
from src.models.neural_btsp_ablations import _btsp_ablation_rollout_jit, _btsp_ablation_rollout_numba
from src.models.online_adaptive_baselines import NeuralDeltaFWP
from src.models.tnnls_revision_controls import BoundedDeltaFWP


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 64) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def test_neural_btsp_sigmoid_eta_init_param_count_and_no_dead_relu() -> None:
    """0.95*sigmoid(raw_eta) starts near 0.08, preserves param count, and never stalls at 0."""
    k_ch = 5
    model = TwoPopNeuralBTSPModel(input_dim=k_ch)
    expected_params = k_ch * k_ch + 42 * k_ch + 3348
    assert sum(p.numel() for p in model.parameters()) == expected_params

    eta0 = float((0.95 * torch.sigmoid(model.raw_eta)).item())
    assert abs(eta0 - 0.08) < 1e-4

    # Under pure L1 penalty pushing raw_eta strongly negative, eta stays strictly positive with live grad.
    opt = torch.optim.SGD([model.raw_eta], lr=5.0)
    for _ in range(8):
        opt.zero_grad()
        eta_t = 0.95 * torch.sigmoid(model.raw_eta)
        eta_t.backward()
        assert model.raw_eta.grad is not None and float(model.raw_eta.grad.abs().item()) > 0.0
        opt.step()
    eta_after = float((0.95 * torch.sigmoid(model.raw_eta)).item())
    assert eta_after > 0.0 and eta_after < eta0

    # Recovery gradient remains nonzero even from very negative raw_eta (no dead-ReLU stall).
    with torch.no_grad():
        model.raw_eta.fill_(-6.0)
    model.raw_eta.grad = None
    (0.95 * torch.sigmoid(model.raw_eta)).backward()
    assert model.raw_eta.grad is not None and float(model.raw_eta.grad.item()) > 0.0

    # Docstring must no longer mention stale "OLM feedback".
    import src.models.neural_btsp as mod

    assert "OLM feedback" not in (mod.__doc__ or "")


def test_ca_neural_btsp_phase1_source_syncs_allow_self() -> None:
    """Loading phase1_source into CA-NeuralBTSP syncs allow_self on both wrapper and backbone."""
    rng = np.random.default_rng(17)
    t_ax = np.arange(360, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 60.0 + k * 0.5) for k in range(4)], axis=1) + 0.05 * rng.normal(
        size=(360, 4)
    )
    tr_w = _make_wins(s[:180], stride=4, w_len=32)
    sel_w = _make_wins(s[120:240], stride=1, w_len=32)
    q_w = _make_wins(s[200:320], stride=1, w_len=32)
    dev = torch.device("cpu")

    v1 = TwoPopNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12, allow_self=True)
    v1.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=2, p2_epochs=1, seed=42)

    ca = CellAutonomousNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12, allow_self=False)
    assert ca.allow_self is False and ca.backbone.allow_self is False
    ca.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=2, p2_epochs=1, seed=42, phase1_source=v1)
    assert ca.allow_self is True and ca.backbone.allow_self is True


def test_unbounded_lms_matches_bounded_small_drive_gain_and_jit_numba_parity() -> None:
    """UnboundedLMS matches bounded update gain within 1% near w=0; Torch/Numba kernels agree."""
    rng = np.random.default_rng(23)
    n_steps, k_ch, d_ca3, w_max = 40, 4, 8, 2.5
    # Small residual amplitude keeps drive_w << 1 so bounded and matched-gain unbounded agree closely.
    y_e = 1e-3 * rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = np.zeros_like(y_e)
    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3))
    lam_d = np.full(k_ch, 0.90)
    lam_p = 0.90
    lam_e = np.full(d_ca3, 0.85)
    eta, theta, rho = 0.08, 0.0, 0.002

    de_b, vd_b, dp_b, mw_b, mg_b = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, False, True, False
    )
    de_u, vd_u, dp_u, mw_u, mg_u = _btsp_ablation_rollout_numba(
        y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, False, True, True
    )
    assert abs(mw_u - mw_b) / max(mw_b, 1e-12) < 0.01
    np.testing.assert_allclose(dp_u, dp_b, rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(de_u, de_b, rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(vd_u, vd_b, rtol=1e-3, atol=1e-7)
    assert abs(mg_u - mg_b) < 1e-12

    # TorchScript vs Numba parity for delegated unbounded ablation kernel with large inputs.
    y_big = rng.normal(0.0, 2.0, size=(n_steps, k_ch))
    de_j, vd_j, dp_j, mw_j, mg_j = _btsp_ablation_rollout_jit(
        torch.from_numpy(y_big).unsqueeze(0),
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
        False,
        False,
        True,
    )
    de_n, vd_n, dp_n, mw_n, mg_n = _btsp_ablation_rollout_numba(
        y_big, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, False, False, True
    )
    np.testing.assert_allclose(de_j[0].numpy(), de_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vd_j[0].numpy(), vd_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_j.item()) - mw_n) < 1e-4
    assert abs(float(mg_j.item()) - mg_n) < 1e-4

    # Default TwoPopNeuralBTSPModel rollout with unbounded_hebbian=True stays finite and matches JIT/Numba.
    de_j2, _, _, mw_j2, _ = _btsp_rollout_jit(
        torch.from_numpy(y_big).unsqueeze(0),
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
        False,
        False,
        True,
    )
    de_n2, _, _, mw_n2, _ = _btsp_rollout_numba(
        y_big, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, False, False, True
    )
    np.testing.assert_allclose(de_j2[0].numpy(), de_n2, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_j2.item()) - mw_n2) < 1e-4


def test_deterministic_pre_init_seeding_and_delta_fwp_defaults() -> None:
    """Seeding before __init__ yields identical w_base regardless of prior RNG calls."""
    # Consume arbitrary RNG state before first instantiation
    _ = torch.randn(17, 3)
    _ = np.random.rand(11)
    torch.manual_seed(123)
    np.random.seed(123)
    m1 = TwoPopNeuralBTSPModel(input_dim=6, d_node=16, d_ca3=24)

    # Consume completely different RNG state before second instantiation
    _ = torch.randn(101, 7)
    _ = np.random.rand(53)
    torch.manual_seed(123)
    np.random.seed(123)
    m2 = TwoPopNeuralBTSPModel(input_dim=6, d_node=16, d_ca3=24)

    assert torch.equal(m1.w_base, m2.w_base)

    # Verify Delta-Rule controls match CA_NeuralBTSP_V2 default eta_l1=0.01.
    assert NeuralDeltaFWP(input_dim=4).backbone.eta_l1 == 0.01
    assert BoundedDeltaFWP(input_dim=4).backbone.eta_l1 == 0.01
