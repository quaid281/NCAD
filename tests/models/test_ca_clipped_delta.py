"""Focused unit tests for clipped delta rule inside CA-NeuralBTSP (#2) and Variant H SigEta (#3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.ca_clipped_delta import (
    ca_clipped_delta_bptt_numba,
    ca_clipped_delta_rollout_numba,
    ca_clipped_delta_rollout_torch,
)
from scripts.run_btsp_ca_controls import VARIANT_H_SIGETA, assert_variant_h_sigeta_contract


@pytest.mark.parametrize("drive_scale", [2.5, 1.0])
@pytest.mark.parametrize("amp_scale", [0.4, 3.0])  # interior regime and active clipping regime
def test_clipped_delta_numba_bptt_matches_pytorch_autograd(drive_scale: float, amp_scale: float) -> None:
    """Hand-written Numba reverse-mode BPTT gradients must match PyTorch float64 autograd <= 1e-11."""
    rng = np.random.default_rng(42 if amp_scale < 1.0 else 99)
    bsz, n_steps, k_ch, d_ca3, warm, w_max = 2, 22, 3, 5, 6, 2.5
    y_np = rng.normal(scale=amp_scale, size=(bsz, n_steps, k_ch)).astype(np.float64)
    yb_np = rng.normal(scale=0.3, size=(bsz, n_steps, k_ch)).astype(np.float64)
    ph_np = rng.normal(scale=0.8, size=(bsz, n_steps, k_ch, d_ca3)).astype(np.float64)

    ld_np = np.array([0.65, 0.72, 0.58], dtype=np.float64)
    lp_val = 0.63
    le_np = np.linspace(0.5, 0.8, d_ca3, dtype=np.float64)
    eta_np = np.array([0.45, 0.70, 0.55], dtype=np.float64)
    th_np = np.array([0.15, 0.25, 0.10], dtype=np.float64)
    rho_val = 0.008

    # Forward rollout parity (batch item 0)
    ld_t = torch.tensor(ld_np, dtype=torch.float64, requires_grad=True)
    lp_t = torch.tensor(lp_val, dtype=torch.float64, requires_grad=True)
    le_t = torch.tensor(le_np, dtype=torch.float64, requires_grad=True)
    eta_t = torch.tensor(eta_np, dtype=torch.float64, requires_grad=True)
    th_t = torch.tensor(th_np, dtype=torch.float64, requires_grad=True)
    rho_t = torch.tensor(rho_val, dtype=torch.float64, requires_grad=True)

    loss_t, de_t, vd_t, dp_t, max_w_t = ca_clipped_delta_rollout_torch(
        torch.tensor(y_np),
        torch.tensor(yb_np),
        torch.tensor(ph_np),
        ld_t, lp_t, le_t, eta_t, th_t, rho_t,
        w_max=w_max, drive_scale=drive_scale, warm=warm,
    )
    g_torch = torch.autograd.grad(loss_t, (ld_t, lp_t, le_t, eta_t, th_t, rho_t))

    loss_n, g_ld, g_lp, g_le, g_et, g_th, g_rh = ca_clipped_delta_bptt_numba(
        y_np, yb_np, ph_np, ld_np, lp_val, le_np, eta_np, th_np, rho_val, w_max, drive_scale, warm
    )
    assert abs(float(loss_t.item()) - loss_n) < 1e-12
    for name, gt, gn in zip(
        ("lam_d", "lam_p", "lam_e", "eta", "theta", "rho"),
        g_torch,
        (g_ld, g_lp, g_le, g_et, g_th, g_rh),
    ):
        err = float(np.max(np.abs(gt.detach().numpy() - np.asarray(gn))))
        assert err < 1e-11, f"Gradient mismatch for {name} (drive_scale={drive_scale}, amp={amp_scale}): {err}"

    # Full-resolution rollout parity on sequence 0
    de_n, vd_n, dp_n, _, max_w_n, _, clip_frac = ca_clipped_delta_rollout_numba(
        y_np[0], yb_np[0], ph_np[0], ld_np, lp_val, le_np, eta_np, th_np, rho_val, w_max, drive_scale
    )
    np.testing.assert_allclose(de_n, de_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(vd_n, vd_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(dp_n, dp_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    assert max_w_n <= w_max + 1e-12
    if amp_scale > 2.0 and drive_scale >= 2.0:
        assert clip_frac > 0.0, "High-amplitude test must exercise active clipping boundary."


def test_clipped_delta_respects_hard_weight_bound_under_extreme_spike() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(scale=1e3, size=(30, 3)).astype(np.float64)
    yb = np.zeros_like(y)
    ph = rng.normal(scale=1.0, size=(30, 3, 6)).astype(np.float64)
    _, _, _, _, max_w, _, clip_frac = ca_clipped_delta_rollout_numba(
        y, yb, ph, np.full(3, 0.6), 0.5, np.full(6, 0.5), np.full(3, 0.9), np.full(3, 0.1), 0.005, 2.5, 2.5
    )
    assert max_w <= 2.5 + 1e-12
    assert clip_frac > 0.1


def test_variant_h_sigeta_contract() -> None:
    diff = assert_variant_h_sigeta_contract()
    assert sorted(diff) == ["init_raw_eta", "label", "name", "sigmoid_eta"]
    assert VARIANT_H_SIGETA.sigmoid_eta is True
    assert VARIANT_H_SIGETA.init_raw_eta == pytest.approx(-1.2)
    assert VARIANT_H_SIGETA.per_ch_eta is False
    assert VARIANT_H_SIGETA.per_ch_theta is False
    assert VARIANT_H_SIGETA.per_ch_comp is True


@pytest.mark.parametrize("amp_scale", [0.4, 3.0])
def test_hsig_clip_global_theta_numba_bptt_matches_pytorch_autograd(amp_scale: float) -> None:
    """Global-threshold Hsig-Clip Numba BPTT must match PyTorch float64 autograd <= 1e-11."""
    rng = np.random.default_rng(17 if amp_scale < 1.0 else 73)
    bsz, n_steps, k_ch, d_ca3, warm, w_max = 2, 20, 3, 5, 6, 2.5
    y_np = rng.normal(scale=amp_scale, size=(bsz, n_steps, k_ch)).astype(np.float64)
    yb_np = rng.normal(scale=0.3, size=(bsz, n_steps, k_ch)).astype(np.float64)
    ph_np = rng.normal(scale=0.8, size=(bsz, n_steps, k_ch, d_ca3)).astype(np.float64)

    ld_np = np.array([0.65, 0.72, 0.58], dtype=np.float64)
    lp_val = 0.63
    le_np = np.linspace(0.5, 0.8, d_ca3, dtype=np.float64)
    eta_val, th_val, rho_val = 0.55, 0.18, 0.008

    ld_t = torch.tensor(ld_np, dtype=torch.float64, requires_grad=True)
    lp_t = torch.tensor(lp_val, dtype=torch.float64, requires_grad=True)
    le_t = torch.tensor(le_np, dtype=torch.float64, requires_grad=True)
    eta_t = torch.tensor(eta_val, dtype=torch.float64, requires_grad=True)
    th_t = torch.tensor(th_val, dtype=torch.float64, requires_grad=True)
    rho_t = torch.tensor(rho_val, dtype=torch.float64, requires_grad=True)

    loss_t, de_t, vd_t, dp_t, _ = ca_clipped_delta_rollout_torch(
        torch.tensor(y_np), torch.tensor(yb_np), torch.tensor(ph_np),
        ld_t, lp_t, le_t, eta_t, th_t, rho_t,
        w_max=w_max, drive_scale=w_max, warm=warm, per_ch_theta=False,
    )
    g_torch = torch.autograd.grad(loss_t, (ld_t, lp_t, le_t, eta_t, th_t, rho_t))

    loss_n, g_ld, g_lp, g_le, g_et, g_th, g_rh = ca_clipped_delta_bptt_numba(
        y_np, yb_np, ph_np, ld_np, lp_val, le_np, np.full(k_ch, eta_val), np.full(k_ch, th_val),
        rho_val, w_max, w_max, warm, False,
    )
    assert abs(float(loss_t.item()) - loss_n) < 1e-12
    assert float(np.max(np.abs(g_torch[0].detach().numpy() - g_ld))) < 1e-11
    assert abs(float(g_torch[1].item()) - g_lp) < 1e-11
    assert float(np.max(np.abs(g_torch[2].detach().numpy() - g_le))) < 1e-11
    assert abs(float(g_torch[3].item()) - float(np.sum(g_et))) < 1e-11
    assert abs(float(g_torch[4].item()) - float(g_th[0])) < 1e-11
    assert abs(float(g_torch[5].item()) - g_rh) < 1e-11

    de_n, vd_n, dp_n, _, max_w_n, _, _ = ca_clipped_delta_rollout_numba(
        y_np[0], yb_np[0], ph_np[0], ld_np, lp_val, le_np, np.full(k_ch, eta_val), np.full(k_ch, th_val),
        rho_val, w_max, w_max, False,
    )
    np.testing.assert_allclose(de_n, de_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(vd_n, vd_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(dp_n, dp_t[0].detach().numpy(), atol=1e-12, rtol=1e-12)
    assert max_w_n <= w_max + 1e-12


def test_ca_single_pop_jit_numba_parity_and_episode_stats() -> None:
    """Verify CASinglePopPlasticBTSP JIT/Numba parity, bounds, and alarm_episode_stats."""
    from src.models.btsp_audit_controls import (
        _ca_single_pop_btsp_rollout_jit,
        _ca_single_pop_btsp_rollout_numba,
        alarm_episode_stats,
    )

    rng = np.random.default_rng(11)
    n_steps, k_ch, d_ca3, w_bound = 40, 4, 6, 2.5
    y = rng.normal(scale=1.5, size=(n_steps, k_ch)).astype(np.float64)
    ph = rng.normal(scale=0.6, size=(n_steps, k_ch, d_ca3)).astype(np.float64)
    wi = rng.normal(scale=0.3, size=(k_ch, d_ca3)).astype(np.float64)
    bi = rng.normal(scale=0.2, size=(k_ch,)).astype(np.float64)
    ld, lp, le = np.full(k_ch, 0.7), 0.6, np.full(d_ca3, 0.5)
    et, th, rh = np.full(k_ch, 0.3), np.full(k_ch, 0.2), 0.005

    de_j, vd_j, mw_j, _, dr_j = _ca_single_pop_btsp_rollout_jit(
        torch.tensor(y[None], dtype=torch.float64), torch.tensor(ph[None], dtype=torch.float64),
        torch.tensor(wi, dtype=torch.float64), torch.tensor(bi, dtype=torch.float64),
        torch.tensor(ld, dtype=torch.float64), torch.tensor(lp, dtype=torch.float64),
        torch.tensor(le, dtype=torch.float64), torch.tensor(et, dtype=torch.float64),
        torch.tensor(th, dtype=torch.float64), torch.tensor(rh, dtype=torch.float64), w_bound, True,
    )
    de_n, vd_n, mw_n, _, dr_n = _ca_single_pop_btsp_rollout_numba(
        y, ph, wi, bi, ld, lp, le, et, th, rh, w_bound, True
    )
    np.testing.assert_allclose(de_n, de_j[0].numpy(), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(vd_n, vd_j[0].numpy(), atol=1e-11, rtol=1e-11)
    assert mw_n <= w_bound + 1e-12
    assert abs(mw_n - float(mw_j.item())) < 1e-11
    assert dr_n > 0.0 and abs(dr_n - float(dr_j.item())) < 1e-11

    y_tl = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0], dtype=np.int8)
    pred = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0], dtype=np.int8)
    st = alarm_episode_stats(pred, y_tl)
    assert st["n_alarm_ep"] == 4.0
    assert st["n_tp_ep"] == 2.0
    assert st["n_fp_ep"] == 2.0
    assert st["ep_precision"] == pytest.approx(0.5)
    assert st["mean_fp_ep_len"] == pytest.approx(1.5)
