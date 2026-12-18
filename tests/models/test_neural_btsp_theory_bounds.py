"""Numerical verification of Propositions 1-3 for TwoPopNeuralBTSPModel."""

from __future__ import annotations

import numpy as np
import torch

from src.models import TwoPopNeuralBTSPModel
from src.models.neural_btsp import _btsp_rollout_numba


def _rollout_with_weights(
    y_e: np.ndarray,
    y_b: np.ndarray,
    phi: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: float,
    theta: float,
    rho: float,
    w_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of _btsp_rollout_numba returning per-step W, b, q, and e trajectories."""
    n_steps, k_ch = y_e.shape
    d_ca3 = phi.shape[2]
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros(k_ch, dtype=np.float64)
    q = np.zeros(k_ch, dtype=np.float64)
    w_mat = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_vec = np.zeros(k_ch, dtype=np.float64)

    d_st_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    vd_out = np.empty((n_steps, k_ch), dtype=np.float64)
    dy_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)
    w_hist = np.empty((n_steps + 1, k_ch, d_ca3), dtype=np.float64)
    b_hist = np.empty((n_steps + 1, k_ch), dtype=np.float64)
    w_hist[0] = w_mat
    b_hist[0] = b_vec

    for t in range(n_steps):
        d_st = y_e[t] - y_b[t]
        dy_pl = np.sum(w_mat * phi[t], axis=1) + b_vec
        d_pl = d_st - dy_pl
        n_st = float(np.sum(d_st * d_st))
        n_pl = float(np.sum(d_pl * d_pl))
        mix_g = 1.0 / (1.0 + np.exp(-np.clip(6.0 * (n_st - n_pl), -40.0, 40.0)))
        d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl
        vd = lam_d * vd + (1.0 - lam_d) * d_eff
        e = lam_e[None, :] * e + (1.0 - lam_e[None, :]) * phi[t]

        d_st_out[t] = d_st
        d_pl_out[t] = d_pl
        d_eff_out[t] = d_eff
        vd_out[t] = vd
        dy_pl_out[t] = dy_pl

        if eta > 0.0 and t > 4:
            vd_rms = float(np.sqrt(np.mean(vd * vd) + 1e-6))
            g_plat = 1.0 / (1.0 + np.exp(-np.clip(4.0 * (vd_rms - theta), -40.0, 40.0)))
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)
            e_sq = 1.0 + np.sum(e * e, axis=1)
            drv_w = eta * (q[:, None] * e) / e_sq[:, None]
            ap_w = np.maximum(drv_w, 0.0) / (1.0 + np.maximum(drv_w, 0.0))
            am_w = np.maximum(-drv_w, 0.0) / (1.0 + np.maximum(-drv_w, 0.0))
            w_dec = (1.0 - rho) * w_mat
            w_mat = w_dec + (w_max - w_dec) * ap_w - (w_max + w_dec) * am_w

            drv_b = eta * q / e_sq
            ap_b = np.maximum(drv_b, 0.0) / (1.0 + np.maximum(drv_b, 0.0))
            am_b = np.maximum(-drv_b, 0.0) / (1.0 + np.maximum(-drv_b, 0.0))
            b_dec = (1.0 - rho) * b_vec
            b_vec = b_dec + (w_max - b_dec) * ap_b - (w_max + b_dec) * am_b

        w_hist[t + 1] = w_mat
        b_hist[t + 1] = b_vec
    return d_st_out, d_pl_out, d_eff_out, vd_out, dy_pl_out, np.concatenate(
        [np.linalg.norm(w_hist[:-1], axis=(1, 2))[:, None], np.linalg.norm(b_hist[:-1], axis=1)[:, None]],
        axis=1,
    )


def test_prop1_forward_invariance_and_bibo_bounds() -> None:
    """Verify exact Proposition 1 bounds under bounded and extreme shock inputs."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    k_ch, d_ca3, n_steps = 5, 12, 90
    model = TwoPopNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=d_ca3, w_max=2.5)
    model.x_mu_ = np.zeros(k_ch, dtype=np.float32)
    model.x_sd_ = np.ones(k_ch, dtype=np.float32)

    x_bounded = rng.uniform(-3.0, 3.0, size=(n_steps, k_ch)).astype(np.float32)
    x_shock = x_bounded.copy()
    x_shock[15:30] = 1.0e6
    x_shock[45:60] = -1.0e6

    for x_seq in (x_bounded, x_shock):
        with torch.inference_mode():
            ye_t, yb_t, phi_t = model.encode_ca3(torch.from_numpy(x_seq).unsqueeze(0))
        ye = ye_t[0].numpy().astype(np.float64)
        yb = yb_t[0].numpy().astype(np.float64)
        phi = phi_t[0].numpy().astype(np.float64)
        lam_d, lam_p, lam_e, _, theta, rho = model._btsp_params_numpy()
        eta = 0.8

        de_n, vd_n, dp_n, max_w, _ = _btsp_rollout_numba(
            ye, yb, phi, lam_d, lam_p, lam_e, eta, theta, rho, model.w_max, True
        )
        assert max_w < model.w_max
        assert np.all(np.linalg.norm(phi, axis=2) < np.sqrt(d_ca3))
        assert np.all(np.linalg.norm(phi.reshape(n_steps, -1), axis=1) < np.sqrt(k_ch * d_ca3))

        w_base_f = float(torch.linalg.norm(model.w_base).item())
        b_base_n = float(torch.linalg.norm(model.b_base).item())
        b_base_bound = w_base_f * np.sqrt(d_ca3) + b_base_n
        assert np.all(np.linalg.norm(yb, axis=1) <= b_base_bound + 1e-6)

        m_x = float(np.max(np.linalg.norm(x_seq.astype(np.float64), axis=1)))
        b_y = min(m_x, float(np.sqrt(k_ch) * np.arcsinh(m_x)))
        b_st = b_y + b_base_bound
        b_pl = b_st + np.sqrt(k_ch) * model.w_max * (d_ca3 + 1)
        vd_factor = min(np.sqrt(k_ch), (1.0 - float(lam_d.min())) / (1.0 - float(lam_d.max())))
        assert np.all(np.linalg.norm(de_n, axis=1) <= b_pl + 1e-6)
        assert np.all(np.linalg.norm(dp_n, axis=1) <= b_pl + 1e-6)
        assert np.all(np.linalg.norm(vd_n, axis=1) <= vd_factor * b_pl + 1e-6)


def test_prop2_zero_self_leakage_and_causal_non_degeneracy() -> None:
    """Verify exact zero self-leakage (K>=2), strict lag (K=1), and d(d_st)/d(x) > 0."""
    torch.manual_seed(7)
    n_steps, k_ch = 12, 4
    m_multi = TwoPopNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=10)
    x_raw = torch.randn(1, n_steps, k_ch, dtype=torch.float64, requires_grad=True)
    m_multi.double()
    ye, yb, phi = m_multi.encode_ca3(x_raw)
    d_st = ye - yb

    for k in range(k_ch):
        for t in (0, n_steps // 2, n_steps - 1):
            g_phi = torch.autograd.grad(phi[0, t, k].sum(), x_raw, retain_graph=True)[0]
            g_yb = torch.autograd.grad(yb[0, t, k], x_raw, retain_graph=True)[0]
            assert float(g_phi[0, :, k].abs().max().item()) == 0.0
            assert float(g_yb[0, :, k].abs().max().item()) == 0.0

            g_dst = torch.autograd.grad(d_st[0, t, k], x_raw, retain_graph=True)[0]
            expected = 1.0 / float(torch.sqrt(1.0 + x_raw[0, t, k] ** 2).item())
            np.testing.assert_allclose(float(g_dst[0, t, k].item()), expected, rtol=1e-10, atol=1e-10)

    m_uni = TwoPopNeuralBTSPModel(input_dim=1, d_node=8, d_ca3=10).double()
    x_uni = torch.randn(1, n_steps, 1, dtype=torch.float64, requires_grad=True)
    ye1, yb1, phi1 = m_uni.encode_ca3(x_uni)
    d_st1 = ye1 - yb1
    for t in (0, 5, n_steps - 1):
        g_phi1 = torch.autograd.grad(phi1[0, t, 0].sum(), x_uni, retain_graph=True)[0]
        g_yb1 = torch.autograd.grad(yb1[0, t, 0], x_uni, retain_graph=True)[0]
        assert float(g_phi1[0, t:, 0].abs().max().item()) == 0.0
        assert float(g_yb1[0, t:, 0].abs().max().item()) == 0.0
        if t > 0:
            assert float(g_phi1[0, :t, 0].abs().max().item()) > 1e-6
        g_dst1 = torch.autograd.grad(d_st1[0, t, 0], x_uni, retain_graph=True)[0]
        expected1 = 1.0 / float(torch.sqrt(1.0 + x_uni[0, t, 0] ** 2).item())
        np.testing.assert_allclose(float(g_dst1[0, t, 0].item()), expected1, rtol=1e-10, atol=1e-10)


def test_prop3_conservation_identity_and_absorption_boundary() -> None:
    """Verify exact d_st == d_pl + Delta y_pl conservation and ramp absorption vs escape."""
    rng = np.random.default_rng(19)
    n_steps, k_ch, d_ca3 = 200, 4, 8
    lam_d = np.full(k_ch, 0.90)
    lam_p, lam_e = 0.92, np.full(d_ca3, 0.80)
    eta, theta, rho, w_max = 0.12, 0.40, 0.002, 2.5

    phi = rng.normal(0.0, 0.4, size=(n_steps, k_ch, d_ca3))
    y_e = rng.normal(0.0, 0.8, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.2, size=(n_steps, k_ch))
    d_st, d_pl, _, _, dy_pl, wb_norms = _rollout_with_weights(
        y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max
    )
    np.testing.assert_allclose(d_st, d_pl + dy_pl, rtol=1e-12, atol=1e-12)
    lhs = np.sqrt(d_ca3) * wb_norms[:, 0] + wb_norms[:, 1]
    dy_norm = np.linalg.norm(dy_pl, axis=1)
    assert np.all(lhs + 1e-12 >= dy_norm)
    assert np.all(dy_norm + 1e-12 >= np.linalg.norm(d_st, axis=1) - np.linalg.norm(d_pl, axis=1))

    # Linear ramp transition: ultra-slow absorbed vs fast-onset escape
    t_len = 160
    phi_c = np.zeros((t_len, k_ch, d_ca3))
    phi_c[:, :, 0] = 0.5
    y_b_c = np.zeros((t_len, k_ch))
    t_ax = np.arange(t_len, dtype=np.float64)[:, None]

    g_mid = 0.5 * (1.0 / (1.0 + np.exp(4.0 * theta)) + 0.5)
    kap = w_max * eta * g_mid
    a_s = rho / (rho + kap)
    denom = a_s * (t_len - 1.0 - lam_d[0] / (1.0 - lam_d[0])) + (kap / ((rho + kap) ** 2)) * (
        1.0 + rho * lam_p / (1.0 - lam_p)
    )
    mu_crit = theta / denom

    de_slow, vd_slow, dp_slow, _, dy_slow, wb_slow = _rollout_with_weights(
        np.repeat(0.3 * mu_crit * t_ax, k_ch, axis=1), y_b_c, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max
    )
    de_fast, vd_fast, _, _, _, _ = _rollout_with_weights(
        np.repeat(3.0 * mu_crit * t_ax, k_ch, axis=1), y_b_c, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max
    )
    assert float(np.max(np.abs(vd_slow))) < theta
    assert float(np.max(np.abs(vd_fast))) > theta
    assert float(np.max(np.abs(de_slow))) < 0.5 * float(np.max(np.abs(de_fast)))
    assert float(wb_slow[-1, 0] + wb_slow[-1, 1]) > 0.25 and float(np.linalg.norm(dy_slow[-1])) > float(
        np.linalg.norm(dp_slow[-1])
    )
