"""Unit tests for online-adaptive and fast-weight baselines."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    OnlineLOO_RLS,
    OnlinePAST_PCA,
    _delta_fwp_rollout_jit,
    _delta_fwp_rollout_numba,
    _fit_loo_ridge_init,
    _to_asinh,
)


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 64) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def _synth_multivar(n: int = 1400, k_ch: int = 6, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    u1 = np.sin(2.0 * np.pi * t / 90.0)
    u2 = np.cos(2.0 * np.pi * t / 65.0)
    cols = [u1, u2, 0.8 * u1 - 0.5 * u2, np.sin(u1 + u2), 0.6 * u1 * u2, -0.7 * u2 + 0.3 * u1]
    return np.stack(cols[:k_ch], axis=1) + 0.05 * rng.normal(size=(n, k_ch))


def test_jit_and_numba_delta_fwp_equivalence() -> None:
    """TorchScript and Numba Delta-Rule rollouts must match closely."""
    rng = np.random.default_rng(11)
    n_steps, k_ch, d_ca3 = 80, 6, 12
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.7, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3))
    eta, rho = 0.22, 0.004

    dp_j, mw_j = _delta_fwp_rollout_jit(
        torch.from_numpy(y_e).unsqueeze(0),
        torch.from_numpy(y_b).unsqueeze(0),
        torch.from_numpy(phi).unsqueeze(0),
        torch.tensor(eta, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    dp_n, mw_n = _delta_fwp_rollout_numba(y_e, y_b, phi, eta, rho)
    np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-5, atol=1e-5)
    assert abs(float(mw_j.item()) - mw_n) < 1e-5


def test_loo_zero_self_leakage_and_delta_fwp_jacobian() -> None:
    """LOO filters and NeuralDeltaFWP encoder must have exact zero self-leakage."""
    s = _synth_multivar(1200, k_ch=5, seed=3)
    tr_w = _make_wins(s[:600], stride=8)
    sel_w = _make_wins(s[500:850], stride=1)
    q_w = _make_wins(s[750:1100], stride=1)

    for cls in (OnlineLOO_NLMS, OnlineLOO_RLS):
        m = cls(input_dim=5)
        m.fit(tr_w, sel_w, q_w)
        assert np.all(np.diag(m.w0_) == 0.0)
        y_seq = _to_asinh(sel_w[:, -1, :], m.x_mu_, m.x_sd_)  # type: ignore[arg-type]
        r_base, _ = m._run_residuals(y_seq, m.selected_hp_)
        t_probe, k_probe, delta = 40, 2, 3.5
        y_pert = y_seq.copy()
        y_pert[t_probe, k_probe] += delta
        r_pert, _ = m._run_residuals(y_pert, m.selected_hp_)
        # Prediction yhat[t_probe, k_probe] cannot depend on y[t_probe, k_probe]
        assert abs((r_pert[t_probe, k_probe] - r_base[t_probe, k_probe]) - delta) < 1e-12

    w0_chk, _ = _fit_loo_ridge_init(_to_asinh(tr_w[:, -1, :], np.zeros(5, np.float32), np.ones(5, np.float32)))
    assert np.all(np.diag(w0_chk) == 0.0)

    fwp = NeuralDeltaFWP(input_dim=5, d_node=8, d_ca3=12)
    x = torch.randn(2, 10, 5, requires_grad=True)
    _, _, phi = fwp.backbone.encode_ca3(x)
    for k in range(5):
        grad_k = torch.autograd.grad(phi[:, :, k, :].sum(), x, retain_graph=True)[0]
        assert float(grad_k[:, :, k].abs().max().item()) < 1e-12
        other = [j for j in range(5) if j != k]
        assert float(grad_k[:, :, other].abs().max().item()) > 1e-5
    assert fwp.phase1_param_count() < 6000


def test_strict_causality_and_univariate_fallback() -> None:
    """Future perturbations cannot alter past scores; K=1 fallback works for all 4 models."""
    dev = torch.device("cpu")
    s = _synth_multivar(1600, k_ch=5, seed=5)
    tr_w, sel_w, q_w = _make_wins(s[:700], 8), _make_wins(s[600:950], 1), _make_wins(s[900:1250], 1)
    te_w = _make_wins(s[1200:], 1)[:250]
    te_pert = te_w.copy()
    te_pert[120:] += 10.0

    models = [
        OnlineLOO_NLMS(5),
        OnlineLOO_RLS(5),
        OnlinePAST_PCA(5),
        NeuralDeltaFWP(5, d_node=8, d_ca3=12),
    ]
    for m in models:
        if isinstance(m, NeuralDeltaFWP):
            m.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=4, p2_epochs=5, seed=42)
        else:
            m.fit(tr_w, sel_w, q_w)
        sa, _ = m.score_block(te_w)
        sb, _ = m.score_block(te_pert)
        assert np.all(np.isfinite(sa))
        assert np.array_equal(sa[:120], sb[:120])

    # K=1 univariate fallback
    rng = np.random.default_rng(17)
    t_ax = np.arange(1500, dtype=np.float64)
    s1 = (np.sin(2.0 * np.pi * t_ax / 80.0) + 0.05 * rng.normal(size=1500))[:, None]
    tr1, sel1, q1 = _make_wins(s1[:650], 8), _make_wins(s1[550:900], 1), _make_wins(s1[850:1200], 1)
    te1 = _make_wins(s1[1150:], 1)[:220]
    te1_pert = te1.copy()
    te1_pert[100:] += 8.0

    for m1 in (OnlineLOO_NLMS(1), OnlineLOO_RLS(1), OnlinePAST_PCA(1), NeuralDeltaFWP(1, d_node=8, d_ca3=12)):
        if isinstance(m1, NeuralDeltaFWP):
            m1.fit_two_phase(tr1, sel1, q1, dev, p1_epochs=4, p2_epochs=5, seed=42)
        else:
            m1.fit(tr1, sel1, q1)
        s1a, _ = m1.score_block(te1)
        s1b, _ = m1.score_block(te1_pert)
        assert len(s1a) == 220 and np.all(np.isfinite(s1a))
        assert np.array_equal(s1a[:100], s1b[:100])


def test_finite_stability_under_extreme_shocks_and_high_k() -> None:
    """All 4 models stay finite and well-conditioned under 1e4 shocks and collinear high K."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(23)
    base = _synth_multivar(1100, k_ch=6, seed=23)
    # Append collinear + zero-variance channels to test high-K conditioning
    col_extra = np.column_stack([base[:, 0], np.zeros(len(base)), base[:, 1] * 0.5 + 1.0, base[:, 2] - base[:, 3]])
    s_hi = np.concatenate([base, col_extra], axis=1) + 1e-5 * rng.normal(size=(len(base), 10))
    tr_w, sel_w, q_w = _make_wins(s_hi[:500], 8), _make_wins(s_hi[420:720], 1), _make_wins(s_hi[680:950], 1)

    te_shock = _make_wins(s_hi[850:], 1)
    te_shock[30:90, -1, 0] += 1.0e4
    te_shock[30:90, -1, 3] -= 1.0e4

    for m in (OnlineLOO_NLMS(10), OnlineLOO_RLS(10), OnlinePAST_PCA(10), NeuralDeltaFWP(10, d_node=8, d_ca3=12)):
        if isinstance(m, NeuralDeltaFWP):
            m.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=4, p2_epochs=5, seed=42)
        else:
            m.fit(tr_w, sel_w, q_w)
        sc, info = m.score_block(te_shock)
        assert np.all(np.isfinite(sc))
        assert np.isfinite(info["max_abs_w"])
        assert np.max(sc[30:90]) > np.median(sc[:25])


def test_regime_switch_adaptation() -> None:
    """On a piecewise regime-switching probe, all 4 models adapt and detect injected faults."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(29)
    centers = rng.normal(0.0, 2.0, size=(5, 6))
    xs = np.zeros((5200, 6), dtype=np.float64)
    for st in range(0, 1600, 200):
        xs[st : st + 200] = centers[(st // 200) % 3] + 0.1 * rng.normal(size=(200, 6))
    xs[1600:2100] = centers[3] + 0.1 * rng.normal(size=(500, 6))
    xs[2100:2600] = centers[4] + 0.1 * rng.normal(size=(500, 6))
    xs[2600:] = centers[1] + 0.1 * rng.normal(size=(2600, 6))
    t_f = np.arange(60, dtype=np.float64)
    xs[4200:4260, 0] += 2.5 + 1.5 * np.sin(0.6 * t_f)
    xs[4200:4260, 2] -= 2.5 + 1.5 * np.cos(0.5 * t_f)

    w_len = 64
    tr_w = _make_wins(xs[:1400], 8, w_len)
    sel_w = _make_wins(xs[1300:1850], 1, w_len)
    q_w = _make_wins(xs[1800:2350], 1, w_len)
    te_w = _make_wins(xs[2350:], 1, w_len)
    y_te = np.zeros(len(te_w), dtype=int)
    sw_idx = 2600 - 2350 - (w_len - 1)
    f_start, f_end = 4200 - 2350 - (w_len - 1), 4260 - 2350 - (w_len - 1)
    y_te[f_start:f_end] = 1

    for m in (OnlineLOO_NLMS(6), OnlineLOO_RLS(6), OnlinePAST_PCA(6), NeuralDeltaFWP(6, d_node=8, d_ca3=12)):
        if isinstance(m, NeuralDeltaFWP):
            tel = m.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=10, p2_epochs=20, seed=42)
            assert 0.0 < tel["learned_eta"] < 0.95
            assert 0.0 < tel["learned_rho"] < 0.02
        else:
            m.fit(tr_w, sel_w, q_w)
        sc, _ = m.score_block(te_w)
        assert np.mean(sc[sw_idx + 120 : sw_idx + 400] ** 2) < 0.5 * np.mean(sc[sw_idx : sw_idx + 3] ** 2)
        tau_995 = float(np.quantile(sc[y_te == 0], 0.995))
        auc_full = roc_auc_score(y_te, sc)
        assert float(np.max(sc[f_start:f_end])) > tau_995 and auc_full > 0.75, (
            f"{type(m).__name__} peak={np.max(sc[f_start:f_end]):.2f}<=tau995={tau_995:.2f}, AUC={auc_full:.3f}"
        )
