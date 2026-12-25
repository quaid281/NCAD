"""Unit tests for TwoPopNeuralBTSPModel and Milstein-Magee plasticity kernels."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
import torch

from src.models import CellAutonomousNeuralBTSPModel, TwoPopNeuralBTSPModel
from src.models.neural_btsp import (
    _btsp_rollout_jit,
    _btsp_rollout_numba,
    _uni_ema_traces_jit,
    _uni_ema_traces_numba,
)
from src.scoring import PCASPEBaseline
from src.scoring.btsp_monodict import _fit_resolvent_whitener


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def test_jit_and_numba_btsp_rollout_equivalence() -> None:
    """TorchScript and Numba Two-Population BTSP rollouts must match closely."""
    rng = np.random.default_rng(7)
    n_steps, k_ch, d_ca3 = 80, 6, 12
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.7, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3))
    lam_d = rng.uniform(0.80, 0.95, size=(k_ch,))
    lam_p = 0.92
    lam_e = rng.uniform(0.70, 0.90, size=(d_ca3,))
    eta, theta, rho, w_max = 0.14, 0.35, 0.005, 2.5

    de_j, vd_j, dp_j, mw_j, mg_j = _btsp_rollout_jit(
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
    )
    de_n, vd_n, dp_n, mw_n, mg_n = _btsp_rollout_numba(
        y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True
    )
    np.testing.assert_allclose(de_j[0].numpy(), de_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vd_j[0].numpy(), vd_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_j.item()) - mw_n) < 1e-4
    assert abs(float(mg_j.item()) - mg_n) < 1e-4


def test_leave_one_out_exact_zero_self_leakage() -> None:
    """Autograd Jacobian d(phi[:, :, k]) / d(x[:, :, k]) must be identically 0.0."""
    torch.manual_seed(11)
    model = TwoPopNeuralBTSPModel(input_dim=6, d_node=8, d_ca3=12)
    x = torch.randn(2, 10, 6, requires_grad=True)
    _, _, phi = model.encode_ca3(x)
    for k in range(6):
        grad_k = torch.autograd.grad(phi[:, :, k, :].sum(), x, retain_graph=True)[0]
        assert float(grad_k[:, :, k].abs().max().item()) < 1e-12
        other_mask = [j for j in range(6) if j != k]
        assert float(grad_k[:, :, other_mask].abs().max().item()) > 1e-5


def test_strict_causality_and_univariate_fallback() -> None:
    """Future edits cannot affect past scores; K=1 univariate mode fits and scores."""
    rng = np.random.default_rng(13)
    t_ax = np.arange(2600, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 120.0 + k * 0.4) for k in range(5)], axis=1) + 0.05 * rng.normal(
        size=(2600, 5)
    )
    dev = torch.device("cpu")
    model = TwoPopNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12)
    model.fit_two_phase(
        _make_wins(s[:1200], 8), _make_wins(s[900:1600], 1), _make_wins(s[1300:2000], 1), dev, p1_epochs=5, p2_epochs=5
    )
    te_w = _make_wins(s[1700:], 1)[:400]
    te_pert = te_w.copy()
    te_pert[200:] += 12.0
    for pl in (False, True):
        sd_a, _ = model.score_block(te_w, enable_plasticity=pl)
        sd_b, _ = model.score_block(te_pert, enable_plasticity=pl)
        assert np.array_equal(sd_a[:200], sd_b[:200])

    s1 = (np.sin(2 * np.pi * t_ax / 120.0) + 0.05 * rng.normal(size=2600))[:, None]
    m1 = TwoPopNeuralBTSPModel(input_dim=1, d_node=8, d_ca3=12)
    m1.fit_two_phase(
        _make_wins(s1[:1200], 8), _make_wins(s1[900:1600], 1), _make_wins(s1[1300:2000], 1), dev, p1_epochs=5, p2_epochs=5
    )
    y_uni = rng.normal(0.0, 1.0, size=(300, 1))
    lams_t = torch.sigmoid(m1.logit_lam_uni).detach()  # type: ignore[arg-type]
    tr_jit = _uni_ema_traces_jit(torch.from_numpy(y_uni).unsqueeze(0), lams_t)[0].numpy()
    tr_numba_2d = _uni_ema_traces_numba(y_uni, float(lams_t[0].item()), float(lams_t[1].item()))
    tr_numba_1d = _uni_ema_traces_numba(y_uni[:, 0], float(lams_t[0].item()), float(lams_t[1].item()))
    np.testing.assert_allclose(tr_jit, tr_numba_2d, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tr_numba_2d, tr_numba_1d, rtol=1e-12, atol=1e-12)

    x1_w = _make_wins(s1[1700:], 1)[:250]
    ye_b, yb_b, ph_b = m1._encode_ca3_batched(x1_w[:, -1, :], batch_size=64)
    with torch.inference_mode():
        xt1 = torch.from_numpy(m1._standardize(x1_w[:, -1, :])).unsqueeze(0)
        ye_d, yb_d, ph_d = m1.encode_ca3(xt1)
    np.testing.assert_allclose(ye_b, ye_d[0].numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(yb_b, yb_d[0].numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ph_b, ph_d[0].numpy(), rtol=1e-4, atol=1e-4)

    x1_pert = x1_w.copy()
    x1_pert[120:] += 9.0
    sd1_a, _ = m1.score_block(x1_w, enable_plasticity=True)
    sd1_b, _ = m1.score_block(x1_pert, enable_plasticity=True)
    assert len(sd1_a) == 250 and np.all(np.isfinite(sd1_a))
    assert np.array_equal(sd1_a[:120], sd1_b[:120])


def test_milstein_magee_exact_weight_bound() -> None:
    """Bidirectional weight-dependent update keeps |W|, |b_btsp| <= w_max under 1e4 shocks."""
    rng = np.random.default_rng(19)
    n_steps, k_ch, d_ca3, w_max = 120, 6, 12, 2.5
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_e[20:90] += 1.0e4
    y_b = np.zeros_like(y_e)
    phi = rng.normal(0.0, 0.8, size=(n_steps, k_ch, d_ca3))
    de, vd, dp, max_w, _ = _btsp_rollout_numba(
        y_e, y_b, phi, np.full(k_ch, 0.9), 0.92, np.full(d_ca3, 0.85), 0.5, 0.1, 0.002, w_max, True
    )
    assert max_w <= w_max + 1e-6
    assert np.all(np.isfinite(de)) and np.all(np.isfinite(vd)) and np.all(np.isfinite(dp))


def test_meta_learned_eta_separates_stationary_vs_regime_switch() -> None:
    """Synthetic nonlinear ramp & unseen regime switch verify eta separation and plasticity."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(1)
    t_ax = np.arange(10000, dtype=np.float64)
    u1 = 1.5 * np.sin(2 * np.pi * t_ax / 480.0) + 0.5 * np.sin(2 * np.pi * t_ax / 173.0)
    u2 = 1.2 * np.cos(2 * np.pi * t_ax / 370.0)
    x_nl = np.stack(
        [u1, u2, u1**2 - 1.0, np.sin(u1 + u2), u1 * u2, 0.7 * u1 - 0.5 * u2, np.tanh(u1 - u2), 0.5 * (u1**2 + u2**2) - 1.2],
        axis=1,
    ) + 0.04 * rng.normal(size=(10000, 8))
    x_nl_te = x_nl[6500:].copy()
    ramp = np.linspace(0.0, 1.3, 1200)
    x_nl_te[1200:2400, 2] += ramp
    x_nl_te[1200:2400, 4] -= 0.7 * ramp
    y_nl = np.zeros(len(x_nl_te) - 319, dtype=int)
    w_ramp = _make_wins(x_nl_te, 1)
    # window index t corresponds to raw point t + 319
    y_nl[1200 - 319 : 2400 - 319] = 1

    tr_w = _make_wins(x_nl[:4200], 16)
    sel_w = _make_wins(x_nl[3800:5400], 1)
    q_w = _make_wins(x_nl[5000:6500], 1)
    cal_w = sel_w[-400:]

    m_stat = TwoPopNeuralBTSPModel(input_dim=8, d_node=12, d_ca3=16)
    tel_stat = m_stat.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=20, p2_epochs=30, seed=42)
    pca = PCASPEBaseline().fit(tr_w)
    sc_pca = pca.score_windows(w_ramp)
    sd_nl, _ = m_stat.score_block(w_ramp, enable_plasticity=True)
    assert roc_auc_score(y_nl, sd_nl, max_fpr=0.05) > 0.70
    assert roc_auc_score(y_nl, sd_nl, max_fpr=0.05) > roc_auc_score(y_nl, sc_pca, max_fpr=0.05)

    # Regime-switching synthetic probe
    rng2 = np.random.default_rng(2)
    c = rng2.normal(0.0, 2.0, size=(6, 8))
    xs = np.zeros((10800, 8), dtype=np.float64)
    for st in range(0, 4400, 400):
        xs[st : st + 400] = c[(st // 400) % 3] + 0.12 * rng2.normal(size=(400, 8))
    xs[4400:5200] = c[3] + 0.12 * rng2.normal(size=(800, 8))
    xs[5200:6000] = c[0] + 0.12 * rng2.normal(size=(800, 8))
    xs[6000:7200] = c[1] + 0.12 * rng2.normal(size=(1200, 8))
    xs[7200:7800] = c[0] + 0.12 * rng2.normal(size=(600, 8))
    xs[7800:9800] = c[4] + 0.12 * rng2.normal(size=(2000, 8))
    xs[9800:] = c[1] + 0.12 * rng2.normal(size=(1000, 8))
    xs[8900:9060, 0] += 3.0
    xs[8900:9060, 3] -= 2.5

    m_sw = TwoPopNeuralBTSPModel(input_dim=8, d_node=12, d_ca3=16)
    tel_sw = m_sw.fit_two_phase(
        _make_wins(xs[:4400], 16), _make_wins(xs[4100:5500], 1), _make_wins(xs[5200:6600], 1), dev,
        p1_epochs=20, p2_epochs=35, seed=42,
    )
    assert tel_sw["learned_eta"] > tel_stat["learned_eta"] + 0.03

    cal_sw = _make_wins(xs[5800:7000], 1)
    te_sw = _make_wins(xs[7000:], 1)
    y_sw = np.zeros(len(te_sw), dtype=int)
    y_sw[8900 - 7000 - 319 : 9060 - 7000 - 319] = 1
    sd_c0, _ = m_sw.score_block(cal_sw, enable_plasticity=False)
    sd_t0, _ = m_sw.score_block(te_sw, enable_plasticity=False)
    tau0 = float(np.quantile(sd_c0, 0.995))

    sd_c1, _ = m_sw.score_block(cal_sw, enable_plasticity=True)
    sd_t1, _ = m_sw.score_block(te_sw, enable_plasticity=True)
    tau1 = float(np.quantile(sd_c1, 0.995))

    fpr0 = float(np.mean(sd_t0[y_sw == 0] > tau0))
    fpr1 = float(np.mean(sd_t1[y_sw == 0] > tau1))
    assert fpr1 <= fpr0 / 3.0


def test_ablation_flags_causality_and_unbounded_behavior() -> None:
    """Drop-one ablation flags preserve strict causality and behave cleanly."""
    rng = np.random.default_rng(29)
    n_steps, k_ch, d_ca3, w_max = 120, 4, 8, 2.5
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_e[20:70] += 1.0e4
    y_b = np.zeros_like(y_e)
    phi = rng.normal(0.0, 0.8, size=(n_steps, k_ch, d_ca3))
    _, _, _, max_w_bnd, _ = _btsp_rollout_numba(
        y_e, y_b, phi, np.full(k_ch, 0.9), 0.92, np.full(d_ca3, 0.85), 0.5, 0.1, 0.002, w_max, True
    )
    _, _, _, max_w_unb, _ = _btsp_rollout_numba(
        y_e, y_b, phi, np.full(k_ch, 0.9), 0.92, np.full(d_ca3, 0.85), 0.5, 0.1, 0.002, w_max, True, False, False, True
    )
    assert max_w_bnd <= w_max + 1e-6
    assert max_w_unb > w_max + 1.0

    t_ax = np.arange(2600, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 100.0 + j * 0.5) for j in range(4)], axis=1) + 0.05 * rng.normal(size=(2600, 4))
    tr_w, sel_w, q_w, te_w = _make_wins(s[:1200], 8), _make_wins(s[900:1600], 1), _make_wins(s[1300:2000], 1), _make_wins(s[1700:], 1)[:240]
    te_pert = te_w.copy()
    te_pert[110:] += 8.0
    dev = torch.device("cpu")
    for kw in (
        {"single_pop": True},
        {"ungated_plateau": True},
        {"unbounded_hebbian": True},
        {"score_vd": True},
        {"skip_meta_bptt": True},
    ):
        m = TwoPopNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12, **kw)
        m.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=4, p2_epochs=4, seed=42)
        sc_a, _ = m.score_block(te_w, enable_plasticity=True)
        sc_b, _ = m.score_block(te_pert, enable_plasticity=True)
        assert np.all(np.isfinite(sc_a))
        assert np.array_equal(sc_a[:110], sc_b[:110])


def test_gain_floor_lifts_only_damped_directions() -> None:
    """The floor reopens near-constant directions and leaves high-variance gains untouched."""
    rng = np.random.default_rng(3)
    sd = np.array([0.0, 0.01, 1.0, 5.0])
    x = np.linalg.qr(rng.normal(size=(4000, 4)))[0] * np.sqrt(3999.0) * sd
    ones = np.ones(4, dtype=bool)
    base = np.linalg.eigvalsh(np.cov(x.T))
    delta = max(2e-2, 0.05 * float(np.median(base) + 1e-4))
    peak = 0.5 / np.sqrt(delta)

    g0 = np.linalg.norm(_fit_resolvent_whitener(x, ones)[1], axis=1)
    g1 = np.linalg.norm(_fit_resolvent_whitener(x, ones, 0.5)[1], axis=1)
    assert g0[0] < 1e-6
    np.testing.assert_allclose(g1[:2], 0.5 * peak, rtol=1e-2)
    np.testing.assert_allclose(g1[2:], g0[2:], rtol=1e-5)
    with pytest.raises(ValueError, match="gain_floor"):
        _fit_resolvent_whitener(x, ones, 1.5)


@pytest.mark.parametrize("cls", [TwoPopNeuralBTSPModel, CellAutonomousNeuralBTSPModel])
def test_models_forward_gain_floor_to_dead_sensor(cls) -> None:
    rng = np.random.default_rng(5)
    s = np.sin(np.arange(2000)[:, None] / np.array([9.0, 14.0, 23.0])) + 0.1 * rng.normal(size=(2000, 3))
    s[:, 2] = 0.0
    wins = _make_wins(s[:1000], 8), _make_wins(s[700:1300]), _make_wins(s[1000:1700])
    gains = []
    for floor in (0.0, 0.5):
        m = cls(3, d_node=8, d_ca3=8, gain_floor=floor)
        m.fit_two_phase(*wins, torch.device("cpu"), p1_epochs=2, p2_epochs=2)
        gains.append(float(np.linalg.norm(m._whiten_pl["w_d"][2])))
    assert gains[1] > 5.0 * gains[0]


def test_univariate_phase1_trains_on_consecutive_samples() -> None:
    """A period-16 signal is constant at stride 16, so it is learnable only in time order."""
    rng = np.random.default_rng(17)
    s = (np.sin(2.0 * np.pi * np.arange(5000) / 16.0) + 0.05 * rng.normal(size=5000))[:, None]
    m = TwoPopNeuralBTSPModel(input_dim=1)
    m.fit_two_phase(_make_wins(s[:3000], 16), _make_wins(s[2800:3700]), _make_wins(s[3500:4400]), torch.device("cpu"), p2_epochs=1)
    y, y_base, _ = m._encode_ca3_batched(s[4400:])
    assert np.mean((y - y_base)[16:] ** 2) < 0.25 * np.var(y)


def test_allow_self_ablation_breaks_zero_self_leakage_and_preserves_causality() -> None:
    """allow_self=True opens diagonal self-coupling while preserving param count and causality."""
    torch.manual_seed(19)
    m_peer = TwoPopNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12, allow_self=False)
    torch.manual_seed(19)
    m_self = TwoPopNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12, allow_self=True)
    assert sum(p.numel() for p in m_peer.parameters()) == sum(p.numel() for p in m_self.parameters())
    assert float(torch.diag(m_peer.off_diag).abs().max().item()) == 0.0
    assert float(torch.diag(m_self.off_diag).min().item()) == 1.0

    x = torch.randn(2, 8, 5, requires_grad=True)
    _, _, phi_p = m_peer.encode_ca3(x)
    _, _, phi_s = m_self.encode_ca3(x)
    for k in range(5):
        gp = torch.autograd.grad(phi_p[:, :, k, :].sum(), x, retain_graph=True)[0]
        gs = torch.autograd.grad(phi_s[:, :, k, :].sum(), x, retain_graph=True)[0]
        assert float(gp[:, :, k].abs().max().item()) < 1e-12
        assert float(gs[:, :, k].abs().max().item()) > 1e-5

    # End-to-end fit + strict temporal causality for both V1 and CA with allow_self=True
    rng = np.random.default_rng(23)
    t_ax = np.arange(2200, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 100.0 + k * 0.5) for k in range(4)], axis=1) + 0.05 * rng.normal(
        size=(2200, 4)
    )
    wins = (_make_wins(s[:1000], 8), _make_wins(s[700:1300], 1), _make_wins(s[1000:1600], 1))
    te_w = _make_wins(s[1400:], 1)[:250]
    te_pert = te_w.copy()
    te_pert[120:] += 10.0
    dev = torch.device("cpu")

    v1 = TwoPopNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12, allow_self=True)
    v1.fit_two_phase(*wins, dev, p1_epochs=3, p2_epochs=3, seed=42)
    ca = CellAutonomousNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12, allow_self=True)
    ca.fit_two_phase(*wins, dev, p1_epochs=3, p2_epochs=3, seed=42, phase1_source=v1)
    for m in (v1, ca):
        sa, _ = m.score_block(te_w, enable_plasticity=True)
        sb, _ = m.score_block(te_pert, enable_plasticity=True)
        assert np.all(np.isfinite(sa))
        assert np.array_equal(sa[:120], sb[:120])
