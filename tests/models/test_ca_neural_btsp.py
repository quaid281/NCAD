"""Unit and synthetic-probe tests for CellAutonomousNeuralBTSPModel (V2)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from src.models.ca_neural_btsp import (
    CellAutonomousNeuralBTSPModel,
    _ca_btsp_rollout_jit,
    _ca_btsp_rollout_numba,
)
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.scoring import PCASPEBaseline
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er


def _make_wins(series: np.ndarray, stride: int = 1, w_len: int = 320) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, stride)
    return np.stack([series[i : i + w_len] for i in idx], axis=0).astype(np.float32)


def test_jit_and_numba_ca_rollout_equivalence() -> None:
    """TorchScript and Numba cell-autonomous BTSP rollouts must match closely."""
    rng = np.random.default_rng(7)
    n_steps, k_ch, d_ca3 = 90, 6, 12
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_b = rng.normal(0.0, 0.7, size=(n_steps, k_ch))
    phi = rng.normal(0.0, 0.5, size=(n_steps, k_ch, d_ca3))
    lam_d = rng.uniform(0.55, 0.90, size=(k_ch,))
    lam_p = 0.65
    lam_e = rng.uniform(0.50, 0.85, size=(d_ca3,))
    eta = rng.uniform(0.05, 0.30, size=(k_ch,))
    theta = rng.uniform(0.10, 0.50, size=(k_ch,))
    rho, w_max = 0.004, 2.5

    de_j, vd_j, dp_j, mw_j, mg_j = _ca_btsp_rollout_jit(
        torch.from_numpy(y_e).unsqueeze(0),
        torch.from_numpy(y_b).unsqueeze(0),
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
    de_n, vd_n, dp_n, mw_n, mg_n = _ca_btsp_rollout_numba(
        y_e, y_b, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True
    )
    np.testing.assert_allclose(de_j[0].numpy(), de_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vd_j[0].numpy(), vd_n, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dp_j[0].numpy(), dp_n, rtol=1e-4, atol=1e-4)
    assert abs(float(mw_j.item()) - mw_n) < 1e-4
    assert abs(float(mg_j.item()) - mg_n) < 1e-4


def test_prop1_bound_prop2_zero_self_leakage_and_causality() -> None:
    """Verify Proposition 1 (|W|,|b| <= w_max), Proposition 2 (zero self-leakage), and block causality."""
    rng = np.random.default_rng(19)
    n_steps, k_ch, d_ca3, w_max = 120, 6, 12, 2.5
    y_e = rng.normal(0.0, 1.0, size=(n_steps, k_ch))
    y_e[20:90] += 1.0e4
    y_b = np.zeros_like(y_e)
    phi = rng.normal(0.0, 0.8, size=(n_steps, k_ch, d_ca3))
    de, vd, dp, max_w, _ = _ca_btsp_rollout_numba(
        y_e, y_b, phi, np.full(k_ch, 0.6), 0.5, np.full(d_ca3, 0.5),
        np.full(k_ch, 0.8), np.full(k_ch, 0.05), 0.002, w_max, True,
    )
    assert max_w <= w_max + 1e-6
    assert np.all(np.isfinite(de)) and np.all(np.isfinite(vd)) and np.all(np.isfinite(dp))

    # Exact zero self-leakage for K=6 and strict temporal lag for K=1
    for k_dim in (6, 1):
        torch.manual_seed(11 + k_dim)
        m = CellAutonomousNeuralBTSPModel(input_dim=k_dim, d_node=8, d_ca3=12)
        x = torch.randn(2, 16, k_dim, requires_grad=True)
        _, yb, ph = m.encode_ca3(x)
        t_chk = 10
        for k in range(k_dim):
            gp = torch.autograd.grad(ph[:, t_chk, k, :].sum(), x, retain_graph=True)[0]
            gb = torch.autograd.grad(yb[:, t_chk, k].sum(), x, retain_graph=True)[0]
            if k_dim > 1:
                assert float(gp[:, :, k].abs().max().item()) < 1e-12
                assert float(gb[:, :, k].abs().max().item()) < 1e-12
            else:
                assert float(gp[:, t_chk:, 0].abs().max().item()) < 1e-12
                assert float(gb[:, t_chk:, 0].abs().max().item()) < 1e-12

    # Strict causality and shared phase1_source parity
    t_ax = np.arange(2200, dtype=np.float64)
    s = np.stack([np.sin(2 * np.pi * t_ax / 80.0 + j * 0.4) for j in range(5)], axis=1) + 0.05 * rng.normal(
        size=(2200, 5)
    )
    tr_w, sel_w, q_w = _make_wins(s[:1100], 16), _make_wins(s[800:1400], 1), _make_wins(s[1100:1700], 1)
    src_m = TwoPopNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12)
    src_m.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p1_epochs=5, p2_epochs=1, seed=42)
    m_ca = CellAutonomousNeuralBTSPModel(input_dim=5, d_node=8, d_ca3=12)
    tel = m_ca.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p2_epochs=5, seed=42, phase1_source=src_m)
    assert tel["learned_eta"] > 0.0
    assert float(m_ca.sig_nom.min().item()) > 0.0
    te_w = _make_wins(s[1500:], 1)[:350]
    te_pert = te_w.copy()
    te_pert[180:] += 12.0
    for pl in (False, True):
        sa, _ = m_ca.score_block(te_w, enable_plasticity=pl)
        sb, _ = m_ca.score_block(te_pert, enable_plasticity=pl)
        assert np.all(np.isfinite(sa)) and np.array_equal(sa[:180], sb[:180])


def test_synthetic_probes_nonlinear_ramp_and_regime_switch() -> None:
    """Scale-free cell-autonomous V2 passes nonlinear ramp and regime-switch FPR probes."""
    dev = torch.device("cpu")
    rng = np.random.default_rng(1)
    t_ax = np.arange(9000, dtype=np.float64)
    u1 = 1.5 * np.sin(2 * np.pi * t_ax / 480.0) + 0.5 * np.sin(2 * np.pi * t_ax / 173.0)
    u2 = 1.2 * np.cos(2 * np.pi * t_ax / 370.0)
    x_nl = np.stack(
        [u1, u2, u1**2 - 1.0, np.sin(u1 + u2), u1 * u2, 0.7 * u1 - 0.5 * u2, np.tanh(u1 - u2), 0.5 * (u1**2 + u2**2) - 1.2],
        axis=1,
    ) + 0.04 * rng.normal(size=(9000, 8))
    x_te = x_nl[6000:].copy()
    # Fast-onset nonlinear manifold break (above Prop. 3 critical ramp rate)
    x_te[900:1060, 2] += np.linspace(0.4, 1.8, 160)
    x_te[900:1060, 4] -= np.linspace(0.3, 1.2, 160)
    w_te = _make_wins(x_te, 1)
    y_nl = np.zeros(len(w_te), dtype=int)
    y_nl[900 - 319 : 1060 - 319] = 1
    tr_w, sel_w, q_w = _make_wins(x_nl[:4000], 16), _make_wins(x_nl[3600:5000], 1), _make_wins(x_nl[4600:6000], 1)

    m_nl = CellAutonomousNeuralBTSPModel(input_dim=8, d_node=12, d_ca3=16)
    m_nl.fit_two_phase(tr_w, sel_w, q_w, dev, p1_epochs=20, p2_epochs=25, seed=42)
    sd_nl, _ = m_nl.score_block(w_te, enable_plasticity=True)
    sd_nopl, _ = m_nl.score_block(w_te, enable_plasticity=False)
    sc_pca = PCASPEBaseline().fit(tr_w).score_windows(w_te)
    segs_nl = [(900 - 319, 1060 - 319)]
    # Event-level onset detection stays sharp under online plasticity, while nopl preserves full-duration pAUC
    assert exact_pauc_er(sd_nl, y_nl, segs_nl, max_fprs=(0.05,))["exact_pauc_05"] > 0.90
    assert roc_auc_score(y_nl, sd_nopl, max_fpr=0.05) > 0.80
    assert roc_auc_score(y_nl, sd_nopl, max_fpr=0.05) > roc_auc_score(y_nl, sc_pca, max_fpr=0.05)

    # Regime-switching synthetic probe + return to familiar regime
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

    m_sw = CellAutonomousNeuralBTSPModel(input_dim=8, d_node=12, d_ca3=16)
    m_sw.fit_two_phase(
        _make_wins(xs[:4400], 16), _make_wins(xs[4100:5500], 1), _make_wins(xs[5200:6600], 1),
        dev, p1_epochs=20, p2_epochs=30, seed=42,
    )
    cal_sw, te_sw = _make_wins(xs[5800:7000], 1), _make_wins(xs[7000:], 1)
    y_sw = np.zeros(len(te_sw), dtype=int)
    y_sw[8900 - 7000 - 319 : 9060 - 7000 - 319] = 1
    sc_c0, _ = m_sw.score_block(cal_sw, enable_plasticity=False)
    sc_t0, _ = m_sw.score_block(te_sw, enable_plasticity=False)
    sc_c1, _ = m_sw.score_block(cal_sw, enable_plasticity=True)
    sc_t1, _ = m_sw.score_block(te_sw, enable_plasticity=True)
    fpr0 = float(np.mean(sc_t0[y_sw == 0] > float(np.quantile(sc_c0, 0.995))))
    fpr1 = float(np.mean(sc_t1[y_sw == 0] > float(np.quantile(sc_c1, 0.995))))
    assert fpr1 <= fpr0 / 3.0
