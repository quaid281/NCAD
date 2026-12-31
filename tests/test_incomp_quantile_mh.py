"""CPU math, end-to-end autograd Jacobian, invariance & collapse-audit tests for Option A (IncompQuantile_MH)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.models.incompressible_flow import (
    IncompQuantileMHSuite,
    MultiHorizonAdditiveNICEFlow,
    MultiHorizonIncompFlow,
    multi_horizon_incomp_nll_loss,
)
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL
from scripts.run_quotient_audit_probes import _sanitize_json, generate_coupled_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PROBE_JSON = ROOT / "reports" / "incomp_quantile_mh_audit_probe.json"


def _end2end_logabsdet_front_step1(
    model: MultiHorizonIncompFlow | MultiHorizonAdditiveNICEFlow,
    x_seq: torch.Tensor,
    q_extra: torch.Tensor | None,
    a0: torch.Tensor,
    t_idx: int,
) -> float:
    """Compute exact end-to-end ``log|det(d z_front_1(t) / d x_t)|`` via ``torch.autograd.functional.jacobian``.

    Differentiates cleanly through linear Stokes anchor ``v0 = x @ A0^T``, causal trunk,
    explicit left-Riemann integral, and the ``det J == 1`` flow map.
    """
    model.eval()
    k_s = x_seq.shape[-1]

    def _f(x_step: torch.Tensor) -> torch.Tensor:
        x_mod = torch.cat([x_seq[:, :t_idx, :], x_step.view(1, 1, k_s), x_seq[:, t_idx + 1 :, :]], dim=1)
        feat = torch.cat([x_mod, q_extra], dim=-1) if q_extra is not None else x_mod
        v0 = torch.matmul(x_mod, a0.T)
        z1 = model.front_step1_transform(feat, x_mod, v0)  # [1, T-1, K_s], index t_idx-1 corresponds to time t_idx
        return z1[0, t_idx - 1]

    jac = torch.autograd.functional.jacobian(_f, x_seq[0, t_idx])
    sign, logabsdet = torch.linalg.slogdet(jac.to(torch.float64))
    assert float(sign.item()) != 0.0, "Singular end-to-end Jacobian!"
    return float(logabsdet.item())


def test_end2end_liouville_jacobian_before_and_after_training() -> None:
    """Exact end-to-end ``|log|det(d z_front_1(t) / d x_t)|| < 1e-4`` BEFORE & AFTER training for K={1,9,38,86}."""
    torch.manual_seed(42)

    # 1. Strongly perturbed non-zero parameters BEFORE training across K={1, 9, 38, 86}
    for k_s in (1, 9, 38, 86):
        t_len, t_idx = 22, 16
        x_seq = torch.randn(1, t_len, k_s)
        q_extra = torch.randn(1, t_len, 2 * k_s)
        a0 = 0.05 * torch.randn(k_s, k_s)

        incomp_q = MultiHorizonIncompFlow(3 * k_s, k_s, m_pts=9, hidden=24, n_blocks=2, rank=8)
        nice_q = MultiHorizonAdditiveNICEFlow(3 * k_s, k_s, m_pts=9, hidden=24, n_blocks=2)
        incomp_r = MultiHorizonIncompFlow(k_s, k_s, m_pts=0, hidden=24, n_blocks=2, rank=8)

        with torch.no_grad():
            for m in (incomp_q, incomp_r):
                m.trunk.head_front.weight.normal_(0.0, 0.2)
                for blk in m.blocks:
                    if k_s >= 2:
                        blk.vorticity.s0_triu.normal_(0.0, 0.8)
                        blk.vorticity.m_proj.weight.normal_(0.0, 0.4)
                        blk.strain.eta0.normal_(0.0, 0.7)
                        blk.strain.eta_proj.weight.normal_(0.0, 0.3)
                        blk.shear.alpha_proj.weight.normal_(0.0, 0.5)
                        blk.shear.beta_proj.weight.normal_(0.0, 0.5)
            nice_q.trunk.head_front.weight.normal_(0.0, 0.2)
            for st in nice_q.steps:
                st.fc2.weight.normal_(0.0, 0.2)

        ld_iq = abs(_end2end_logabsdet_front_step1(incomp_q, x_seq, q_extra, a0, t_idx))
        ld_nq = abs(_end2end_logabsdet_front_step1(nice_q, x_seq, q_extra, a0, t_idx))
        ld_ir = abs(_end2end_logabsdet_front_step1(incomp_r, x_seq, None, a0, t_idx))
        assert ld_iq < 1e-4, f"Pre-train IncompQuantile_MH K={k_s} |log|det J||={ld_iq:.3e}"
        assert ld_nq < 1e-4, f"Pre-train AdditiveNICE_Quantile_MH K={k_s} |log|det J||={ld_nq:.3e}"
        assert ld_ir < 1e-4, f"Pre-train IncompRaw_MH K={k_s} |log|det J||={ld_ir:.3e}"

    # 2. Verify BEFORE and AFTER multi-horizon NLL training on coupled telemetry (K=18)
    raw = generate_coupled_telemetry(256, 18, seed=42)
    x_tr = torch.from_numpy(raw.astype(np.float32)).unsqueeze(0)
    q_tr = x_tr.unsqueeze(-1).expand(-1, -1, -1, 9) + 0.1 * torch.randn(1, 256, 18, 9)
    q_extra_tr = torch.cat([q_tr[:, :, :, 4], torch.zeros_like(x_tr)], dim=-1)
    feat_tr = torch.cat([x_tr, q_extra_tr], dim=-1)
    a0_tr = -0.05 * torch.eye(18)
    v0_tr = torch.matmul(x_tr, a0_tr.T)

    m_iq = MultiHorizonIncompFlow(3 * 18, 18, m_pts=9, hidden=24, n_blocks=2, rank=8)
    m_nq = MultiHorizonAdditiveNICEFlow(3 * 18, 18, m_pts=9, hidden=24, n_blocks=2)
    opt_i = torch.optim.AdamW(m_iq.parameters(), lr=3e-3, weight_decay=1e-3)
    opt_n = torch.optim.AdamW(m_nq.parameters(), lr=3e-3, weight_decay=1e-3)
    init_loss = float(multi_horizon_incomp_nll_loss(m_iq, feat_tr, x_tr, v0_tr, (1, 8, 32), q_tr).item())
    for _ in range(20):
        opt_i.zero_grad(set_to_none=True)
        multi_horizon_incomp_nll_loss(m_iq, feat_tr, x_tr, v0_tr, (1, 8, 32), q_tr).backward()
        opt_i.step()
        opt_n.zero_grad(set_to_none=True)
        multi_horizon_incomp_nll_loss(m_nq, feat_tr, x_tr, v0_tr, (1, 8, 32), q_tr).backward()
        opt_n.step()
    final_loss = float(multi_horizon_incomp_nll_loss(m_iq, feat_tr, x_tr, v0_tr, (1, 8, 32), q_tr).item())
    assert final_loss < init_loss * 0.90, f"Expected NLL drop: {init_loss:.4f} -> {final_loss:.4f}"

    for t_chk in (40, 120, 200):
        ld_i = abs(_end2end_logabsdet_front_step1(m_iq, x_tr, q_extra_tr, a0_tr, t_chk))
        ld_n = abs(_end2end_logabsdet_front_step1(m_nq, x_tr, q_extra_tr, a0_tr, t_chk))
        assert ld_i < 1e-4, f"Post-train IncompQuantile_MH |log|det J||={ld_i:.3e}"
        assert ld_n < 1e-4, f"Post-train AdditiveNICE_Quantile_MH |log|det J||={ld_n:.3e}"


def _eval_synthetic(cal_s: np.ndarray, te_s: np.ndarray, y: np.ndarray) -> dict[str, float]:
    tau = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > tau).astype(np.int8)
    segs = _fast_segs(y)
    pos, nom = y > 0, y == 0
    er = float(np.mean([float(np.any(pred[a : b + 1] > 0)) for a, b in segs])) if segs else float("nan")
    pr = float(np.mean(pred[pos] > 0)) if np.any(pos) else float("nan")
    fpr = float(np.mean(pred[nom] > 0)) if np.any(nom) else float("nan")
    auroc = float(roc_auc_score(y, te_s)) if (np.any(pos) and np.any(nom)) else float("nan")
    return {"tau_cal005": tau, "event_recall": er, "point_recall": pr, "test_fpr": fpr, "auroc": auroc}


def test_synthetic_k9_38_86_collapse_and_const_flip_audit() -> None:
    """K={9, 38, 86} 8-sigma 12-step single-sensor collapse probe + constant 0->1 flip probe across all 6 arms."""
    seed = 42
    report: dict[str, Any] = {
        "seed": seed,
        "single_sensor_8sigma_12step": {},
        "const_channel_0to1_flip": {},
    }

    for k_ch in (9, 38, 86):
        tr_raw = generate_coupled_telemetry(2200, k_ch, seed=seed * 1000 + k_ch * 10 + 1)
        x_fit, x_cal = tr_raw[:1500], tr_raw[1564:2150]
        te_nom = generate_coupled_telemetry(2200, k_ch, seed=seed * 1000 + k_ch * 10 + 2)
        te_flt = te_nom.copy()
        y = np.zeros(len(te_flt), dtype=np.int8)
        for ep_idx, t0 in enumerate((400, 800, 1200, 1600, 1950)):
            te_flt[t0 : t0 + 12, (ep_idx * 7 + seed) % k_ch] += 8.0
            y[t0 : t0 + 12] = 1

        suite = IncompQuantileMHSuite(
            fluid_win=32, center_win=64, horizons=(1, 8, 64), flow_hidden=36, ctrl_hidden=48,
            n_blocks=2, rank=8, epochs=10, batch_size=32, max_train_chunks=128, seed=seed, device="cpu",
        ).fit(x_fit)

        cal_arms = suite.score_all_arms(x_cal)
        te_arms = suite.score_all_arms(te_flt)
        assert isinstance(cal_arms, dict) and isinstance(te_arms, dict)

        # End-to-end post-training Jacobian check for all three det J == 1 flow arms
        assert suite.step2.splitter_ is not None and suite.step2.A0_ is not None
        assert suite.incomp_q_net_ is not None and suite.nice_q_net_ is not None and suite.incomp_raw_net_ is not None
        xc_s, _, _ = suite.step2.splitter_.transform_centered_f64(x_cal[:128])
        from src.models.quantile_fluid.lagrangian_ops import extract_quantile_fluid_f64

        q_s, tau_s = extract_quantile_fluid_f64(xc_s, win=suite.fluid_win, mass_grid=suite.mass_grid, device="cpu")
        ft_s = suite._build_fluid_feat(xc_s, q_s, tau_s)
        x_t = torch.from_numpy(xc_s.astype(np.float32)).unsqueeze(0)
        q_ex_t = torch.from_numpy(ft_s[:, k_ch:].astype(np.float32)).unsqueeze(0)
        a0_t = torch.from_numpy(suite.step2.A0_.astype(np.float32))
        ld_iq = _end2end_logabsdet_front_step1(suite.incomp_q_net_, x_t, q_ex_t, a0_t, 100)
        ld_nq = _end2end_logabsdet_front_step1(suite.nice_q_net_, x_t, q_ex_t, a0_t, 100)
        ld_ir = _end2end_logabsdet_front_step1(suite.incomp_raw_net_, x_t, None, a0_t, 100)
        assert abs(ld_iq) < 1e-4 and abs(ld_nq) < 1e-4 and abs(ld_ir) < 1e-4

        sl = 128
        report["single_sensor_8sigma_12step"][f"K={k_ch}"] = {
            "logabsdet_J_end2end": {
                "IncompQuantile_MH": ld_iq,
                "AdditiveNICE_Quantile_MH": ld_nq,
                "IncompRaw_MH": ld_ir,
            },
            "param_counts": suite.arm_param_counts,
            "arms": {arm: _eval_synthetic(cal_arms[arm][sl:], te_arms[arm][sl:], y[sl:]) for arm in IncompQuantileMHSuite.ARM_NAMES},
        }

    # Constant-channel 0 -> 1 flip probe at K=86 (18 trailing constant channels, 12-step and 200-step)
    k_c, n_c = 86, 18
    tr_c = generate_coupled_telemetry(2200, k_c, seed=42011, n_const=n_c)
    te_c_nom = generate_coupled_telemetry(2200, k_c, seed=42012, n_const=n_c)
    suite_c = IncompQuantileMHSuite(
        fluid_win=32, center_win=64, horizons=(1, 8, 64), flow_hidden=36, ctrl_hidden=48,
        n_blocks=2, rank=8, epochs=8, batch_size=32, max_train_chunks=96, seed=seed, device="cpu",
    ).fit(tr_c[:1500])
    cal_c = suite_c.score_all_arms(tr_c[1564:2150])
    assert isinstance(cal_c, dict)

    for sc_name, eps in (
        ("flip_12step", [(400, 12), (900, 12), (1400, 12), (1800, 12)]),
        ("flip_200step", [(400, 200), (1100, 200), (1700, 200)]),
    ):
        te_c = te_c_nom.copy()
        y_c = np.zeros(len(te_c), dtype=np.int8)
        for t0, dur in eps:
            te_c[t0 : t0 + dur, k_c - 1] = 1.0
            y_c[t0 : t0 + dur] = 1
        te_c_arms = suite_c.score_all_arms(te_c)
        assert isinstance(te_c_arms, dict)
        report["const_channel_0to1_flip"][sc_name] = {
            arm: _eval_synthetic(cal_c[arm][128:], te_c_arms[arm][128:], y_c[128:])
            for arm in IncompQuantileMHSuite.ARM_NAMES
        }

    atomic_write_json(_sanitize_json(report), AUDIT_PROBE_JSON)

    # Quantitative assertions
    k86 = report["single_sensor_8sigma_12step"]["K=86"]["arms"]
    for flow_arm in ("IncompQuantile_MH", "AdditiveNICE_Quantile_MH", "IncompRaw_MH"):
        assert k86[flow_arm]["event_recall"] >= 0.85, f"K=86 {flow_arm} ER={k86[flow_arm]}"
        assert k86[flow_arm]["point_recall"] >= 0.85, f"K=86 {flow_arm} PR={k86[flow_arm]}"
        assert k86[flow_arm]["auroc"] >= 0.90, f"K=86 {flow_arm} AUROC={k86[flow_arm]}"
    for sc_name in ("flip_12step", "flip_200step"):
        fl = report["const_channel_0to1_flip"][sc_name]
        assert fl["IncompQuantile_MH"]["event_recall"] >= 0.95
        assert fl["IncompQuantile_MH"]["point_recall"] >= 0.95
        assert fl["UnconstrainedQuantileConv"]["point_recall"] < 0.15


def test_causality_offset_invariance_dead_col_nan_guard_and_k1() -> None:
    """Verify causality (<1e-5), +1e7 float64 DC invariance (<1e-3), dead-NaN mask, NaN/1e37 sentinel, and K=1."""
    rng = np.random.default_rng(42)
    t_fit, t_te, k_ch = 360, 220, 7
    x_fit = np.cumsum(rng.normal(0.0, 0.2, (t_fit, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_fit, k_ch))
    x_te = np.cumsum(rng.normal(0.0, 0.2, (t_te, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_te, k_ch))
    x_fit[:, 5], x_te[:, 5] = 0.0, 0.0
    x_fit[:, 6], x_te[:, 6] = np.nan, np.nan

    suite = IncompQuantileMHSuite(
        fluid_win=24, center_win=32, horizons=(1, 8, 32), flow_hidden=16, ctrl_hidden=24,
        n_blocks=2, rank=4, epochs=3, batch_size=32, max_train_chunks=48, seed=42, device="cpu",
    ).fit(x_fit)

    a0, ps0 = suite.score_all_arms(x_te, return_per_sensor=True)
    assert isinstance(a0, dict) and isinstance(ps0, dict)
    assert ps0["IncompQuantile_MH"].shape == x_te.shape

    t_cut = 120
    x_mod = x_te.copy()
    x_mod[t_cut:, :5] += 50.0
    x_mod[t_cut:, 5] = 1.0
    a_mod = suite.score_all_arms(x_mod)
    assert isinstance(a_mod, dict)

    x_sh = x_te.copy()
    x_sh[:, :6] += 1e7
    a_sh = suite.score_all_arms(x_sh)
    assert isinstance(a_sh, dict)

    x_bad = x_te.copy()
    x_bad[70, 0], x_bad[100, 1] = np.nan, 1e37
    a_bad = suite.score_all_arms(x_bad)
    assert isinstance(a_bad, dict)

    for name in IncompQuantileMHSuite.ARM_NAMES:
        s0 = a0[name]
        assert np.all(np.isfinite(s0)) and float(np.max(s0)) < ALARM_SENTINEL * 0.1
        assert float(np.max(np.abs(s0[:t_cut] - a_mod[name][:t_cut]))) < 1e-5, f"{name} causality breach"
        assert float(np.max(np.abs(s0 - a_sh[name]))) < 1e-3, f"{name} +1e7 DC invariance breach"
        assert a_bad[name][70] >= ALARM_SENTINEL * 0.99
        assert a_bad[name][100] >= ALARM_SENTINEL * 0.99

    # Univariate K=1 edge case (exclude h=32 post-shock wake from nominal mask, matching multi-horizon window)
    t_arr = np.arange(600, dtype=np.float64)
    sig = (np.sin(0.15 * t_arr) + rng.normal(0.0, 0.25, len(t_arr)))[:, None]
    x_f1, x_t1 = sig[:300].copy(), sig[300:].copy()
    x_t1[120:135, 0] += 6.0
    s1 = IncompQuantileMHSuite(
        fluid_win=24, center_win=32, horizons=(1, 8, 32), flow_hidden=16, ctrl_hidden=24,
        n_blocks=2, rank=4, epochs=3, batch_size=32, max_train_chunks=48, seed=42, device="cpu",
    ).fit(x_f1)
    a1 = s1.score_all_arms(x_t1)
    assert isinstance(a1, dict)
    for name in IncompQuantileMHSuite.ARM_NAMES:
        assert np.all(np.isfinite(a1[name]))
    nom_idx = np.concatenate([np.arange(64, 118), np.arange(200, 295)])
    flt_idx = np.arange(120, 135)
    y_eval = np.concatenate([np.zeros(len(nom_idx), dtype=np.int8), np.ones(len(flt_idx), dtype=np.int8)])
    s_eval = np.concatenate([a1["IncompQuantile_MH"][nom_idx], a1["IncompQuantile_MH"][flt_idx]])
    assert float(roc_auc_score(y_eval, s_eval)) > 0.90
