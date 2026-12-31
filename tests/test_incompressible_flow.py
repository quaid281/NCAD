"""CPU mathematical, invariance & synthetic collapse-audit tests for Proposal 2 (Incompressible Flow)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.models.incompressible_flow import (
    AdditiveNICEFlow,
    IncompressibleFlowSuite,
    IncompressibleStreamFlow,
    UnconstrainedPredictiveEncoder,
    incompressible_nll_loss,
)
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL
from scripts.run_quotient_audit_probes import _sanitize_json, generate_coupled_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PROBE_JSON = ROOT / "reports" / "incompressible_flow_audit_probe.json"


def _logabsdet_spatial_jacobian(
    model: IncompressibleStreamFlow | AdditiveNICEFlow,
    x_t: torch.Tensor,
    h_t: torch.Tensor,
) -> float:
    """Compute exact ``log|det(d Phi / d x_t)|`` via ``torch.autograd.functional.jacobian``."""
    model.eval()
    h_fixed = h_t.detach()

    def _f(x_in: torch.Tensor) -> torch.Tensor:
        return model.spatial_transform(x_in, h_fixed)

    jac = torch.autograd.functional.jacobian(_f, x_t)
    sign, logabsdet = torch.linalg.slogdet(jac.to(torch.float64))
    assert float(sign.item()) != 0.0, "Singular Jacobian!"
    return float(logabsdet.item())


def _logabsdet_unconstrained_jacobian(
    model: UnconstrainedPredictiveEncoder, x_t: torch.Tensor
) -> float:
    model.eval()
    jac = torch.autograd.functional.jacobian(model.encode_spatial, x_t)
    _, logabsdet = torch.linalg.slogdet(jac.to(torch.float64))
    return float(logabsdet.item())


def test_exact_liouville_volume_preservation_before_and_after_training() -> None:
    """Exact ``|log|det J|| < 1e-4`` via ``torch.autograd.functional.jacobian`` BEFORE and AFTER training."""
    torch.manual_seed(42)

    # 1. Verify across odd, even, 1D, and wide K=86 with strongly activated non-zero parameters BEFORE training
    for k_s in (1, 5, 9, 38, 86):
        flow = IncompressibleStreamFlow(k_s=k_s, k_u=2, hidden=24, n_blocks=2, rank=8)
        nice = AdditiveNICEFlow(k_s=k_s, k_u=2, hidden=24, n_blocks=2)
        with torch.no_grad():
            for blk in flow.blocks:
                if k_s >= 2:
                    blk.vorticity.s0_triu.normal_(0.0, 0.8)
                    blk.vorticity.m_proj.weight.normal_(0.0, 0.4)
                    blk.strain.eta0.normal_(0.0, 0.7)
                    blk.strain.eta_proj.weight.normal_(0.0, 0.3)
                    blk.shear.alpha_proj.weight.normal_(0.0, 0.5)
                    blk.shear.beta_proj.weight.normal_(0.0, 0.5)
            for st in nice.steps:
                st.fc2.weight.normal_(0.0, 0.2)

        x_t = torch.randn(k_s)
        h_t = torch.randn(24)
        ld_flow = abs(_logabsdet_spatial_jacobian(flow, x_t, h_t))
        ld_nice = abs(_logabsdet_spatial_jacobian(nice, x_t, h_t))
        assert ld_flow < 1e-4, f"IncompStream K={k_s} pre-train |log|det J||={ld_flow:.3e}"
        assert ld_nice < 1e-4, f"AdditiveNICE K={k_s} pre-train |log|det J||={ld_nice:.3e}"

    # 2. Verify full end-to-end sequence Jacobian at interior step t (proving dh_{t-1}/dx_t == 0)
    flow_seq = IncompressibleStreamFlow(k_s=9, k_u=0, hidden=16, n_blocks=2, rank=6)
    with torch.no_grad():
        for blk in flow_seq.blocks:
            blk.vorticity.s0_triu.normal_(0.0, 0.6)
            blk.vorticity.m_proj.weight.normal_(0.0, 0.3)
            blk.strain.eta0.normal_(0.0, 0.5)
            blk.shear.alpha_proj.weight.normal_(0.0, 0.4)
    x_seq = torch.randn(1, 20, 9)
    t_idx = 14

    def _seq_step_fn(x_step: torch.Tensor) -> torch.Tensor:
        x_mod = torch.cat([x_seq[:, :t_idx, :], x_step.view(1, 1, 9), x_seq[:, t_idx + 1 :, :]], dim=1)
        return flow_seq(x_mod)[0, t_idx]

    j_end2end = torch.autograd.functional.jacobian(_seq_step_fn, x_seq[0, t_idx])
    _, ld_e2e = torch.linalg.slogdet(j_end2end.to(torch.float64))
    assert abs(float(ld_e2e.item())) < 1e-4, f"End-to-end sequence |log|det J||={abs(float(ld_e2e.item())):.3e}"

    # 3. Verify BEFORE and AFTER real gradient training on correlated data (K=18)
    raw = generate_coupled_telemetry(512, 18, seed=42)
    x_tr = torch.from_numpy(raw.astype(np.float32)).unsqueeze(0)
    flow_tr = IncompressibleStreamFlow(k_s=18, k_u=0, hidden=24, n_blocks=2, rank=8)
    nice_tr = AdditiveNICEFlow(k_s=18, k_u=0, hidden=24, n_blocks=2)

    h_pre = flow_tr.encode_context(x_tr)[0, 80]
    assert abs(_logabsdet_spatial_jacobian(flow_tr, x_tr[0, 80], h_pre)) < 1e-4

    opt_f = torch.optim.AdamW(flow_tr.parameters(), lr=3e-3, weight_decay=1e-3)
    opt_n = torch.optim.AdamW(nice_tr.parameters(), lr=3e-3, weight_decay=1e-3)
    init_loss = float(incompressible_nll_loss(flow_tr(x_tr)).item())
    for _ in range(25):
        opt_f.zero_grad(set_to_none=True)
        incompressible_nll_loss(flow_tr(x_tr)).backward()
        opt_f.step()
        opt_n.zero_grad(set_to_none=True)
        incompressible_nll_loss(nice_tr(x_tr)).backward()
        opt_n.step()
    final_loss = float(incompressible_nll_loss(flow_tr(x_tr)).item())
    assert final_loss < init_loss * 0.85, f"Expected NLL drop during training: {init_loss:.4f} -> {final_loss:.4f}"

    for t_chk in (80, 200, 400):
        hf = flow_tr.encode_context(x_tr)[0, t_chk]
        hn = nice_tr.encode_context(x_tr)[0, t_chk]
        ld_f = abs(_logabsdet_spatial_jacobian(flow_tr, x_tr[0, t_chk], hf))
        ld_n = abs(_logabsdet_spatial_jacobian(nice_tr, x_tr[0, t_chk], hn))
        assert ld_f < 1e-4, f"Post-train IncompStream |log|det J||={ld_f:.3e}"
        assert ld_n < 1e-4, f"Post-train AdditiveNICE |log|det J||={ld_n:.3e}"


def _eval_synthetic_detection(cal_s: np.ndarray, te_s: np.ndarray, y: np.ndarray) -> dict[str, float]:
    tau = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > tau).astype(np.int8)
    segs = _fast_segs(y)
    pos = y > 0
    nom = ~pos
    er = float(np.mean([float(np.any(pred[a : b + 1] > 0)) for a, b in segs])) if segs else float("nan")
    pr = float(np.mean(pred[pos] > 0)) if np.any(pos) else float("nan")
    fpr = float(np.mean(pred[nom] > 0)) if np.any(nom) else float("nan")
    auroc = float(roc_auc_score(y, te_s)) if (np.any(pos) and np.any(nom)) else float("nan")
    return {"tau_cal005": tau, "event_recall": er, "point_recall": pr, "test_fpr": fpr, "auroc": auroc}


def test_synthetic_k9_38_86_collapse_and_const_channel_audit() -> None:
    """Synthetic K=9, 38, 86 single-sensor 8-sigma 12-step collapse audit + constant 0->1 flip test.

    Saves full metrics to ``reports/incompressible_flow_audit_probe.json`` and asserts:
      - ``IncompStream_Trained`` preserves ``|log|det J|| < 1e-4`` and >= 0.85 detection at K=86 AFTER training.
      - ``UnconstrainedEnc_Trained`` collapses on K=86 single-sensor fault (with ``log|det J| << 0``).
      - Constant-channel 0->1 flip (both 12-step and 200-step) is detected at >= 0.95 recall by ``IncompStream_Trained``.
    """
    seed = 42
    probe_report: dict[str, Any] = {
        "seed": seed,
        "single_sensor_8sigma_12step": {},
        "const_channel_0to1_flip": {},
    }

    for k_ch in (9, 38, 86):
        tr_raw = generate_coupled_telemetry(2400, k_ch, seed=seed * 1000 + k_ch * 10 + 1)
        x_fit = tr_raw[:1600]
        x_cal = tr_raw[1664:2350]

        te_nom = generate_coupled_telemetry(2400, k_ch, seed=seed * 1000 + k_ch * 10 + 2)
        te_flt = te_nom.copy()
        y = np.zeros(len(te_flt), dtype=np.int8)
        for ep_idx, t0 in enumerate((400, 800, 1200, 1600, 2000)):
            ch = (ep_idx * 7 + seed) % k_ch
            te_flt[t0 : t0 + 12, ch] += 8.0
            y[t0 : t0 + 12] = 1

        suite = IncompressibleFlowSuite(
            center_win=64,
            horizons=(1, 8, 64),
            hidden=32,
            n_blocks=2,
            rank=8,
            epochs=15,
            batch_size=32,
            max_train_chunks=192,
            seed=seed,
            fit_step2=True,
            device="cpu",
        ).fit(x_fit)

        cal_arms = suite.score_all_arms(x_cal)
        te_arms = suite.score_all_arms(te_flt)
        assert isinstance(cal_arms, dict) and isinstance(te_arms, dict)

        # Measure exact post-training log|det J| via torch.autograd.functional.jacobian
        assert suite.incomp_net_ is not None and suite.nice_net_ is not None
        assert suite.enc_trained_ is not None and suite.enc_untrained_ is not None and suite.splitter_ is not None
        xc_sample, uc_sample, _ = suite.splitter_.transform_centered_f64(x_cal[:128])
        xs_t = torch.from_numpy(xc_sample.astype(np.float32)).unsqueeze(0)
        us_t = torch.from_numpy(uc_sample.astype(np.float32)).unsqueeze(0) if uc_sample.shape[1] > 0 else None
        h_inc = suite.incomp_net_.encode_context(xs_t, us_t)[0, 100]
        h_nic = suite.nice_net_.encode_context(xs_t, us_t)[0, 100]
        ld_inc = _logabsdet_spatial_jacobian(suite.incomp_net_, xs_t[0, 100], h_inc)
        ld_nic = _logabsdet_spatial_jacobian(suite.nice_net_, xs_t[0, 100], h_nic)
        ld_etr = _logabsdet_unconstrained_jacobian(suite.enc_trained_, xs_t[0, 100])
        ld_eun = _logabsdet_unconstrained_jacobian(suite.enc_untrained_, xs_t[0, 100])

        assert abs(ld_inc) < 1e-4, f"K={k_ch} IncompStream post-train |log|det J||={abs(ld_inc):.3e}"
        assert abs(ld_nic) < 1e-4, f"K={k_ch} AdditiveNICE post-train |log|det J||={abs(ld_nic):.3e}"

        k_res: dict[str, Any] = {
            "logabsdet_J": {
                "IncompStream_Trained": ld_inc,
                "AdditiveNICE_StripPhys": ld_nic,
                "UnconstrainedEnc_Trained": ld_etr,
                "UnconstrainedEnc_Untrained": ld_eun,
            },
            "param_counts": suite.arm_param_counts,
            "arms": {},
        }
        sl = 128
        for arm in IncompressibleFlowSuite.ARM_NAMES:
            k_res["arms"][arm] = _eval_synthetic_detection(cal_arms[arm][sl:], te_arms[arm][sl:], y[sl:])
        probe_report["single_sensor_8sigma_12step"][f"K={k_ch}"] = k_res

    # Constant-channel 0 -> 1 flip test at K=86 (18 trailing constant channels, 12-step and 200-step flips)
    k_const_test, n_const = 86, 18
    tr_c = generate_coupled_telemetry(2200, k_const_test, seed=42011, n_const=n_const)
    te_c_nom = generate_coupled_telemetry(2200, k_const_test, seed=42012, n_const=n_const)
    suite_c = IncompressibleFlowSuite(
        center_win=64,
        horizons=(1, 8, 64),
        hidden=32,
        n_blocks=2,
        rank=8,
        epochs=10,
        batch_size=32,
        max_train_chunks=128,
        seed=seed,
        fit_step2=True,
        device="cpu",
    ).fit(tr_c[:1500])
    cal_c = suite_c.score_all_arms(tr_c[1564:2150])
    assert isinstance(cal_c, dict)

    for sc_name, episodes in (
        ("flip_12step", [(400, 12), (900, 12), (1400, 12), (1800, 12)]),
        ("flip_200step", [(400, 200), (1100, 200), (1700, 200)]),
    ):
        te_c = te_c_nom.copy()
        y_c = np.zeros(len(te_c), dtype=np.int8)
        for t0, dur in episodes:
            te_c[t0 : t0 + dur, k_const_test - 1] = 1.0
            y_c[t0 : t0 + dur] = 1
        te_c_arms = suite_c.score_all_arms(te_c)
        assert isinstance(te_c_arms, dict)
        sc_res = {}
        for arm in IncompressibleFlowSuite.ARM_NAMES:
            sc_res[arm] = _eval_synthetic_detection(cal_c[arm][128:], te_c_arms[arm][128:], y_c[128:])
        probe_report["const_channel_0to1_flip"][sc_name] = sc_res

    atomic_write_json(_sanitize_json(probe_report), AUDIT_PROBE_JSON)

    # Assertions on K=86 collapse vs incompressible preservation
    k86 = probe_report["single_sensor_8sigma_12step"]["K=86"]
    incomp_k86 = k86["arms"]["IncompStream_Trained"]
    enc_tr_k86 = k86["arms"]["UnconstrainedEnc_Trained"]
    enc_un_k86 = k86["arms"]["UnconstrainedEnc_Untrained"]

    assert incomp_k86["event_recall"] >= 0.85, f"IncompStream K=86 event_recall={incomp_k86}"
    assert incomp_k86["point_recall"] >= 0.85, f"IncompStream K=86 point_recall={incomp_k86}"
    assert incomp_k86["auroc"] >= 0.90, f"IncompStream K=86 auroc={incomp_k86}"
    assert enc_un_k86["event_recall"] >= 0.80, f"Expected Untrained Enc to detect K=86 faults: {enc_un_k86}"
    assert enc_tr_k86["point_recall"] < enc_un_k86["point_recall"] - 0.25 or enc_tr_k86["event_recall"] < 0.65, (
        f"Expected UnconstrainedEnc_Trained collapse vs Untrained: tr={enc_tr_k86}, un={enc_un_k86}"
    )
    assert k86["logabsdet_J"]["UnconstrainedEnc_Trained"] < -5.0, (
        f"Expected negative log|det J| compression for UnconstrainedEnc_Trained: {k86['logabsdet_J']}"
    )

    # Assertions on constant-channel 0->1 flips
    for sc_name in ("flip_12step", "flip_200step"):
        fl = probe_report["const_channel_0to1_flip"][sc_name]
        assert fl["IncompStream_Trained"]["event_recall"] >= 0.95, f"{sc_name} IncompStream ER={fl['IncompStream_Trained']}"
        assert fl["IncompStream_Trained"]["point_recall"] >= 0.95, f"{sc_name} IncompStream PR={fl['IncompStream_Trained']}"
        assert fl["UnconstrainedEnc_Trained"]["point_recall"] < 0.15, (
            f"Expected UnconstrainedEnc_Trained to miss const flip: {fl['UnconstrainedEnc_Trained']}"
        )


def test_strict_causality_offset_invariance_dead_col_and_nan_guard() -> None:
    """Verify exact causality (<1e-5), +1e7 float64 DC-offset invariance (<1e-3), dead-NaN col mask, and NaN/1e37 guard."""
    rng = np.random.default_rng(42)
    t_fit, t_te, k_ch = 360, 220, 7
    x_fit = np.cumsum(rng.normal(0.0, 0.2, (t_fit, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_fit, k_ch))
    x_te = np.cumsum(rng.normal(0.0, 0.2, (t_te, k_ch)), axis=0) + rng.normal(0.0, 1.0, (t_te, k_ch))
    # Channel 5: strictly constant channel (0.0); Channel 6: permanently dead-NaN column (like swan:sf)
    x_fit[:, 5] = 0.0
    x_te[:, 5] = 0.0
    x_fit[:, 6] = np.nan
    x_te[:, 6] = np.nan

    suite = IncompressibleFlowSuite(
        center_win=32,
        horizons=(1, 8, 32),
        hidden=16,
        n_blocks=2,
        rank=4,
        epochs=4,
        batch_size=32,
        max_train_chunks=48,
        seed=42,
        fit_step2=True,
        device="cpu",
    ).fit(x_fit)

    a0 = suite.score_all_arms(x_te)
    assert isinstance(a0, dict)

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
    x_bad[70, 0] = np.nan
    x_bad[100, 1] = 1e37
    a_bad = suite.score_all_arms(x_bad)
    assert isinstance(a_bad, dict)

    for name in IncompressibleFlowSuite.ARM_NAMES:
        s0 = a0[name]
        assert np.all(np.isfinite(s0)) and float(np.max(s0)) < ALARM_SENTINEL * 0.1, f"{name} dead-NaN triggered alarm!"
        c_diff = float(np.max(np.abs(s0[:t_cut] - a_mod[name][:t_cut])))
        assert c_diff < 1e-5, f"{name} causality diff={c_diff:.3e}"
        sh_diff = float(np.max(np.abs(s0 - a_sh[name])))
        assert sh_diff < 1e-3, f"{name} +1e7 DC-offset diff={sh_diff:.3e}"
        assert a_bad[name][70] >= ALARM_SENTINEL * 0.99, f"{name} missed active NaN sentinel"
        assert a_bad[name][100] >= ALARM_SENTINEL * 0.99, f"{name} missed active 1e37 sentinel"


def test_univariate_k1_edge_case_and_localization_output() -> None:
    """Verify clean K=1 univariate handling (SO(1) identity + causal drift) and per-sensor localization output."""
    rng = np.random.default_rng(7)
    t_arr = np.arange(520, dtype=np.float64)
    sig = (np.sin(0.15 * t_arr) + rng.normal(0.0, 0.25, len(t_arr)))[:, None]
    x_fit, x_te = sig[:320].copy(), sig[320:].copy()
    x_te[110:125, 0] += 6.0
    y = np.zeros(len(x_te), dtype=np.int8)
    y[110:125] = 1

    suite = IncompressibleFlowSuite(
        center_win=32, horizons=(1, 8, 32), hidden=16, n_blocks=2, rank=4,
        epochs=4, batch_size=32, max_train_chunks=48, seed=42, fit_step2=True, device="cpu",
    ).fit(x_fit)
    arms, per_sensor = suite.score_all_arms(x_te, return_per_sensor=True)
    assert isinstance(arms, dict) and isinstance(per_sensor, dict)
    for name in IncompressibleFlowSuite.ARM_NAMES:
        assert np.all(np.isfinite(arms[name]))
    assert float(roc_auc_score(y[64:], arms["IncompStream_Trained"][64:])) > 0.90
    assert per_sensor["IncompStream_Trained"].shape == x_te.shape

