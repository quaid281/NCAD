#!/usr/bin/env python3
"""3-Seed, All-53-Stream SMAP+MSL Telemetry-Only Target-Aware Control & Quadratic Decomposition.

Closes IEEE TNNLS Referee Checklist Items #7 (HIGH) and #4 (ESSENTIAL):
  1. Replays the exact 5 trained models across ALL 53 Main-118 SMAP+MSL streams
     (36 point, 15 contextual, 2 mixed) and ALL 3 seeds {42, 123, 456}:
       - CA_NeuralBTSP_V2
       - NeuralBTSP_Standalone
       - NeuralBTSP_NoPlast_Standalone
       - NeuralDeltaFWP (Delta-Rule Control)
       - OnlineLOO_NLMS
     keeping ALL K channels as conditioning inputs and verifying exact <= 1e-6 parity
     of joint covariance-filtered scoring against saved archive CSVs and
     reports/btsp_smap_msl_point_vs_contextual.json.
  2. Evaluates strictly causal Telemetry-Only (ch0) Target-Aware Scoring
     s_{t,0} = |d_{t,0}^{eff} - mu_{d,0}| (mu_{d,0} fit on X_sel/X_q, p99.5 cutoff on X_cal,
     zero leakage) on the exact same frozen residuals, computing 3-seed stream-averaged
     metrics (pAUC@5%, pAUC@1%, Early-64 exact AND 10-pt grid, ER, Point F1, Test FPR,
     Hold FPR) + paired Wilcoxon tests with Holm-Bonferroni adjusted p-values.
  3. Computes the exact three-term quadratic decomposition of
     s_t^2 = u_t^T A u_t = u_c^T A_cc u_c + 2 u_c^T A_cb u_b + u_b^T A_bb u_b (A = W_d^2)
     across all streams (highlighting the 4 failing vs. 9 winning contextual streams on
     top-5% healthy test steps, both seed-42 and 3-seed mean) verifying exact 100.0% sum.

Supports sharded execution (--shard-idx / --num-shards / --merge-shards) for fast parallel runs.

Outputs:
  - reports/btsp_smap_msl_telemetry_target_audit.csv
  - reports/btsp_smap_msl_telemetry_target_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS, _to_asinh
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

REP = ROOT / "reports"
STRAT_JSON = REP / "btsp_smap_msl_point_vs_contextual.json"
MANIFEST_CSV = REP / "smap_msl_class_manifest.csv"
OUT_CSV = REP / "btsp_smap_msl_telemetry_target_audit.csv"
OUT_JSON = REP / "btsp_smap_msl_telemetry_target_audit.json"
SHARD_DIR = REP / "_telemetry_audit_shards"

SEEDS_3 = (42, 123, 456)
MODELS_5 = (
    "CA_NeuralBTSP_V2",
    "NeuralBTSP_Standalone",
    "NeuralBTSP_NoPlast_Standalone",
    "NeuralDeltaFWP",
    "OnlineLOO_NLMS",
)
FAILING_4 = ("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3")
WINNING_9 = ("MSL:F-8", "MSL:M-2", "MSL:M-3", "MSL:M-4", "MSL:M-5", "SMAP:E-10", "SMAP:E-11", "SMAP:F-3", "SMAP:P-1")
BORDERLINE_2 = ("SMAP:A-4", "SMAP:E-12")
N_BOOT, BOOT_SEED = 5000, 42

METRIC_COLS = (
    "exact_pauc_05",
    "exact_pauc_01",
    "early64_pauc_05_exact",
    "early64_pauc_05_grid10",
    "early64_er_op",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
)
QUAD_COLS = (
    "quad_top5_ch0_share", "quad_top5_cmd_share", "quad_top5_cross_share", "quad_top5_abs_cross_share", "quad_top5_sum_check",
    "quad_top1_ch0_share", "quad_top1_cmd_share", "quad_top1_cross_share", "quad_top1_abs_cross_share",
    "quad_allnom_ch0_share", "quad_allnom_cmd_share", "quad_allnom_cross_share",
    "quad_anom_ch0_share", "quad_anom_cmd_share", "quad_anom_cross_share",
    "quad_max_identity_err", "a00_val",
)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj, running = [float("nan")] * m, 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(pvals[idx]):
            running = max(running, min(1.0, (m - rank) * float(pvals[idx])))
            adj[idx] = running
    return adj


def _boot_ci_paired(diffs: np.ndarray, stat_fn: Any) -> list[float | None]:
    if len(diffs) < 2:
        return [None, None]
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(diffs), size=(N_BOOT, len(diffs)))
    lo, hi = np.percentile(stat_fn(diffs[idx], axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff = av - bv
    n = int(len(diff))
    wins, losses = int(np.sum(diff > tol)), int(np.sum(diff < -tol))
    ties = n - wins - losses
    if n < 2:
        return {"n": n, "wins": wins, "ties": ties, "losses": losses, "p_raw": float("nan")}
    p_val = 1.0 if np.all(np.abs(diff) <= tol) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "cand_mean": float(np.mean(av)),
        "base_mean": float(np.mean(bv)),
        "cand_median": float(np.median(av)),
        "base_median": float(np.median(bv)),
        "diff_mean": float(np.mean(diff)),
        "diff_mean_ci95": _boot_ci_paired(diff, np.mean),
        "diff_median": float(np.median(diff)),
        "diff_median_ci95": _boot_ci_paired(diff, np.median),
        "p_raw": p_val,
    }


def _load_ground_truth_seed_refs() -> dict[tuple[str, str, int], dict[str, float]]:
    """Load exact per-(model, stream, seed) saved metrics for strict <= 1e-6 parity checks."""
    ca42 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv")
    r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2a = r2[(r2["suite"] == "archive118") & (r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    ca_all = pd.concat([ca42, r2a], ignore_index=True).assign(model=lambda d: d["arm"])
    nb = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv").assign(model=lambda d: d["arm"])
    comb = pd.concat([ca_all, nb], ignore_index=True)
    comb = comb[comb["model"].isin(MODELS_5) & comb["seed"].isin(SEEDS_3)]
    refs: dict[tuple[str, str, int], dict[str, float]] = {}
    for r in comb.to_dict(orient="records"):
        key = (str(r["model"]), str(r["stream"]), int(r["seed"]))
        refs[key] = {
            "exact_pauc_05": float(r["exact_pauc_05"]),
            "exact_pauc_01": float(r["exact_pauc_01"]),
            "event_recall": float(r["event_recall"]),
            "test_fpr": float(r["test_fpr"]),
            "hold_fpr": float(r["hold_fpr"]),
        }
    return refs


def _score_pair_eval(
    cal_raw: np.ndarray,
    hold_raw: np.ndarray,
    te_raw: np.ndarray,
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    segs_e64: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
    div_by_tau: bool = False,
) -> dict[str, float]:
    """Evaluate one strictly causal score trajectory with exact + 10-pt Early-64 metrics."""
    cl = lambda a: np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=1e6, neginf=0.0)
    cal_pt, hold_pt, te_pt = _to_trailing_points(cl(cal_raw), cl(hold_raw), cl(te_raw), len_va, len_test)
    if div_by_tau:
        tau = max(float(_rate_threshold(cal_pt, 0.005)), 1e-6)
        cal_pt, hold_pt, te_pt = cal_pt / tau, hold_pt / tau, te_pt / tau
    th = float(_rate_threshold(cal_pt, 0.005))
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
    pauc_e64 = exact_pauc_er(te_pt, y_tl, segs_e64, max_fprs=(0.05,))
    es = early_and_stratified_er(te_pt, y_tl, segs, th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "early64_pauc_05_exact": float(pauc_e64["exact_pauc_05"]),
        "early64_pauc_05_grid10": float(es["early64_pauc_05"]),
        "early64_er_op": float(es["early64_er_op"]),
        "event_recall": float(er),
        "f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
    }


def _exact_quadratic_decomp(
    d_te: np.ndarray, wh: dict[str, np.ndarray], y_tl: np.ndarray
) -> dict[str, float]:
    """Exact 3-term quadratic decomposition s_t^2 = u_c^T A_cc u_c + 2 u_c^T A_cb u_b + u_b^T A_bb u_b."""
    mu_d = np.asarray(wh["mu_d"], dtype=np.float64)
    w_d = np.asarray(wh["w_d"], dtype=np.float64)
    sym_err = float(np.max(np.abs(w_d - w_d.T)))
    if sym_err > 1e-5:
        raise RuntimeError(f"Non-symmetric W_d detected: max|W_d - W_d^T| = {sym_err:.2e}")
    a_mat = w_d.T @ w_d  # Equals W_d^2
    u = np.asarray(d_te, dtype=np.float64) - mu_d[None, :]
    uc = u[:, 0]
    ub = u[:, 1:]

    e_c = (uc * uc) * a_mat[0, 0]
    a_bb_ub = ub @ a_mat[1:, 1:]
    e_b = np.sum(ub * a_bb_ub, axis=1)
    e_x = 2.0 * uc * (ub @ a_mat[1:, 0])

    s_vec = u @ w_d
    s2 = np.sum(s_vec * s_vec, axis=1)
    s_norm = np.sqrt(np.maximum(s2, 0.0))

    id_err = float(np.max(np.abs((e_c + e_b + e_x) - s2)))
    rel_tol = 1e-7 * (1.0 + float(np.max(s2)))
    if id_err > rel_tol:
        raise RuntimeError(f"Quadratic identity failed: max err = {id_err:.3e} (tol={rel_tol:.3e})")

    nom_m = y_tl <= 0.5
    an_m = y_tl > 0.5
    pos_s2 = s2 > 1e-12
    q95 = float(np.quantile(s_norm[nom_m], 0.95)) if np.any(nom_m) else 0.0
    q99 = float(np.quantile(s_norm[nom_m], 0.99)) if np.any(nom_m) else 0.0

    def _shares(mask: np.ndarray) -> tuple[float, float, float, float, float]:
        m = mask & pos_s2
        if not np.any(m):
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
        sc = float(np.mean(e_c[m] / s2[m]))
        sb = float(np.mean(e_b[m] / s2[m]))
        sx = float(np.mean(e_x[m] / s2[m]))
        sax = float(np.mean(np.abs(e_x[m]) / s2[m]))
        ssum = sc + sb + sx
        if abs(ssum - 1.0) > 1e-8:
            raise RuntimeError(f"Quadratic share sum != 1.0: {ssum:.12f}")
        return sc, sb, sx, sax, ssum

    t5 = _shares(nom_m & (s_norm >= q95))
    t1 = _shares(nom_m & (s_norm >= q99))
    an = _shares(nom_m)
    aa = _shares(an_m)
    return {
        "quad_top5_ch0_share": t5[0], "quad_top5_cmd_share": t5[1], "quad_top5_cross_share": t5[2],
        "quad_top5_abs_cross_share": t5[3], "quad_top5_sum_check": t5[4],
        "quad_top1_ch0_share": t1[0], "quad_top1_cmd_share": t1[1], "quad_top1_cross_share": t1[2],
        "quad_top1_abs_cross_share": t1[3],
        "quad_allnom_ch0_share": an[0], "quad_allnom_cmd_share": an[1], "quad_allnom_cross_share": an[2],
        "quad_anom_ch0_share": aa[0], "quad_anom_cmd_share": aa[1], "quad_anom_cross_share": aa[2],
        "quad_max_identity_err": id_err,
        "a00_val": float(a_mat[0, 0]),
    }


def _evaluate_frozen_residuals(
    model_name: str,
    meta: dict[str, Any],
    d_cal: np.ndarray,
    d_hold: np.ndarray,
    d_te: np.ndarray,
    wh: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    segs_e64: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
    div_by_tau: bool,
    ref_metrics: dict[str, float],
) -> list[dict[str, Any]]:
    """Evaluate BOTH joint and ch0_only causal scoring rules on identical frozen residuals."""
    mu_d = np.asarray(wh["mu_d"], dtype=np.float64)
    w_d = np.asarray(wh["w_d"], dtype=np.float64)

    joint_cal = np.linalg.norm((d_cal - mu_d[None, :]) @ w_d, axis=1).astype(np.float32)
    joint_hold = np.linalg.norm((d_hold - mu_d[None, :]) @ w_d, axis=1).astype(np.float32)
    joint_te = np.linalg.norm((d_te - mu_d[None, :]) @ w_d, axis=1).astype(np.float32)

    ch0_cal = np.abs(d_cal[:, 0] - mu_d[0]).astype(np.float32)
    ch0_hold = np.abs(d_hold[:, 0] - mu_d[0]).astype(np.float32)
    ch0_te = np.abs(d_te[:, 0] - mu_d[0]).astype(np.float32)

    m_joint = _score_pair_eval(joint_cal, joint_hold, joint_te, len_va, len_test, y_tl, segs, segs_e64, pos, nom, div_by_tau=div_by_tau)
    m_ch0 = _score_pair_eval(ch0_cal, ch0_hold, ch0_te, len_va, len_test, y_tl, segs, segs_e64, pos, nom, div_by_tau=False)

    # Strict <= 1e-6 parity assertion against saved archive CSVs
    max_p_err = max(abs(m_joint[k] - ref_metrics[k]) for k in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "hold_fpr"))
    if max_p_err > 1e-6:
        raise RuntimeError(
            f"Parity FAILED for ({model_name}, {meta['stream']}, seed={meta['seed']}): "
            f"max_err={max_p_err:.3e}, got={m_joint}, ref={ref_metrics}"
        )

    q_decomp = _exact_quadratic_decomp(d_te, wh, y_tl)
    base_meta = {**meta, "model": model_name, "parity_max_err": float(max_p_err)}
    return [
        {**base_meta, "scoring_rule": "joint", **m_joint, **q_decomp},
        {**base_meta, "scoring_rule": "ch0_only", **m_ch0, **{k: float("nan") for k in QUAD_COLS}},
    ]


def run_stream_all_models(
    rec: dict[str, Any],
    refs: dict[tuple[str, str, int], dict[str, float]],
    dev_gpu: torch.device,
    dev_cpu: torch.device,
) -> list[dict[str, Any]]:
    """Run all 5 models x 3 seeds x 2 scoring rules on one SMAP/MSL stream with <=1e-6 parity."""
    ds, ch, st, cls = str(rec["dataset"]), str(rec["chan_id"]), str(rec["stream"]), str(rec["post_warmup_class"])
    train, test, y = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    len_va, len_test, n_cal_w, sel_end = int(sp["len_va"]), int(sp["len_test"]), len(va_w) // 2, int(sp["n_sel_w"])
    sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
    cal_w, hold_w, k_ch = va_w[:n_cal_w], va_w[n_cal_w:], int(train.shape[1])

    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    segs = _fast_segs(y_tl)
    segs_e64 = [(a, min(b, a + 64)) for a, b in segs]
    pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
    blks_x = {k: b[:, -1, :].astype(np.float32, copy=False) for k, b in (("cal", cal_w), ("hold", hold_w), ("te", te_w))}
    out_rows: list[dict[str, Any]] = []

    # 1. OnlineLOO_NLMS (deterministic across all 3 seeds)
    nl = OnlineLOO_NLMS(input_dim=k_ch)
    nl.fit(tr_w, sel_w, q_w)
    assert nl._whiten is not None and nl.x_mu_ is not None and nl.x_sd_ is not None
    nl_res = {k: nl._run_residuals(_to_asinh(blks_x[k], nl.x_mu_, nl.x_sd_), nl.selected_hp_)[0] for k in ("cal", "hold", "te")}
    for sd in SEEDS_3:
        meta = {"dataset": ds, "stream": st, "post_warmup_class": cls, "k_channels": k_ch, "seed": sd}
        out_rows.extend(_evaluate_frozen_residuals(
            "OnlineLOO_NLMS", meta, nl_res["cal"], nl_res["hold"], nl_res["te"], nl._whiten,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs[("OnlineLOO_NLMS", st, sd)],
        ))

    # 2. Neural models across seeds {42, 123, 456}
    for sd in SEEDS_3:
        meta = {"dataset": ds, "stream": st, "post_warmup_class": cls, "k_channels": k_ch, "seed": sd}

        # 2a. NeuralBTSP_Standalone & NeuralBTSP_NoPlast_Standalone (GPU, exact parity with nbtsp_scale_archive118_real.csv)
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
        m_nb.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p1_epochs=30, p2_epochs=45, seed=sd)
        nb_enc = {k: m_nb._encode_ca3_batched(blks_x[k]) for k in ("cal", "hold", "te")}
        nb_pl = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=True)[0] for k in ("cal", "hold", "te")}
        nb_np = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=False)[0] for k in ("cal", "hold", "te")}
        assert m_nb._whiten_pl is not None and m_nb._whiten_nopl is not None
        out_rows.extend(_evaluate_frozen_residuals(
            "NeuralBTSP_Standalone", meta, nb_pl["cal"], nb_pl["hold"], nb_pl["te"], m_nb._whiten_pl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, True, refs[("NeuralBTSP_Standalone", st, sd)],
        ))
        out_rows.extend(_evaluate_frozen_residuals(
            "NeuralBTSP_NoPlast_Standalone", meta, nb_np["cal"], nb_np["hold"], nb_np["te"], m_nb._whiten_nopl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, True, refs[("NeuralBTSP_NoPlast_Standalone", st, sd)],
        ))

        # 2b. CA_NeuralBTSP_V2 & NeuralDeltaFWP
        # Seed 42 ran on GPU (reusing exact m_nb Phase-1 backbone!); seeds 123 & 456 ran on CPU in tnnls_r2_multiseed_scale.csv.
        if sd == 42:
            src_dev, p1_src = dev_gpu, m_nb
        else:
            src_dev = dev_cpu
            init_sd = 456 if sd == 123 else 123
            torch.manual_seed(init_sd)
            np.random.seed(init_sd)
            p1_src = TwoPopNeuralBTSPModel(input_dim=k_ch).to(src_dev)
            p1_src.fit_two_phase(tr_w, sel_w, q_w, src_dev, p1_epochs=30, p2_epochs=1, seed=sd)

        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(src_dev)
        m_v2.fit_two_phase(tr_w, sel_w, q_w, src_dev, p2_epochs=45, seed=sd, phase1_source=p1_src)
        v2_enc = {k: m_v2.backbone._encode_ca3_batched(blks_x[k]) for k in ("cal", "hold", "te")}
        v2_pl = {k: m_v2._rollout_np(*v2_enc[k], enable_plasticity=True)[0] for k in ("cal", "hold", "te")}
        assert m_v2._whiten_pl is not None
        out_rows.extend(_evaluate_frozen_residuals(
            "CA_NeuralBTSP_V2", meta, v2_pl["cal"], v2_pl["hold"], v2_pl["te"], m_v2._whiten_pl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs[("CA_NeuralBTSP_V2", st, sd)],
        ))

        dfwp = NeuralDeltaFWP(input_dim=k_ch).to(src_dev)
        dfwp.fit_two_phase(tr_w, sel_w, q_w, src_dev, p2_epochs=45, seed=sd, phase1_source=p1_src)
        eta_v, rho_v = dfwp._eta_rho_float()
        from src.models.online_adaptive_baselines import _delta_fwp_rollout_numba
        dw_res = {k: _delta_fwp_rollout_numba(*v2_enc[k], eta_v, rho_v)[0] for k in ("cal", "hold", "te")}
        assert dfwp._whiten is not None
        out_rows.extend(_evaluate_frozen_residuals(
            "NeuralDeltaFWP", meta, dw_res["cal"], dw_res["hold"], dw_res["te"], dfwp._whiten,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs[("NeuralDeltaFWP", st, sd)],
        ))

        if p1_src is not m_nb:
            del p1_src
        del m_nb, m_v2, dfwp

    return out_rows


def _build_full_summary(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Verify exact parity with btsp_smap_msl_point_vs_contextual.json, summarize metrics, tests, and quad decomp."""
    strat_payload = json.loads(STRAT_JSON.read_text(encoding="utf-8"))
    meta_df = pd.DataFrame(strat_payload["per_stream_metadata"])
    ref_met_df = pd.DataFrame(strat_payload["per_stream_metrics"])

    # 1. Stream-level 3-seed averages
    s_avg = (
        df_raw.groupby(["model", "scoring_rule", "dataset", "stream", "post_warmup_class"], as_index=False)[[*METRIC_COLS, *QUAD_COLS]]
        .mean(numeric_only=True)
    )
    if len(s_avg) != 53 * len(MODELS_5) * 2:
        raise RuntimeError(f"Expected {53 * len(MODELS_5) * 2} stream-model-rule rows, found {len(s_avg)}")

    # 2. Verify exact <= 1e-6 parity of joint 3-seed averages against btsp_smap_msl_point_vs_contextual.json
    joint_avg = s_avg[s_avg["scoring_rule"] == "joint"]
    ref_sub = ref_met_df[ref_met_df["model"].isin(MODELS_5)]
    chk = joint_avg.merge(ref_sub, on=["model", "stream"], suffixes=("_new", "_ref"))
    if len(chk) != 53 * len(MODELS_5):
        raise RuntimeError(f"Parity merge incomplete: {len(chk)} vs {53 * len(MODELS_5)}")
    parity_errs = {
        col: float(np.max(np.abs(chk[f"{col}_new"] - chk[f"{col}_ref"])))
        for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr")
    }
    parity_errs["early64_grid10_vs_ref"] = float(np.max(np.abs(chk["early64_pauc_05_grid10"] - chk["early64_pauc_05"])))
    max_json_err = max(parity_errs.values())
    if max_json_err > 1e-6:
        raise RuntimeError(f"Joint 3-seed parity vs JSON FAILED: {parity_errs}")

    # Attach analytical chance & Obs_Ch0_AbsZ references per stream
    obs_ch0 = ref_met_df[ref_met_df["model"] == "Obs_Ch0_AbsZ"][
        ["stream", "exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr"]
    ].rename(columns={
        "exact_pauc_05": "obs_ch0_p05", "exact_pauc_01": "obs_ch0_p01", "early64_pauc_05": "obs_ch0_e64",
        "event_recall": "obs_ch0_er", "f1": "obs_ch0_f1", "test_fpr": "obs_ch0_tfpr", "hold_fpr": "obs_ch0_hfpr",
    })
    s_avg = s_avg.merge(
        meta_df[["stream", "ana_rand_05", "ana_rand_01", "ana_rand_e64"]], on="stream", how="left"
    ).merge(obs_ch0, on="stream", how="left")

    # 3. Stratified summary table (contextual, point, mixed, all)
    strata_defs = {
        "contextual": s_avg["post_warmup_class"] == "contextual",
        "point": s_avg["post_warmup_class"] == "point",
        "mixed": s_avg["post_warmup_class"] == "mixed",
        "all": np.ones(len(s_avg), dtype=bool),
    }
    strat_summary: dict[str, dict[str, Any]] = {}
    for st_name, st_mask in strata_defs.items():
        sub = s_avg[st_mask]
        m_sub = meta_df if st_name == "all" else meta_df[meta_df["post_warmup_class"] == st_name]
        rows_st: list[dict[str, Any]] = []
        for model in MODELS_5:
            for rule in ("joint", "ch0_only"):
                g = sub[(sub["model"] == model) & (sub["scoring_rule"] == rule)]
                rows_st.append({
                    "model": model,
                    "scoring_rule": rule,
                    "n_streams": int(len(g)),
                    "pauc_05_mean": float(g["exact_pauc_05"].mean()),
                    "pauc_05_median": float(g["exact_pauc_05"].median()),
                    "pauc_01_mean": float(g["exact_pauc_01"].mean()),
                    "pauc_01_median": float(g["exact_pauc_01"].median()),
                    "early64_exact_mean": float(g["early64_pauc_05_exact"].mean()),
                    "early64_grid10_mean": float(g["early64_pauc_05_grid10"].mean()),
                    "early64_er_op_mean": float(g["early64_er_op"].mean()),
                    "event_recall_mean": float(g["event_recall"].mean()),
                    "point_f1_mean": float(g["f1"].mean()),
                    "test_fpr_pct_mean": float(100.0 * g["test_fpr"].mean()),
                    "test_fpr_pct_median": float(100.0 * g["test_fpr"].median()),
                    "hold_fpr_pct_mean": float(100.0 * g["hold_fpr"].mean()),
                    "excess_pauc_05_mean": float((g["exact_pauc_05"] - g["ana_rand_05"]).mean()),
                    "excess_pauc_01_mean": float((g["exact_pauc_01"] - g["ana_rand_01"]).mean()),
                    "excess_early64_exact_mean": float((g["early64_pauc_05_exact"] - g["ana_rand_e64"]).mean()),
                })
        obs_sub = sub[(sub["model"] == MODELS_5[0]) & (sub["scoring_rule"] == "joint")]
        strat_summary[st_name] = {
            "n_streams": int(len(m_sub)),
            "null_iid_05": float(m_sub["ana_rand_05"].mean()),
            "null_iid_01": float(m_sub["ana_rand_01"].mean()),
            "null_iid_e64": float(m_sub["ana_rand_e64"].mean()),
            "obs_ch0_p05": float(obs_sub["obs_ch0_p05"].mean()),
            "obs_ch0_p01": float(obs_sub["obs_ch0_p01"].mean()),
            "models": rows_st,
        }

    # 4. Paired Wilcoxon + Holm-Bonferroni tests (stream as independent unit)
    tests_out: dict[str, Any] = {}
    for st_name in ("contextual", "point", "all"):
        sub = s_avg if st_name == "all" else s_avg[s_avg["post_warmup_class"] == st_name]
        fam_ch0_vs_joint: dict[str, list[dict[str, Any]]] = {}
        for col in ("exact_pauc_05", "exact_pauc_01", "early64_pauc_05_exact", "event_recall", "f1", "test_fpr", "hold_fpr"):
            items = []
            for model in MODELS_5:
                c0 = sub[(sub["model"] == model) & (sub["scoring_rule"] == "ch0_only")].set_index("stream").sort_index()
                jt = sub[(sub["model"] == model) & (sub["scoring_rule"] == "joint")].set_index("stream").reindex(c0.index)
                items.append({"model": model, **_paired_wilcoxon(c0[col].to_numpy(float), jt[col].to_numpy(float))})
            for it, ph in zip(items, _holm([r["p_raw"] for r in items])):
                it["p_holm_5models"] = ph
            fam_ch0_vs_joint[col] = items

        fam_ch0_vs_null: dict[str, list[dict[str, Any]]] = {}
        for col, n_col in (("exact_pauc_05", "ana_rand_05"), ("exact_pauc_01", "ana_rand_01"), ("early64_pauc_05_exact", "ana_rand_e64")):
            items = []
            for model in MODELS_5:
                c0 = sub[(sub["model"] == model) & (sub["scoring_rule"] == "ch0_only")].set_index("stream").sort_index()
                items.append({"model": model, **_paired_wilcoxon(c0[col].to_numpy(float), c0[n_col].to_numpy(float))})
            for it, ph in zip(items, _holm([r["p_raw"] for r in items])):
                it["p_holm_5models"] = ph
            fam_ch0_vs_null[col] = items

        fam_ch0_vs_obs: dict[str, list[dict[str, Any]]] = {}
        for col, o_col in (("exact_pauc_05", "obs_ch0_p05"), ("exact_pauc_01", "obs_ch0_p01"), ("event_recall", "obs_ch0_er"), ("test_fpr", "obs_ch0_tfpr")):
            items = []
            for model in MODELS_5:
                c0 = sub[(sub["model"] == model) & (sub["scoring_rule"] == "ch0_only")].set_index("stream").sort_index()
                items.append({"model": model, **_paired_wilcoxon(c0[col].to_numpy(float), c0[o_col].to_numpy(float))})
            for it, ph in zip(items, _holm([r["p_raw"] for r in items])):
                it["p_holm_5models"] = ph
            fam_ch0_vs_obs[col] = items

        # Within ch0_only: CA_NeuralBTSP_V2 & NeuralBTSP_Standalone vs NoPlast, Delta, NLMS
        fam_ch0_cross: dict[str, Any] = {}
        for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
            opps = [m for m in MODELS_5 if m != cand]
            fam_ch0_cross[cand] = {}
            for col in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
                items = []
                ca = sub[(sub["model"] == cand) & (sub["scoring_rule"] == "ch0_only")].set_index("stream").sort_index()
                for opp in opps:
                    op = sub[(sub["model"] == opp) & (sub["scoring_rule"] == "ch0_only")].set_index("stream").reindex(ca.index)
                    items.append({"base": opp, **_paired_wilcoxon(ca[col].to_numpy(float), op[col].to_numpy(float))})
                for it, ph in zip(items, _holm([r["p_raw"] for r in items])):
                    it["p_holm_4opps"] = ph
                fam_ch0_cross[cand][col] = items

        tests_out[st_name] = {
            "ch0_only_vs_joint": fam_ch0_vs_joint,
            "ch0_only_vs_null_iid": fam_ch0_vs_null,
            "ch0_only_vs_obs_ch0_absz": fam_ch0_vs_obs,
            "within_ch0_only_cross_model": fam_ch0_cross,
        }

    # 5. Checklist #4: Exact Quadratic Decomposition (seed-42 AND 3-seed mean)
    def _quad_group_stats(df_q: pd.DataFrame, streams: tuple[str, ...] | list[str]) -> dict[str, Any]:
        g = df_q[df_q["stream"].isin(streams)].sort_values("stream")
        per_st = [
            {
                "stream": str(r["stream"]),
                "top5_ch0_pct": float(100.0 * r["quad_top5_ch0_share"]),
                "top5_cmd_pct": float(100.0 * r["quad_top5_cmd_share"]),
                "top5_cross_pct": float(100.0 * r["quad_top5_cross_share"]),
                "top5_abs_cross_pct": float(100.0 * r["quad_top5_abs_cross_share"]),
                "top5_sum_pct": float(100.0 * r["quad_top5_sum_check"]),
                "top1_cmd_pct": float(100.0 * r["quad_top1_cmd_share"]),
                "top1_cross_pct": float(100.0 * r["quad_top1_cross_share"]),
                "anom_ch0_pct": float(100.0 * r["quad_anom_ch0_share"]),
                "anom_cmd_pct": float(100.0 * r["quad_anom_cmd_share"]),
                "anom_cross_pct": float(100.0 * r["quad_anom_cross_share"]),
                "joint_p05": float(r["exact_pauc_05"]),
            }
            for r in g.to_dict(orient="records")
        ]
        return {
            "n_streams": int(len(g)),
            "top5_ch0_pct_mean": float(100.0 * g["quad_top5_ch0_share"].mean()),
            "top5_cmd_pct_mean": float(100.0 * g["quad_top5_cmd_share"].mean()),
            "top5_cmd_pct_min": float(100.0 * g["quad_top5_cmd_share"].min()),
            "top5_cmd_pct_max": float(100.0 * g["quad_top5_cmd_share"].max()),
            "top5_cross_pct_mean": float(100.0 * g["quad_top5_cross_share"].mean()),
            "top5_cross_pct_min": float(100.0 * g["quad_top5_cross_share"].min()),
            "top5_cross_pct_max": float(100.0 * g["quad_top5_cross_share"].max()),
            "top5_abs_cross_pct_mean": float(100.0 * g["quad_top5_abs_cross_share"].mean()),
            "top5_abs_cross_pct_max": float(100.0 * g["quad_top5_abs_cross_share"].max()),
            "top5_sum_pct_mean": float(100.0 * g["quad_top5_sum_check"].mean()),
            "top5_max_sum_err": float(np.max(np.abs(g["quad_top5_sum_check"] - 1.0))),
            "top1_cmd_pct_mean": float(100.0 * g["quad_top1_cmd_share"].mean()),
            "top1_cross_pct_mean": float(100.0 * g["quad_top1_cross_share"].mean()),
            "top1_abs_cross_pct_mean": float(100.0 * g["quad_top1_abs_cross_share"].mean()),
            "allnom_cmd_pct_mean": float(100.0 * g["quad_allnom_cmd_share"].mean()),
            "allnom_cross_pct_mean": float(100.0 * g["quad_allnom_cross_share"].mean()),
            "anom_ch0_pct_mean": float(100.0 * g["quad_anom_ch0_share"].mean()),
            "anom_cmd_pct_mean": float(100.0 * g["quad_anom_cmd_share"].mean()),
            "anom_cross_pct_mean": float(100.0 * g["quad_anom_cross_share"].mean()),
            "per_stream": per_st,
        }

    quad_out: dict[str, Any] = {}
    pure_ctx_streams = meta_df[meta_df["post_warmup_class"] == "contextual"]["stream"].tolist()
    point_streams = meta_df[meta_df["post_warmup_class"] == "point"]["stream"].tolist()
    for model in MODELS_5:
        q_s42 = df_raw[(df_raw["model"] == model) & (df_raw["scoring_rule"] == "joint") & (df_raw["seed"] == 42)]
        q_3s = s_avg[(s_avg["model"] == model) & (s_avg["scoring_rule"] == "joint")]
        quad_out[model] = {
            "seed42": {
                "failing_4": _quad_group_stats(q_s42, FAILING_4),
                "winning_9": _quad_group_stats(q_s42, WINNING_9),
                "borderline_2": _quad_group_stats(q_s42, BORDERLINE_2),
                "contextual_15": _quad_group_stats(q_s42, pure_ctx_streams),
                "point_36": _quad_group_stats(q_s42, point_streams),
            },
            "mean_3seed": {
                "failing_4": _quad_group_stats(q_3s, FAILING_4),
                "winning_9": _quad_group_stats(q_3s, WINNING_9),
                "borderline_2": _quad_group_stats(q_3s, BORDERLINE_2),
                "contextual_15": _quad_group_stats(q_3s, pure_ctx_streams),
                "point_36": _quad_group_stats(q_3s, point_streams),
            },
        }

    # 6. Early-64 exact vs 10-pt grid audit across all 53 streams x 3 seeds x 5 models
    e64_diff_joint = (df_raw[df_raw["scoring_rule"] == "joint"]["early64_pauc_05_exact"] - df_raw[df_raw["scoring_rule"] == "joint"]["early64_pauc_05_grid10"]).to_numpy(float)
    e64_diff_ch0 = (df_raw[df_raw["scoring_rule"] == "ch0_only"]["early64_pauc_05_exact"] - df_raw[df_raw["scoring_rule"] == "ch0_only"]["early64_pauc_05_grid10"]).to_numpy(float)
    e64_audit = {
        "joint_53x3x5": {
            "n_evals": int(len(e64_diff_joint)),
            "signed_mean_diff": float(np.mean(e64_diff_joint)),
            "mean_abs_diff": float(np.mean(np.abs(e64_diff_joint))),
            "median_abs_diff": float(np.median(np.abs(e64_diff_joint))),
            "max_abs_diff": float(np.max(np.abs(e64_diff_joint))),
        },
        "ch0_only_53x3x5": {
            "n_evals": int(len(e64_diff_ch0)),
            "signed_mean_diff": float(np.mean(e64_diff_ch0)),
            "mean_abs_diff": float(np.mean(np.abs(e64_diff_ch0))),
            "median_abs_diff": float(np.median(np.abs(e64_diff_ch0))),
            "max_abs_diff": float(np.max(np.abs(e64_diff_ch0))),
        },
    }

    # Per-stream 3-seed scorecard for the 15 contextual + 2 mixed streams (ch0_only vs joint)
    ctx_per_stream: list[dict[str, Any]] = []
    for st in sorted(pure_ctx_streams + ["SMAP:G-7", "SMAP:T-1"]):
        row_s: dict[str, Any] = {"stream": st, "stratum": meta_df.set_index("stream").loc[st, "post_warmup_class"],
                                 "null_05": float(meta_df.set_index("stream").loc[st, "ana_rand_05"])}
        for model in MODELS_5:
            for rule in ("joint", "ch0_only"):
                g = s_avg[(s_avg["stream"] == st) & (s_avg["model"] == model) & (s_avg["scoring_rule"] == rule)]
                row_s[f"{model}_{rule}_p05"] = float(g["exact_pauc_05"].iloc[0])
                row_s[f"{model}_{rule}_tfpr_pct"] = float(100.0 * g["test_fpr"].iloc[0])
        ctx_per_stream.append(row_s)

    return {
        "metadata": {
            "n_streams": 53,
            "seeds": list(SEEDS_3),
            "models": list(MODELS_5),
            "scoring_rules": ["joint", "ch0_only"],
            "ch0_only_definition": "s_{t,0} = |d_{t,0}^{eff} - mu_{d,0}|, mu_{d,0} fit on X_sel/X_q, p99.5 cutoff fit on X_cal (zero leakage)",
            "max_seed_level_parity_err": float(df_raw["parity_max_err"].max()),
            "max_3seed_json_parity_err": float(max_json_err),
            "parity_by_metric_vs_strat_json": parity_errs,
            "max_quad_identity_err": float(df_raw["quad_max_identity_err"].dropna().max()),
        },
        "stratified_summary": strat_summary,
        "statistical_tests": tests_out,
        "quadratic_decomposition": quad_out,
        "early64_exact_vs_grid10_smap_msl": e64_audit,
        "contextual_and_mixed_per_stream_3seed": ctx_per_stream,
    }


def _print_summary(payload: dict[str, Any]) -> None:
    md = payload["metadata"]
    print(f"\n[PARITY] max seed-level err={md['max_seed_level_parity_err']:.2e} | max 3-seed JSON err={md['max_3seed_json_parity_err']:.2e} | max quad err={md['max_quad_identity_err']:.2e}", flush=True)
    for st in ("contextual", "point", "mixed", "all"):
        blk = payload["stratified_summary"][st]
        print(f"\n=== {st.upper()} (n={blk['n_streams']}, Null_5%={blk['null_iid_05']:.3f}, Null_1%={blk['null_iid_01']:.3f}) ===", flush=True)
        print(f"{'Model':30s} {'Rule':9s} {'p05':>6s} {'p01':>6s} {'e64ex':>6s} {'e64g10':>6s} {'ER':>6s} {'F1':>6s} {'tFPR%':>6s} {'hFPR%':>6s}", flush=True)
        for r in blk["models"]:
            print(
                f"{r['model']:30s} {r['scoring_rule']:9s} {r['pauc_05_mean']:6.3f} {r['pauc_01_mean']:6.3f} "
                f"{r['early64_exact_mean']:6.3f} {r['early64_grid10_mean']:6.3f} {r['event_recall_mean']:6.3f} "
                f"{r['point_f1_mean']:6.3f} {r['test_fpr_pct_mean']:6.2f} {r['hold_fpr_pct_mean']:6.2f}",
                flush=True,
            )

    print("\n=== CONTEXTUAL (n=15) PAIRED TESTS: ch0_only vs joint (pAUC@5% / pAUC@1% / Test FPR) ===", flush=True)
    ct = payload["statistical_tests"]["contextual"]
    for col in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
        print(f"  [{col}]", flush=True)
        for r in ct["ch0_only_vs_joint"][col]:
            print(f"    {r['model']:30s}: {r['cand_mean']:.4f} vs {r['base_mean']:.4f} (diff={r['diff_mean']:+.4f}, W/T/L={r['wins']}/{r['ties']}/{r['losses']}, p_raw={r['p_raw']:.4g}, p_Holm={r['p_holm_5models']:.4g})", flush=True)

    print("\n=== QUADRATIC DECOMPOSITION (CA_NeuralBTSP_V2, top-5% healthy test steps) ===", flush=True)
    qc = payload["quadratic_decomposition"]["CA_NeuralBTSP_V2"]
    for mode in ("seed42", "mean_3seed"):
        for grp in ("failing_4", "winning_9", "contextual_15"):
            g = qc[mode][grp]
            print(
                f"  {mode:10s} {grp:14s}: ch0={g['top5_ch0_pct_mean']:6.2f}% | cmd={g['top5_cmd_pct_mean']:6.2f}% "
                f"[{g['top5_cmd_pct_min']:.1f}-{g['top5_cmd_pct_max']:.1f}%] | cross={g['top5_cross_pct_mean']:+6.2f}% "
                f"(|cross|={g['top5_abs_cross_pct_mean']:.2f}%, max={g['top5_abs_cross_pct_max']:.2f}%) | sum={g['top5_sum_pct_mean']:.4f}%",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="SMAP+MSL 3-seed telemetry-only target-aware scoring & quadratic audit.")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.merge_shards:
        parts = sorted(SHARD_DIR.glob("shard*_raw.csv"))
        if not parts:
            raise FileNotFoundError(f"No shard CSVs in {SHARD_DIR}")
        df_raw = (
            pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
            .drop_duplicates(subset=["stream", "seed", "model", "scoring_rule"], keep="last")
            .sort_values(["post_warmup_class", "stream", "model", "scoring_rule", "seed"])
            .reset_index(drop=True)
        )
        payload = _build_full_summary(df_raw)
        atomic_write_csv(df_raw, OUT_CSV)
        atomic_write_json(payload, OUT_JSON)
        _print_summary(payload)
        print(f"\n[DONE] Merged {len(parts)} shards -> {OUT_CSV.relative_to(ROOT)} ({len(df_raw)} rows) and {OUT_JSON.relative_to(ROOT)}.", flush=True)
        return

    manifest = pd.read_csv(MANIFEST_CSV).sort_values(["dataset", "stream"]).reset_index(drop=True)
    if len(manifest) != 53:
        raise RuntimeError(f"Expected 53 streams in {MANIFEST_CSV}, found {len(manifest)}")
    records = manifest.to_dict(orient="records")
    if args.limit > 0:
        records = records[: args.limit]
    if args.num_shards > 1:
        records = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_idx]

    out_path = (SHARD_DIR / f"shard{args.shard_idx}_raw.csv") if args.num_shards > 1 else OUT_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = pd.read_csv(out_path).to_dict(orient="records") if out_path.exists() else []
    done_streams = {
        st for st, g in pd.DataFrame(existing).groupby("stream") if len(g) == len(MODELS_5) * len(SEEDS_3) * 2
    } if existing else set()

    refs = _load_ground_truth_seed_refs()
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")
    t0 = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        st = str(rec["stream"])
        if st in done_streams:
            continue
        ts = time.perf_counter()
        rows_st = run_stream_all_models(rec, refs, dev_gpu, dev_cpu)
        existing.extend(rows_st)
        atomic_write_csv(pd.DataFrame(existing), out_path)
        ca_j = np.mean([r["exact_pauc_05"] for r in rows_st if r["model"] == "CA_NeuralBTSP_V2" and r["scoring_rule"] == "joint"])
        ca_c = np.mean([r["exact_pauc_05"] for r in rows_st if r["model"] == "CA_NeuralBTSP_V2" and r["scoring_rule"] == "ch0_only"])
        print(
            f"[TEL-AUDIT S{args.shard_idx} {idx:2d}/{len(records)}] {st:10s} ({rec['post_warmup_class']:10s}) "
            f"CA joint={ca_j:.3f} -> ch0={ca_c:.3f} ({time.perf_counter()-ts:.1f}s, tot={time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        df_raw = pd.DataFrame(existing).sort_values(["post_warmup_class", "stream", "model", "scoring_rule", "seed"]).reset_index(drop=True)
        payload = _build_full_summary(df_raw)
        atomic_write_csv(df_raw, OUT_CSV)
        atomic_write_json(payload, OUT_JSON)
        _print_summary(payload)
        print(f"\n[DONE] Wrote {OUT_CSV.relative_to(ROOT)} ({len(df_raw)} rows) and {OUT_JSON.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
