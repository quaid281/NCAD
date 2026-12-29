#!/usr/bin/env python3
"""Second-pass TNNLS reviewer audit checks for NeuralBTSP / CA-NeuralBTSP.

Covers:
  1. Checklist #11: Unfiltered all-channel residual norm s_t^{raw} = ||d_t^{eff} - mu_d||_2
     vs. joint covariance-filtered ||(d_t^{eff} - mu_d) W_d||_2 vs. target-aware
     telemetry-only |d_{t,0}^{eff} - mu_{d,0}| across all 53 SMAP+MSL streams x 3 seeds
     x 5 models on identical frozen residuals (zero leakage, each with its own causal
     X_cal p99.5 cutoff). Verifies <= 1e-12 parity against
     reports/btsp_smap_msl_telemetry_target_audit.json.
  2. Checklist #3: Exact variance-floor audit (1e-4 vs. 0.01 vs. 1e-6) across SMAP+MSL
     (all 53 streams) and HAI 22.04 (K=86).
  3. Section 10 verifications: 2 remaining contextual streams (SMAP:A-4, SMAP:E-12),
     aba_4000 vs. abcab_5800 post-fault FPR reconciliation (0.7% vs. 0.8%), HAI 22.04
     latency speedups vs. RLS, complete 5-model Table VI target-aware dump, TE-131
     Mac.@5% vs. analytical chance, and Eq. (7) transition matrix A verification.

Outputs:
  - reports/btsp_pass2_raw_norm_audit.csv
  - reports/btsp_pass2_audit_checks.json
"""

from __future__ import annotations

import argparse
import json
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
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    _delta_fwp_rollout_numba,
    _to_asinh,
)
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR, FROZEN_CFG_PATH, load_hai_csv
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
MANIFEST_CSV = REP / "smap_msl_class_manifest.csv"
TEL_AUDIT_CSV = REP / "btsp_smap_msl_telemetry_target_audit.csv"
TEL_AUDIT_JSON = REP / "btsp_smap_msl_telemetry_target_audit.json"
OUT_CSV = REP / "btsp_pass2_raw_norm_audit.csv"
OUT_JSON = REP / "btsp_pass2_audit_checks.json"
SHARD_DIR = REP / "_pass2_raw_norm_shards"

SEEDS_3 = (42, 123, 456)
MODELS_5 = (
    "CA_NeuralBTSP_V2",
    "NeuralBTSP_Standalone",
    "NeuralBTSP_NoPlast_Standalone",
    "NeuralDeltaFWP",
    "OnlineLOO_NLMS",
)
RULES_3 = ("joint", "raw_l2", "ch0_only")
FAILING_4 = ("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3")
REMAINING_2 = ("SMAP:A-4", "SMAP:E-12")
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
N_BOOT, BOOT_SEED = 5000, 42


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj, running = [float("nan")] * m, 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(pvals[idx]):
            running = max(running, min(1.0, (m - rank) * float(pvals[idx])))
            adj[idx] = running
    return adj


def _boot_ci(diffs: np.ndarray, stat_fn: Any) -> list[float | None]:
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
        "diff_mean_ci95": _boot_ci(diff, np.mean),
        "diff_median": float(np.median(diff)),
        "diff_median_ci95": _boot_ci(diff, np.median),
        "p_raw": p_val,
    }


def _load_tel_audit_refs() -> dict[tuple[str, str, int, str], dict[str, float]]:
    df = pd.read_csv(TEL_AUDIT_CSV)
    refs: dict[tuple[str, str, int, str], dict[str, float]] = {}
    for r in df.to_dict(orient="records"):
        key = (str(r["model"]), str(r["stream"]), int(r["seed"]), str(r["scoring_rule"]))
        refs[key] = {k: float(r[k]) for k in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "hold_fpr")}
    return refs


def _score_eval(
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


def _eval_three_rules(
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
    div_by_tau_joint: bool,
    refs: dict[tuple[str, str, int, str], dict[str, float]],
) -> list[dict[str, Any]]:
    mu_d = np.asarray(wh["mu_d"], dtype=np.float64)
    w_d = np.asarray(wh["w_d"], dtype=np.float64)

    uc, uh, ut = d_cal - mu_d[None, :], d_hold - mu_d[None, :], d_te - mu_d[None, :]
    scores = {
        "joint": (
            np.linalg.norm(uc @ w_d, axis=1).astype(np.float32),
            np.linalg.norm(uh @ w_d, axis=1).astype(np.float32),
            np.linalg.norm(ut @ w_d, axis=1).astype(np.float32),
            div_by_tau_joint,
        ),
        "raw_l2": (
            np.linalg.norm(uc, axis=1).astype(np.float32),
            np.linalg.norm(uh, axis=1).astype(np.float32),
            np.linalg.norm(ut, axis=1).astype(np.float32),
            False,
        ),
        "ch0_only": (
            np.abs(uc[:, 0]).astype(np.float32),
            np.abs(uh[:, 0]).astype(np.float32),
            np.abs(ut[:, 0]).astype(np.float32),
            False,
        ),
    }

    rows: list[dict[str, Any]] = []
    for rule in RULES_3:
        sc_c, sc_h, sc_t, dbt = scores[rule]
        met = _score_eval(sc_c, sc_h, sc_t, len_va, len_test, y_tl, segs, segs_e64, pos, nom, div_by_tau=dbt)
        p_err = float("nan")
        if rule in ("joint", "ch0_only"):
            ref = refs[(model_name, meta["stream"], int(meta["seed"]), rule)]
            p_err = max(abs(met[k] - ref[k]) for k in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "hold_fpr"))
            if p_err > 1e-12:
                raise RuntimeError(
                    f"Strict 1e-12 parity FAILED for ({model_name}, {meta['stream']}, seed={meta['seed']}, {rule}): "
                    f"max_err={p_err:.3e}"
                )
        rows.append({**meta, "model": model_name, "scoring_rule": rule, "parity_max_err": p_err, **met})
    return rows


def run_stream_3rules(
    rec: dict[str, Any],
    refs: dict[tuple[str, str, int, str], dict[str, float]],
    dev_gpu: torch.device,
    dev_cpu: torch.device,
) -> list[dict[str, Any]]:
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

    nl = OnlineLOO_NLMS(input_dim=k_ch)
    nl.fit(tr_w, sel_w, q_w)
    assert nl._whiten is not None and nl.x_mu_ is not None and nl.x_sd_ is not None
    nl_res = {k: nl._run_residuals(_to_asinh(blks_x[k], nl.x_mu_, nl.x_sd_), nl.selected_hp_)[0] for k in ("cal", "hold", "te")}
    for sd in SEEDS_3:
        meta = {"dataset": ds, "stream": st, "post_warmup_class": cls, "k_channels": k_ch, "seed": sd}
        out_rows.extend(_eval_three_rules(
            "OnlineLOO_NLMS", meta, nl_res["cal"], nl_res["hold"], nl_res["te"], nl._whiten,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs,
        ))

    for sd in SEEDS_3:
        meta = {"dataset": ds, "stream": st, "post_warmup_class": cls, "k_channels": k_ch, "seed": sd}
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_gpu)
        m_nb.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p1_epochs=30, p2_epochs=45, seed=sd)
        nb_enc = {k: m_nb._encode_ca3_batched(blks_x[k]) for k in ("cal", "hold", "te")}
        nb_pl = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=True)[0] for k in ("cal", "hold", "te")}
        nb_np = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=False)[0] for k in ("cal", "hold", "te")}
        assert m_nb._whiten_pl is not None and m_nb._whiten_nopl is not None
        out_rows.extend(_eval_three_rules(
            "NeuralBTSP_Standalone", meta, nb_pl["cal"], nb_pl["hold"], nb_pl["te"], m_nb._whiten_pl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, True, refs,
        ))
        out_rows.extend(_eval_three_rules(
            "NeuralBTSP_NoPlast_Standalone", meta, nb_np["cal"], nb_np["hold"], nb_np["te"], m_nb._whiten_nopl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, True, refs,
        ))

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
        out_rows.extend(_eval_three_rules(
            "CA_NeuralBTSP_V2", meta, v2_pl["cal"], v2_pl["hold"], v2_pl["te"], m_v2._whiten_pl,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs,
        ))

        dfwp = NeuralDeltaFWP(input_dim=k_ch).to(src_dev)
        dfwp.fit_two_phase(tr_w, sel_w, q_w, src_dev, p2_epochs=45, seed=sd, phase1_source=p1_src)
        eta_v, rho_v = dfwp._eta_rho_float()
        dw_res = {k: _delta_fwp_rollout_numba(*v2_enc[k], eta_v, rho_v)[0] for k in ("cal", "hold", "te")}
        assert dfwp._whiten is not None
        out_rows.extend(_eval_three_rules(
            "NeuralDeltaFWP", meta, dw_res["cal"], dw_res["hold"], dw_res["te"], dfwp._whiten,
            len_va, len_test, y_tl, segs, segs_e64, pos, nom, False, refs,
        ))

        if p1_src is not m_nb:
            del p1_src
        del m_nb, m_v2, dfwp

    return out_rows


def _variance_floor_audit() -> dict[str, Any]:
    manifest = pd.read_csv(MANIFEST_CSV).sort_values(["dataset", "stream"]).reset_index(drop=True)
    rows_smap: list[dict[str, Any]] = []
    for rec in manifest.to_dict(orient="records"):
        ds, ch, st, cls = str(rec["dataset"]), str(rec["chan_id"]), str(rec["stream"]), str(rec["post_warmup_class"])
        train, test, _ = load_stream(ds, ch)
        n_tot = len(train)
        n_val = int(n_tot * 0.35)
        n_fit = (n_tot - n_val) - max(416, int(n_tot * 0.22))
        tr_fit = train[:n_fit].astype(np.float64)
        sd_raw = float(tr_fit.std(0)[0])
        sc1 = 1.0 if sd_raw < 1e-8 else max(sd_raw, 0.01)
        sp = _split_nominal_5block_post(train, test)
        sd_trw = float(sp["tr_w"][:, -1, 0].std(0))
        rows_smap.append({
            "stream": st,
            "class": cls,
            "k_channels": int(train.shape[1]),
            "sd_fit_raw_ch0": sd_raw,
            "stage1_scale_ch0": sc1,
            "sd_after_stage1_ch0": sd_raw / sc1,
            "sd_trw_tail_ch0": sd_trw,
            "trig_raw_lt_1e8": bool(sd_raw < 1e-8),
            "trig_raw_lt_1e4": bool(sd_raw < 1e-4),
            "trig_raw_1e4_to_001": bool(1e-4 <= sd_raw < 0.01),
            "trig_raw_lt_001": bool(sd_raw < 0.01),
            "trig_stage2_lt_1e4": bool(sd_trw < 1e-4),
            "min_tr_fit_ch0": float(tr_fit[:, 0].min()),
            "max_tr_fit_ch0": float(tr_fit[:, 0].max()),
            "min_test_ch0": float(test[:, 0].min()),
            "max_test_ch0": float(test[:, 0].max()),
        })
    df_s = pd.DataFrame(rows_smap)
    counts_by_class = {
        cls: {
            "n_streams": int(len(g)),
            "raw_lt_1e8": int(g["trig_raw_lt_1e8"].sum()),
            "raw_lt_1e4": int(g["trig_raw_lt_1e4"].sum()),
            "raw_1e4_to_001": int(g["trig_raw_1e4_to_001"].sum()),
            "raw_lt_001": int(g["trig_raw_lt_001"].sum()),
            "stage2_actual_lt_1e4": int(g["trig_stage2_lt_1e4"].sum()),
            "min_sd_fit_raw_ch0": float(g["sd_fit_raw_ch0"].min()),
            "min_sd_trw_tail_ch0": float(g["sd_trw_tail_ch0"].min()),
        }
        for cls, g in df_s.groupby("class")
    }

    cfg = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    tr_arrs = [load_hai_csv(DEFAULT_DATA_DIR / fn)[0] for fn in cfg["split_protocol"]["X_tr_files"]]
    x_tr = np.concatenate(tr_arrs, axis=0)
    mu_h = x_tr.mean(axis=0, dtype=np.float64)
    sd_h = x_tr.std(axis=0, dtype=np.float64)
    sc_h = np.where(sd_h < 1e-6, 1.0, sd_h)
    tails_h = np.concatenate([((a - mu_h) / sc_h)[319 :: int(cfg["split_protocol"]["tr_stride"])] for a in tr_arrs], axis=0)
    sd_h_s2 = tails_h.std(axis=0)
    mid_idx = np.where((sd_h >= 1e-6) & (sd_h < 0.01))[0]

    return {
        "pipeline_map": {
            "stage1_mtsbench_tables_II_IIIa_VI": {
                "location": "scripts/run_laminar_paired_benchmarks.py:71-80 (_standardize_arrays) called by scripts/tnnls_revision/run_r4_audit_experiments.py:214 (_split_nominal_5block_post)",
                "rule": "sc = np.where(sd_arr < 1e-8, 1.0, np.maximum(sd_arr, 0.01))",
                "applies_to_all_models_on_main118_te131_pooled35_smapmsl": True,
                "static_baselines_stage1_only": ["TimesNet", "TranAD", "AnomalyTransformer", "CATCH", "DCdetector", "NCAD", "PCA-LinPred-LN"],
            },
            "stage2_online_models_all_suites": {
                "location": "src/models/neural_btsp.py:339 (_fit_standardizer)",
                "rule": "np.maximum(x_tr.std(axis=0), 1e-4) on tr_w[:, -1, :] (stride=16 window tails)",
                "shared_identically_by": [
                    "TwoPopNeuralBTSPModel",
                    "CellAutonomousNeuralBTSPModel (CA_NeuralBTSP_V2)",
                    "NeuralDeltaFWP (Delta-Rule Control)",
                    "BoundedDeltaFWP (Bounded Delta-Rule Control)",
                    "OnlineLOO_NLMS",
                    "OnlineLOO_RLS",
                    "OnlinePAST_PCA",
                ],
                "delta_rule_shares_exact_floor_with_btsp": True,
            },
            "stage1_hai2204_table_IIIb": {
                "location": "scripts/run_btsp_hai2204_eval.py:86-90 + reports/btsp_hai2204_frozen_config.json (standardizer_sd_floor=1e-6)",
                "rule": "sd = np.where(sd_raw < 1e-6, 1.0, sd_raw) (NO 0.01 floor; Stage-2 _fit_standardizer 1e-4 follows)",
                "k_channels": int(x_tr.shape[1]),
                "n_lt_1e6": int((sd_h < 1e-6).sum()),
                "n_1e6_to_1e4": int(((sd_h >= 1e-6) & (sd_h < 1e-4)).sum()),
                "n_1e4_to_001": int(((sd_h >= 1e-4) & (sd_h < 0.01)).sum()),
                "n_stage2_actual_lt_1e4": int((sd_h_s2 < 1e-4).sum()),
                "channels_1e4_to_001": [
                    {"idx": int(i), "sd_raw": float(sd_h[i]), "sd_after_s1": float(sd_h[i] / sc_h[i]), "sd_s2_tail": float(sd_h_s2[i])}
                    for i in mid_idx
                ],
            },
        },
        "smap_msl_53_counts_by_class": counts_by_class,
        "smap_msl_15_streams_below_001": df_s[df_s["trig_raw_lt_001"]].sort_values("sd_fit_raw_ch0").to_dict(orient="records"),
        "smap_msl_4_streams_1e4_to_001": df_s[df_s["trig_raw_1e4_to_001"]].sort_values("sd_fit_raw_ch0").to_dict(orient="records"),
    }


def _section10_verifications() -> dict[str, Any]:
    mr = json.loads((REP / "tnnls_r2_multiregime.json").read_text(encoding="utf-8"))
    r2 = json.loads((REP / "btsp_r2_hsig_clip_casingle_regime.json").read_text(encoding="utf-8"))
    r5 = json.loads((REP / "btsp_r5_audit_fixes.json").read_text(encoding="utf-8"))
    lat = json.loads((REP / "btsp_r2_single_step_latency.json").read_text(encoding="utf-8"))
    hai_s = json.loads((REP / "btsp_hai2204_eval_summary.json").read_text(encoding="utf-8"))
    r3n = json.loads((REP / "btsp_r3_null_pauc_summary.json").read_text(encoding="utf-8"))
    tel = json.loads(TEL_AUDIT_JSON.read_text(encoding="utf-8"))
    cfd = json.loads((REP / "btsp_contextual_failure_diagnosis.json").read_text(encoding="utf-8"))

    # Post-fault reconciliation
    def _grab(src: dict[str, Any], suite: str, mdl: str) -> dict[str, float]:
        row = next(r for r in src[suite]["aggregate_stats"] if r["model"] == mdl)
        return {
            "retA_pct": 100.0 * float(row["return_a_burst100_fpr_mean"]),
            "retB_pct": 100.0 * float(row["return_b_burst100_fpr_mean"]) if "return_b_burst100_fpr_mean" in row else float("nan"),
            "post_fault_pct": 100.0 * float(row["post_fault_recovery_fpr_mean"]),
        }

    r5_sw = r5["part2_bounded_delta_comp_switching"]
    switching_rec = {
        "aba_4000": {
            "CA_NeuralBTSP_mr": _grab(mr, "aba_4000", "CA_NeuralBTSP"),
            "CA_NeuralBTSP_r2": _grab(r2, "aba_4000", "CA_NeuralBTSP"),
            "BoundedDeltaFWP_mr": _grab(mr, "aba_4000", "BoundedDeltaFWP"),
            "BoundedDeltaFWP_r5": _grab(r5_sw, "aba_4000", "BoundedDeltaFWP"),
            "BoundedDeltaFWP_CompGlobal_r5": _grab(r5_sw, "aba_4000", "BoundedDeltaFWP_CompGlobal"),
            "BoundedDeltaFWP_CompPerCh_r5": _grab(r5_sw, "aba_4000", "BoundedDeltaFWP_CompPerCh"),
        },
        "abcab_5800": {
            "CA_NeuralBTSP_mr": _grab(mr, "abcab_5800", "CA_NeuralBTSP"),
            "CA_NeuralBTSP_r2": _grab(r2, "abcab_5800", "CA_NeuralBTSP"),
            "BoundedDeltaFWP_mr": _grab(mr, "abcab_5800", "BoundedDeltaFWP"),
            "BoundedDeltaFWP_r5": _grab(r5_sw, "abcab_5800", "BoundedDeltaFWP"),
            "BoundedDeltaFWP_CompGlobal_r5": _grab(r5_sw, "abcab_5800", "BoundedDeltaFWP_CompGlobal"),
            "BoundedDeltaFWP_CompPerCh_r5": _grab(r5_sw, "abcab_5800", "BoundedDeltaFWP_CompPerCh"),
        },
        "explanation": "0.8% = CA_NeuralBTSP post-fault FPR on aba_4000 (0.76% mr, 0.84% r2; vs. BoundedDeltaFWP 11.40% mr / 11.20% r5). 0.7% = CA_NeuralBTSP post-fault FPR on abcab_5800 (0.72% both mr & r2; vs. BoundedDeltaFWP_CompPerCh 1.48%, p_raw=0.013672).",
    }

    hai_lat = {r["model"]: r for r in lat["results"] if r["setting"] == "HAI_K86"}
    rls_med, rls_mean = float(hai_lat["OnlineLOO_RLS"]["median_us"]), float(hai_lat["OnlineLOO_RLS"]["mean_us"])
    hai_p58 = {r["arm"]: r for r in hai_s["pooled_58_summary"]}
    hai_latency = {
        m: {
            "median_us": float(r["median_us"]),
            "mean_us": float(r["mean_us"]),
            "speedup_median_vs_rls": rls_med / float(r["median_us"]),
            "speedup_mean_vs_rls": rls_mean / float(r["mean_us"]),
        }
        for m, r in hai_lat.items()
    }
    hai_batched = {
        m: {"score_sec": float(r["score_sec"]), "speedup_vs_rls": float(hai_p58["OnlineLOO_RLS"]["score_sec"]) / float(r["score_sec"])}
        for m, r in hai_p58.items()
    }

    # TE-131 macro
    r2_sc = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2p = r2_sc[(r2_sc["suite"] == "prospective131") & (r2_sc["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    cap = pd.concat([pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv"), r2p], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    nbp = pd.read_csv(REP / "nbtsp_scale_prospective131_real.csv")
    comb = pd.concat([cap, nbp], ignore_index=True)
    te131_macro = {}
    for arm in MODELS_5:
        sa = comb[comb["arm"] == arm].groupby(["dataset", "stream"], as_index=False)["exact_pauc_05"].mean()
        dm = sa.groupby("dataset")["exact_pauc_05"].mean()
        te131_macro[arm] = {"macro_pauc_05": float(dm.mean()), "by_dataset": {str(k): float(v) for k, v in dm.items()}}
    te131_macro["analytical_random_macro_pauc_05"] = float(r3n["mTSBench"]["Tuning-Excluded-131"]["dataset_macro"]["ana_rand_05"])

    # 2 remaining contextual streams
    rem2_out = {}
    for st in REMAINING_2:
        t = cfd["per_stream_diagnosis"][st]["telemetry"]
        srow = next(r for r in tel["contextual_and_mixed_per_stream_3seed"] if r["stream"] == st)
        q3 = next(r for r in tel["quadratic_decomposition"]["CA_NeuralBTSP_V2"]["mean_3seed"]["borderline_2"]["per_stream"] if r["stream"] == st)
        rem2_out[st] = {
            "null_05": srow["null_05"],
            "CA_joint_p05": srow["CA_NeuralBTSP_V2_joint_p05"],
            "CA_ch0_only_p05": srow["CA_NeuralBTSP_V2_ch0_only_p05"],
            "NB_joint_p05": srow["NeuralBTSP_Standalone_joint_p05"],
            "NB_ch0_only_p05": srow["NeuralBTSP_Standalone_ch0_only_p05"],
            "Delta_joint_p05": srow["NeuralDeltaFWP_joint_p05"],
            "Delta_ch0_only_p05": srow["NeuralDeltaFWP_ch0_only_p05"],
            "NLMS_joint_p05": srow["OnlineLOO_NLMS_joint_p05"],
            "NLMS_ch0_only_p05": srow["OnlineLOO_NLMS_ch0_only_p05"],
            "quad_3seed_top5_ch0_pct": q3["top5_ch0_pct"],
            "quad_3seed_top5_cmd_pct": q3["top5_cmd_pct"],
            "quad_3seed_top5_cross_pct": q3["top5_cross_pct"],
            "quad_3seed_top5_abs_cross_pct": q3["top5_abs_cross_pct"],
            "const_train_act_anom_count": int(t["const_train_act_anom_count"]),
            "const_selq_act_anom_count": int(t["const_selq_act_anom_count"]),
            "const_train_act_anom_channels": t["const_train_act_anom_channels"],
            "cmd_n_active_anom": int(t["cmd_n_active_anom"]),
            "n_events": int(t["n_events"]),
            "ch0_in_train_range_frac": float(t["ch0_in_train_range_frac"]),
            "seed42_CA_F1_p05": float(cfd["per_stream_diagnosis"][st]["replay"]["ca_v2"]["F1_plastic"]["pauc_05"]),
        }

    return {
        "post_fault_reconciliation": switching_rec,
        "hai2204_single_step_latency": hai_latency,
        "hai2204_batched_scoring_latency": hai_batched,
        "te131_macro_pauc_05": te131_macro,
        "eq7_matrix_A_verification": r5["part4_section9_verifications"]["sec9_5_sec52_eq7_and_competition_slope"],
        "remaining_2_contextual_streams": rem2_out,
    }


def _build_summary(df_raw: pd.DataFrame) -> dict[str, Any]:
    tel = json.loads(TEL_AUDIT_JSON.read_text(encoding="utf-8"))
    s_avg = (
        df_raw.groupby(["model", "scoring_rule", "dataset", "stream", "post_warmup_class"], as_index=False)[list(METRIC_COLS)]
        .mean(numeric_only=True)
    )
    if len(s_avg) != 53 * len(MODELS_5) * len(RULES_3):
        raise RuntimeError(f"Expected {53 * len(MODELS_5) * len(RULES_3)} rows, got {len(s_avg)}")

    # Verify <= 1e-12 parity against btsp_smap_msl_telemetry_target_audit.json stratified summary
    max_json_err = 0.0
    for st_name in ("contextual", "point", "mixed", "all"):
        sub = s_avg if st_name == "all" else s_avg[s_avg["post_warmup_class"] == st_name]
        for ref_r in tel["stratified_summary"][st_name]["models"]:
            g = sub[(sub["model"] == ref_r["model"]) & (sub["scoring_rule"] == ref_r["scoring_rule"])]
            for jkey, col in (
                ("pauc_05_mean", "exact_pauc_05"),
                ("pauc_01_mean", "exact_pauc_01"),
                ("event_recall_mean", "event_recall"),
            ):
                err = abs(float(g[col].mean()) - float(ref_r[jkey]))
                max_json_err = max(max_json_err, err)
            err_f = abs(float(100.0 * g["test_fpr"].mean()) - float(ref_r["test_fpr_pct_mean"]))
            err_h = abs(float(100.0 * g["hold_fpr"].mean()) - float(ref_r["hold_fpr_pct_mean"]))
            max_json_err = max(max_json_err, err_f, err_h)
    if max_json_err > 1e-12:
        raise RuntimeError(f"Strict 1e-12 JSON parity FAILED: max_err={max_json_err:.3e}")

    strata_defs = {
        "contextual": s_avg["post_warmup_class"] == "contextual",
        "point": s_avg["post_warmup_class"] == "point",
        "mixed": s_avg["post_warmup_class"] == "mixed",
        "all": np.ones(len(s_avg), dtype=bool),
        "failing_4": s_avg["stream"].isin(FAILING_4),
        "remaining_2": s_avg["stream"].isin(REMAINING_2),
    }
    summary_tables: dict[str, list[dict[str, Any]]] = {}
    for st_name, mask in strata_defs.items():
        sub = s_avg[mask]
        rows_st = []
        for m in MODELS_5:
            for rule in RULES_3:
                g = sub[(sub["model"] == m) & (sub["scoring_rule"] == rule)]
                rows_st.append({
                    "model": m,
                    "scoring_rule": rule,
                    "n_streams": int(len(g)),
                    "pauc_05_mean": float(g["exact_pauc_05"].mean()),
                    "pauc_05_median": float(g["exact_pauc_05"].median()),
                    "pauc_01_mean": float(g["exact_pauc_01"].mean()),
                    "early64_exact_mean": float(g["early64_pauc_05_exact"].mean()),
                    "event_recall_mean": float(g["event_recall"].mean()),
                    "point_f1_mean": float(g["f1"].mean()),
                    "test_fpr_pct_mean": float(100.0 * g["test_fpr"].mean()),
                    "hold_fpr_pct_mean": float(100.0 * g["hold_fpr"].mean()),
                })
        summary_tables[st_name] = rows_st

    paired_tests: dict[str, Any] = {}
    for st_name in ("contextual", "point", "all"):
        sub = s_avg if st_name == "all" else s_avg[s_avg["post_warmup_class"] == st_name]
        paired_tests[st_name] = {}
        for contrast_name, cand_r, base_r in (
            ("filter_removal_raw_vs_joint", "raw_l2", "joint"),
            ("target_selection_ch0_vs_raw", "ch0_only", "raw_l2"),
            ("combined_ch0_vs_joint", "ch0_only", "joint"),
        ):
            paired_tests[st_name][contrast_name] = {}
            for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "hold_fpr"):
                items = []
                for m in MODELS_5:
                    ca = sub[(sub["model"] == m) & (sub["scoring_rule"] == cand_r)].set_index("stream").sort_index()
                    ba = sub[(sub["model"] == m) & (sub["scoring_rule"] == base_r)].set_index("stream").reindex(ca.index)
                    items.append({"model": m, **_paired_wilcoxon(ca[col].to_numpy(float), ba[col].to_numpy(float))})
                for it, ph in zip(items, _holm([r["p_raw"] for r in items])):
                    it["p_holm_5models"] = ph
                paired_tests[st_name][contrast_name][col] = items

    return {
        "metadata": {
            "n_streams": 53,
            "seeds": list(SEEDS_3),
            "models": list(MODELS_5),
            "scoring_rules": list(RULES_3),
            "max_seed_level_parity_err": float(df_raw["parity_max_err"].dropna().max()),
            "max_3seed_json_parity_err": float(max_json_err),
            "raw_l2_definition": "s_t^{raw} = ||d_t^{eff} - mu_d||_2 (mu_d fit on X_sel/X_q, causal X_cal p99.5 cutoff, zero leakage)",
        },
        "checklist_11_three_rule_summary": summary_tables,
        "checklist_11_paired_tests": paired_tests,
        "checklist_3_variance_floor_audit": _variance_floor_audit(),
        "section_10_verifications": _section10_verifications(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pass-2 TNNLS audit checks & raw-norm 3-rule control.")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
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
        payload = _build_summary(df_raw)
        atomic_write_csv(df_raw, OUT_CSV)
        atomic_write_json(payload, OUT_JSON)
        md = payload["metadata"]
        print(f"[DONE] Merged {len(parts)} shards -> {OUT_CSV.name} ({len(df_raw)} rows), seed_err={md['max_seed_level_parity_err']:.2e}, json_err={md['max_3seed_json_parity_err']:.2e}", flush=True)
        return

    manifest = pd.read_csv(MANIFEST_CSV).sort_values(["dataset", "stream"]).reset_index(drop=True)
    records = manifest.to_dict(orient="records")
    if args.num_shards > 1:
        records = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_idx]

    out_path = (SHARD_DIR / f"shard{args.shard_idx}_raw.csv") if args.num_shards > 1 else OUT_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = pd.read_csv(out_path).to_dict(orient="records") if out_path.exists() else []
    done_streams = {
        st for st, g in pd.DataFrame(existing).groupby("stream") if len(g) == len(MODELS_5) * len(SEEDS_3) * len(RULES_3)
    } if existing else set()

    refs = _load_tel_audit_refs()
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")
    t0 = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        st = str(rec["stream"])
        if st in done_streams:
            continue
        ts = time.perf_counter()
        rows_st = run_stream_3rules(rec, refs, dev_gpu, dev_cpu)
        existing.extend(rows_st)
        atomic_write_csv(pd.DataFrame(existing), out_path)
        ca = {rl: np.mean([r["exact_pauc_05"] for r in rows_st if r["model"] == "CA_NeuralBTSP_V2" and r["scoring_rule"] == rl]) for rl in RULES_3}
        print(
            f"[PASS2 S{args.shard_idx} {idx:2d}/{len(records)}] {st:10s} ({rec['post_warmup_class']:10s}) "
            f"CA joint={ca['joint']:.3f} raw={ca['raw_l2']:.3f} ch0={ca['ch0_only']:.3f} "
            f"({time.perf_counter() - ts:.1f}s, tot={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        df_raw = pd.DataFrame(existing).sort_values(["post_warmup_class", "stream", "model", "scoring_rule", "seed"]).reset_index(drop=True)
        payload = _build_summary(df_raw)
        atomic_write_csv(df_raw, OUT_CSV)
        atomic_write_json(payload, OUT_JSON)
        print(f"[DONE] Wrote {OUT_CSV.name} ({len(df_raw)} rows) and {OUT_JSON.name}.", flush=True)


if __name__ == "__main__":
    main()
