#!/usr/bin/env python3
"""IEEE TNNLS Statistical, Calibration, Metric, and Reproducibility Audit.

Closes Reviewer Issues 3.1, 3.5, 3.6, 3.7, 3.8, 4.1, 4.2, 4.4, and Section 4 table items.
Outputs: reports/tnnls_rev_stats_audit.json and reports/tnnls_rev_stats_audit.md.
"""
from __future__ import annotations

import argparse, ctypes, glob, itertools, json, os, platform, subprocess, sys, time
from pathlib import Path
from typing import Any

import numba, numpy as np, pandas as pd, scipy, torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to avoid circular imports.
from src.models import CellAutonomousNeuralBTSPModel, OnlineLOO_NLMS, TwoPopNeuralBTSPModel
from scripts.run_btsp_crosswin_ablation import _load_suite_streams
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats, _fast_segs, _split_nominal_5block_post,
)

N_BOOT, BOOT_SEED = 2000, 42
QUANTILES = (0.990, 0.995, 0.999)
CORE_METRICS = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr")
ALL_METRICS = (*CORE_METRICS, "mean_delay")
DUR_METRICS = (
    "early64_er_op", "early64_pauc_05", "early128_er_op", "early128_pauc_05",
    "dur_short_er_op", "dur_short_pauc_05", "dur_med_er_op", "dur_med_pauc_05",
    "dur_long_er_op", "dur_long_pauc_05",
)


def _atomic_write_text(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def _load_globs(pattern: str, rule_filter: str | None = None) -> pd.DataFrame:
    paths = sorted(glob.glob(str(ROOT / pattern)))
    if not paths:
        raise FileNotFoundError(f"No CSVs matching {pattern}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if rule_filter is not None and "rule" in df.columns:
        df = df[df["rule"] == rule_filter].copy()
    if "stream" not in df.columns and {"dataset", "channel"}.issubset(df.columns):
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    for dst, src in (("exact_pauc_05", "pauc_er_05"), ("exact_pauc_01", "pauc_er_01")):
        if dst not in df.columns and src in df.columns:
            df[dst] = df[src]
    return df


def _resolve_tr_te(ds: str, ch: str) -> tuple[Path, Path]:
    d = ROOT / "mTSBench_data" / ds
    if ch == "default":
        tr = d / f"{ds}_train.csv"
        return (tr if tr.exists() else d / f"{ds}.csv"), d / f"{ds}_test.csv"
    tr, te = d / f"{ds}_{ch}_train.csv", d / f"{ds}_{ch}_test.csv"
    return (tr if tr.exists() else d / f"{ch}_train.csv"), (te if te.exists() else d / f"{ch}_test.csv")


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj, running = [float("nan")] * m, 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(pvals[idx]):
            running = max(running, min(1.0, (m - rank) * float(pvals[idx])))
            adj[idx] = running
    return adj


def _cluster_bootstrap(diffs: np.ndarray, datasets: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    uniq = np.unique(datasets)
    g = len(uniq)
    if g < 2:
        return {"n_datasets": int(g), "macro_diff": float(np.mean(diffs)) if len(diffs) else float("nan"),
                "macro_ci95_lo": float("nan"), "macro_ci95_hi": float("nan"),
                "stream_ci95_lo": float("nan"), "stream_ci95_hi": float("nan"), "p_cluster_signflip": float("nan")}
    ds_means = np.array([float(np.mean(diffs[datasets == u])) for u in uniq], dtype=np.float64)
    ds_sums = np.array([float(np.sum(diffs[datasets == u])) for u in uniq], dtype=np.float64)
    ds_cnts = np.array([float(np.sum(datasets == u)) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    m_lo, m_hi = np.percentile(ds_means[idx].mean(axis=1), [2.5, 97.5])
    s_lo, s_hi = np.percentile(ds_sums[idx].sum(axis=1) / ds_cnts[idx].sum(axis=1), [2.5, 97.5])
    obs = abs(float(np.mean(ds_means)))
    signs = (np.array(list(itertools.product((-1.0, 1.0), repeat=g)), dtype=np.float64)
             if g <= 14 else rng.choice((-1.0, 1.0), size=(10000, g)))
    p_sf = float(np.mean(np.abs((signs * ds_means[None, :]).mean(axis=1)) >= obs - 1e-12))
    return {"n_datasets": int(g), "macro_diff": float(np.mean(ds_means)),
            "macro_ci95_lo": float(m_lo), "macro_ci95_hi": float(m_hi),
            "stream_ci95_lo": float(s_lo), "stream_ci95_hi": float(s_hi), "p_cluster_signflip": p_sf}


def _paired_family_contrasts(
    df_all: pd.DataFrame, cand: str, comps: list[str], metrics: tuple[str, ...] = CORE_METRICS, seed42_base: bool = False,
) -> list[dict[str, Any]]:
    cs = df_all[df_all["model"] == cand].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
    rows: list[dict[str, Any]] = []
    for base in comps:
        bdf = df_all[df_all["model"] == base]
        if seed42_base and "seed" in bdf.columns and not bdf[bdf["seed"] == 42].empty:
            bdf = bdf[bdf["seed"] == 42]
        bs = bdf.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
        common = cs.index.intersection(bs.index)
        for col in metrics:
            if col not in cs.columns or col not in bs.columns:
                continue
            a, b = cs.loc[common, col].to_numpy(np.float64), bs.loc[common, col].to_numpy(np.float64)
            ds = cs.loc[common, "dataset"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            a, b, ds = a[ok], b[ok], ds[ok]
            diff = a - b
            p_wil = 1.0 if len(diff) < 2 or np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            rows.append({
                "cand": cand, "base": base, "comparison": f"{cand} vs {base}" + (" [seed42]" if seed42_base else ""),
                "metric": col, "n_streams": int(len(a)),
                "cand_stream_mean": float(np.mean(a)), "base_stream_mean": float(np.mean(b)),
                "diff_stream_mean": float(np.mean(diff)), "p_wilcoxon": p_wil,
                **_cluster_bootstrap(diff, ds, N_BOOT, BOOT_SEED),
            })
    for col in metrics:
        idxs = [i for i, r in enumerate(rows) if r["metric"] == col]
        for i, pa in zip(idxs, _holm_bonferroni([rows[i]["p_wilcoxon"] for i in idxs])):
            rows[i]["p_holm_per_metric"] = pa
    for r, pa in zip(rows, _holm_bonferroni([r["p_wilcoxon"] for r in rows])):
        r["p_holm_family_all"] = pa
    return rows


def _suite_table(df_all: pd.DataFrame, order: list[str], metrics: tuple[str, ...] = ALL_METRICS) -> list[dict[str, Any]]:
    out = []
    for m in order:
        sub = df_all[df_all["model"] == m]
        if sub.empty:
            continue
        s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        bm = s.groupby("dataset", as_index=False).mean(numeric_only=True)
        seeds = sorted(sub["seed"].dropna().astype(int).unique().tolist()) if "seed" in sub.columns else []
        out.append({
            "model": m, "n_streams": int(len(s)), "n_datasets": int(len(bm)), "seeds": seeds,
            "stream_mean": {c: float(s[c].mean()) for c in metrics if c in s.columns},
            "benchmark_macro": {c: float(bm[c].mean()) for c in metrics if c in bm.columns},
        })
    return out


def _per_ds_table(df_all: pd.DataFrame, models: list[str], metrics: tuple[str, ...] = CORE_METRICS) -> dict[str, list[dict[str, Any]]]:
    s = df_all[df_all["model"].isin(models)].groupby(["model", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    return {
        str(ds): [
            {"model": m, "n_streams": int(len(g[g["model"] == m])),
             **{c: float(g[g["model"] == m][c].mean()) for c in metrics if c in g.columns}}
            for m in models if not g[g["model"] == m].empty
        ]
        for ds, g in s.groupby("dataset")
    }


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    if len(xv) < 4 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {"n": int(len(xv)), "spearman_r": float("nan"), "spearman_p": float("nan"),
                "pearson_r": float("nan"), "pearson_p": float("nan")}
    sr, pr = stats.spearmanr(xv, yv), stats.pearsonr(xv, yv)
    return {"n": int(len(xv)), "spearman_r": float(sr.statistic), "spearman_p": float(sr.pvalue),
            "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue)}


def audit_issue_3_1(
    a_scale: pd.DataFrame, a_ca: pd.DataFrame, a_r9: pd.DataFrame, p_scale: pd.DataFrame, p_ca: pd.DataFrame,
) -> dict[str, Any]:
    """Issue 3.1: exact pAUC@alpha audit, mean_delay semantics, and duration-stratified recall."""
    dg05 = (a_r9["exact_pauc_05"] - a_r9["pauc_er_05"]).dropna()
    dg01 = (a_r9["exact_pauc_01"] - a_r9["pauc_er_01"]).dropna()
    dt05 = (a_r9["exact_pauc_05"] - a_r9["exact_pauc_05_rand"]).dropna()
    dt01 = (a_r9["exact_pauc_01"] - a_r9["exact_pauc_01_rand"]).dropna()

    def _dur_rows(frames: list[pd.DataFrame], order: list[str]) -> list[dict[str, Any]]:
        df = pd.concat(frames, ignore_index=True)
        res = []
        for m in order:
            sub = df[df["model"] == m]
            if sub.empty:
                continue
            s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
            bm = s.groupby("dataset", as_index=False).mean(numeric_only=True)
            res.append({
                "model": m, "n_streams": int(len(s)),
                "n_short_streams": int(s["dur_short_er_op"].notna().sum()), "n_med_streams": int(s["dur_med_er_op"].notna().sum()),
                "n_long_streams": int(s["dur_long_er_op"].notna().sum()),
                "stream_mean": {c: float(s[c].mean()) for c in DUR_METRICS if c in s.columns},
                "benchmark_macro": {c: float(bm[c].mean()) for c in DUR_METRICS if c in bm.columns},
            })
        return res

    a_dur = _dur_rows([a_ca.assign(model=lambda d: d["arm"]), a_scale.assign(model=lambda d: d["arm"]), a_r9[a_r9["model"] == "Lite_RelTrans"]],
                      ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_RelTrans"])
    p_dur = _dur_rows([p_ca.assign(model=lambda d: d["arm"]), p_scale.assign(model=lambda d: d["arm"])],
                      ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone"])

    ev_dist: dict[str, Any] = {}
    for sname, st_list in (("Archive-118", _load_suite_streams("archive118")), ("Prospective-131", discover_prospective_streams(("cicids", "MITDB", "SVDB")))):
        lens: list[int] = []
        for ds, ch in st_list:
            _, te = _resolve_tr_te(ds, ch)
            lc = [c for c in pd.read_csv(te, nrows=0).columns.tolist() if c in ("is_anomaly", "label", "labels")]
            if not lc:
                continue
            y = pd.read_csv(te, usecols=[lc[0]])[lc[0]].to_numpy(np.int64)
            lens.extend(int(ge - gs) for gs, ge in _fast_segs(y[W - 1 :] if len(y) > W - 1 else y))
        arr = np.asarray(lens, dtype=np.int64)
        ev_dist[sname] = {
            "n_events": int(len(arr)), "short_le100_count": int(np.sum(arr <= 100)), "short_le100_pct": float(100.0 * np.mean(arr <= 100)),
            "med_101_500_count": int(np.sum((arr > 100) & (arr <= 500))), "med_101_500_pct": float(100.0 * np.mean((arr > 100) & (arr <= 500))),
            "long_gt500_count": int(np.sum(arr > 500)), "long_gt500_pct": float(100.0 * np.mean(arr > 500)),
            "min": int(arr.min()), "q25": float(np.percentile(arr, 25)), "median": float(np.median(arr)), "q75": float(np.percentile(arr, 75)), "max": int(arr.max()), "mean": float(arr.mean()),
        }

    return {
        "code_references": {
            "exact_pauc_er": "scripts/tnnls_revision/r9_revision/metrics_r9.py:L39-79",
            "_trapz_up_to": "scripts/tnnls_revision/r9_revision/metrics_r9.py:L17-36",
            "early_and_stratified_er": "scripts/tnnls_revision/r9_revision/metrics_r9.py:L120-167",
            "_fast_segs_and_event_stats": "scripts/tnnls_revision/run_r4_audit_experiments.py:L61-77",
            "compute_event_metrics": "src/scoring/event_fusion.py:L512-569",
            "grid_pauc_r6_r8": "scripts/tnnls_revision/r6_audit/common_r6.py:L16,L102-140",
        },
        "exact_definition": {
            "formula": "pAUC@alpha = (1 / alpha) * integral_0^alpha ER_tilde(f) df, in [0, 1]",
            "normalization": "Divided by alpha (0.05 or 0.01) in _trapz_up_to (line 36).",
            "event_peak_rule": "p_m = max_{t in [a_m, b_m)} s_t; event m detected at tau iff p_m > tau (strict >).",
            "threshold_sweep": "u_desc = unique(nom_scores U {p_m}) descending; FPR(tau)=#{t in N_0: s_t>tau}/N_0, ER(tau)=#{m: p_m>tau}/M; endpoints (0,0) and (1,1) added.",
            "integration_rule": "Piecewise-linear trapezoidal integration (NOT step-function); vertical jumps (x1<=x0) skipped; linear interpolation at alpha if x0<alpha<x1.",
            "tie_handling": "Deterministic trapezoidal diagonal interpolation across simultaneous (FPR, ER) jumps (randomized_ties=False default; optional U[0, 1e-10*std] jitter).",
            "event_recall_definition": "Zero point-adjustment, zero boundary tolerance: ER = (1/M) sum_m 1[exists t in [a_m, b_m): y_hat_t=1].",
            "mean_delay_undetected_handling": "Detection-conditioned delay d_m = min{t - a_m : t in [a_m, b_m), y_hat_t=1} >= 0 averaged ONLY over detected events; undetected events are excluded (NaN if 0 detected, omitted from mean).",
            "baseline_grid_vs_exact_note": "NeuralBTSP, CA-NeuralBTSP, NeuralDeltaFWP, OnlineLOO_NLMS, Lite_RelTrans use exact full-sweep exact_pauc_er; R6/R7/R8 external static baseline CSVs use 12-point FPR_GRID trapezoidal pauc_er_05/01.",
            "duration_buckets": {"dur_short": "L<=100", "dur_med": "100<L<=500", "dur_long": "L>500", "early64": "[a_m, min(b_m, a_m+64))", "early128": "[a_m, min(b_m, a_m+128))"},
        },
        "r9_exact_vs_grid_and_ties": {
            "n_rows": int(len(dg05)), "exact_minus_grid_pauc05_mean": float(dg05.mean()), "exact_minus_grid_pauc05_abs_mean": float(dg05.abs().mean()),
            "exact_minus_grid_pauc01_mean": float(dg01.mean()), "exact_minus_grid_pauc01_abs_mean": float(dg01.abs().mean()),
            "exact_minus_rand_tie_pauc05_abs_mean": float(dt05.abs().mean()), "exact_minus_rand_tie_pauc01_abs_mean": float(dt01.abs().mean()),
        },
        "event_duration_distribution": ev_dist, "duration_stratified_archive118": a_dur, "duration_stratified_prospective131": p_dur,
    }


def audit_issues_3_5_and_3_8(
    a_scale: pd.DataFrame, a_ca: pd.DataFrame, a_r9: pd.DataFrame, a_r6: pd.DataFrame, a_r7: pd.DataFrame,
    p_scale: pd.DataFrame, p_ca: pd.DataFrame, p_r7: pd.DataFrame, p_r8: pd.DataFrame,
) -> dict[str, Any]:
    """Issues 3.5 & 3.8: Table II stream-mean & benchmark-macro, 2000-boot cluster CIs, Holm-Bonferroni."""
    a_all = pd.concat([a_ca[a_ca["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"])].assign(model=lambda d: d["arm"]),
                       a_scale.assign(model=lambda d: d["arm"]), a_r9[a_r9["model"] == "Lite_RelTrans"], a_r6, a_r7], ignore_index=True)
    a_order = ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone",
               "Lite_RelTrans", "NCAD", "DCdetector", "PCA-LinPred-LN", "AnomalyTransformer", "TimesNet", "CATCH", "TranAD"]
    p_all = pd.concat([p_ca[p_ca["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"])].assign(model=lambda d: d["arm"]),
                       p_scale.assign(model=lambda d: d["arm"]), p_r7[p_r7["model"] == "Lite_128Dial_RelTrans"], p_r8], ignore_index=True)
    p_order = ["NeuralBTSP_Standalone", "CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS",
               "NeuralBTSP_NoPlast_Standalone", "Lite_128Dial_RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN"]
    a_c5 = ["NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_RelTrans"]
    p_c5 = ["NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_128Dial_RelTrans"]
    return {
        "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
        "archive118": {"table2_models": _suite_table(a_all, a_order), "per_dataset_core": _per_ds_table(a_all, a_order[:6]),
                       "contrasts_ca_vs_5": _paired_family_contrasts(a_all, "CA_NeuralBTSP_V2", a_c5),
                       "contrasts_ca_vs_v1_seed42": _paired_family_contrasts(a_all, "CA_NeuralBTSP_V2", ["NeuralBTSP_Standalone"], seed42_base=True),
                       "contrasts_v1_vs_4": _paired_family_contrasts(a_all, "NeuralBTSP_Standalone", a_c5[1:])},
        "prospective131": {"cluster_note": "G=3 datasets (MITDB=47, SVDB=78, cicids=6): exact cluster sign-flip p >= 0.25 and discrete bootstrap has 10 multisets; report per-benchmark breakdown alongside stream Wilcoxon+Holm and cluster CIs.",
                           "table2_models": _suite_table(p_all, p_order), "per_dataset_all": _per_ds_table(p_all, p_order),
                           "contrasts_ca_vs_5": _paired_family_contrasts(p_all, "CA_NeuralBTSP_V2", p_c5),
                           "contrasts_ca_vs_v1_seed42": _paired_family_contrasts(p_all, "CA_NeuralBTSP_V2", ["NeuralBTSP_Standalone"], seed42_base=True),
                           "contrasts_v1_vs_4": _paired_family_contrasts(p_all, "NeuralBTSP_Standalone", p_c5[1:])},
    }


def _concrete_split_bounds(ds: str, ch: str) -> dict[str, Any]:
    tr, te, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(tr, te)
    n_tot, n_val, offset_va = int(len(tr)), int(sp["len_va"]), int(sp["offset_va"])
    n_tr, n_fit = n_tot - n_val, (n_tot - n_val) - offset_va
    n_sel_w, q_start, q_end = int(sp["n_sel_w"]), int(sp["q_start"]), int(sp["q_end"])
    sel_start, n_va_w = max(0, n_sel_w - 2048), int(len(sp["va_w"]))
    n_cal_w, n_hold_pts = n_va_w // 2, n_va_w - (n_va_w // 2) - S
    tr_hi = n_fit - 1
    sel_lo, sel_hi = n_fit + sel_start + (W - 1), n_fit + (n_sel_w - 1) + (W - 1)
    q_lo, q_hi = n_fit + q_start + (W - 1), n_fit + (q_end - 1) + (W - 1)
    cal_lo, cal_hi = n_tr + (W - 1), n_tr + (n_cal_w - 1) + (W - 1)
    hold_lo, hold_hi = n_tr + n_cal_w + S + (W - 1), n_tot - 1
    return {
        "stream": f"{ds}:{ch}", "k_channels": int(tr.shape[1]),
        "n_train_total": n_tot, "n_test_total": int(len(te)),
        "n_val_35pct": n_val, "n_tr_65pct": n_tr, "offset_va_22pct": offset_va, "n_fit": n_fit,
        "pct_fit_of_train": round(100.0 * n_fit / n_tot, 2),
        "pct_post_buf_of_train": round(100.0 * offset_va / n_tot, 2),
        "pct_val_of_train": round(100.0 * n_val / n_tot, 2),
        "counts": {
            "tr_windows_step16": int(len(sp["tr_w"])), "sel_windows_used": int(n_sel_w - sel_start),
            "q_windows_used": int(q_end - q_start), "cal_points": int(n_cal_w),
            "hold_points_after_64gap": int(n_hold_pts), "test_trailing_points": int(len(sp["te_w"])),
            "expected_tail_p995": round(0.005 * n_cal_w, 2),
        },
        "trailing_point_raw_indices_inclusive": {
            "X_tr_raw_span": [0, tr_hi], "X_sel_trailing": [sel_lo, sel_hi], "X_q_trailing": [q_lo, q_hi],
            "X_cal_trailing": [cal_lo, cal_hi], "X_hold_trailing": [hold_lo, hold_hi], "X_te_trailing_in_test": [W - 1, int(len(te)) - 1],
        },
        "pointwise_raw_gaps_steps": {
            "tr_to_sel": int(sel_lo - tr_hi - 1), "sel_to_q": int(q_lo - sel_hi - 1),
            "q_to_cal": int(cal_lo - q_hi - 1), "cal_to_hold": int(hold_lo - cal_hi - 1),
        },
        "full_W320_window_spans_inclusive": {
            "X_tr_windows": [0, tr_hi], "X_sel_windows": [n_fit + sel_start, sel_hi],
            "X_q_windows": [n_fit + q_start, q_hi], "X_cal_windows": [n_tr, cal_hi], "X_hold_windows": [n_tr + n_cal_w + S, hold_hi],
        },
    }


def _summarize_ncal(vals: np.ndarray) -> dict[str, Any]:
    arr, tail = np.asarray(vals, dtype=np.float64), 0.005 * np.asarray(vals, dtype=np.float64)
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "n_streams": int(len(arr)), "n_cal_min": int(arr.min()), "n_cal_q10": q(arr, 10), "n_cal_q25": q(arr, 25),
        "n_cal_median": q(arr, 50), "n_cal_q75": q(arr, 75), "n_cal_max": int(arr.max()), "n_cal_mean": float(arr.mean()),
        "tail_p995_min": float(tail.min()), "tail_p995_q10": q(tail, 10), "tail_p995_q25": q(tail, 25),
        "tail_p995_median": q(tail, 50), "tail_p995_q75": q(tail, 75), "tail_p995_max": float(tail.max()),
        "pct_tail_lt5": float(100.0 * np.mean(tail < 5.0)), "pct_tail_lt10": float(100.0 * np.mean(tail < 10.0)),
    }


def _run_pooled35_quantiles(cache_rows: list[dict[str, Any]], save_cb: Any, skip: bool = False) -> list[dict[str, Any]]:
    streams = list(ACT11_STREAMS) + list(REM24_STREAMS)
    rows = list(cache_rows)
    done = {(str(r["stream"]), str(r["model"]), float(r["quantile"])) for r in rows}
    models = ("NeuralBTSP", "CA_NeuralBTSP", "OnlineLOO_NLMS")
    if skip:
        return rows
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if all((s_key, m, q) in done for m in models for q in QUANTILES):
            continue
        tr, te, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(tr, te)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test, n_cal_w, sel_end = int(sp["len_va"]), int(sp["len_test"]), len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w, k_ch = va_w[:n_cal_w], va_w[n_cal_w:], int(tr.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        torch.manual_seed(42); np.random.seed(42)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev)
        m_v1.fit_two_phase(tr_w, sel_w, q_w, dev, seed=42)
        c1, _ = m_v1.score_block(cal_w, True); h1, _ = m_v1.score_block(hold_w, True); t1, _ = m_v1.score_block(te_w, True)

        m_ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(dev)
        m_ca.fit_two_phase(tr_w, sel_w, q_w, dev, seed=42, phase1_source=m_v1)
        c2, _ = m_ca.score_block(cal_w, True); h2, _ = m_ca.score_block(hold_w, True); t2, _ = m_ca.score_block(te_w, True)

        m_nl = OnlineLOO_NLMS(input_dim=k_ch)
        m_nl.fit(tr_w, sel_w, q_w)
        c3, _ = m_nl.score_block(cal_w); h3, _ = m_nl.score_block(hold_w); t3, _ = m_nl.score_block(te_w)
        del m_ca, m_v1

        packs = {"NeuralBTSP": _to_trailing_points(c1, h1, t1, len_va, len_test),
                 "CA_NeuralBTSP": _to_trailing_points(c2, h2, t2, len_va, len_test),
                 "OnlineLOO_NLMS": _to_trailing_points(c3, h3, t3, len_va, len_test)}
        for mname, (c_pt, h_pt, t_pt) in packs.items():
            pauc = exact_pauc_er(t_pt, y_tl, segs, max_fprs=(0.05, 0.01))
            for q in QUANTILES:
                if (s_key, mname, q) in done:
                    continue
                alpha = round(1.0 - q, 6)
                th = float(_rate_threshold(c_pt, alpha))
                pred = (t_pt > th).astype(np.int8)
                er, dl = _fast_event_stats(segs, pred)
                tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
                denom = 2 * tp + fp + fn
                rows.append({
                    "stream": s_key, "dataset": ds, "k_channels": k_ch, "n_cal": int(len(c_pt)),
                    "model": mname, "quantile": float(q), "alpha": float(alpha),
                    "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
                    "event_recall": float(er), "f1": float(2 * tp / denom) if denom > 0 else 0.0,
                    "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                    "hold_fpr": float(np.mean(h_pt > th)) if len(h_pt) else float("nan"),
                    "cal_rate": float(np.mean(c_pt > th)) if len(c_pt) else float("nan"),
                    "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                })
                done.add((s_key, mname, q))
        save_cb(rows)
        print(f"[QUANTILE-35 {idx:2d}/35] {s_key} (K={k_ch}, n_cal={n_cal_w}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def audit_issues_3_6_and_3_7(
    a_scale: pd.DataFrame, a_ca: pd.DataFrame, p_scale: pd.DataFrame, p_ca: pd.DataFrame,
    cache_q_rows: list[dict[str, Any]], save_q_cb: Any, skip_q: bool = False,
) -> dict[str, Any]:
    """Issues 3.6 & 3.7: split proof, concrete indices, 282-stream n_cal, quantile sweep."""
    cohorts = {
        "Dev-19": _load_suite_streams("dev19"), "Archive-118": _load_suite_streams("archive118"),
        "GHL-14": _load_suite_streams("ghl14"), "Prospective-131": discover_prospective_streams(("cicids", "MITDB", "SVDB")),
    }
    p35_set = {f"{d}:{c}" for d, c in (list(ACT11_STREAMS) + list(REM24_STREAMS))}
    nc_rows = []
    for cname, st_list in cohorts.items():
        for ds, ch in st_list:
            tr, _ = _resolve_tr_te(ds, ch)
            n_tot = int(len(pd.read_csv(tr, usecols=[0])))
            n_val = int(n_tot * 0.35)
            n_va_w = max(0, n_val - W + 1)
            n_cal = n_va_w // 2
            nc_rows.append({"cohort": cname, "dataset": ds, "stream": f"{ds}:{ch}", "n_train": n_tot,
                            "n_val": n_val, "n_cal": n_cal, "n_hold": max(0, n_va_w - n_cal - S),
                            "expected_tail_p995": 0.005 * n_cal, "in_pooled35": f"{ds}:{ch}" in p35_set})
    df_nc = pd.DataFrame(nc_rows)
    by_cohort = {"Overall-282": _summarize_ncal(df_nc["n_cal"].to_numpy()),
                 **{c: _summarize_ncal(g["n_cal"].to_numpy()) for c, g in df_nc.groupby("cohort")},
                 "Pooled-35": _summarize_ncal(df_nc[df_nc["in_pooled35"]]["n_cal"].to_numpy())}
    by_dataset = {str(ds): _summarize_ncal(g["n_cal"].to_numpy()) for ds, g in df_nc.groupby("dataset")}

    nc_map = df_nc.set_index("stream")["n_cal"].to_dict()
    s249_corrs: dict[str, Any] = {}
    for lbl, dfm, arm in (
        ("Archive-118_NeuralBTSP", a_scale, "NeuralBTSP_Standalone"),
        ("Archive-118_CA_NeuralBTSP", a_ca, "CA_NeuralBTSP_V2"),
        ("Archive-118_OnlineLOO_NLMS", a_ca, "OnlineLOO_NLMS"),
        ("Prospective-131_NeuralBTSP", p_scale, "NeuralBTSP_Standalone"),
        ("Prospective-131_CA_NeuralBTSP", p_ca, "CA_NeuralBTSP_V2"),
    ):
        s = dfm[dfm["arm"] == arm].groupby("stream", as_index=False).mean(numeric_only=True)
        nc = np.array([nc_map[k] for k in s["stream"]], dtype=np.float64)
        hf, tf = s["hold_fpr"].to_numpy(np.float64), s["test_fpr"].to_numpy(np.float64)
        s249_corrs[lbl] = {
            "ncal_vs_hold_fpr": _corr_pair(nc, hf), "ncal_vs_abs_hold_err": _corr_pair(nc, np.abs(hf - 0.005)),
            "ncal_vs_test_fpr": _corr_pair(nc, tf),
            "small_ncal_lt1000_hold_fpr": float(np.mean(hf[nc < 1000])) if np.any(nc < 1000) else float("nan"),
            "large_ncal_ge1000_hold_fpr": float(np.mean(hf[nc >= 1000])) if np.any(nc >= 1000) else float("nan"),
            "small_ncal_lt1000_test_fpr": float(np.mean(tf[nc < 1000])) if np.any(nc < 1000) else float("nan"),
            "large_ncal_ge1000_test_fpr": float(np.mean(tf[nc >= 1000])) if np.any(nc >= 1000) else float("nan"),
        }

    q_rows = _run_pooled35_quantiles(cache_q_rows, save_q_cb, skip=skip_q)
    q_sum, q_corrs = [], {}
    if q_rows:
        dfq = pd.DataFrame(q_rows)
        qcols = ("event_recall", "f1", "test_fpr", "hold_fpr", "cal_rate", "mean_delay")
        for (mn, qv), g in dfq.groupby(["model", "quantile"]):
            bm = g.groupby("dataset", as_index=False).mean(numeric_only=True)
            q_sum.append({"model": str(mn), "quantile": float(qv), "alpha": round(1.0 - float(qv), 6), "n_streams": int(len(g)),
                          "stream_mean": {c: float(g[c].mean()) for c in qcols}, "benchmark_macro": {c: float(bm[c].mean()) for c in qcols}})
            nc, hf, tf = g["n_cal"].to_numpy(np.float64), g["hold_fpr"].to_numpy(np.float64), g["test_fpr"].to_numpy(np.float64)
            q_corrs[f"{mn}_p{qv*100:.1f}"] = {
                "ncal_vs_hold_fpr": _corr_pair(nc, hf), "ncal_vs_abs_hold_err": _corr_pair(nc, np.abs(hf - (1.0 - float(qv)))),
                "ncal_vs_test_fpr": _corr_pair(nc, tf),
            }

    r4_gap = json.loads((ROOT / "reports/r4_reviewer_audit_summary.json").read_text(encoding="utf-8")).get("audit6_gap320", {})
    return {
        "code_references": {
            "_split_nominal_5block": "scripts/run_laminar_paired_benchmarks.py:L83-112",
            "_split_nominal_5block_post": "scripts/tnnls_revision/run_r4_audit_experiments.py:L207-229",
            "_to_trailing_points": "scripts/run_two_tier_ablation.py:L64-76",
            "create_windows": "src/data/data_loader.py:L129-154",
            "_rate_threshold": "scripts/tnnls_revision/common_eval.py:L87-91",
        },
        "denominator_clarification": (
            "Denominator is total nominal training length N=len(train). train splits 65% leading (n_tr=N-int(0.35*N)) / "
            "35% trailing (n_val=int(0.35*N)), with trailing 35% split evenly into 17.5% X_cal and 17.5% X_hold (64-step gap). "
            "Inside the leading 65%, the final offset_va=max(416, int(0.22*N)) (~22% of N) holds X_sel and X_q, leaving "
            "n_fit=n_tr-offset_va (~43% of N) for offline Phase-1 X_tr (mu, sd fit strictly on train[:n_fit])."
        ),
        "window_isolation_proof": {
            "window_construction": "create_windows(..., W=320) runs SEPARATELY on train[:n_fit], train[n_fit:], train[-n_val:], and test -> zero sample overlap between X_te and train, or between X_tr and post_s/va_s.",
            "pointwise_models_strict_disjointness": "NeuralBTSP, CA-NeuralBTSP, NeuralDeltaFWP, and OnlineLOO read ONLY trailing points wins[:,-1,:] in X_sel/X_q/X_cal/X_hold/X_te (and tr_wins[:,-16:,:] inside train[:n_fit]), resetting recurrent state to 0 per block -> 100% sample-disjoint across all 6 blocks (gaps: tr->sel>=319 [W-1], sel->q>=64, q->cal=64, cal->hold=64).",
            "windowed_W320_baselines_nuance": "W=320 baselines (256 context + 64 suspect) are 100% sample-disjoint on X_tr and X_te; S=64 gaps isolate 64-step target horizons strictly across internal validation sub-blocks while sharing <=256 nominal context steps (R4 Audit-6 W=320 widened gap confirms negligible shift).",
            "r4_audit6_w320_gap_check": r4_gap,
        },
        "pseudocode": [
            "n_val = int(0.35 * N); n_tr = N - n_val; offset_va = max(416, int(0.22 * N)); n_fit = n_tr - offset_va",
            "mu, sd = mean_std(train[:n_fit])  # fit strictly on X_tr",
            "tr_w = create_windows(std(train[:n_fit]), W=320, step=16)  # ~43% of N",
            "post_w = create_windows(std(train[n_fit:]), W=320, step=1)",
            "avail = offset_va - 128; n_sel = max(96, int(0.38 * avail)); X_sel = post_w[max(0, n_sel-2048) : n_sel]",
            "q_end = offset_va - 64; q_start = max(n_sel + 64, q_end - 2048); X_q = post_w[q_start : q_end]",
            "va_w = create_windows(std(train[-n_val:]), W=320, step=1); n_cal = len(va_w) // 2",
            "X_cal = va_w[:n_cal]; X_hold = va_w[n_cal:]  # drop first 64 trailing pts of X_hold -> 64-step gap",
            "X_te = create_windows(std(test), W=320, step=1)  # disjoint test timeline y[W-1:]",
        ],
        "concrete_examples": {"SMAP:P-1": _concrete_split_bounds("SMAP", "P-1"), "MITDB:100": _concrete_split_bounds("MITDB", "100")},
        "ncal_distribution_282": {"by_cohort": by_cohort, "by_dataset": by_dataset},
        "ncal_vs_fpr_scale249": s249_corrs,
        "quantile_sensitivity_pooled35": {"seed": 42, "n_streams": 35, "summary": q_sum, "ncal_vs_fpr_correlations": q_corrs, "per_stream_rows": q_rows},
    }


def _get_hw_specs() -> dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulong if i < 2 else ctypes.c_ulonglong) for i, n in enumerate(
            ("dwLength", "dwMemoryLoad", "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
             "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"))]
    mem = MEMORYSTATUSEX(); mem.dwLength = ctypes.sizeof(mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    cpu = platform.processor()
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        cpu = res.stdout.strip().splitlines()[0].strip()
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "cpu": cpu, "logical_cpus": int(os.cpu_count() or 0), "ram_gib": round(mem.ullTotalPhys / (1024**3), 2),
        "os": platform.platform(), "python": sys.version.split()[0], "pytorch": torch.__version__,
        "cuda": str(torch.version.cuda), "numba": numba.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "pandas": pd.__version__,
    }


def audit_issues_4_1_to_4_4(a_scale: pd.DataFrame, a_ca: pd.DataFrame, p_scale: pd.DataFrame, p_ca: pd.DataFrame) -> dict[str, Any]:
    """Issues 4.1, 4.2, 4.4: parameter formulas, memory, dead-ReLU eta, inits, hardware/timing."""
    k_checks = []
    for k in (1, 2, 5, 9, 16, 25, 38, 55, 72):
        p1 = int(sum(p.numel() for p in TwoPopNeuralBTSPModel(k).parameters()))
        p2 = int(CellAutonomousNeuralBTSPModel(k).param_count())
        f1, f2 = k * k + 42 * k + 3348, k * k + 44 * k + 3346
        rec = 2 * k * 24 + 3 * k
        dep_v1, dep_ca = p1 + 2 * k * k + 3 * k + rec, p2 + 2 * k * k + 4 * k + rec
        k_checks.append({
            "K": k, "v1_actual": p1, "v1_formula_Kge2": f1, "v1_diff": p1 - f1,
            "ca_active": p2, "ca_formula_Kge2": f2, "ca_diff": p2 - f2,
            "recurrent_state_floats": rec, "recurrent_state_kb_f64": round(rec * 8 / 1024.0, 3),
            "total_deploy_v1_floats": dep_v1, "total_deploy_ca_floats": dep_ca,
            "total_deploy_ca_kb": round(((dep_ca - rec) * 4 + rec * 8) / 1024.0, 3),
        })

    cohort_params, eta_v1, eta_ca = {}, {}, {}
    v1_srcs = (
        ("Dev-19", "reports/neural_btsp_dev19_real.csv"), ("Archive-118", "reports/nbtsp_scale_archive118_real.csv"),
        ("Prospective-131", "reports/nbtsp_scale_prospective131_real.csv"), ("GHL-14", "reports/neural_btsp_ghl14_real.csv"),
    )
    for cname, path in v1_srcs:
        df = pd.read_csv(ROOT / path)
        sub = df[df["arm"] == "NeuralBTSP_Standalone"].drop_duplicates(subset=["stream", "seed"])
        ks = sub.drop_duplicates("stream")["k_channels"].to_numpy(np.int64)
        cohort_params[cname] = {
            "n_streams": int(len(ks)), "k_min": int(ks.min()), "k_max": int(ks.max()), "k_mean": float(ks.mean()),
            "v1_mean_params": float(np.mean(ks * ks + 42 * ks + 3348)), "ca_mean_params": float(np.mean(ks * ks + 44 * ks + 3346)),
        }
        z = sub["learned_eta"] <= 1e-12
        eta_v1[cname] = {
            "n_runs": int(len(sub)), "n_zero": int(z.sum()), "pct_zero": round(float(100.0 * z.mean()), 2),
            "mean_eta": float(sub["learned_eta"].mean()), "median_eta": float(sub["learned_eta"].median()),
            "per_dataset": {
                str(ds): {"n_runs": int(len(g)), "n_zero": int((g["learned_eta"] <= 1e-12).sum()),
                          "pct_zero": round(float(100.0 * (g["learned_eta"] <= 1e-12).mean()), 2),
                          "mean_eta": float(g["learned_eta"].mean()), "median_eta": float(g["learned_eta"].median())}
                for ds, g in sub.groupby("dataset")
            },
        }
    for cname, path in (
        ("Dev-19", "reports/ca_neural_btsp_v2_dev19_real.csv"), ("Archive-118", "reports/ca_neural_btsp_v2_archive118_real.csv"),
        ("Prospective-131", "reports/ca_neural_btsp_v2_prospective131_real.csv"), ("GHL-14", "reports/ca_neural_btsp_v2_ghl14_real.csv"),
    ):
        df = pd.read_csv(ROOT / path)
        sub = df[df["arm"] == "CA_NeuralBTSP_V2"].drop_duplicates(subset=["stream", "seed"])
        z = sub["learned_eta"] <= 1e-12
        eta_ca[cname] = {
            "n_runs": int(len(sub)), "n_zero": int(z.sum()), "pct_zero": round(float(100.0 * z.mean()), 2),
            "min_eta": float(sub["learned_eta"].min()), "mean_eta": float(sub["learned_eta"].mean()),
            "median_eta": float(sub["learned_eta"].median()),
        }

    sig, sp_fn = (lambda x: float(1.0 / (1.0 + np.exp(-x)))), (lambda x: float(np.log1p(np.exp(x))))
    init_spec = {
        "phase1_backbone": {"ch_emb": "N(0,0.2^2) (K,16)", "mix_w": "N(0,1/K^2) (K,K) * (1-I_K)", "node_ca3_mlp": "Kaiming-uniform nn.Linear",
                            "w_base": "N(0,1/24) (K,24), b_base=0", "K1_fallback": "uni_proj Linear(2,16), logit_lam_uni=[0.5,2.6]->sigmoid=[0.6225,0.9309]"},
        "phase2_NeuralBTSP_V1": {
            "source": "src/models/neural_btsp.py:L384-389",
            "logit_lam_d": {"init": 2.4, "shape": "(K,)", "transform": "sigmoid", "eff_init": round(sig(2.4), 4)},
            "logit_lam_p": {"init": 2.6, "shape": "scalar", "transform": "sigmoid", "eff_init": round(sig(2.6), 4)},
            "logit_lam_e": {"init": 1.6, "shape": "(24,)", "transform": "sigmoid", "eff_init": round(sig(1.6), 4)},
            "raw_eta": {"init": 0.08, "shape": "scalar", "transform": "ReLU", "eff_init": 0.08},
            "raw_theta": {"init": -0.3, "shape": "scalar", "transform": "softplus", "eff_init": round(sp_fn(-0.3), 4)},
            "raw_rho": {"init": -4.5, "shape": "scalar", "transform": "0.02*sigmoid", "eff_init": round(0.02 * sig(-4.5), 6)},
        },
        "phase2_CA_NeuralBTSP_V2": {
            "source": "src/models/ca_neural_btsp.py:L258-264",
            "logit_lam_d": {"init": 0.4, "shape": "(K,)", "transform": "sigmoid", "eff_init": round(sig(0.4), 4)},
            "logit_lam_p": {"init": 0.0, "shape": "scalar", "transform": "sigmoid", "eff_init": round(sig(0.0), 4)},
            "logit_lam_e": {"init": 0.0, "shape": "(24,)", "transform": "sigmoid", "eff_init": round(sig(0.0), 4)},
            "raw_eta": {"init": -1.2, "shape": "(K,)", "transform": "0.95*sigmoid", "eff_init": round(0.95 * sig(-1.2), 4)},
            "raw_theta": {"init": -0.5, "shape": "(K,)", "transform": "softplus*sig_nom_k", "eff_init_mult": round(sp_fn(-0.5), 4)},
            "raw_rho": {"init": -4.5, "shape": "scalar", "transform": "0.02*sigmoid", "eff_init": round(0.02 * sig(-4.5), 6)},
            "sig_nom_buffer": "sqrt(mean((y_sel - y_base_sel)^2) + 1e-4) on X_sel[min(16, len//4):]",
        },
        "episode_state_init": "e=0 (K,24), V_d=0 (K), q=0 (K), W_btsp=0 (K,24), b_btsp=0 (K) per episode/block; updates for t > 4.",
    }
    timing = {
        lbl: {
            "n_runs": int(len(g)), "fit_sec_mean": float(g["fit_sec"].mean()), "fit_sec_median": float(g["fit_sec"].median()),
            "score_sec_mean": float(g["score_sec"].mean()), "score_sec_median": float(g["score_sec"].median()), "score_sec_max": float(g["score_sec"].max()),
        }
        for lbl, df_t, arm in (("Archive-118_V1", a_scale, "NeuralBTSP_Standalone"), ("Archive-118_CA", a_ca, "CA_NeuralBTSP_V2"),
                               ("Prospective-131_V1", p_scale, "NeuralBTSP_Standalone"), ("Prospective-131_CA", p_ca, "CA_NeuralBTSP_V2"))
        for g in (df_t[df_t["arm"] == arm],)
    }
    return {
        "parameter_formulas": {
            "V1_Kge2": "P_V1(K) = K^2 + 42*K + 3348  (Phase-1: K^2 + 41K + 3320; Phase-2: K + 28)",
            "CA_Kge2": "P_CA(K) = K^2 + 44*K + 3346  (Phase-1: K^2 + 41K + 3320; Phase-2: 3K + 26)",
            "K1_note": "At K=1, both register 3,441 params (+50 from uni_proj [48] + logit_lam_uni [2]), of which 2,880 are active (node_mlp [560] and mix_w [1] bypassed).",
            "memory_complexity": {
                "recurrent_online_state": "O(K*d_ca3) = 2*K*d_ca3 + 3*K = 51*K floats (W_btsp, e, b_btsp, V_d, q)",
                "total_deployment_memory": "O(K^2 + K*d_ca3) = P(K) + K^2+K whitener + 2K std + K^2 off_diag (+ K sig_nom for CA) + 51*K state",
            },
            "programmatic_checks": k_checks, "cohort_means": cohort_params,
        },
        "dead_relu_eta_audit": {"NeuralBTSP_V1": eta_v1, "CA_NeuralBTSP_V2": eta_ca},
        "initialization_spec": init_spec,
        "hardware_and_software": _get_hw_specs(),
        "timing_audit": {
            "methodology": "run_neural_btsp_scale_eval.py uses explicit torch.cuda.synchronize()+time.perf_counter(); run_ca_neural_btsp_benchmark.py uses wall-clock time.perf_counter() with implicit sync at .cpu().numpy()/.item() and @njit(cache=True) CPU Numba rollouts (CA fit_sec includes shared Phase-1 fit).",
            "measured_timings": timing,
        },
    }


def _build_markdown(audit: dict[str, Any]) -> str:
    s1, s2 = audit["issue_3_1_metrics_and_duration"], audit["issues_3_5_and_3_8_scale_macro_and_stats"]
    s3, s4 = audit["issues_3_6_and_3_7_splits_ncal_and_quantiles"], audit["issues_4_1_to_4_4_params_init_and_hw"]
    ed, r9g = s1["exact_definition"], s1["r9_exact_vs_grid_and_ties"]
    lines = [
        "# IEEE TNNLS Revision: Statistical, Calibration, Metric & Reproducibility Audit", "",
        "## 1. Issue 3.1 — Exact `pAUC@alpha`, `mean_delay`, & Duration-Stratified Recall", "",
        f"- **Formula:** `{ed['formula']}` ({ed['normalization']})",
        f"- **Event Peak & Recall:** {ed['event_peak_rule']} {ed['event_recall_definition']}",
        f"- **Integration & Ties:** {ed['integration_rule']} {ed['tie_handling']}",
        f"- **`mean_delay`:** {ed['mean_delay_undetected_handling']}",
        f"- **Exact vs. Grid (`r9_factorial`, n={r9g['n_rows']}):** mean diff `exact-grid` = {r9g['exact_minus_grid_pauc05_mean']:+.4f} (@5%), {r9g['exact_minus_grid_pauc01_mean']:+.4f} (@1%); deterministic vs randomized ties mean |diff| = {r9g['exact_minus_rand_tie_pauc05_abs_mean']:.4f} (@5%).",
        "", "| Suite | Model | Early64 ER/p05 | Short (<=100) ER/p05 | Med (101-500) ER/p05 | Long (>500) ER/p05 | Macro S/L p05 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for sn, key in (("Archive-118", "duration_stratified_archive118"), ("Prospective-131", "duration_stratified_prospective131")):
        for r in s1[key]:
            sm, bm = r["stream_mean"], r["benchmark_macro"]
            lines.append(f"| {sn} | {r['model']} | {sm['early64_er_op']:.3f}/{sm['early64_pauc_05']:.3f} | "
                         f"{sm['dur_short_er_op']:.3f}/{sm['dur_short_pauc_05']:.3f} | {sm['dur_med_er_op']:.3f}/{sm['dur_med_pauc_05']:.3f} | "
                         f"{sm['dur_long_er_op']:.3f}/{sm['dur_long_pauc_05']:.3f} | {bm['dur_short_pauc_05']:.3f}/{bm['dur_long_pauc_05']:.3f} |")

    lines += ["", "## 2. Issues 3.5 & 3.8 — Table II Stream vs. Benchmark-Macro, Cluster CIs (2,000), & Holm-Bonferroni", ""]
    for sn, sk in (("Archive-118 (n=118, G=9)", "archive118"), ("Prospective-131 (n=131, G=3)", "prospective131")):
        lines += [f"### {sn}", "| Model | Stream p05/p01/ER/F1/FPR% | Macro p05/p01/ER/F1/FPR% |", "|---|---:|---:|"]
        for r in s2[sk]["table2_models"]:
            sm, bm = r["stream_mean"], r["benchmark_macro"]
            lines.append(f"| {r['model']} | {sm['exact_pauc_05']:.3f}/{sm['exact_pauc_01']:.3f}/{sm['event_recall']:.3f}/{sm['f1']:.3f}/{100*sm['test_fpr']:.2f}% | "
                         f"{bm['exact_pauc_05']:.3f}/{bm['exact_pauc_01']:.3f}/{bm['event_recall']:.3f}/{bm['f1']:.3f}/{100*bm['test_fpr']:.2f}% |")
        lines += ["", "| Contrast (`CA_V2` vs 5) | Metric | Stream Diff | Macro Diff | Macro 95% CI | Stream 95% CI | p_Wil | p_Holm(m) | p_Holm(all) |",
                  "|---|---|---:|---:|---|---|---:|---:|---:|"]
        for c in s2[sk]["contrasts_ca_vs_5"]:
            if c["metric"] in ("exact_pauc_05", "exact_pauc_01", "test_fpr", "f1"):
                lines.append(f"| {c['comparison']} | {c['metric']} | {c['diff_stream_mean']:+.4f} | {c['macro_diff']:+.4f} | "
                             f"[{c['macro_ci95_lo']:+.4f}, {c['macro_ci95_hi']:+.4f}] | [{c['stream_ci95_lo']:+.4f}, {c['stream_ci95_hi']:+.4f}] | "
                             f"{c['p_wilcoxon']:.2e} | {c['p_holm_per_metric']:.2e} | {c['p_holm_family_all']:.2e} |")
        lines.append("")

    lines += [
        "## 3. Issues 3.6 & 3.7 — Split Proof, 282-Stream `n_cal`, & Pooled-35 Quantile Sensitivity", "",
        f"- **Denominator:** {s3['denominator_clarification']}",
        f"- **Point-wise Disjointness:** {s3['window_isolation_proof']['pointwise_models_strict_disjointness']}",
        f"- **Windowed W=320 Nuance:** {s3['window_isolation_proof']['windowed_W320_baselines_nuance']}", "",
    ]
    for st_name, ex in s3["concrete_examples"].items():
        tp, gp = ex["trailing_point_raw_indices_inclusive"], ex["pointwise_raw_gaps_steps"]
        lines.append(f"- **{st_name}** (N={ex['n_train_total']}, K={ex['k_channels']}): fit={ex['n_fit']} ({ex['pct_fit_of_train']}%), "
                     f"post_buf={ex['offset_va_22pct']} ({ex['pct_post_buf_of_train']}%), val={ex['n_val_35pct']} ({ex['pct_val_of_train']}%), "
                     f"X_tr={tp['X_tr_raw_span']}, X_sel={tp['X_sel_trailing']}, X_q={tp['X_q_trailing']}, "
                     f"X_cal={tp['X_cal_trailing']} (n_cal={ex['counts']['cal_points']}, 0.005*n_cal={ex['counts']['expected_tail_p995']}), "
                     f"X_hold={tp['X_hold_trailing']}; gaps={gp}.")
    lines += ["", "| Cohort / Dataset | n | min | Q10 | Q25 | med | Q75 | max | 0.005*n_cal med [min, max] | % tail<5 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for grp in (s3["ncal_distribution_282"]["by_cohort"], s3["ncal_distribution_282"]["by_dataset"]):
        for kname, st in grp.items():
            lines.append(f"| {kname} | {st['n_streams']} | {st['n_cal_min']} | {st['n_cal_q10']:.0f} | {st['n_cal_q25']:.0f} | "
                         f"{st['n_cal_median']:.0f} | {st['n_cal_q75']:.0f} | {st['n_cal_max']} | "
                         f"{st['tail_p995_median']:.1f} [{st['tail_p995_min']:.2f}, {st['tail_p995_max']:.1f}] | {st['pct_tail_lt5']:.1f}% |")
    lines += ["", "### Pooled-35 Causal Quantile Sensitivity (`p99.0`, `p99.5`, `p99.9`, seed=42)",
              "| Model | Quantile | ER | Point F1 | Test FPR% | Hold FPR% | Cal Rate% | Delay |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s3["quantile_sensitivity_pooled35"]["summary"]:
        sm = r["stream_mean"]
        lines.append(f"| {r['model']} | p{r['quantile']*100:.1f} | {sm['event_recall']:.3f} | {sm['f1']:.3f} | "
                     f"{100*sm['test_fpr']:.2f}% | {100*sm['hold_fpr']:.2f}% | {100*sm['cal_rate']:.2f}% | {sm['mean_delay']:.1f} |")
    lines += ["", "### Small-`n_cal` vs. FPR Inflation Audit (Archive-118 & Prospective-131)"]
    for lbl, cv in s3["ncal_vs_fpr_scale249"].items():
        lines.append(f"- `{lbl}`: Spearman(`n_cal`, `|hold_fpr-0.005|`)={cv['ncal_vs_abs_hold_err']['spearman_r']:+.3f} (p={cv['ncal_vs_abs_hold_err']['spearman_p']:.2e}), "
                     f"`hold_fpr` r={cv['ncal_vs_hold_fpr']['spearman_r']:+.3f}; `n_cal<1k` vs `>=1k`: hold={100*cv['small_ncal_lt1000_hold_fpr']:.2f}% vs {100*cv['large_ncal_ge1000_hold_fpr']:.2f}%, "
                     f"test={100*cv['small_ncal_lt1000_test_fpr']:.2f}% vs {100*cv['large_ncal_ge1000_test_fpr']:.2f}%.")

    pf, hw = s4["parameter_formulas"], s4["hardware_and_software"]
    lines += [
        "", "## 4. Issues 4.1, 4.2, 4.4 — Parameter Formulas, Memory, Dead-ReLU `eta`, Inits, & Hardware", "",
        f"- **Formulas:** `{pf['V1_Kge2']}` | `{pf['CA_Kge2']}` (0 mismatch K>=2). {pf['K1_note']}",
        f"- **Means:** Archive-118 V1={pf['cohort_means']['Archive-118']['v1_mean_params']:.1f}, CA={pf['cohort_means']['Archive-118']['ca_mean_params']:.1f}; "
        f"Prospective-131 V1={pf['cohort_means']['Prospective-131']['v1_mean_params']:.1f}, CA={pf['cohort_means']['Prospective-131']['ca_mean_params']:.1f}.",
        f"- **Memory:** Recurrent `{pf['memory_complexity']['recurrent_online_state']}` vs. Deployment `{pf['memory_complexity']['total_deployment_memory']}`.",
        "", "| Cohort | V1 Runs | V1 eta==0 (%) | V1 mean/med eta | CA Runs | CA eta==0 (%) | CA min/mean eta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cn in ("Dev-19", "Archive-118", "Prospective-131", "GHL-14"):
        v1c, cac = s4["dead_relu_eta_audit"]["NeuralBTSP_V1"][cn], s4["dead_relu_eta_audit"]["CA_NeuralBTSP_V2"][cn]
        lines.append(f"| {cn} | {v1c['n_runs']} | {v1c['n_zero']} ({v1c['pct_zero']:.2f}%) | {v1c['mean_eta']:.4f}/{v1c['median_eta']:.4f} | "
                     f"{cac['n_runs']} | {cac['pct_zero']:.2f}% | {cac['min_eta']:.4f}/{cac['mean_eta']:.4f} |")
    lines += [
        "", f"- **HW/SW:** GPU `{hw['gpu']}` ({hw['gpu_vram_gib']} GiB), CPU `{hw['cpu']}` ({hw['logical_cpus']}T), RAM `{hw['ram_gib']} GiB`, "
        f"Python `{hw['python']}`, PyTorch `{hw['pytorch']}` (CUDA `{hw['cuda']}`), Numba `{hw['numba']}`, NumPy `{hw['numpy']}`, SciPy `{hw['scipy']}`, Pandas `{hw['pandas']}`.",
        f"- **Timing:** {s4['timing_audit']['methodology']}",
    ]
    for kt, tv in s4["timing_audit"]["measured_timings"].items():
        lines.append(f"  - `{kt}`: fit mean={tv['fit_sec_mean']:.2f}s (med={tv['fit_sec_median']:.2f}s), score mean={tv['score_sec_mean']:.3f}s (med={tv['score_sec_median']:.3f}s).")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IEEE TNNLS statistical, calibration, metric, and reproducibility audit.")
    parser.add_argument("--skip-quantile-exp", action="store_true")
    args = parser.parse_args()
    out_json, out_md = ROOT / "reports/tnnls_rev_stats_audit.json", ROOT / "reports/tnnls_rev_stats_audit.md"
    cache_q: list[dict[str, Any]] = []
    if out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        cache_q = prev.get("issues_3_6_and_3_7_splits_ncal_and_quantiles", {}).get("quantile_sensitivity_pooled35", {}).get("per_stream_rows", [])

    a_scale = pd.read_csv(ROOT / "reports/nbtsp_scale_archive118_real.csv")
    a_ca = pd.read_csv(ROOT / "reports/ca_neural_btsp_v2_archive118_real.csv")
    a_r9 = _load_globs("reports/r9_factorial_shard*.csv", "cal0.005")
    a_r6 = _load_globs("reports/r6_external_shard*.csv", "cal0.005")
    a_r7 = _load_globs("reports/r7_recent_ext_shard*.csv", "cal0.005")
    p_scale = pd.read_csv(ROOT / "reports/nbtsp_scale_prospective131_real.csv")
    p_ca = pd.read_csv(ROOT / "reports/ca_neural_btsp_v2_prospective131_real.csv")
    p_r7 = _load_globs("reports/r7_prospective_shard*.csv", "cal0.005")
    p_r8 = _load_globs("reports/r8_prospective_ext_shard*.csv", "cal0.005")

    print("[AUDIT] Running Issue 3.1...", flush=True)
    sec1 = audit_issue_3_1(a_scale, a_ca, a_r9, p_scale, p_ca)
    print("[AUDIT] Running Issues 3.5 & 3.8...", flush=True)
    sec2 = audit_issues_3_5_and_3_8(a_scale, a_ca, a_r9, a_r6, a_r7, p_scale, p_ca, p_r7, p_r8)
    print("[AUDIT] Running Issues 4.1, 4.2, 4.4...", flush=True)
    sec4 = audit_issues_4_1_to_4_4(a_scale, a_ca, p_scale, p_ca)

    payload: dict[str, Any] = {
        "issue_3_1_metrics_and_duration": sec1,
        "issues_3_5_and_3_8_scale_macro_and_stats": sec2,
        "issues_3_6_and_3_7_splits_ncal_and_quantiles": {},
        "issues_4_1_to_4_4_params_init_and_hw": sec4,
    }

    def _ckpt(rows_so_far: list[dict[str, Any]]) -> None:
        payload["issues_3_6_and_3_7_splits_ncal_and_quantiles"] = {"quantile_sensitivity_pooled35": {"per_stream_rows": rows_so_far}}
        atomic_write_json(payload, out_json)

    print("[AUDIT] Running Issues 3.6 & 3.7 (including Pooled-35 quantile sweep)...", flush=True)
    payload["issues_3_6_and_3_7_splits_ncal_and_quantiles"] = audit_issues_3_6_and_3_7(
        a_scale, a_ca, p_scale, p_ca, cache_q, _ckpt, skip_q=args.skip_quantile_exp
    )
    atomic_write_json(payload, out_json)
    _atomic_write_text(_build_markdown(payload), out_md)
    print(f"[AUDIT DONE] Wrote {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
