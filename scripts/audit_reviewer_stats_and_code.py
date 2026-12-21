#!/usr/bin/env python3
"""CPU-only statistical, diagnostic, memory, and reproducibility audit for IEEE TNNLS Major Revision."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import itertools, json, math, re, sys, time
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd, torch
from pypdf import PdfReader
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.models.invariant_attractor import QuotientScoreAttractor  # noqa: E402
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table  # noqa: E402
from scripts.run_laminar_paired_benchmarks import load_stream  # noqa: E402
from scripts.run_quotient_memory_complete import _load_merged_suite  # noqa: E402
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID  # noqa: E402
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs  # noqa: E402

REPORTS, PAPER_DIR = ROOT / "reports", ROOT / "paper" / "Fluid Dynamic Inspired NN"
GT_PATH, CC_PATH, OUT_PATH = REPORTS / "quotient_memory_ground_truth.json", REPORTS / "quotient_memory_clean_contrasts.json", REPORTS / "quotient_reviewer_stats_audit.json"
PDF_PATH, SEC_DIR, _TRAPZ = PAPER_DIR / "Galilean_Quotient_TNNLS.pdf", PAPER_DIR / "sections", getattr(np, "trapezoid", np.trapz)
DISPLAY = {
    "Control_QuotientGaussian": "Quotient-ZCA", "Gem1_QuotientScoreAttractor": "Quotient-DSM",
    "Control_QuotientGaussian_FrozenEnc": "Quotient-ZCA-Rand", "Gem1_Untrained_DSM": "Quotient-DSM-Rand",
    "Gem1_FrozenEnc": "Quotient-FrozenDSM", "Centered_MultiLagDiff_ZeroPred": "Centered-MultiLag",
    "Unwhitened_MultiLagDiff_ZeroPred": "Unwhitened-MultiLag", "Centered_BrenierFlow": "Centered-Brenier",
    "Centered_HelmholtzFluid": "Centered-Helmholtz", "Centered_AE": "Centered-AE",
    "Centered_TimesNet": "Centered-TimesNet", "Centered_CATCH": "Centered-CATCH",
}
KEY_COMPS = (
    "Control_QuotientGaussian_FrozenEnc", "Gem1_Untrained_DSM", "Gem1_FrozenEnc",
    "Centered_MultiLagDiff_ZeroPred", "Centered_BrenierFlow", "Centered_AE",
    "NCAD", "Centered_TimesNet", "Centered_CATCH",
)
STRAT_MODELS = (
    "Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc",
    "Gem1_FrozenEnc", "Centered_MultiLagDiff_ZeroPred", "Centered_AE", "NCAD", "Centered_TimesNet", "Centered_CATCH",
)


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    return int(obj) if isinstance(obj, np.integer) else (bool(obj) if isinstance(obj, np.bool_) else obj)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(_sanitize(payload), indent=2, allow_nan=False)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _load_test_labels_fast(ds: str, ch: str) -> np.ndarray:
    d = ROOT / "mTSBench_data" / ds
    te = d / f"{ds}_test.csv" if ch == "default" else (
        d / f"{ds}_{ch}_test.csv" if (d / f"{ds}_{ch}_test.csv").exists() else d / f"{ch}_test.csv"
    )
    df = pd.read_csv(te, usecols=lambda c: c in ("is_anomaly", "label", "labels"))
    if df.empty:
        with open(te, "r", encoding="utf-8", errors="ignore") as fh:
            return np.zeros(max(sum(1 for _ in fh) - 1, 0), dtype=np.int64)
    return df.iloc[:, 0].to_numpy(dtype=np.int64)


def _load_suites(cc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for su in ("archive118", "holdout131"):
        df, ncal, loaded = _load_merged_suite(su)
        kept = list(cc["meta"][f"{su}_models"])
        rules = {}
        for rule in ("cal0.005", "SPOT"):
            sa = _stream_rule_table(df, rule)
            sa = sa[sa["model"].isin(set(kept))].copy()
            sa["n_cal"] = sa["stream"].map(ncal)
            rules[rule] = sa
        out[su] = {"kept": kept, "ncal": ncal, "loaded_refs": loaded, "rules": rules}
    return out


def audit_1_hfpr_ptf1_shift(gt: dict[str, Any], suites: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for su in ("archive118", "holdout131"):
        out[su] = {}
        for rule, alpha in (("cal0.005", 0.005), ("SPOT", 0.001)):
            sa, gt_ov = suites[su]["rules"][rule], {r["model"]: r for r in gt[su]["rules"][rule]["overall"]}
            rows, max_err = [], 0.0
            for m in suites[su]["kept"]:
                sub = sa[sa["model"] == m]
                hf, tf, nc = sub["hold_fpr"].to_numpy(float), sub["test_fpr"].to_numpy(float), sub["n_cal"].to_numpy(float)
                gap = tf - hf
                for col in ("hold_fpr", "test_fpr", "f1", "event_recall", "er_excess_perm", "pauc_er_05"):
                    max_err = max(max_err, abs(float(sub[col].mean()) - float(gt_ov[m][col])))
                p_w = 1.0 if np.all(np.abs(gap) < 1e-12) else float(stats.wilcoxon(gap).pvalue)
                sp_h, mh, mt = stats.spearmanr(nc, hf), float(hf.mean()), float(tf.mean())
                tot_ov, hq, gq = mt - alpha, np.percentile(hf * 100.0, [25, 50, 75, 90, 95]), np.percentile(gap * 100.0, [50, 90])
                rec: dict[str, Any] = {
                    "model": m, "display": DISPLAY.get(m, m), "n_streams": int(len(sub)),
                    "hFPR_pct": 100.0 * mh, "tFPR_pct": 100.0 * mt, "shift_gap_pp": 100.0 * (mt - mh),
                    "Pt_F1": float(sub["f1"].mean()), "ER": float(sub["event_recall"].mean()), "Exc_ER": float(sub["er_excess_perm"].mean()),
                    "pA5": float(sub["pauc_er_05"].mean()), "pA1": float(sub["pauc_er_01"].mean()), "PR_AUC": float(sub["pr_auc"].mean()),
                    "hFPR_med_pct": float(hq[1]), "hFPR_iqr_pp": float(hq[2] - hq[0]), "hFPR_p90_pct": float(hq[3]), "hFPR_p95_pct": float(hq[4]),
                    "pct_hFPR_le_0p5": 100.0 * float(np.mean(hf <= 0.005)), "pct_hFPR_le_1p0": 100.0 * float(np.mean(hf <= 0.010)),
                    "pct_hFPR_le_5p0": 100.0 * float(np.mean(hf <= 0.050)), "gap_med_pp": float(gq[0]), "gap_p90_pp": float(gq[1]),
                    "pct_tFPR_gt_hFPR": 100.0 * float(np.mean(gap > 1e-12)), "wilcoxon_tFPR_vs_hFPR_p": p_w,
                    "spearman_ncal_hFPR_rho": float(sp_h.statistic), "spearman_ncal_hFPR_p": float(sp_h.pvalue),
                    "overshoot_intra_nominal_pp": 100.0 * (mh - alpha), "overshoot_shift_pp": 100.0 * (mt - mh),
                    "share_intra_nominal": float((mh - alpha) / tot_ov) if tot_ov > 1e-9 else None,
                    "share_cal_to_test_shift": float((mt - mh) / tot_ov) if tot_ov > 1e-9 else None,
                }
                if su == "archive118" and m in ("Control_QuotientGaussian", "Gem1_QuotientScoreAttractor"):
                    lo, hi = sub[sub["n_cal"] < 500], sub[sub["n_cal"] >= 500]
                    rec["ncal_split_500"] = {"lt500_n": int(len(lo)), "lt500_hFPR_pct": 100.0 * float(lo["hold_fpr"].mean()), "lt500_tFPR_pct": 100.0 * float(lo["test_fpr"].mean()), "ge500_n": int(len(hi)), "ge500_hFPR_pct": 100.0 * float(hi["hold_fpr"].mean()), "ge500_tFPR_pct": 100.0 * float(hi["test_fpr"].mean())}
                rows.append(rec)
            if max_err > 1e-12:
                raise AssertionError(f"Parity mismatch {su}/{rule}: {max_err:.3e}")
            out[su][rule] = {"target_fpr_pct": 100.0 * alpha, "max_abs_err_vs_gt": max_err, "models": rows}
    return out


def _hier_cluster_stats(diffs: np.ndarray, datasets: np.ndarray, n_boot: int = 4000, seed: int = 42) -> dict[str, Any]:
    uniq = sorted(set(str(d) for d in datasets))
    groups = [diffs[datasets == g] for g in uniq]
    ds_means = np.array([float(g.mean()) for g in groups], dtype=np.float64)
    g_cnt, obs_ds = len(uniq), float(ds_means.mean())
    grid = np.array(list(itertools.product((-1.0, 1.0), repeat=g_cnt)), dtype=np.float64)
    p_cl = float(np.mean(np.abs((grid * ds_means[None, :]).mean(axis=1)) >= abs(obs_ds) - 1e-12))
    rng = np.random.default_rng(seed)
    ds_draws = rng.integers(0, g_cnt, size=(n_boot, g_cnt))
    s_means, s_ns = np.empty((n_boot, g_cnt)), np.empty((n_boot, g_cnt))
    for gi, arr in enumerate(groups):
        mask = ds_draws == gi
        if (cnt := int(mask.sum())):
            s_means[mask] = arr[rng.integers(0, len(arr), size=(cnt, len(arr)))].mean(axis=1)
            s_ns[mask] = float(len(arr))
    boot_unw, boot_pool = s_means.mean(axis=1), (s_means * s_ns).sum(axis=1) / s_ns.sum(axis=1)
    return {
        "n_datasets": g_cnt, "stream_mean_diff": float(diffs.mean()), "dataset_unweighted_mean_diff": obs_ds,
        "hier_boot_unw_ci95": [float(np.percentile(boot_unw, 2.5)), float(np.percentile(boot_unw, 97.5))],
        "hier_boot_pooled_ci95": [float(np.percentile(boot_pool, 2.5)), float(np.percentile(boot_pool, 97.5))],
        "p_cluster_signflip": p_cl, "n_datasets_positive": int(np.sum(ds_means > 0.0)),
        "per_dataset_deltas": {g: float(v) for g, v in zip(uniq, ds_means)},
    }


def _null_metrics_from_lengths(lengths: np.ndarray) -> dict[str, Any]:
    lf = lengths.astype(np.float64)
    er = {f"ER_null_f{int(round(f * 1000)):03d}": float(np.mean(1.0 - (1.0 - f) ** lf)) for f in (0.005, 0.01, 0.05)}
    xs = np.array([0.0, *FPR_GRID], dtype=np.float64)
    ys = np.array([0.0, *[float(np.mean(1.0 - (1.0 - f) ** lf)) for f in FPR_GRID]], dtype=np.float64)
    i5, i1, qs = int(np.searchsorted(xs, 0.05)) + 1, int(np.searchsorted(xs, 0.01)) + 1, np.percentile(lf, [0, 25, 50, 75, 90, 100])
    n_s, n_m, n_l = int(np.sum(lengths <= 32)), int(np.sum((lengths > 32) & (lengths <= 256))), int(np.sum(lengths > 256))
    return {
        "n_events": int(len(lengths)), "n_short_le32": n_s, "pct_short_le32": 100.0 * n_s / len(lengths),
        "n_med_33_256": n_m, "pct_med_33_256": 100.0 * n_m / len(lengths), "n_long_gt256": n_l, "pct_long_gt256": 100.0 * n_l / len(lengths),
        "L_min": int(qs[0]), "L_q25": float(qs[1]), "L_median": float(qs[2]), "L_mean": float(lf.mean()), "L_q75": float(qs[3]), "L_p90": float(qs[4]), "L_max": int(qs[5]), **er,
        "EpA5_null_exact": float(np.mean(1.0 - (1.0 - 0.95 ** (lf + 1.0)) / (0.05 * (lf + 1.0)))),
        "EpA1_null_exact": float(np.mean(1.0 - (1.0 - 0.99 ** (lf + 1.0)) / (0.01 * (lf + 1.0)))),
        "EpA5_null_grid": float(_TRAPZ(ys[:i5], xs[:i5]) / 0.05), "EpA1_null_grid": float(_TRAPZ(ys[:i1], xs[:i1]) / 0.01),
    }


def audit_2_cluster_and_durations(suites: dict[str, dict[str, Any]]) -> dict[str, Any]:
    for ds, ch in (("SMAP", "A-3"), ("GECCO", "water_quality"), ("MITDB", "100")):
        if not np.array_equal(_load_test_labels_fast(ds, ch), load_stream(ds, ch)[2]):
            raise AssertionError(f"Label loader mismatch on {ds}:{ch}")
    cluster_out, dur_out = {}, {}
    for su in ("archive118", "holdout131"):
        sa_cal = suites[su]["rules"]["cal0.005"]
        avail = set(sa_cal["model"].unique())
        pairs = [("Gem1_QuotientScoreAttractor", "Control_QuotientGaussian")] + [
            (f, c) for f in ("Control_QuotientGaussian", "Gem1_QuotientScoreAttractor") for c in KEY_COMPS if c in avail and c != f
        ]
        c_rows = []
        for foc, comp in pairs:
            fdf, cdf = sa_cal[sa_cal["model"] == foc].set_index("stream"), sa_cal[sa_cal["model"] == comp].set_index("stream")
            common = fdf.index.intersection(cdf.index)
            for met, sc in (("pauc_er_05", 1.0), ("test_fpr", 100.0), ("pauc_er_01", 1.0), ("event_recall", 1.0)):
                a, b, ds = fdf.loc[common, met].to_numpy(float) * sc, cdf.loc[common, met].to_numpy(float) * sc, fdf.loc[common, "dataset"].to_numpy(str)
                ok = np.isfinite(a) & np.isfinite(b)
                c_rows.append({"focal": DISPLAY.get(foc, foc), "comparator": DISPLAY.get(comp, comp), "metric": "tFPR_pp" if met == "test_fpr" else met, "n_streams": int(ok.sum()), **_hier_cluster_stats(a[ok] - b[ok], ds[ok])})
        cluster_out[su] = c_rows

        stream_meta, all_lens, by_ds = [], [], {}
        for st_id in sorted(sa_cal["stream"].unique()):
            ds, ch = st_id.split(":", 1)
            lens = np.array([b - a for a, b in _fast_segs(_load_test_labels_fast(ds, ch)[319:])], dtype=np.int64)
            if lens.size == 0:
                stream_meta.append({"stream": st_id, "dataset": ds, "n_events": 0, "cohort": "no_post_prefix_events"})
                continue
            all_lens.append(lens); by_ds.setdefault(ds, []).append(lens)
            med_l, nm = float(np.median(lens)), _null_metrics_from_lengths(lens)
            coh = "short_le32" if med_l <= 32.0 else ("med_33_256" if med_l <= 256.0 else "long_gt256")
            stream_meta.append({"stream": st_id, "dataset": ds, "n_events": int(len(lens)), "med_L": med_l, "cohort": coh, **{k: nm[k] for k in ("ER_null_f005", "ER_null_f010", "ER_null_f050", "EpA5_null_exact", "EpA5_null_grid", "EpA1_null_exact")}})
        ev_df = pd.DataFrame(stream_meta)
        ev_df = ev_df[ev_df["n_events"] > 0]
        strat_rules: dict[str, Any] = {}
        for rule in ("cal0.005", "SPOT"):
            sa_r = suites[su]["rules"][rule].merge(ev_df[["stream", "cohort", "med_L", "ER_null_f005", "EpA5_null_exact"]], on="stream", how="inner")
            coh_blk: dict[str, Any] = {}
            for coh in ("short_le32", "med_33_256", "long_gt256"):
                sub_c, ev_c = sa_r[sa_r["cohort"] == coh], ev_df[ev_df["cohort"] == coh]
                if sub_c.empty:
                    continue
                m_rows = [{"model": DISPLAY.get(m, m), "n_streams": int(len(ms)), "pA5": float(ms["pauc_er_05"].mean()), "pA1": float(ms["pauc_er_01"].mean()), "ER": float(ms["event_recall"].mean()), "Exc_ER": float(ms["er_excess_perm"].mean()), "PR_AUC": float(ms["pr_auc"].mean()), "Pt_F1": float(ms["f1"].mean()), "tFPR_pct": 100.0 * float(ms["test_fpr"].mean())} for m in STRAT_MODELS if not (ms := sub_c[sub_c["model"] == m]).empty]
                coh_blk[coh] = {"n_streams": int(len(ev_c)), "datasets": sorted(ev_c["dataset"].unique().tolist()), "stream_median_L_range": [float(ev_c["med_L"].min()), float(ev_c["med_L"].max())], "cohort_ER_null_f005": float(ev_c["ER_null_f005"].mean()), "cohort_EpA5_null_exact": float(ev_c["EpA5_null_exact"].mean()), "models": m_rows}
            strat_rules[rule] = coh_blk
        dur_out[su] = {
            "n_total_streams": int(sa_cal["stream"].nunique()), "n_ranking_streams": int(len(ev_df)),
            "pooled_events": _null_metrics_from_lengths(np.concatenate(all_lens)),
            "stream_averaged_null": {k: float(ev_df[k].mean()) for k in ("ER_null_f005", "ER_null_f010", "ER_null_f050", "EpA5_null_exact", "EpA5_null_grid", "EpA1_null_exact")},
            "per_dataset": {ds: _null_metrics_from_lengths(np.concatenate(arrs)) for ds, arrs in sorted(by_ds.items())},
            "stratified_by_stream_median_L": strat_rules,
        }
    return {"cluster_contrasts": cluster_out, "event_duration_stratification": dur_out}


def audit_3_reproducibility(gt: dict[str, Any], suites: dict[str, dict[str, Any]]) -> dict[str, Any]:
    dev_df = pd.read_csv(REPORTS / "quotient_rand_dev19.csv", dtype={"dataset": str, "channel": str})
    dev_df["stream"] = dev_df["dataset"] + ":" + dev_df["channel"]
    tnoms = {"dev19": dev_df[dev_df["rule"] == "cal0.005"].groupby("stream")["t_nom"].first().to_dict(), **{su: suites[su]["rules"]["cal0.005"].groupby("stream")["t_nom"].first().to_dict() for su in ("archive118", "holdout131")}}
    split_stats, pauc_check = {}, {}
    for coh, tmap in tnoms.items():
        rows = []
        for st_id, tf in tmap.items():
            tn = int(round(float(tf)))
            nv, ov = int(tn * 0.35), max(416, int(tn * 0.22))
            nf = (tn - nv) - ov
            st64, ns = max(1, (nf - 64) // 1536), max(96, int(0.38 * (ov - 128)))
            ss, qe, nva = max(1, min(8, ns // 32)), ov - 64, nv - 319
            rows.append((st_id, tn, nf, min(1536, (nf - 64) // st64 + 1), (ns + ss - 1) // ss, qe - max(ns + 64, qe - 2048), nva // 2, nva - (nva // 2) - 64))
        dsf = pd.DataFrame(rows, columns=["stream", "t_nom", "n_fit", "n_tr64", "n_val_mon", "n_q", "n_cal", "n_hold"])
        split_stats[coh] = {"n_streams": int(len(dsf)), "shortest_stream": dsf.loc[dsf["t_nom"].idxmin()].to_dict(), "ranges": {c: [int(dsf[c].min()), int(dsf[c].median()), int(dsf[c].max())] for c in ("t_nom", "n_fit", "n_tr64", "n_val_mon", "n_q", "n_cal", "n_hold")}}
    for su in ("archive118", "holdout131"):
        ov = [r for r in gt[su]["rules"]["cal0.005"]["overall"] if r["model"] in set(suites[su]["kept"]) and r.get("exact_pauc_05") is not None]
        gv, ev = np.array([r["pauc_er_05"] for r in ov], float), np.array([r["exact_pauc_05"] for r in ov], float)
        pauc_check[su] = {"n_models_with_exact": len(ov), "spearman_r": float(stats.spearmanr(gv, ev).statistic) if len(ov) > 2 else None, "mean_diff_grid_minus_exact": float((gv - ev).mean()), "max_abs_diff": float(np.abs(gv - ev).max())}
    return {
        "split_5block_verified": split_stats,
        "split_equations": {
            "source": "scripts/tnnls_revision/run_r4_audit_experiments.py:207-229 & scripts/run_invariant_attractor_frozen_eval.py:75-84",
            "formulas": "n_val=floor(0.35*T_nom), n_tr=T_nom-n_val, offset_va=max(416,floor(0.22*T_nom)), n_fit=n_tr-offset_va; tr64 stride=max(1,(n_fit-64)//1536) capped at 1536 via linspace; avail=offset_va-128, n_sel_w=max(96,floor(0.38*avail)), sel_step=max(1,min(8,n_sel_w//32)), val_mon_w=post_w[:n_sel_w:sel_step]; q_end=offset_va-64, q_start=max(n_sel_w+64,q_end-2048); va_w=post_w[offset_va:] (len=n_val-319); h=len(va_w)//2; X_cal=v[:h], 64-step gap [h,h+64), X_hold=v[h+64:].",
            "short_stream_and_w64_disjointness": "Min T_nom across all 268 streams=1920 (Daphnet:S09R01E0, n_cal=176, n_hold=113; discovery floor 1200, assertions n_fit>=576 & n_cal>=100). For W=64 Quotient models, X_cal ends at va index h+318 and X_hold starts at h+320 (0 raw-sample overlap across 64-step gap); X_sel trailing-64 starts at n_fit+256.",
        },
        "baseline_training_fairness": {
            "Centered_TimesNet_CATCH": "scripts/run_centered_sota_factorial.py:60-165: retrained from scratch on float64 centered W=320 windows (seq_len=320, trailing S=64 score slice, <=1536 windows), AdamW lr=1e-3, wd=1e-4, clip=1.0, <=10 ep, bs=64(16 if <256), CATCH patience=4 (1e-5), TimesNet CosineAnnealing(1e-5) ep>=4 patience=3 (1e-4); d_model=48, d_ff=96, e_layers=2, n_heads=4.",
            "DISCREPANCY_FLAG_TABLE_IV_B": "tab_ablations_latency.tex:64-65 lists W=64 for Centered-CATCH and Centered-TimesNet, but run_centered_sota_factorial.py:112,193,315-317 trains and profiles both at W=320 (256 context + 64 scored steps, float64-centered over 320 steps). Fix Table IV(b) W to 320.",
            "Centered_AE_Brenier_Helmholtz": "run_option_a_verification.py:271-432 & fluid_ad/_common.py:122-178: retrained from scratch on trailing W=64 centered windows (<=2048 windows), AdamW lr=1e-3, wd=1e-4, CosineAnnealing(1e-5), clip=1.0, 12 ep, patience=4 (ep>=6), TailMatchedUnion(shock_only) trailing score.",
            "Uncentered_SOTA": "run_r2_archive_audit_and_baselines.py, run_r5_external_baselines.py, run_recent_baselines_r7.py, run_prospective_external_baselines.py: per-stream W=320 (<=1536 windows, AdamW lr=1e-3, wd=1e-4, <=10 ep, val_mon_w early stopping, trailing S=64 scoring; CATCH/AT reduced-width d_model=48, n_heads=4, e_layers=2, d_ff=96).",
        },
        "pauc_tie_handling_and_grid": {"source": "scripts/tnnls_revision/r6_audit/common_r6.py:16-17,120-140", "grid": [0.0, *list(FPR_GRID[:10])], "rule": "th_f = np.quantile(nom, 1.0 - f, method='higher'); er_f = mean(seg_peaks > th_f) (strict > conservative under ties); anchored at (0,0), max pA@5=0.990, pA@1=0.950.", "exact_sweep_parity": pauc_check},
        "synthetic_generator_and_probes": {
            "nominal": "run_spectral_ns_envelope_probes.py:85-147: K=9, T_TRAIN_NOM=8000 (n_fit=3440, n_cal=1240, n_hold=1177); Q=qr(default_rng(202601).normal(0,1,(9,9))), A_osc=Q[:6], a_nl=Q[6], A_ar=Q[7:]; phases~U(0,2pi); periods (64,24,11) amps (0.85,0.65,0.45); nl 0.22*cos(w1*t+ph1)*sin(w2*t+ph2)*a_nl; 2-mode AR(1) r_t=0.85*r_{t-1}+N(0,0.22^2); noise N(0,0.14^2); scaled by fixed std on 40k ref (seed=99991).",
            "probes": "run_quotient_memory_complete.py:43,146-261 (seeds={42,123,456}, train 100*sd+1): A1_impulse_12 (T=3500, sd*100+11, 5 eps @600..3000, L=12, +5.0 on 3 rot chs); A2_single_ch_dc_800 (T=4800, sd*100+33, 3 eps @600,2000,3400, L=800, +5*pre_sc[c] ch (3*ep)%9); A3_freq_shift_800 (T=4800, sd*100+22, 3 eps, L=800, 2x-decimated[::2]+roll(1) all 9 chs); B1_offset15 (T=3000, sd*100+66, +15*pre_sc all chs, no-TF32); B2_step (T=1304, sd*100+77, step @600 of {5,10}*pre_sc, horizon=640, 16-step quiet streak).",
        },
    }


def audit_4_peak_activation_memory() -> dict[str, Any]:
    if torch.cuda.is_available():
        raise AssertionError("CUDA must be disabled.")
    m = QuotientScoreAttractor(input_dim=9, win_len=64, latent_dim=32, hidden_dim=32, score_hidden=64)
    enc_p, mlp_p = int(sum(p.numel() for p in m.encoder.parameters())), int(sum(p.numel() for p in m.score_net.parameters()))
    assert enc_p == 11039 and mlp_p == 8416
    enc_buf = int(sum(b.numel() * b.element_size() for b in m.encoder.buffers()))
    trace = [{"stage": s, "live": lv, "bytes": b} for s, lv, b in (
        ("galilean_window_center", "windows f32[2304]+x64 f64[4608]+mu64[72]+diff64[4608]+x_tilde f32[2304]", 13896),
        ("in_proj", "x_tilde(1,64,9)[2304]+h0(1,32,64)[8192]", 10496),
        ("block1_pad2_dwconv", "h0=x[8192]+norm_or_dw[8192]+pad2(1,32,66)[8448]", 24832),
        ("block2_pad8_dwconv", "h0[8192]+x=h1[8192]+norm_or_dw[8192]+pad8(1,32,72)[9216]", 33792),
        ("block3_pad32_dwconv_PEAK", "h0[8192]+x=h2[8192]+pad32(1,32,96)[12288]+norm_or_dw[8192]", 36864),
        ("block3_gelu_pw_resadd", "h0[8192]+x=h2[8192]+act[8192]+out[8192]", 32768),
        ("pool_multiscale", "h0[8192]+h3[8192]+diff_tmp(1,32,63)[8064]+stats[1792]", 26240),
        ("readout_and_lift", "p(224)[896]+u(31)[124]+u_s[124]+cat[128]+z[128]", 1400),
        ("head_A_ZCA_f64", "z64[256]+diff64[256]+proj64[256]", 768),
        ("head_B_DSM_MLP_f32", "z[128]+sig/sf[8]+cat[132]+fc1[256]+silu[256]+fc2[256]", 1036),
    )]
    peak_b = max(t["bytes"] for t in trace)
    return {
        "config": {"B": 1, "W": 64, "F": 32, "K": 9, "d": 32, "H_score": 64},
        "weights_kib": {"encoder_params": enc_p, "encoder_weights_kib": enc_p * 4 / 1024.0, "encoder_buffers_bytes": enc_buf, "zca_head_f64_kib": (32 + 1024) * 8 / 1024.0, "zca_total_kib": (enc_p * 4 + enc_buf + (32 + 1024) * 8) / 1024.0, "dsm_mlp_params": mlp_p, "dsm_mlp_weights_kib": mlp_p * 4 / 1024.0, "dsm_total_params": enc_p + mlp_p, "dsm_total_weights_kib": (enc_p + mlp_p) * 4 / 1024.0},
        "macs_k9_verified": {"encoder": 2048 * 9 + 221984, "Quotient-ZCA": 2048 * 9 + 223008, "Quotient-DSM": 2048 * 9 + 230240},
        "activation_trace": trace, "peak_eager_bytes": peak_b, "peak_eager_kib": peak_b / 1024.0,
        "peak_fused_early_h0_pool_kib": (8192 + 8192 + 512) / 1024.0,
        "claim_audit": "FALSIFIED: Sec. III-E 'under 10 kilobytes of activation memory' undercounts live fp32 tensors. One [1,32,64] tensor is 8.0 KiB; eager PyTorch peaks at 36.00 KiB (36,864 B) in Block 3 (h0+x+LeftPad32+norm/dw), and minimal fused MCU execution (early h0 stats + implicit zero-pad) still needs 16.50 KiB (16,896 B).",
    }


def audit_5_no_proofs_and_page_budget() -> dict[str, Any]:
    reader = PdfReader(str(PDF_PATH))
    p13 = reader.pages[-1]
    w, h, items = float(p13.mediabox.width), float(p13.mediabox.height), []

    def _vis(text: str, cm: list[float], tm: list[float], _fd: Any, _fs: float) -> None:
        if text.strip() and 40.0 <= (y := cm[1] * tm[4] + cm[3] * tm[5] + cm[5]) <= h - 40.0:
            items.append((cm[0] * tm[4] + cm[2] * tm[5] + cm[4], y))

    p13.extract_text(visitor_text=_vis)
    left_min = min((y for x, y in items if x < w / 2.0 - 10.0), default=h)
    right_min = min((y for x, y in items if x >= w / 2.0 - 10.0), default=h)
    hr = right_min - 46.0
    tabs = {f.name: c for f in sorted(SEC_DIR.glob("*.tex")) if (c := len(re.findall(r"\\begin\{table\*?\}", f.read_text(encoding="utf-8")))) > 0}
    return {
        "pdf_page_budget": {"pdf_pages": len(reader.pages), "page_limit": 13, "p13_left_min_y_pt": round(left_min, 1), "p13_right_min_y_pt": round(right_min, 1), "p13_headroom_pt": round(hr, 1), "p13_approx_body_lines_12pt": round(hr / 12.0, 1), "p13_approx_bib_lines_9p5pt": round(hr / 9.5, 1), "active_tables": tabs, "total_tables": sum(tabs.values()), "max_tables_allowed": 5},
        "inv_no_proofs_reviewer_2_4_plan": "Zero \\begin{proposition}/\\begin{proof}/amsthm ([INV-NO-PROOFS]). State in 2-3 plain-English sentences + 1 display equation: tilde_X_t = P_W X_t with symmetric idempotent orthogonal projector P_W = I_W - (1/W) 1_W 1_W^T onto 1_W^perp. Because ker(P_W) = span{1_W}, P_W X = P_W X' iff X' = X + 1_W c^T, making P_W X_t a maximal invariant of G_c: every translation-invariant causal detector factors through P_W X_t (the exact subspace spanned by all within-window differences x_i - x_j), discarding zero non-constant dynamics.",
    }


def main() -> int:
    t0 = time.perf_counter()
    gt, cc = json.loads(GT_PATH.read_text(encoding="utf-8")), json.loads(CC_PATH.read_text(encoding="utf-8"))
    suites = _load_suites(cc)
    payload = {
        "meta": {"cpu_only_verified": not torch.cuda.is_available(), "elapsed_s": None, "archive118_models": len(suites["archive118"]["kept"]), "holdout131_models": len(suites["holdout131"]["kept"])},
        "audit_1_hfpr_ptf1_shift": audit_1_hfpr_ptf1_shift(gt, suites),
        "audit_2_cluster_and_durations": audit_2_cluster_and_durations(suites),
        "audit_3_reproducibility": audit_3_reproducibility(gt, suites),
        "audit_4_peak_activation_memory": audit_4_peak_activation_memory(),
        "audit_5_no_proofs_and_page_budget": audit_5_no_proofs_and_page_budget(),
    }
    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(payload, OUT_PATH)
    print(f"[AUDIT OK] Wrote {OUT_PATH} in {payload['meta']['elapsed_s']}s (CUDA={torch.cuda.is_available()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
