#!/usr/bin/env python3
"""CPU-only Rev-4 audit: original-timestamp chronology, anomaly-removal seams,
official-only sensitivity, scale-controlled geometry stats, tFPR>5% failures, and Dev-19 W sweep.

Deterministically writes `reports/quotient_rev4_temporal_audit.json` atomically.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json, math, sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._quotient_rev3_helpers import hier_cluster_stats
from scripts.audit_reviewer_stats_and_code import DISPLAY
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import _holm
from scripts.run_quotient_memory_complete import _load_merged_suite
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

assert not torch.cuda.is_available(), "Audit script must run strictly CPU-only."

REPORTS, DATA_ROOT = ROOT / "reports", ROOT / "mTSBench_data"
OUT_JSON = REPORTS / "quotient_rev4_temporal_audit.json"
W_MAIN, W_Q, ISO_GAP, MAX_TR_WIN = 320, 64, 64, 1536
OFFICIAL_SEPARATE = {"MSL", "SMAP", "SMD", "PSM"}
KEY_SENS_MODELS = (
    "Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc",
    "Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow",
    "NCAD", "Centered_TimesNet", "Centered_CATCH",
)
REV3_SCALE_ARMS = (
    "QuotSphere_Fixed1e3", "NoSphere_Fixed1e3", "UnitSphere_Fixed1e3",
    "QuotSphere_ScaleNorm", "NoSphere_ScaleNorm", "UnitSphere_ScaleNorm",
    "NoSphere_TraceNorm", "NoSphere_Matched31e3",
    "QuotSphere_SharedAlpha", "NoSphere_SharedAlpha", "UnitSphere_SharedAlpha",
)
REV3_CONTRAST_PAIRS = (
    ("QuotSphere_Fixed1e3", "NoSphere_Fixed1e3"), ("QuotSphere_Fixed1e3", "NoSphere_ScaleNorm"),
    ("QuotSphere_Fixed1e3", "NoSphere_TraceNorm"), ("QuotSphere_Fixed1e3", "NoSphere_SharedAlpha"),
    ("QuotSphere_Fixed1e3", "NoSphere_Matched31e3"), ("QuotSphere_SharedAlpha", "NoSphere_SharedAlpha"),
    ("QuotSphere_ScaleNorm", "NoSphere_ScaleNorm"),
)
DISP_ALL = {**DISPLAY, **{a: a for a in REV3_SCALE_ARMS}}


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
        tmp.unlink(missing_ok=True); raise


def _stream_paths(ds: str, ch: str) -> tuple[Path, Path, Path]:
    d = DATA_ROOT / ds
    if ch == "default":
        tr = d / f"{ds}_train.csv"
        tr, te = (tr if tr.exists() else d / f"{ds}.csv"), d / f"{ds}_test.csv"
    else:
        tr = d / f"{ds}_{ch}_train.csv"
        tr = tr if tr.exists() else d / f"{ch}_train.csv"
        te = d / f"{ds}_{ch}_test.csv"
        te = te if te.exists() else d / f"{ch}_test.csv"
    return tr, te, Path(str(tr).replace("_train.csv", "_val.csv"))


def _parse_ts_col(series: pd.Series) -> tuple[np.ndarray | None, str, list[str]]:
    ex = [str(series.iloc[0]), str(series.iloc[-1])] if len(series) else []
    if pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=np.float64, copy=True)
        return (arr, "numeric_row_index", ex) if np.all(np.isfinite(arr)) else (None, "numeric_nonfinite", ex)
    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().all():
        return (dt - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s"), "datetime_s", ex
    return None, "unparsed", ex


def _mono_stats(ts: np.ndarray | None) -> dict[str, Any]:
    if ts is None or len(ts) < 2:
        return {"n_backward": 0, "n_duplicate": 0, "is_strictly_increasing": None}
    d = np.diff(ts)
    nb, nd = int(np.sum(d < 0.0)), int(np.sum(d == 0.0))
    return {"n_backward": nb, "n_duplicate": nd, "is_strictly_increasing": bool(nb == 0 and nd == 0)}


def _split_indices(n_tot: int, n_test: int) -> dict[str, int]:
    n_val = int(n_tot * 0.35)
    n_tr, offset_va = n_tot - n_val, max(416, int(n_tot * 0.22))
    n_fit, n_sel_w = n_tr - offset_va, max(96, int(0.38 * (offset_va - 2 * ISO_GAP)))
    q_end = offset_va - ISO_GAP
    q_start, len_va = max(n_sel_w + ISO_GAP, q_end - 2048), n_val - (W_MAIN - 1)
    h = len_va // 2
    return {
        "n_tot": n_tot, "n_test": n_test, "n_val": n_val, "n_tr": n_tr, "offset_va": offset_va,
        "n_fit": n_fit, "n_sel_w": n_sel_w, "q_start": q_start, "q_end": q_end,
        "len_va": len_va, "n_cal": h, "n_hold": len_va - (h + ISO_GAP),
    }


def _cross_counts(prefix: np.ndarray, starts: np.ndarray, wl: int) -> tuple[int, int]:
    n = int(len(starts))
    return (0, 0) if (n == 0 or wl < 2) else (int(np.sum((prefix[starts + wl - 1] - prefix[starts]) > 0)), n)


def _seam_block_stats(ts: np.ndarray, dt_med: float, mult: float, smap: dict[str, tuple[np.ndarray, int]]) -> dict[str, Any]:
    diffs = np.diff(ts)
    is_s = diffs > (mult * dt_med)
    pref = np.concatenate(([0], np.cumsum(is_s, dtype=np.int64)))
    out: dict[str, Any] = {"n_seams_total": int(is_s.sum()), "max_gap_mult": float(np.max(diffs) / dt_med) if len(diffs) else 0.0}
    for name, (st, wl) in smap.items():
        cr, tot = _cross_counts(pref, st, wl)
        out[name] = {"crossed": cr, "total": tot, "pct": (100.0 * cr / tot) if tot else 0.0}
    return out


def _make_starts_map(sp: dict[str, int]) -> tuple[dict[str, tuple[np.ndarray, int]], dict[str, tuple[np.ndarray, int]]]:
    n_fit, n_tr, n_sel, h, lva, off = sp["n_fit"], sp["n_tr"], sp["n_sel_w"], sp["n_cal"], sp["len_va"], W_MAIN - W_Q
    step = max(1, (n_fit - W_Q) // MAX_TR_WIN) if n_fit >= W_Q else 1
    tr64 = np.arange(0, max(0, n_fit - W_Q + 1), step, dtype=np.int64)
    if len(tr64) > MAX_TR_WIN:
        tr64 = tr64[np.linspace(0, len(tr64) - 1, MAX_TR_WIN, dtype=int)]
    sel320, q320 = np.arange(n_fit, n_fit + n_sel, dtype=np.int64), np.arange(n_fit + sp["q_start"], n_fit + sp["q_end"], dtype=np.int64)
    cal320, hld320 = np.arange(n_tr, n_tr + h, dtype=np.int64), np.arange(n_tr + h + ISO_GAP, n_tr + lva, dtype=np.int64)
    te320 = np.arange(0, max(0, sp["n_test"] - W_MAIN + 1), dtype=np.int64)
    tr_map = {
        "fit_w64_all": (np.arange(0, max(0, n_fit - W_Q + 1), dtype=np.int64), W_Q),
        "fit_tr64_strided": (tr64, W_Q),
        "fit_w320_all": (np.arange(0, max(0, n_fit - W_MAIN + 1), dtype=np.int64), W_MAIN),
        "sel_w64_trail": (sel320 + off, W_Q), "sel_w320": (sel320, W_MAIN),
        "q_w64_trail": (q320 + off, W_Q), "q_w320": (q320, W_MAIN),
        "cal_w64_trail": (cal320 + off, W_Q), "cal_w320": (cal320, W_MAIN),
        "hold_w64_trail": (hld320 + off, W_Q), "hold_w320": (hld320, W_MAIN),
    }
    return tr_map, {"test_w64_trail": (te320 + off, W_Q), "test_w320": (te320, W_MAIN)}


def _audit_single_stream(ds: str, ch: str, cohort: str) -> dict[str, Any]:
    tr_p, te_p, va_p = _stream_paths(ds, ch)
    tr_cols, te_cols = list(pd.read_csv(tr_p, nrows=0).columns), list(pd.read_csv(te_p, nrows=0).columns)
    ts_col = "timestamp" if "timestamp" in tr_cols else None
    lbl_tr = next((c for c in ("is_anomaly", "label", "labels") if c in tr_cols), None)
    lbl_te = next((c for c in ("is_anomaly", "label", "labels") if c in te_cols), None)
    tr_use = [c for c in (ts_col, lbl_tr, "feature_1" if ds == "PSM" else None) if c and c in tr_cols] or [tr_cols[0]]
    te_use = [c for c in (ts_col, lbl_te, "feature_1" if ds == "PSM" else None) if c and c in te_cols] or [te_cols[0]]
    tr_df, te_df = pd.read_csv(tr_p, usecols=tr_use, low_memory=False), pd.read_csv(te_p, usecols=te_use, low_memory=False)
    n_tr, n_te = int(len(tr_df)), int(len(te_df))
    sp = _split_indices(n_tr, n_te)

    y_te = (te_df[lbl_te].to_numpy() > 0).astype(np.int64) if lbl_te else np.zeros(n_te, dtype=np.int64)
    y_post = y_te[W_MAIN - 1 :]
    segs = _fast_segs(y_post)
    tr_pos = int((tr_df[lbl_tr].to_numpy() > 0).sum()) if lbl_tr else 0

    val_info: dict[str, Any] = {"exists": bool(va_p.exists())}
    if va_p.exists():
        vc = list(pd.read_csv(va_p, nrows=0).columns)
        vl = next((c for c in ("is_anomaly", "label", "labels") if c in vc), None)
        vd = pd.read_csv(va_p, usecols=[c for c in ("timestamp" if "timestamp" in vc else None, vl) if c] or [vc[0]], low_memory=False)
        vp = int((vd[vl].to_numpy() > 0).sum()) if vl else None
        val_info.update({"rows": int(len(vd)), "pos_labels": vp, "train_eq_val_minus_pos": bool(vp is not None and len(vd) - vp == n_tr)})

    tr_ts, ts_kind, tr_ex = _parse_ts_col(tr_df[ts_col]) if ts_col else (None, "none", [])
    te_ts, _, te_ex = _parse_ts_col(te_df[ts_col]) if ts_col else (None, "none", [])
    is_off = bool(ds in OFFICIAL_SEPARATE)
    rec: dict[str, Any] = {
        "dataset": ds, "channel": ch, "stream": f"{ds}:{ch}", "cohort": cohort, "is_official_separate": is_off,
        "n_train": n_tr, "n_test": n_te, "n_cal": sp["n_cal"], "n_fit": sp["n_fit"],
        "train_pos_labels": tr_pos, "n_events_post": int(len(segs)),
        "anom_prev_post": float(y_post.mean()) if len(y_post) else 0.0,
        "ts_kind": ts_kind, "tr_ts_range_raw": tr_ex, "te_ts_range_raw": te_ex, "val_csv": val_info,
    }
    if tr_ts is not None and te_ts is not None:
        tr_ts_arr, te_ts_arr = np.asarray(tr_ts, dtype=np.float64), np.asarray(te_ts, dtype=np.float64)
        tr_min, tr_max, te_min, te_max = float(tr_ts_arr.min()), float(tr_ts_arr.max()), float(te_ts_arr.min()), float(te_ts_arr.max())
        n_gt, n_in, n_after_max = int(np.sum(tr_ts_arr > te_min)), int(np.sum((tr_ts_arr >= te_min) & (tr_ts_arr <= te_max))), int(np.sum(tr_ts_arr > te_max))
        if is_off:
            cls = "separate_split_row_index"
        elif tr_max <= te_min:
            cls = "strictly_prospective"
        elif tr_min > te_max:
            cls = "inverted_zero_overlap"
        else:
            cls = "overlap"
        rec["chronology"] = {
            "classification": cls, "train_end_le_test_start": bool(tr_max <= te_min),
            "train_min_ts": tr_min, "train_max_ts": tr_max, "test_min_ts": te_min, "test_max_ts": te_max,
            "n_train_gt_test_min": n_gt, "frac_train_gt_test_min": float(n_gt / n_tr),
            "n_train_inside_test_span": n_in, "frac_train_inside_test_span": float(n_in / n_tr),
            "n_train_gt_test_max": n_after_max,
            "train_mono": _mono_stats(tr_ts_arr), "test_mono": _mono_stats(te_ts_arr),
        }
        te_d, tr_d = np.diff(te_ts_arr), np.diff(tr_ts_arr)
        dt_te = float(np.median(te_d[te_d > 0.0])) if np.any(te_d > 0.0) else 0.0
        dt_tr = float(np.median(tr_d[tr_d > 0.0])) if np.any(tr_d > 0.0) else 0.0
        dt_med = dt_te if dt_te > 0.0 else dt_tr
        tr_map, te_map = _make_starts_map(sp)
        seams: dict[str, Any] = {"dt_med_test": dt_te, "dt_med_train": dt_tr, "dt_med_used": dt_med}
        if dt_med > 0.0:
            for tag, mult in (("m1p5", 1.5), ("m2p5", 2.5)):
                s_tr = tr_d > (mult * dt_med)
                bp = {
                    "fit": int(s_tr[: max(0, sp["n_fit"] - 1)].sum()),
                    "sel_post_fit": int(s_tr[max(0, sp["n_fit"] - 1) : max(0, sp["n_fit"] + sp["n_sel_w"] - 1)].sum()),
                    "q_rem_tr": int(s_tr[max(0, sp["n_fit"] + sp["n_sel_w"] - 1) : max(0, sp["n_tr"] - 1)].sum()),
                    "cal_half": int(s_tr[max(0, sp["n_tr"] - 1) : max(0, sp["n_tr"] + sp["n_cal"] - 1)].sum()),
                    "hold_half": int(s_tr[max(0, sp["n_tr"] + sp["n_cal"] - 1) :].sum()),
                }
                seams[tag] = {"train": {**_seam_block_stats(tr_ts_arr, dt_med, mult, tr_map), "block_partition_seams": bp}, "test": _seam_block_stats(te_ts_arr, dt_med, mult, te_map)}
        rec["seams"] = seams
    else:
        rec["chronology"], rec["seams"] = {"classification": "no_timestamp"}, None
    return rec


def _agg_seams(recs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    wt = [r for r in recs if r["seams"] is not None]
    if not wt:
        return {"n_streams_with_ts": 0}
    tr_wins, te_wins = {}, {}
    for wk in ("fit_w64_all", "fit_tr64_strided", "fit_w320_all", "cal_w64_trail", "cal_w320", "hold_w64_trail", "hold_w320"):
        cr = sum(r["seams"][tag]["train"][wk]["crossed"] for r in wt)
        tot = sum(r["seams"][tag]["train"][wk]["total"] for r in wt)
        pcts = [r["seams"][tag]["train"][wk]["pct"] for r in wt if r["seams"][tag]["train"][wk]["total"] > 0]
        tr_wins[wk] = {
            "crossed_total": int(cr), "windows_total": int(tot), "pooled_pct": float(100.0 * cr / tot) if tot else 0.0,
            "stream_mean_pct": float(np.mean(pcts)) if pcts else 0.0, "stream_max_pct": float(np.max(pcts)) if pcts else 0.0,
            "n_streams_gt_1pct": int(sum(1 for p in pcts if p > 1.0)), "n_streams_gt_5pct": int(sum(1 for p in pcts if p > 5.0)),
        }
    for wk in ("test_w64_trail", "test_w320"):
        cr, tot = sum(r["seams"][tag]["test"][wk]["crossed"] for r in wt), sum(r["seams"][tag]["test"][wk]["total"] for r in wt)
        te_wins[wk] = {"crossed_total": int(cr), "windows_total": int(tot), "pooled_pct": float(100.0 * cr / tot) if tot else 0.0}
    bp_keys = ("fit", "sel_post_fit", "q_rem_tr", "cal_half", "hold_half")
    return {
        "n_streams_with_ts": len(wt),
        "n_streams_zero_seams_train": int(sum(1 for r in wt if r["seams"][tag]["train"]["n_seams_total"] == 0)),
        "n_streams_ge1_seam_train": int(sum(1 for r in wt if r["seams"][tag]["train"]["n_seams_total"] >= 1)),
        "n_streams_zero_seams_fit": int(sum(1 for r in wt if r["seams"][tag]["train"]["block_partition_seams"]["fit"] == 0)),
        "n_streams_zero_seams_fit_cal": int(sum(1 for r in wt if r["seams"][tag]["train"]["block_partition_seams"]["fit"] + r["seams"][tag]["train"]["block_partition_seams"]["cal_half"] == 0)),
        "n_streams_ge1_seam_test": int(sum(1 for r in wt if r["seams"][tag]["test"]["n_seams_total"] >= 1)),
        "total_seams_train": int(sum(r["seams"][tag]["train"]["n_seams_total"] for r in wt)),
        "total_seams_test": int(sum(r["seams"][tag]["test"]["n_seams_total"] for r in wt)),
        "block_partition_seams_sum": {k: int(sum(r["seams"][tag]["train"]["block_partition_seams"][k] for r in wt)) for k in bp_keys},
        "train_windows": tr_wins, "test_windows": te_wins,
    }


def _paired_contrast(s_avg: pd.DataFrame, focal: str, comp: str, metric: str, n_boot: int = 4000, seed: int = 42) -> dict[str, Any]:
    fdf, cdf = s_avg[s_avg["model"] == focal].set_index("stream"), s_avg[s_avg["model"] == comp].set_index("stream")
    common = fdf.index.intersection(cdf.index)
    if len(common) < 2 or metric not in fdf or metric not in cdf:
        return {"focal": focal, "comparator": comp, "metric": metric, "n_streams": int(len(common)), "skipped": True}
    a, b = fdf.loc[common, metric].to_numpy(float), cdf.loc[common, metric].to_numpy(float)
    ds = fdf.loc[common, "dataset"].to_numpy(str)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 2:
        return {"focal": focal, "comparator": comp, "metric": metric, "n_streams": int(ok.sum()), "skipped": True}
    a, b, ds = a[ok], b[ok], ds[ok]
    diff = a - b
    boot = np.random.default_rng(seed).choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    pw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rec = {
        "focal": DISP_ALL.get(focal, focal), "comparator": DISP_ALL.get(comp, comp),
        "focal_raw": focal, "comparator_raw": comp, "metric": metric, "n_streams": int(len(diff)),
        "mean_focal": float(a.mean()), "mean_comp": float(b.mean()),
        "mean_diff": float(diff.mean()), "median_diff": float(np.median(diff)),
        "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "p_wilcoxon": pw, "n_pos": int(np.sum(diff > 1e-12)), "n_neg": int(np.sum(diff < -1e-12)),
    }
    rec.update(hier_cluster_stats(diff, ds, n_boot=n_boot, seed=seed))
    return rec


def _apply_holm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grps: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if not r.get("skipped"):
            grps[(r["focal_raw"], r["metric"])].append(r)
    for grp in grps.values():
        for r, ph in zip(grp, _holm([float(g["p_wilcoxon"]) for g in grp])):
            r["p_holm"], r["family_size"] = float(ph), len(grp)
    return rows


def _subset_table(s_avg: pd.DataFrame, streams: set[str], models: tuple[str, ...]) -> list[dict[str, Any]]:
    sub = s_avg[s_avg["stream"].isin(streams)]
    cols = ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr")
    out: list[dict[str, Any]] = []
    for m in models:
        ms = sub[sub["model"] == m]
        if ms.empty:
            continue
        dm = ms.groupby("dataset")[[c for c in cols if c in ms]].mean()
        out.append({
            "model": DISP_ALL.get(m, m), "raw_model": m, "n_streams": int(ms["stream"].nunique()),
            "n_ranking_streams": int(ms.dropna(subset=["pauc_er_05"])["stream"].nunique()),
            "n_datasets": int(ms["dataset"].nunique()),
            **{c: float(ms[c].mean()) for c in cols if c in ms},
            **{f"macro_{c}": float(dm[c].mean()) for c in cols if c in ms},
        })
    return out


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"dataset": str, "channel": str})
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    return df


def _audit_3_sensitivity(recs: list[dict[str, Any]]) -> dict[str, Any]:
    eval_recs = [r for r in recs if r["cohort"] in ("Archive-118", "Holdout-131")]
    df_a, _, _ = _load_merged_suite("archive118")
    df_h, _, _ = _load_merged_suite("holdout131")
    sa_m = pd.concat([_stream_rule_table(df_a, "cal0.005"), _stream_rule_table(df_h, "cal0.005")], ignore_index=True)
    sa_s = pd.concat([_stream_rule_table(_load_csv(REPORTS / f"quotient_rev3_scale_sphere_{t}.csv"), "cal0.005") for t in ("arch118", "holdout131")], ignore_index=True)
    extra_s = ("QuotSphere_Fixed1e3", "NoSphere_ScaleNorm", "NoSphere_TraceNorm", "NoSphere_SharedAlpha")
    sa_all = pd.concat([sa_m[sa_m["model"].isin(KEY_SENS_MODELS)], sa_s[sa_s["model"].isin(extra_s)]], ignore_index=True)
    models = KEY_SENS_MODELS + extra_s

    off_s = {r["stream"] for r in eval_recs if r["is_official_separate"]}
    cur_s = {r["stream"] for r in eval_recs if not r["is_official_separate"]}
    inv_s = {r["stream"] for r in eval_recs if r["chronology"]["classification"] in ("inverted_zero_overlap", "overlap")}
    no_inv_s = {r["stream"] for r in eval_recs if r["stream"] not in inv_s}
    c_fit15 = {r["stream"] for r in eval_recs if (not r["is_official_separate"]) and r["seams"] and r["seams"]["m1p5"]["train"]["block_partition_seams"]["fit"] == 0}
    c_tr15 = {r["stream"] for r in eval_recs if (not r["is_official_separate"]) and r["seams"] and r["seams"]["m1p5"]["train"]["n_seams_total"] == 0}
    c_tr25 = {r["stream"] for r in eval_recs if (not r["is_official_separate"]) and r["seams"] and r["seams"]["m2p5"]["train"]["n_seams_total"] == 0}
    gt5_w64 = {r["stream"] for r in eval_recs if (not r["is_official_separate"]) and r["seams"] and r["seams"]["m1p5"]["train"]["fit_w64_all"]["pct"] > 5.0}
    subsets = {
        "official_separate": sorted(off_s), "label_curated": sorted(cur_s),
        "excluding_inverted_or_overlap": sorted(no_inv_s),
        "curated_zero_seams_train_1p5x": sorted(c_tr15), "curated_ge1_seam_train_1p5x": sorted(cur_s - c_tr15),
        "curated_zero_seams_fit_1p5x": sorted(c_fit15), "curated_ge1_seam_fit_1p5x": sorted(cur_s - c_fit15),
        "curated_zero_seams_train_2p5x": sorted(c_tr25), "curated_ge1_seam_train_2p5x": sorted(cur_s - c_tr25),
        "curated_fit_w64_le5pct_1p5x": sorted(cur_s - gt5_w64), "curated_fit_w64_gt5pct_1p5x": sorted(gt5_w64),
    }
    comps_std = ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "NCAD", "Centered_CATCH", "NoSphere_ScaleNorm", "NoSphere_SharedAlpha")
    return {
        "subset_counts": {k: len(v) for k, v in subsets.items()},
        "official_datasets": sorted({r["dataset"] for r in eval_recs if r["is_official_separate"]}),
        "label_curated_datasets": sorted({r["dataset"] for r in eval_recs if not r["is_official_separate"]}),
        "inverted_or_overlap_excluded": sorted(inv_s),
        "tables_cal005": {k: _subset_table(sa_all, set(v), models) for k, v in subsets.items()},
        "paired_official_only": _apply_holm([_paired_contrast(sa_all[sa_all["stream"].isin(off_s)], "Control_QuotientGaussian", c, m) for m in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr") for c in models if c not in ("Control_QuotientGaussian", "QuotSphere_Fixed1e3")]),
        "paired_curated_zero_seam_1p5x": _apply_holm([_paired_contrast(sa_all[sa_all["stream"].isin(c_tr15)], "Control_QuotientGaussian", c, m) for m in ("pauc_er_05", "pauc_er_01", "test_fpr") for c in comps_std]),
        "paired_excluding_inverted_overlap": _apply_holm([_paired_contrast(sa_all[sa_all["stream"].isin(no_inv_s)], "Control_QuotientGaussian", c, m) for m in ("pauc_er_05", "pauc_er_01", "test_fpr") for c in comps_std]),
    }


def _audit_4_scale_sphere() -> dict[str, Any]:
    ctrl_j = json.loads((REPORTS / "quotient_rev3_controls.json").read_text(encoding="utf-8"))
    dsel = ctrl_j["exp_a_scale_controlled_sphere"]["dev19_selection"]
    mets, suites_out = ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "test_fpr"), {}
    for su, fn, mk in (("archive118", "quotient_rev3_scale_sphere_arch118.csv", "macro9"), ("holdout131", "quotient_rev3_scale_sphere_holdout131.csv", "macro3")):
        df = _load_csv(REPORTS / fn)
        rc, sa, means = df[df["rule"] == "cal0.005"], _stream_rule_table(df, "cal0.005"), {}
        for arm in REV3_SCALE_ARMS:
            sub, rsub = sa[sa["model"] == arm], rc[rc["model"] == arm]
            dm = sub.groupby("dataset")[list(mets)].mean()
            means[arm] = {
                **{m: float(sub[m].mean()) for m in mets},
                f"{mk}_pauc_er_05": float(dm["pauc_er_05"].mean()), f"{mk}_pauc_er_01": float(dm["pauc_er_01"].mean()),
                "mean_cov_trace": float(rsub["cov_trace"].mean()), "mean_cov_trace_over_d": float(rsub["cov_trace_over_d"].mean()),
                "mean_reg_u_eff": float(rsub["reg_u_eff"].mean()), "max_score_all": float(rsub["max_score_all"].max()),
            }
        base, top, gain_ret = means["NoSphere_Fixed1e3"], means["QuotSphere_Fixed1e3"], {}
        for arm in ("NoSphere_ScaleNorm", "NoSphere_TraceNorm", "NoSphere_SharedAlpha", "NoSphere_Matched31e3", "UnitSphere_ScaleNorm", "UnitSphere_SharedAlpha", "QuotSphere_ScaleNorm", "QuotSphere_SharedAlpha"):
            gain_ret[arm] = {m: {"gain_retained_pct": 100.0 * (means[arm][m] - base[m]) / (top[m] - base[m]), "gap_remaining_pct": 100.0 * (top[m] - means[arm][m]) / (top[m] - base[m])} for m in ("pauc_er_05", "pauc_er_01", f"{mk}_pauc_er_05", "test_fpr") if abs(top[m] - base[m]) > 1e-12}
        suites_out[su] = {"n_streams": int(sa["stream"].nunique()), "arm_means": means, "gain_retained": gain_ret, "contrasts": _apply_holm([_paired_contrast(sa, f, c, m) for m in ("pauc_er_05", "pauc_er_01", "test_fpr", "pr_auc", "event_recall", "er_excess_perm") for f, c in REV3_CONTRAST_PAIRS])}
    ts = dsel["dev19_trace_stats"]
    return {
        "exact_code_formulas": {
            "source": "scripts/_quotient_rev3_helpers.py:67-87",
            "fixed": "u_eff = u_or_alpha (DEFAULT_U=1e-3; Matched31e3 uses MATCHED_NO_SPHERE_U=0.031)",
            "scale_norm": "u_eff = max(alpha * (tr(Sigma) / D), 1e-12)",
            "trace_norm": "u_eff = max(u * tr(Sigma), 1e-12) with u=1e-3",
            "shared_alpha": "scale_norm with alpha_shared = 1e-3 / (mean_dev19 tr(Sigma_QuotSphere) / 32)",
            "matched31e3_explanation": f"Dev-19 mean tr(Sigma_NoSphere)={ts['NoSphere']['mean_cov_trace']:.6f} (D=31, tr/D={ts['NoSphere']['mean_cov_trace_over_d']:.6f}), so 1e-3*tr={1e-3*ts['NoSphere']['mean_cov_trace']:.6f} (~0.031). Ratio tr/D NoSphere/QuotSphere={ts['NoSphere']['mean_cov_trace_over_d']/ts['QuotSphere']['mean_cov_trace_over_d']:.4f}x.",
        },
        "dev19_selection": {"alpha_star": dsel["alpha_star"], "alpha_shared": dsel["alpha_shared"], "dev19_trace_stats": ts},
        "suites": suites_out,
    }


def _audit_5_failures_and_window(recs: list[dict[str, Any]]) -> dict[str, Any]:
    rby = {r["stream"]: r for r in recs}
    df_249 = pd.concat([_load_merged_suite("archive118")[0], _load_merged_suite("holdout131")[0]], ignore_index=True)
    tfpr_out: dict[str, Any] = {}
    for rule in ("cal0.005", "SPOT"):
        qz = _stream_rule_table(df_249, rule)
        qz = qz[qz["model"] == "Control_QuotientGaussian"]
        vals = qz["test_fpr"].to_numpy(float)
        fails = []
        for row in qz[qz["test_fpr"] > 0.05].sort_values("test_fpr", ascending=False).to_dict("records"):
            rr = rby[str(row["stream"])]
            se = rr["seams"]
            fails.append({
                "cohort": rr["cohort"], "dataset": rr["dataset"], "channel": rr["channel"], "stream": rr["stream"],
                "n_cal": rr["n_cal"], "hFPR": float(row["hold_fpr"]), "tFPR": float(row["test_fpr"]),
                "anomaly_prevalence": rr["anom_prev_post"], "n_events": rr["n_events_post"],
                "seam_count_train_1p5x": se["m1p5"]["train"]["n_seams_total"] if se else None,
                "seam_count_train_2p5x": se["m2p5"]["train"]["n_seams_total"] if se else None,
                "seam_count_fit_1p5x": se["m1p5"]["train"]["block_partition_seams"]["fit"] if se else None,
                "is_inverted_or_overlap": bool(rr["chronology"]["classification"] in ("inverted_zero_overlap", "overlap")),
                "chrono_classification": rr["chronology"]["classification"],
            })
        tfpr_out[rule] = {
            "n_streams": int(len(vals)),
            "summary": {
                "min": float(vals.min()), "p10": float(np.percentile(vals, 10)), "p25": float(np.percentile(vals, 25)),
                "median": float(np.median(vals)), "p75": float(np.percentile(vals, 75)), "p90": float(np.percentile(vals, 90)),
                "p95": float(np.percentile(vals, 95)), "mean": float(vals.mean()), "max": float(vals.max()),
                "n_le_0p5pct": int((vals <= 0.005).sum()), "n_le_1pct": int((vals <= 0.01).sum()),
                "n_le_5pct": int((vals <= 0.05).sum()), "n_gt_5pct": int((vals > 0.05).sum()),
            },
            "streams_gt_5pct": fails,
        }
    df_w = _load_csv(REPORTS / "quotient_rev3_window_dev19.csv")
    ctrl_j = json.loads((REPORTS / "quotient_rev3_controls.json").read_text(encoding="utf-8"))
    lat_w = {int(r["win_len"]): r for r in ctrl_j["exp_b_window_sensitivity_dev19"]["latency_k9"]}
    step_w: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in ctrl_j["exp_b_window_sensitivity_dev19"]["step_recovery_agg"]:
        step_w[int(r["win_len"])].append(r)
    w_cols = ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "seed_time_s")
    spot_pr = df_w[df_w["rule"] == "SPOT"].groupby(["stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    w_sweep = {}
    for rule in ("cal0.005", "SPOT"):
        sub_r = df_w[df_w["rule"] == rule].drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["stream", "seed", "model"], how="left")
        sa_w = _stream_rule_table(df_w, rule)
        rows_w = []
        for wl in (32, 64, 128, 256):
            arm = f"QuotZCA_W{wl}"
            sm, smed = sa_w[sa_w["model"] == arm], sub_r[sub_r["model"] == arm].groupby("seed")[list(w_cols)].mean()
            rows_w.append({
                "win_len": wl, "model": arm, "n_streams": int(sm["stream"].nunique()),
                "batch1_gpu_ms": lat_w[wl].get("gpu_mean_ms"), "batch1_cpu_1t_ms": lat_w[wl].get("cpu_1t_mean_ms"),
                "recovery_horizon": lat_w[wl].get("exact_step_recovery_horizon"), "step_recovery_agg": step_w.get(wl, []),
                **{c: {"mean": float(sm[c].mean()), "seed_std": float(smed[c].std(ddof=1)), "stream_std": float(sm[c].std(ddof=1)), "per_seed": {str(int(k)): float(v) for k, v in smed[c].items()}} for c in w_cols},
            })
        w_sweep[rule] = rows_w
    lat_j = json.loads((REPORTS / "quotient_memory_probes_latency.json").read_text(encoding="utf-8"))
    qz_l = {r["model"]: r for r in lat_j["latency_memory_k9"]["quotient_models"]}["Control_QuotientGaussian"]
    tn_l = {r["model"]: r for r in lat_j["latency_memory_k9"]["imported_reference_models"]}["Centered-TimesNet"]
    cv = ctrl_j["exp_a_scale_controlled_sphere"]["global_score_ceiling_verification"]
    return {
        "quotient_zca_tfpr_249": tfpr_out, "dev19_window_sweep": w_sweep,
        "latency_speedup_vs_timesnet": {
            "quot_zca_cpu_1t_mean_ms": qz_l["cpu_1t_mean_ms"], "timesnet_cpu_1t_mean_ms": tn_l["cpu_1t_mean_ms"],
            "cpu_1t_mean_speedup_x": float(tn_l["cpu_1t_mean_ms"] / qz_l["cpu_1t_mean_ms"]),
            "quot_zca_cpu_1t_median_ms": qz_l["cpu_1t_median_ms"], "timesnet_cpu_1t_median_ms": tn_l["cpu_1t_median_ms"],
            "cpu_1t_median_speedup_x": float(tn_l["cpu_1t_median_ms"] / qz_l["cpu_1t_median_ms"]),
            "quot_zca_gpu_mean_ms": qz_l["gpu_mean_ms"], "timesnet_gpu_mean_ms": tn_l["gpu_mean_ms"],
            "gpu_mean_speedup_x": float(tn_l["gpu_mean_ms"] / qz_l["gpu_mean_ms"]),
        },
        "score_ceiling_verification": {**cv, "pct_of_theoretical_ceiling": float(100.0 * cv["global_max_observed"] / cv["theoretical_ceiling_1e3"])},
    }


def main() -> None:
    recs = [_audit_single_stream(ds, ch, lbl) for lbl, key in (("Dev-19", "dev19"), ("Archive-118", "archive118"), ("Holdout-131", "holdout131")) for ds, ch in _discover_suite_streams(key)]
    assert len(recs) == 268, f"Expected 268 streams, got {len(recs)}"
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_ds[r["dataset"]].append(r)
    ds_chron = {}
    for ds, dr in sorted(by_ds.items()):
        cc: dict[str, int] = defaultdict(int)
        for r in dr:
            cc[r["chronology"]["classification"]] += 1
        ds_chron[ds] = {
            "n_streams": len(dr), "cohorts": {c: sum(1 for r in dr if r["cohort"] == c) for c in ("Dev-19", "Archive-118", "Holdout-131")},
            "is_official_separate": bool(ds in OFFICIAL_SEPARATE), "ts_kinds": sorted({r["ts_kind"] for r in dr}),
            "classification_counts": dict(cc),
            "train_backward_streams": sum(1 for r in dr if r["chronology"].get("train_mono", {}).get("n_backward", 0) > 0),
            "train_duplicate_streams": sum(1 for r in dr if r["chronology"].get("train_mono", {}).get("n_duplicate", 0) > 0),
            "test_backward_streams": sum(1 for r in dr if r["chronology"].get("test_mono", {}).get("n_backward", 0) > 0),
            "test_duplicate_streams": sum(1 for r in dr if r["chronology"].get("test_mono", {}).get("n_duplicate", 0) > 0),
            "val_csv_matches": [r["val_csv"] for r in dr if r["val_csv"]["exists"]],
            "seams_m1p5": _agg_seams(dr, "m1p5"), "seams_m2p5": _agg_seams(dr, "m2p5"),
        }
    flagged = [r for r in recs if r["chronology"]["classification"] in ("inverted_zero_overlap", "overlap")]
    mono = [
        {"stream": r["stream"], "cohort": r["cohort"], "train_mono": r["chronology"]["train_mono"], "test_mono": r["chronology"]["test_mono"]}
        for r in recs if any(r["chronology"].get(k, {}).get(f, 0) > 0 for k in ("train_mono", "test_mono") for f in ("n_backward", "n_duplicate"))
    ]
    eval_r = [r for r in recs if r["cohort"] in ("Archive-118", "Holdout-131")]
    cur_all, cur_ev = [r for r in recs if not r["is_official_separate"]], [r for r in eval_r if not r["is_official_separate"]]
    psm_f1 = {sp: [float(v) for v in (pd.read_csv(DATA_ROOT / "PSM" / f"PSM_{sp}.csv", usecols=["feature_1"])["feature_1"].iloc[[0, -1]])] for sp in ("train", "val", "test")}
    payload = {
        "meta": {"script": "scripts/audit_rev4_temporal_and_stats.py", "cpu_only": True, "n_streams_total": len(recs), "n_datasets": len(by_ds)},
        "audit_1_chronology": {
            "n_flagged_real_inverted_or_overlap": len(flagged),
            "n_official_separate_row_index": sum(1 for r in recs if r["chronology"]["classification"] == "separate_split_row_index"),
            "n_strictly_prospective_datetime": sum(1 for r in recs if r["chronology"]["classification"] == "strictly_prospective"),
            "flagged_streams": [{"stream": r["stream"], "dataset": r["dataset"], "channel": r["channel"], "cohort": r["cohort"], **r["chronology"], "tr_ts_range_raw": r["tr_ts_range_raw"], "te_ts_range_raw": r["te_ts_range_raw"]} for r in flagged],
            "psm_feature_1_counter_ranges": psm_f1,
            "official_split_note": "MSL/SMAP/SMD/PSM (82 streams: 10 Dev-19, 72 Arch-118) use synthetic 1-based integer row-index timestamp columns (not wall-clock); PSM feature_1 retains true minute counter with exact 17,568-row val gap; SMAP:G-7 test starts at 4015 (val=4014); SMD:machine-1-2 test starts at 3287 (val=3286).",
            "n_monotonicity_or_dup_issues": len(mono), "monotonicity_or_dup_issues": mono,
            "by_dataset": ds_chron,
        },
        "audit_2_seams": {
            "all_268_m1p5": _agg_seams(recs, "m1p5"), "all_268_m2p5": _agg_seams(recs, "m2p5"),
            "curated_all_186_m1p5": _agg_seams(cur_all, "m1p5"), "curated_all_186_m2p5": _agg_seams(cur_all, "m2p5"),
            "curated_eval_177_m1p5": _agg_seams(cur_ev, "m1p5"), "curated_eval_177_m2p5": _agg_seams(cur_ev, "m2p5"),
            "eval_curated_count": len(cur_ev), "eval_official_count": len(eval_r) - len(cur_ev),
            "exathlon_jitter_note": "Exathlon has 2,011 test gaps >1.5x dt_med (20.25% of test W=64 windows) vs only 5 >2.5x dt_med (0.051%), reflecting native ~2x sampling jitter; the other 9 non-metro curated datasets have 0 test gaps even at >1.5x.",
        },
        "audit_3_sensitivity": _audit_3_sensitivity(recs),
        "audit_4_scale_controlled_geometry": _audit_4_scale_sphere(),
        "audit_5_failures_and_window": _audit_5_failures_and_window(recs),
    }
    _atomic_write_json(payload, OUT_JSON)
    print(f"Wrote {OUT_JSON} cleanly ({len(recs)} streams, {len(flagged)} real inverted/overlap, {payload['audit_1_chronology']['n_strictly_prospective_datetime']} prospective, {payload['audit_1_chronology']['n_official_separate_row_index']} row-index).")


if __name__ == "__main__":
    main()
