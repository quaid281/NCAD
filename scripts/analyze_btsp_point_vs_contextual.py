#!/usr/bin/env python3
"""SMAP+MSL Point vs. Contextual Stratified Performance Breakdown for NeuralBTSP.

Loads the exact Table II Main-118 causal p99.5 multi-seed ({42, 123, 456}) results,
verifies 3-decimal parity against paper/BTSP Inspired NN/sections/tab_main_scale.tex,
evaluates strictly causal 5-block marginal point-anomaly controls on the 53 SMAP+MSL
streams, computes exact post-warmup analytical i.i.d. random chance and NLMS
circular-shift references per stratum, and outputs stratified metrics and statistical
contrasts (stream as the independent statistical unit).

Outputs:
  - reports/btsp_smap_msl_point_vs_contextual.csv
  - reports/btsp_smap_msl_point_vs_contextual.json
"""

from __future__ import annotations

import glob
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to avoid circular imports.
import src.models  # noqa: F401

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
NULL_BASELINES_CSV = REP / "btsp_r3_null_pauc_baselines.csv"
OUT_CSV = REP / "btsp_smap_msl_point_vs_contextual.csv"
OUT_JSON = REP / "btsp_smap_msl_point_vs_contextual.json"

SEEDS_3 = (42, 123, 456)
N_BOOT = 5000
BOOT_SEED = 42

TABLE2_MODELS = (
    "CA_NeuralBTSP_V2",
    "NeuralBTSP_Standalone",
    "NeuralDeltaFWP",
    "OnlineLOO_NLMS",
    "NeuralBTSP_NoPlast_Standalone",
    "NCAD",
    "DCdetector",
    "PCA-LinPred-LN",
    "AnomalyTransformer",
    "TimesNet",
    "CATCH",
    "TranAD",
)

MARGINAL_CONTROLS = (
    "Obs_MaxAbsZ",
    "Obs_L2Z",
    "Obs_Ch0_AbsZ",
)

ALL_MODELS = TABLE2_MODELS + MARGINAL_CONTROLS

# Ground-truth Main-118 values from paper/BTSP Inspired NN/sections/tab_main_scale.tex
TABLE2_EXPECTED: dict[str, dict[str, float]] = {
    "CA_NeuralBTSP_V2": {"exact_pauc_05": 0.851, "macro_pauc_05": 0.818, "exact_pauc_01": 0.662, "event_recall": 0.700, "f1": 0.053, "test_fpr_pct": 3.73, "hold_fpr_pct": 1.63},
    "NeuralBTSP_Standalone": {"exact_pauc_05": 0.825, "macro_pauc_05": 0.804, "exact_pauc_01": 0.626, "event_recall": 0.695, "f1": 0.082, "test_fpr_pct": 3.72, "hold_fpr_pct": 1.56},
    "NeuralDeltaFWP": {"exact_pauc_05": 0.862, "macro_pauc_05": 0.832, "exact_pauc_01": 0.662, "event_recall": 0.736, "f1": 0.060, "test_fpr_pct": 2.14, "hold_fpr_pct": 2.12},
    "OnlineLOO_NLMS": {"exact_pauc_05": 0.846, "macro_pauc_05": 0.838, "exact_pauc_01": 0.660, "event_recall": 0.708, "f1": 0.048, "test_fpr_pct": 2.02, "hold_fpr_pct": 1.79},
    "NeuralBTSP_NoPlast_Standalone": {"exact_pauc_05": 0.727, "macro_pauc_05": 0.658, "exact_pauc_01": 0.564, "event_recall": 0.765, "f1": 0.104, "test_fpr_pct": 22.77, "hold_fpr_pct": 8.18},
    "NCAD": {"exact_pauc_05": 0.597, "macro_pauc_05": 0.464, "exact_pauc_01": 0.344, "event_recall": 0.436, "f1": 0.037, "test_fpr_pct": 3.57, "hold_fpr_pct": 3.83},
    "DCdetector": {"exact_pauc_05": 0.437, "macro_pauc_05": 0.330, "exact_pauc_01": 0.260, "event_recall": 0.449, "f1": 0.081, "test_fpr_pct": 10.23, "hold_fpr_pct": 8.60},
    "PCA-LinPred-LN": {"exact_pauc_05": 0.422, "macro_pauc_05": 0.310, "exact_pauc_01": 0.246, "event_recall": 0.365, "f1": 0.028, "test_fpr_pct": 5.18, "hold_fpr_pct": 1.84},
    "AnomalyTransformer": {"exact_pauc_05": 0.353, "macro_pauc_05": 0.260, "exact_pauc_01": 0.182, "event_recall": 0.578, "f1": 0.127, "test_fpr_pct": 20.32, "hold_fpr_pct": 13.42},
    "TimesNet": {"exact_pauc_05": 0.325, "macro_pauc_05": 0.236, "exact_pauc_01": 0.176, "event_recall": 0.658, "f1": 0.176, "test_fpr_pct": 30.59, "hold_fpr_pct": 25.68},
    "CATCH": {"exact_pauc_05": 0.324, "macro_pauc_05": 0.257, "exact_pauc_01": 0.211, "event_recall": 0.595, "f1": 0.167, "test_fpr_pct": 27.42, "hold_fpr_pct": 24.56},
    "TranAD": {"exact_pauc_05": 0.322, "macro_pauc_05": 0.233, "exact_pauc_01": 0.187, "event_recall": 0.642, "f1": 0.158, "test_fpr_pct": 29.95, "hold_fpr_pct": 25.41},
}

CORE_METRIC_COLS = (
    "exact_pauc_05",
    "exact_pauc_01",
    "early64_pauc_05",
    "early64_er_op",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
)

PAIRED_CONTRASTS = (
    ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"),
    ("CA_NeuralBTSP_V2", "NeuralDeltaFWP"),
    ("CA_NeuralBTSP_V2", "OnlineLOO_NLMS"),
    ("CA_NeuralBTSP_V2", "NeuralBTSP_NoPlast_Standalone"),
    ("CA_NeuralBTSP_V2", "NCAD"),
    ("CA_NeuralBTSP_V2", "Obs_MaxAbsZ"),
    ("CA_NeuralBTSP_V2", "Obs_L2Z"),
    ("CA_NeuralBTSP_V2", "Obs_Ch0_AbsZ"),
    ("NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone"),
    ("NeuralBTSP_Standalone", "NCAD"),
    ("NeuralBTSP_Standalone", "Obs_MaxAbsZ"),
    ("NeuralBTSP_Standalone", "Obs_Ch0_AbsZ"),
    ("OnlineLOO_NLMS", "Obs_MaxAbsZ"),
    ("NCAD", "Obs_MaxAbsZ"),
)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if not math.isfinite(f) else f


def analytical_random_pauc(segs: list[tuple[int, int]], early_h: int = 64) -> dict[str, float]:
    """Exact expected normalized pAUC of an i.i.d. random detector given event lengths {L_m}."""
    if not segs:
        return {"ana_rand_05": float("nan"), "ana_rand_01": float("nan"), "ana_rand_e64": float("nan")}
    lens = np.array([max(1, int(b - a)) for a, b in segs], dtype=np.float64)
    lens_e64 = np.minimum(lens, float(early_h))

    def _exp(arr: np.ndarray, alpha: float) -> float:
        return float(np.mean(1.0 - (1.0 - (1.0 - alpha) ** (arr + 1.0)) / (alpha * (arr + 1.0))))

    return {
        "ana_rand_05": _exp(lens, 0.05),
        "ana_rand_01": _exp(lens, 0.01),
        "ana_rand_e64": _exp(lens_e64, 0.05),
    }


def load_table2_main118() -> pd.DataFrame:
    """Load exact Table II Main-118 rows (causal p99.5, seeds {42, 123, 456}) for all 12 models."""
    ca42 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv")
    r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2_a = r2[
        (r2["suite"] == "archive118")
        & (r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))
    ].copy()
    ca_all = pd.concat([ca42, r2_a], ignore_index=True).assign(model=lambda d: d["arm"])

    nb = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv").assign(model=lambda d: d["arm"])
    tn = pd.read_csv(REP / "tnnls_r5_timesnet_causal_archive118.csv").assign(model="TimesNet")

    def _load_ext(pattern: str) -> pd.DataFrame:
        paths = sorted(glob.glob(str(ROOT / pattern)))
        if not paths:
            raise FileNotFoundError(f"Missing CSV shards for pattern: {pattern}")
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        df = df[df["rule"] == "cal0.005"].copy()
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
        df["exact_pauc_05"] = df["pauc_er_05"]
        df["exact_pauc_01"] = df["pauc_er_01"]
        return df

    r6 = _load_ext("reports/r6_external_shard*.csv")
    r6 = r6[r6["model"] != "TimesNet"].copy()
    r7 = _load_ext("reports/r7_recent_ext_shard*.csv")

    keep_cols = ["model", "dataset", "stream", "seed", *CORE_METRIC_COLS]
    frames: list[pd.DataFrame] = []
    for part in (ca_all, nb, tn, r6, r7):
        sub = part.copy()
        for col in keep_cols:
            if col not in sub.columns:
                sub[col] = np.nan
        frames.append(sub[keep_cols])

    df_all = pd.concat(frames, ignore_index=True)
    df_all["seed"] = df_all["seed"].astype(int)
    df_all = df_all[df_all["seed"].isin(SEEDS_3)].copy()

    dups = int(df_all.duplicated(subset=["model", "stream", "seed"]).sum())
    if dups != 0:
        raise RuntimeError(f"Unexpected {dups} duplicate (model, stream, seed) rows in Main-118 loader.")
    return df_all


def verify_table2_parity(df_all: pd.DataFrame) -> dict[str, Any]:
    """Verify 3-decimal parity on Main-118 against paper/BTSP Inspired NN/sections/tab_main_scale.tex."""
    checks: list[dict[str, Any]] = []
    max_abs_err = 0.0
    all_pass = True
    for model in TABLE2_MODELS:
        sub = df_all[df_all["model"] == model]
        seeds_found = sorted(sub["seed"].unique().tolist())
        seed_counts = sub.groupby("stream")["seed"].nunique()
        s_avg = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        bm_avg = s_avg.groupby("dataset", as_index=False).mean(numeric_only=True)
        measured = {
            "exact_pauc_05": float(s_avg["exact_pauc_05"].mean()),
            "macro_pauc_05": float(bm_avg["exact_pauc_05"].mean()),
            "exact_pauc_01": float(s_avg["exact_pauc_01"].mean()),
            "event_recall": float(s_avg["event_recall"].mean()),
            "f1": float(s_avg["f1"].mean()),
            "test_fpr_pct": float(100.0 * s_avg["test_fpr"].mean()),
            "hold_fpr_pct": float(100.0 * s_avg["hold_fpr"].mean()),
        }
        expected = TABLE2_EXPECTED[model]
        diffs: dict[str, float] = {}
        row_ok = (len(s_avg) == 118) and (seeds_found == list(SEEDS_3)) and (int(seed_counts.min()) == 3)
        for key, exp_val in expected.items():
            dec = 2 if key.endswith("_pct") else 3
            rounded = round(measured[key], dec)
            diff = abs(rounded - exp_val)
            diffs[key] = float(diff)
            max_abs_err = max(max_abs_err, diff)
            if diff > 1e-9:
                row_ok = False
        all_pass = all_pass and row_ok
        checks.append({
            "model": model,
            "n_streams": int(len(s_avg)),
            "n_datasets": int(len(bm_avg)),
            "seeds": seeds_found,
            "min_seeds_per_stream": int(seed_counts.min()),
            "measured": measured,
            "expected": expected,
            "rounded_diffs": diffs,
            "pass": row_ok,
        })
    if not all_pass:
        failed = [c["model"] for c in checks if not c["pass"]]
        raise RuntimeError(f"Table II parity check FAILED for models: {failed}")
    return {"all_pass": all_pass, "max_rounded_abs_err": float(max_abs_err), "models": checks}


def compute_marginal_controls_and_nulls(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly causal 5-block marginal point-anomaly controls and exact nulls on 53 SMAP+MSL streams."""
    null_ref = pd.read_csv(NULL_BASELINES_CSV) if NULL_BASELINES_CSV.exists() else pd.DataFrame()
    null_lookup = (
        null_ref[null_ref["cohort"] == "Archive-118"].set_index("stream").to_dict(orient="index")
        if not null_ref.empty
        else {}
    )

    ctrl_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []
    max_ana_diff = 0.0

    for rec in manifest.to_dict(orient="records"):
        ds = str(rec["dataset"])
        ch = str(rec["chan_id"])
        stream = str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        va_w, te_w = sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w = len(va_w) // 2

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos = y_tl > 0.5
        nom = ~pos
        lens = [b - a for a, b in segs]

        ana = analytical_random_pauc(segs, early_h=64)
        nrec = null_lookup.get(stream, {})
        if "ana_rand_05" in nrec and np.isfinite(nrec["ana_rand_05"]):
            max_ana_diff = max(max_ana_diff, abs(ana["ana_rand_05"] - float(nrec["ana_rand_05"])))

        null_rows.append({
            "dataset": ds,
            "stream": stream,
            "k_channels": int(train.shape[1]),
            "n_events_post_warmup_check": int(len(segs)),
            "median_ev_len_check": float(np.median(lens)) if lens else float("nan"),
            "mean_ev_len_check": float(np.mean(lens)) if lens else float("nan"),
            "min_ev_len": int(min(lens)) if lens else 0,
            "max_ev_len": int(max(lens)) if lens else 0,
            **ana,
            "nlms_circ_05": float(nrec.get("nlms_circ_05", np.nan)),
            "nlms_circ_01": float(nrec.get("nlms_circ_01", np.nan)),
            "nlms_circ_e64": float(nrec.get("nlms_circ_e64", np.nan)),
            "max_ana_diff_vs_r3": float(max_ana_diff),
        })

        # Standardized trailing observations z_t (fit strictly on train[:n_fit]).
        z_cal = va_w[:n_cal_w, -1, :].astype(np.float64, copy=False)
        z_hold = va_w[n_cal_w:, -1, :].astype(np.float64, copy=False)
        z_te = te_w[:, -1, :].astype(np.float64, copy=False)

        score_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            "Obs_MaxAbsZ": (
                np.max(np.abs(z_cal), axis=1),
                np.max(np.abs(z_hold), axis=1),
                np.max(np.abs(z_te), axis=1),
            ),
            "Obs_L2Z": (
                np.linalg.norm(z_cal, axis=1),
                np.linalg.norm(z_hold, axis=1),
                np.linalg.norm(z_te, axis=1),
            ),
            "Obs_Ch0_AbsZ": (
                np.abs(z_cal[:, 0]),
                np.abs(z_hold[:, 0]),
                np.abs(z_te[:, 0]),
            ),
        }

        for cname, (c_raw, h_raw, t_raw) in score_specs.items():
            c_pt, h_pt, t_pt = _to_trailing_points(c_raw, h_raw, t_raw, len_va, len_test)
            th = float(_rate_threshold(c_pt, 0.005))
            pred = (t_pt > th).astype(np.int8)
            pauc = exact_pauc_er(t_pt, y_tl, segs, max_fprs=(0.05, 0.01))
            es = early_and_stratified_er(t_pt, y_tl, segs, th, early_windows=(64,))
            er, _ = _fast_event_stats(segs, pred)
            tp = int(np.sum((pred > 0) & pos))
            fp = int(np.sum((pred > 0) & nom))
            fn = int(np.sum((pred == 0) & pos))
            denom = 2 * tp + fp + fn
            f1 = float(2 * tp / denom) if denom > 0 else 0.0
            ctrl_rows.append({
                "model": cname,
                "dataset": ds,
                "stream": stream,
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "early64_pauc_05": float(es["early64_pauc_05"]),
                "early64_er_op": float(es["early64_er_op"]),
                "event_recall": float(er),
                "f1": f1,
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "hold_fpr": float(np.mean(h_pt > th)) if len(h_pt) else float("nan"),
            })

    if max_ana_diff > 1e-9:
        raise RuntimeError(f"Analytical random pAUC mismatch vs r3_null_pauc_baselines: {max_ana_diff:.3e}")
    return pd.DataFrame(ctrl_rows), pd.DataFrame(null_rows)


def _boot_ci_diff_indep(
    x: np.ndarray, y: np.ndarray, stat_fn: Any, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> tuple[float, float]:
    if len(x) < 2 or len(y) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(n_boot, len(x)))
    iy = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = stat_fn(x[ix], axis=1) - stat_fn(y[iy], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _boot_ci_paired(
    diffs: np.ndarray, stat_fn: Any, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> tuple[float, float]:
    if len(diffs) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    vals = stat_fn(diffs[idx], axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta in [-1, 1]; positive means x tends to exceed y."""
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    gt = float(np.sum(diff > 0))
    lt = float(np.sum(diff < 0))
    return (gt - lt) / float(len(x) * len(y))


def _unpaired_comparison(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    xv = x[np.isfinite(x)]
    yv = y[np.isfinite(y)]
    if len(xv) < 2 or len(yv) < 2:
        return {
            "n_point": int(len(xv)),
            "n_contextual": int(len(yv)),
            "point_mean": _clean_float(np.mean(xv)) if len(xv) else None,
            "contextual_mean": _clean_float(np.mean(yv)) if len(yv) else None,
            "diff_mean": None,
            "diff_mean_ci95": [None, None],
            "point_median": _clean_float(np.median(xv)) if len(xv) else None,
            "contextual_median": _clean_float(np.median(yv)) if len(yv) else None,
            "diff_median": None,
            "diff_median_ci95": [None, None],
            "cliffs_delta": None,
            "p_mannwhitney": None,
        }
    u_res = stats.mannwhitneyu(xv, yv, alternative="two-sided")
    m_lo, m_hi = _boot_ci_diff_indep(xv, yv, np.mean)
    md_lo, md_hi = _boot_ci_diff_indep(xv, yv, np.median)
    return {
        "n_point": int(len(xv)),
        "n_contextual": int(len(yv)),
        "point_mean": float(np.mean(xv)),
        "contextual_mean": float(np.mean(yv)),
        "diff_mean": float(np.mean(xv) - np.mean(yv)),
        "diff_mean_ci95": [m_lo, m_hi],
        "point_median": float(np.median(xv)),
        "contextual_median": float(np.median(yv)),
        "diff_median": float(np.median(xv) - np.median(yv)),
        "diff_median_ci95": [md_lo, md_hi],
        "cliffs_delta": _cliffs_delta(xv, yv),
        "p_mannwhitney": float(u_res.pvalue),
    }


def _paired_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff = av - bv
    if len(diff) < 2:
        return {
            "n_streams": int(len(diff)),
            "cand_mean": _clean_float(np.mean(av)) if len(av) else None,
            "base_mean": _clean_float(np.mean(bv)) if len(bv) else None,
            "diff_mean": None,
            "diff_mean_ci95": [None, None],
            "diff_median": None,
            "diff_median_ci95": [None, None],
            "win_rate": None,
            "p_wilcoxon": None,
        }
    if np.all(np.abs(diff) < 1e-12):
        p_wil = 1.0
    else:
        p_wil = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    m_lo, m_hi = _boot_ci_paired(diff, np.mean)
    md_lo, md_hi = _boot_ci_paired(diff, np.median)
    nz = diff[np.abs(diff) > 1e-12]
    win_rate = float(np.mean(nz > 0)) if len(nz) else 0.5
    return {
        "n_streams": int(len(diff)),
        "cand_mean": float(np.mean(av)),
        "base_mean": float(np.mean(bv)),
        "diff_mean": float(np.mean(diff)),
        "diff_mean_ci95": [m_lo, m_hi],
        "diff_median": float(np.median(diff)),
        "diff_median_ci95": [md_lo, md_hi],
        "win_rate": win_rate,
        "p_wilcoxon": p_wil,
    }


def _scope_filter(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "SMAP+MSL":
        return df
    return df[df["dataset"] == scope]


def _summary_row(
    scope: str, stratum: str, model: str, row_type: str, n_st: int,
    ana: tuple[float, float, float], ev_len: tuple[float, float], **vals: float,
) -> dict[str, Any]:
    nan = float("nan")
    return {
        "scope": scope, "stratum": stratum, "model": model, "row_type": row_type, "n_streams": n_st,
        "pauc_05_mean": vals.get("p05_m", nan), "pauc_05_median": vals.get("p05_md", nan),
        "pauc_01_mean": vals.get("p01_m", nan), "pauc_01_median": vals.get("p01_md", nan),
        "early64_pauc_05_mean": vals.get("e64_m", nan), "early64_pauc_05_median": vals.get("e64_md", nan),
        "early64_er_mean": vals.get("e64_er", nan),
        "event_recall_mean": vals.get("er_m", nan), "event_recall_median": vals.get("er_md", nan),
        "point_f1_mean": vals.get("f1_m", nan), "point_f1_median": vals.get("f1_md", nan),
        "test_fpr_pct_mean": vals.get("tfpr_m", nan), "test_fpr_pct_median": vals.get("tfpr_md", nan),
        "hold_fpr_pct_mean": vals.get("hfpr_m", nan), "hold_fpr_pct_median": vals.get("hfpr_md", nan),
        "excess_pauc_05_mean": vals.get("ex05_m", nan), "excess_pauc_01_mean": vals.get("ex01_m", nan),
        "excess_early64_05_mean": vals.get("exe64_m", nan),
        "ana_rand_05_mean": ana[0], "ana_rand_01_mean": ana[1], "ana_rand_e64_mean": ana[2],
        "median_ev_len_median": ev_len[0], "median_ev_len_mean": ev_len[1],
    }


def build_stratified_tables(stream_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Build tidy stratified summary table across (scope, stratum, model) plus null/reference rows."""
    rows: list[dict[str, Any]] = []
    for scope in ("SMAP+MSL", "SMAP", "MSL"):
        sub_scope = _scope_filter(stream_df, scope)
        meta_scope = _scope_filter(meta_df, scope)
        for stratum in ("point", "contextual", "mixed", "all"):
            s_cur = sub_scope if stratum == "all" else sub_scope[sub_scope["post_warmup_class"] == stratum]
            m_cur = meta_scope if stratum == "all" else meta_scope[meta_scope["post_warmup_class"] == stratum]
            if m_cur.empty:
                continue
            n_st = int(len(m_cur))
            ana = (float(m_cur["ana_rand_05"].mean()), float(m_cur["ana_rand_01"].mean()), float(m_cur["ana_rand_e64"].mean()))
            ev_len = (float(m_cur["median_event_len"].median()), float(m_cur["median_event_len"].mean()))

            for model in ALL_MODELS:
                mg = s_cur[s_cur["model"] == model]
                if mg.empty:
                    continue
                has_e64 = bool(mg["early64_pauc_05"].notna().any())
                rows.append(_summary_row(
                    scope, stratum, model, "control" if model in MARGINAL_CONTROLS else "model", n_st, ana, ev_len,
                    p05_m=float(mg["exact_pauc_05"].mean()), p05_md=float(mg["exact_pauc_05"].median()),
                    p01_m=float(mg["exact_pauc_01"].mean()), p01_md=float(mg["exact_pauc_01"].median()),
                    e64_m=float(mg["early64_pauc_05"].mean()) if has_e64 else float("nan"),
                    e64_md=float(mg["early64_pauc_05"].median()) if has_e64 else float("nan"),
                    e64_er=float(mg["early64_er_op"].mean()) if mg["early64_er_op"].notna().any() else float("nan"),
                    er_m=float(mg["event_recall"].mean()), er_md=float(mg["event_recall"].median()),
                    f1_m=float(mg["f1"].mean()), f1_md=float(mg["f1"].median()),
                    tfpr_m=float(100.0 * mg["test_fpr"].mean()), tfpr_md=float(100.0 * mg["test_fpr"].median()),
                    hfpr_m=float(100.0 * mg["hold_fpr"].mean()), hfpr_md=float(100.0 * mg["hold_fpr"].median()),
                    ex05_m=float(mg["excess_pauc_05"].mean()), ex01_m=float(mg["excess_pauc_01"].mean()),
                    exe64_m=float(mg["excess_early64_05"].mean()) if mg["excess_early64_05"].notna().any() else float("nan"),
                ))

            rows.append(_summary_row(
                scope, stratum, "Null_Analytical_IID", "null", n_st, ana, ev_len,
                p05_m=ana[0], p05_md=float(m_cur["ana_rand_05"].median()),
                p01_m=ana[1], p01_md=float(m_cur["ana_rand_01"].median()),
                e64_m=ana[2], e64_md=float(m_cur["ana_rand_e64"].median()),
                ex05_m=0.0, ex01_m=0.0, exe64_m=0.0,
            ))
            if m_cur["nlms_circ_05"].notna().any():
                rows.append(_summary_row(
                    scope, stratum, "Ref_CircularShift_NLMS", "reference", n_st, ana, ev_len,
                    p05_m=float(m_cur["nlms_circ_05"].mean()), p05_md=float(m_cur["nlms_circ_05"].median()),
                    p01_m=float(m_cur["nlms_circ_01"].mean()), p01_md=float(m_cur["nlms_circ_01"].median()),
                    e64_m=float(m_cur["nlms_circ_e64"].mean()), e64_md=float(m_cur["nlms_circ_e64"].median()),
                    ex05_m=float((m_cur["nlms_circ_05"] - m_cur["ana_rand_05"]).mean()),
                    ex01_m=float((m_cur["nlms_circ_01"] - m_cur["ana_rand_01"]).mean()),
                    exe64_m=float((m_cur["nlms_circ_e64"] - m_cur["ana_rand_e64"]).mean()),
                ))
    return pd.DataFrame(rows)


def compute_statistical_tests(stream_df: pd.DataFrame, meta_df: pd.DataFrame) -> dict[str, Any]:
    """Compute unpaired point-vs-contextual tests and within-class paired model contrasts."""
    between_metrics = (
        "exact_pauc_05",
        "exact_pauc_01",
        "early64_pauc_05",
        "excess_pauc_05",
        "excess_pauc_01",
        "excess_early64_05",
        "event_recall",
        "f1",
        "test_fpr",
        "hold_fpr",
    )
    between_class: dict[str, Any] = {}
    for scope in ("SMAP+MSL", "SMAP", "MSL"):
        sub_s = _scope_filter(stream_df, scope)
        by_model: dict[str, Any] = {}
        for model in ALL_MODELS:
            mg = sub_s[sub_s["model"] == model]
            pt = mg[mg["post_warmup_class"] == "point"]
            cx = mg[mg["post_warmup_class"] == "contextual"]
            by_model[model] = {
                col: _unpaired_comparison(
                    pt[col].to_numpy(dtype=np.float64),
                    cx[col].to_numpy(dtype=np.float64),
                )
                for col in between_metrics
            }
        between_class[scope] = by_model

    # Event-length and analytical chance confound tests between point and contextual streams.
    meta_tests: dict[str, Any] = {}
    meta_cols = (
        "median_event_len",
        "mean_ev_len_check",
        "ana_rand_05",
        "ana_rand_01",
        "ana_rand_e64",
        "nlms_circ_05",
        "nlms_circ_01",
        "max_abs_z_anom",
        "in_train_range_frac",
    )
    for scope in ("SMAP+MSL", "SMAP", "MSL"):
        ms = _scope_filter(meta_df, scope)
        pt_m = ms[ms["post_warmup_class"] == "point"]
        cx_m = ms[ms["post_warmup_class"] == "contextual"]
        meta_tests[scope] = {
            col: _unpaired_comparison(
                pt_m[col].to_numpy(dtype=np.float64),
                cx_m[col].to_numpy(dtype=np.float64),
            )
            for col in meta_cols
            if col in ms.columns
        }

    # Within-class paired contrasts across identical streams.
    paired_metrics = ("exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "f1", "test_fpr")
    within_paired: dict[str, Any] = {}
    for scope in ("SMAP+MSL", "SMAP", "MSL"):
        sub_s = _scope_filter(stream_df, scope)
        within_paired[scope] = {}
        for stratum in ("point", "contextual", "all"):
            cur = sub_s if stratum == "all" else sub_s[sub_s["post_warmup_class"] == stratum]
            contrasts: list[dict[str, Any]] = []
            for cand, base in PAIRED_CONTRASTS:
                ca = cur[cur["model"] == cand].set_index("stream")
                ba = cur[cur["model"] == base].set_index("stream")
                common = ca.index.intersection(ba.index)
                if len(common) < 2:
                    continue
                mres = {
                    col: _paired_comparison(
                        ca.loc[common, col].to_numpy(dtype=np.float64),
                        ba.loc[common, col].to_numpy(dtype=np.float64),
                    )
                    for col in paired_metrics
                }
                contrasts.append({"cand": cand, "base": base, "metrics": mres})
            within_paired[scope][stratum] = contrasts

    return {
        "between_class_point_vs_contextual": between_class,
        "class_physical_and_chance_confounds": meta_tests,
        "within_class_paired_contrasts": within_paired,
    }


def _print_console_summary(tab_df: pd.DataFrame, stats_dict: dict[str, Any]) -> None:
    print("\n=== SMAP+MSL Combined: Point (n=36) vs. Contextual (n=15) vs. Mixed (n=2) ===", flush=True)
    for stratum in ("point", "contextual", "mixed"):
        sub = tab_df[(tab_df["scope"] == "SMAP+MSL") & (tab_df["stratum"] == stratum)]
        if sub.empty:
            continue
        n_st = int(sub["n_streams"].iloc[0])
        print(f"\n--- SMAP+MSL [{stratum}] (n={n_st}) ---", flush=True)
        hdr = f"{'Model':30s} {'p05':>6s} {'ex05':>7s} {'p01':>6s} {'ex01':>7s} {'e64p5':>6s} {'ER':>6s} {'F1':>6s} {'tFPR%':>6s} {'hFPR%':>6s}"
        print(hdr, flush=True)
        for r in sub.to_dict(orient="records"):
            def _f(v: float, fmt: str) -> str:
                return f"{v:{fmt}}" if np.isfinite(v) else f"{'--':>{fmt.split('.')[0].lstrip('+')}}"
            print(
                f"{r['model']:30s} {_f(r['pauc_05_mean'], '6.3f')} {_f(r['excess_pauc_05_mean'], '+7.3f')} "
                f"{_f(r['pauc_01_mean'], '6.3f')} {_f(r['excess_pauc_01_mean'], '+7.3f')} "
                f"{_f(r['early64_pauc_05_mean'], '6.3f')} {_f(r['event_recall_mean'], '6.3f')} "
                f"{_f(r['point_f1_mean'], '6.3f')} {_f(r['test_fpr_pct_mean'], '6.2f')} {_f(r['hold_fpr_pct_mean'], '6.2f')}",
                flush=True,
            )

    print("\n=== Key Between-Class Stats (SMAP+MSL, Point minus Contextual) ===", flush=True)
    bc = stats_dict["between_class_point_vs_contextual"]["SMAP+MSL"]
    for m in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NCAD", "Obs_MaxAbsZ", "Obs_Ch0_AbsZ"):
        d5 = bc[m]["exact_pauc_05"]
        e5 = bc[m]["excess_pauc_05"]
        d1 = bc[m]["exact_pauc_01"]
        print(
            f"{m:24s} | p05: {d5['point_mean']:.3f} vs {d5['contextual_mean']:.3f} (diff={d5['diff_mean']:+.3f}, p={d5['p_mannwhitney']:.3f}) "
            f"| ex05: {e5['point_mean']:+.3f} vs {e5['contextual_mean']:+.3f} (diff={e5['diff_mean']:+.3f}, p={e5['p_mannwhitney']:.3f}) "
            f"| p01: {d1['point_mean']:.3f} vs {d1['contextual_mean']:.3f} (p={d1['p_mannwhitney']:.3f})",
            flush=True,
        )


def main() -> None:
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"Missing class manifest: {MANIFEST_CSV}")
    manifest = pd.read_csv(MANIFEST_CSV)
    if len(manifest) != 53:
        raise RuntimeError(f"Expected 53 SMAP+MSL streams in manifest, found {len(manifest)}.")

    df_main118 = load_table2_main118()
    parity = verify_table2_parity(df_main118)
    print(f"[PARITY] Table II Main-118 parity PASSED across all 12 models (max rounded abs err = {parity['max_rounded_abs_err']:.4f}).", flush=True)

    # Filter to the 53 SMAP+MSL streams and average seeds {42, 123, 456} within each stream.
    sm_raw = df_main118[df_main118["stream"].isin(manifest["stream"])].copy()
    for model in TABLE2_MODELS:
        msub = sm_raw[sm_raw["model"] == model]
        scnt = msub.groupby("stream")["seed"].nunique()
        if len(scnt) != 53 or int(scnt.min()) != 3 or int(scnt.max()) != 3:
            raise RuntimeError(f"Model {model} missing SMAP/MSL streams or seeds: n={len(scnt)}, seeds=[{scnt.min()},{scnt.max()}].")

    sm_stream = (
        sm_raw.groupby(["model", "dataset", "stream"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["seed"])
    )

    ctrl_df, null_df = compute_marginal_controls_and_nulls(manifest)
    meta_df = manifest.merge(null_df, on=["dataset", "stream"], how="inner")
    if len(meta_df) != 53:
        raise RuntimeError(f"Meta merge failed: expected 53 rows, got {len(meta_df)}.")

    # Verify manifest event counts match direct mTSBench post-warmup check.
    ev_mismatch = int((meta_df["n_events_post_warmup"] != meta_df["n_events_post_warmup_check"]).sum())
    if ev_mismatch != 0:
        raise RuntimeError(f"Event count mismatch between manifest and mTSBench on {ev_mismatch} streams.")

    stream_all = pd.concat([sm_stream, ctrl_df], ignore_index=True)
    stream_all = stream_all.merge(
        meta_df[["stream", "post_warmup_class", "nasa_classes", "median_event_len", "ana_rand_05", "ana_rand_01", "ana_rand_e64", "nlms_circ_05", "nlms_circ_01", "nlms_circ_e64"]],
        on="stream",
        how="left",
    )
    stream_all["excess_pauc_05"] = stream_all["exact_pauc_05"] - stream_all["ana_rand_05"]
    stream_all["excess_pauc_01"] = stream_all["exact_pauc_01"] - stream_all["ana_rand_01"]
    stream_all["excess_early64_05"] = stream_all["early64_pauc_05"] - stream_all["ana_rand_e64"]

    tab_df = build_stratified_tables(stream_all, meta_df)
    stats_dict = compute_statistical_tests(stream_all, meta_df)

    counts_by_scope = {
        scope: _scope_filter(meta_df, scope)["post_warmup_class"].value_counts().to_dict()
        for scope in ("SMAP+MSL", "SMAP", "MSL")
    }
    mixed_streams = meta_df[meta_df["post_warmup_class"] == "mixed"][
        ["dataset", "stream", "nasa_classes", "n_events_raw", "n_events_post_warmup", "median_event_len", "ana_rand_05", "ana_rand_01", "ana_rand_e64"]
    ].to_dict(orient="records")

    payload: dict[str, Any] = {
        "metadata": {
            "seeds": list(SEEDS_3),
            "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "rule": "causal X_cal p99.5 cutoff (strict >), trailing point alignment, stream as statistical unit",
            "n_smap_msl_streams": 53,
            "counts_by_scope_and_class": counts_by_scope,
            "mixed_streams": mixed_streams,
            "marginal_controls_spec": (
                "Deterministic pointwise scores on identical X_tr-standardized trailing points z_t "
                "(va_w[:, -1, :], te_w[:, -1, :]), evaluated with identical 64-step cal/hold gap, "
                "causal p99.5 cutoff, and exact_pauc_er: Obs_MaxAbsZ = max_k |z_{t,k}|, "
                "Obs_L2Z = ||z_t||_2, Obs_Ch0_AbsZ = |z_{t,0}| (continuous telemetry channel 0)."
            ),
        },
        "table2_parity_audit": parity,
        "stratified_summary": tab_df.to_dict(orient="records"),
        "statistics": stats_dict,
        "per_stream_metadata": meta_df.to_dict(orient="records"),
        "per_stream_metrics": stream_all.to_dict(orient="records"),
    }

    atomic_write_csv(tab_df, OUT_CSV)
    atomic_write_json(payload, OUT_JSON)
    _print_console_summary(tab_df, stats_dict)
    print(f"\n[DONE] Wrote {OUT_CSV.relative_to(ROOT)} ({len(tab_df)} rows) and {OUT_JSON.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
