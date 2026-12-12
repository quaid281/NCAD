#!/usr/bin/env python3
"""Unified R8 Statistical Audit: MSPC Controls, Dataset-Level Sensitivity, Calibration, Drift & Holdout Baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tnnls_revision.common_eval import atomic_write_json
from scripts.tnnls_revision.r6_audit.analyze_and_plot_r6 import (
    _load_shards,
    _stream_frame,
    _summarize_frame,
)
from scripts.tnnls_revision.run_path_a_dev19_and_unified_audit import _bh_adjust
from scripts.tnnls_revision.run_r4_audit_experiments import _boot_ci, _wilcoxon_p
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import (
    _exact_signflip_p,
    _paired_summary,
)

MSPC_CONTROLS = (
    "MSPC_MEWMA_lam0015",
    "MSPC_MEWMA_lam020",
    "MSPC_MEWMA_128d_lam0015",
    "MSPC_CUSUM_k05_Max",
    "MSPC_CUSUM_k05_Softmax",
    "MSPC_CUSUM_k10_Max",
    "MSPC_Hotelling_T2",
    "Lite_128Dial_Unclamped_EWMA",
)

P_METRICS = (
    "pauc_er_05",
    "pauc_er_01",
    "event_recall",
    "er_excess_perm",
    "f1",
    "test_fpr",
    "hold_fpr",
    "mean_delay",
)


def _check_anchor_parity(mspc_df: pd.DataFrame, r7_sum: dict[str, Any]) -> dict[str, Any]:
    """Compare R8 archive anchor runs (`Lite_128Dial_RelTrans`, `Lite_ZCA_Softmax`) against R7."""
    out: dict[str, Any] = {}
    max_diff = 0.0
    for mod in ("Lite_128Dial_RelTrans", "Lite_ZCA_Softmax"):
        out[mod] = {}
        for rule in ("SPOT", "cal0.005"):
            s_r8 = _summarize_frame(_stream_frame(mspc_df, mod, rule))
            s_r7 = r7_sum["models"][mod][rule]
            diffs = {}
            for m in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1"):
                d = abs(float(s_r8[m]) - float(s_r7[m]))
                diffs[m] = {"r8": float(s_r8[m]), "r7": float(s_r7[m]), "abs_diff": d}
                if m in ("pauc_er_05", "event_recall"):
                    max_diff = max(max_diff, d)
            out[mod][rule] = diffs
    out["max_primary_abs_diff"] = max_diff
    return out


def _summarize_mspc(mspc_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize all MSPC models and BH-adjusted paired contrasts vs. `Lite_128Dial_RelTrans`."""
    models: dict[str, Any] = {}
    for mod in sorted(mspc_df["model"].unique()):
        models[mod] = {}
        for rule in ("SPOT", "cal0.005"):
            g = _stream_frame(mspc_df, mod, rule)
            if len(g):
                models[mod][rule] = _summarize_frame(g)

    rel_p = _stream_frame(mspc_df, "Lite_128Dial_RelTrans", "cal0.005")
    contrasts: dict[str, Any] = {}
    for ctrl in MSPC_CONTROLS:
        g_c = _stream_frame(mspc_df, ctrl, "cal0.005")
        if len(g_c):
            contrasts[f"RelTrans_vs_{ctrl}"] = _paired_summary(rel_p, g_c, P_METRICS)

    c_keys = list(contrasts.keys())
    for col in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr"):
        adj = _bh_adjust([contrasts[k][col]["p_wilcoxon"] for k in c_keys])
        for k, pa in zip(c_keys, adj):
            contrasts[k][col]["p_wilcoxon_bh"] = pa
    return {"models": models, "contrasts_vs_reltrans": contrasts}


def _dataset_level_macro_sensitivity(fac_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate metrics at the G=9 independent dataset level (Section 4.1)."""
    rel = _stream_frame(fac_df, "Lite_128Dial_RelTrans", "cal0.005")
    sft = _stream_frame(fac_df, "Lite_ZCA_Softmax", "cal0.005")
    quo = _stream_frame(fac_df, "Lite_ZCA_Quorum", "cal0.005")

    mg = (
        rel.merge(sft, on=["dataset", "channel"], suffixes=("_rel", "_sft"))
        .merge(quo[["dataset", "channel", "pauc_er_05", "event_recall", "test_fpr", "f1"]], on=["dataset", "channel"])
    )
    ds_means = mg.groupby("dataset", as_index=False).mean(numeric_only=True)
    n_ds = int(len(ds_means))

    out: dict[str, Any] = {"n_datasets": n_ds, "per_dataset": ds_means.to_dict("records"), "macro_means": {}, "paired_ds_level": {}}
    for tag, suf in (("RelTrans", "_rel"), ("ZCA_Softmax", "_sft"), ("Binary_Quorum", "")):
        out["macro_means"][tag] = {
            m: float(ds_means[f"{m}{suf}"].mean())
            for m in ("pauc_er_05", "event_recall", "test_fpr", "f1")
            if f"{m}{suf}" in ds_means.columns
        }

    for m in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1"):
        d_vec = (ds_means[f"{m}_rel"] - ds_means[f"{m}_sft"]).to_numpy(dtype=np.float64)
        lodo_min = float(min(np.mean(np.delete(d_vec, i)) for i in range(n_ds)))
        lodo_max = float(max(np.mean(np.delete(d_vec, i)) for i in range(n_ds)))
        out["paired_ds_level"][m] = {
            "diff_macro": float(np.mean(d_vec)),
            "ci_ds_boot": _boot_ci(d_vec),
            "p_wilcoxon_ds": _wilcoxon_p(d_vec),
            "p_signflip_ds": _exact_signflip_p(d_vec),
            "pos_datasets": int((d_vec > 0).sum()),
            "lodo_jackknife_range": [lodo_min, lodo_max],
        }
    return out


def _summarize_calibration_and_corr(calib_df: pd.DataFrame, sweep_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize quantile reliability (p99/p99.5/p99.9/MBB90), length sweep, abstention gate, and corr."""
    # Per-stream averages
    st = calib_df.groupby(["model", "cal_rule", "dataset", "channel"], as_index=False).mean(numeric_only=True)
    rules_out: dict[str, Any] = {}
    for mod in ("Lite_128Dial_RelTrans", "Lite_ZCA_Softmax"):
        rules_out[mod] = {}
        sub_m = st[st["model"] == mod]
        for rname, g in sub_m.groupby("cal_rule"):
            rules_out[mod][str(rname)] = {
                "n_streams": int(len(g)),
                "event_recall": float(np.nanmean(g["event_recall"])),
                "er_excess_perm": float(np.nanmean(g["er_excess_perm"])),
                "f1": float(np.nanmean(g["f1"])),
                "hold_fpr": float(np.nanmean(g["hold_fpr"])),
                "test_fpr": float(np.nanmean(g["test_fpr"])),
                "test_fpr_med": float(np.nanmedian(g["test_fpr"])),
                "tau_int_med": float(np.nanmedian(g["tau_int"])),
                "n_eff_med": float(np.nanmedian(g["n_eff"])),
                "n_eff_iqr": [float(np.nanpercentile(g["n_eff"], 25)), float(np.nanpercentile(g["n_eff"], 75))],
                "hw95_rel_med": float(np.nanmedian(g["hw95_rel"])),
                "hw95_rel_iqr": [float(np.nanpercentile(g["hw95_rel"], 25)), float(np.nanpercentile(g["hw95_rel"], 75))],
                "boot_cv_med": float(np.nanmedian(g["boot_cv"])),
                "n_eff_lt100_count": int((g["n_eff"] < 100.0).sum()),
            }

        # Abstention / conservative fallback policy: deploy q995 if n_eff >= 100 and hw95 <= 0.15, else fallback to q995_mbb90
        g_995 = sub_m[sub_m["cal_rule"] == "q995"].set_index(["dataset", "channel"])
        g_mbb = sub_m[sub_m["cal_rule"] == "q995_mbb90"].set_index(["dataset", "channel"]).loc[g_995.index]
        pass_gate = (g_995["n_eff"] >= 100.0) & (g_995["hw95_rel"] <= 0.15)
        rules_out[mod]["abstention_policy"] = {
            "n_pass_direct": int(pass_gate.sum()),
            "n_refuse_fallback": int((~pass_gate).sum()),
            "hybrid_er": float(np.nanmean(np.where(pass_gate, g_995["event_recall"], g_mbb["event_recall"]))),
            "hybrid_tfpr": float(np.nanmean(np.where(pass_gate, g_995["test_fpr"], g_mbb["test_fpr"]))),
            "hybrid_hfpr": float(np.nanmean(np.where(pass_gate, g_995["hold_fpr"], g_mbb["hold_fpr"]))),
            "direct_only_tfpr": float(np.nanmean(g_995.loc[pass_gate, "test_fpr"])) if bool(pass_gate.any()) else float("nan"),
        }

    # Whitened magnitude correlation across 118 streams
    c_st = calib_df[calib_df["cal_rule"] == "q995"].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
    corr_summary = {
        "n_streams": int(len(c_st)),
        "signed_abs_corr_mean": float(np.nanmean(c_st["signed_abs_corr_mean"])),
        "signed_abs_corr_med": float(np.nanmedian(c_st["signed_abs_corr_med"])),
        "mag_corr_mean": float(np.nanmean(c_st["mag_corr_mean"])),
        "mag_corr_med": float(np.nanmedian(c_st["mag_corr_med"])),
        "mag_corr_p90_mean": float(np.nanmean(c_st["mag_corr_p90"])),
        "mag_pos_frac_mean": float(np.nanmean(c_st["mag_pos_frac"])),
    }

    # Length sweep summary
    sw_st = sweep_df.groupby(["model", "n_cal_sweep", "dataset", "channel"], as_index=False).mean(numeric_only=True)
    sweep_out: dict[str, Any] = {}
    for mod in ("Lite_128Dial_RelTrans", "Lite_ZCA_Softmax"):
        sub = sw_st[sw_st["model"] == mod]
        sweep_out[mod] = []
        for n_c, g in sub.groupby("n_cal_sweep"):
            sweep_out[mod].append(
                {
                    "n_cal": int(n_c),
                    "n_streams": int(len(g)),
                    "n_eff_med": float(np.nanmedian(g["n_eff_chron"])),
                    "stat_hw95_med": float(np.nanmedian(g["stat_hw95_med"])),
                    "stat_boot_cv_med": float(np.nanmedian(g["stat_boot_cv_med"])),
                    "stat_underest_prob_mean": float(np.nanmean(g["stat_underest_prob"])),
                    "stat_severe_underest_prob_mean": float(np.nanmean(g["stat_severe_underest_prob"])),
                    "stat_hold_fpr_mean": float(np.nanmean(g["stat_hold_fpr_mean"])),
                    "chron_hold_fpr_mean": float(np.nanmean(g["chron_hold_fpr"])),
                }
            )
    return {"quantile_reliability": rules_out, "whitened_mag_corr": corr_summary, "length_sweep": sweep_out}


def _summarize_gap320(gap_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize widened W=320 zero-sample-overlap gap check vs. S=64."""
    out: dict[str, Any] = {}
    for mod in ("Lite_128Dial_RelTrans", "Lite_ZCA_Softmax"):
        g320 = gap_df[(gap_df["model"] == mod) & (gap_df["gap"] == 320)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        g64 = gap_df[(gap_df["model"] == mod) & (gap_df["gap"] == 64)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        out[mod] = _paired_summary(g320, g64, ("pauc_er_05", "event_recall", "f1", "precision", "hold_fpr", "test_fpr"))
        out[mod]["means_320"] = {c: float(np.nanmean(g320[c])) for c in ("pauc_er_05", "event_recall", "f1", "hold_fpr", "test_fpr")}
        out[mod]["means_64"] = {c: float(np.nanmean(g64[c])) for c in ("pauc_er_05", "event_recall", "f1", "hold_fpr", "test_fpr")}
    return out


def _summarize_prospective_with_ext(prosp_r7_df: pd.DataFrame, prosp_ext_df: pd.DataFrame) -> dict[str, Any]:
    """Combine R7 Lite variants + R8 external baselines across all 131 frozen prospective streams."""
    df = pd.concat([prosp_r7_df, prosp_ext_df], ignore_index=True)
    overall: dict[str, Any] = {}
    for mod in sorted(df["model"].unique()):
        overall[mod] = {}
        for rule in ("SPOT", "deployed", "cal0.005"):
            g = _stream_frame(df, mod, rule)
            if len(g):
                overall[mod][rule] = _summarize_frame(g)

    per_ds: dict[str, Any] = {}
    for ds, sub_ds in df.groupby("dataset"):
        per_ds[str(ds)] = {"n_streams": int(sub_ds[["dataset", "channel"]].drop_duplicates().shape[0])}
        for mod in sorted(sub_ds["model"].unique()):
            per_ds[str(ds)][mod] = {}
            for rule in ("SPOT", "cal0.005"):
                g = _stream_frame(sub_ds, mod, rule)
                if len(g):
                    per_ds[str(ds)][mod][rule] = _summarize_frame(g)

    rel_g = _stream_frame(df, "Lite_128Dial_RelTrans", "cal0.005")
    contrasts: dict[str, Any] = {}
    for ctrl in ("Lite_ZCA_Softmax", "NCAD", "CATCH", "PCA-LinPred-LN"):
        g_c = _stream_frame(df, ctrl, "cal0.005")
        if len(g_c):
            contrasts[f"RelTrans_vs_{ctrl}"] = _paired_summary(rel_g, g_c, P_METRICS)
    keys = list(contrasts.keys())
    for col in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr"):
        adj = _bh_adjust([contrasts[k][col]["p_wilcoxon"] for k in keys])
        for k, pa in zip(keys, adj):
            contrasts[k][col]["p_wilcoxon_bh"] = pa

    return {"n_streams": int(df[["dataset", "channel"]].drop_duplicates().shape[0]), "overall": overall, "per_dataset": per_ds, "contrasts": contrasts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-prosp-ext", action="store_true")
    ap.add_argument("--skip-drift", action="store_true")
    args = ap.parse_args()

    rep = ROOT / "reports"
    r7_sum = json.loads((rep / "r7_unified_summary.json").read_text(encoding="utf-8"))
    fac_df = _load_shards(rep, "r7_factorial_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    mspc_df = _load_shards(rep, "r8_archive_mspc_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    calib_df = _load_shards(rep, "r8_archive_calib_shard*.csv", ["dataset", "channel", "seed", "model", "cal_rule"])
    sweep_df = _load_shards(rep, "r8_archive_cal_sweep_shard*.csv", ["dataset", "channel", "seed", "model", "n_cal_sweep"])
    gap_df = _load_shards(rep, "r8_archive_gap320_shard*.csv", ["dataset", "channel", "seed", "model", "gap"])

    summary: dict[str, Any] = {
        "anchor_parity": _check_anchor_parity(mspc_df, r7_sum),
        "mspc_archive": _summarize_mspc(mspc_df),
        "dataset_macro_sensitivity": _dataset_level_macro_sensitivity(fac_df),
        "calibration_and_corr": _summarize_calibration_and_corr(calib_df, sweep_df),
        "gap320_verification": _summarize_gap320(gap_df),
    }

    if (rep / "r8_reltrans_latency.json").exists():
        summary["reltrans_latency"] = json.loads((rep / "r8_reltrans_latency.json").read_text(encoding="utf-8"))

    if not args.skip_drift and (rep / "r8_drift_absorption_summary.json").exists():
        summary["controlled_drift_absorption"] = json.loads((rep / "r8_drift_absorption_summary.json").read_text(encoding="utf-8"))

    if not args.skip_prosp_ext:
        prosp_r7 = _load_shards(rep, "r7_prospective_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
        prosp_ext = _load_shards(rep, "r8_prospective_ext_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
        summary["prospective_with_ext"] = _summarize_prospective_with_ext(prosp_r7, prosp_ext)

    out_json = rep / "r8_unified_summary.json"
    atomic_write_json(summary, out_json)
    print(f"[R8-ANALYZE] Wrote {out_json}; anchor max_primary_abs_diff={summary['anchor_parity']['max_primary_abs_diff']:.6f}", flush=True)


if __name__ == "__main__":
    main()
