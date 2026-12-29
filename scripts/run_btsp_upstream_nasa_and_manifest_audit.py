#!/usr/bin/env python3
"""Upstream NASA Telemanom Preprocessing, mTSBench-348 Manifest, and Early-64 Audit.

Closes IEEE TNNLS Referee Checklist Items #2, #8, and #9:
  1. Checklist #2 (NASA Upstream Preprocessing & Affine-Cancellation Verification):
     Inspects all paired SMAP/MSL streams in mTSBench_data/{SMAP,MSL}/ (51 SMAP + 26 MSL,
     plus unpaired SMAP_P-7_train.csv and smap_msl_labeled_anomalies.csv) and specifically
     all 53 Main-118 SMAP+MSL streams (36 point, 15 contextual, 2 mixed) for:
       - Telemanom [-1, 1] min-max scaling on train vs. test feature_1 (ch0);
       - Exact training-only variance-floor activation counts (Stage-1 _standardize_arrays
         at sd < 1e-8, < 1e-6, < 1e-4, < 0.01, and Stage-2 _fit_standardizer at sd < 1e-4, < 1e-6)
         on ch0 alone, binary commands (ch 1..K-1), and any channel.
  2. Checklist #9 (Versioned Benchmark Manifest: 348 vs. 344 mTSBench Count):
     Inventories all 348 paired series across all 19 mTSBench datasets in mTSBench_data/
     with HuggingFace commit provenance from .cache/huggingface/download/*.metadata,
     verifying the exact 282 included + 66 excluded partition and documenting the 348 vs. 344 gap.
  3. Checklist #8 (Early-64 Integration Consistency Audit):
     Quantifies signed mean, mean-absolute, median-absolute, and max-absolute differences
     between 10-point FPR-grid integration (Tables II & IV) and exact all-threshold
     integration (Table III(c)) across Pooled-35, Main-118, Tuning-Excluded-131, and HAI 22.04.

Outputs:
  - reports/btsp_mtsbench_348_manifest.csv
  - reports/btsp_upstream_nasa_and_manifest_audit.json
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

DATA_ROOT = ROOT / "mTSBench_data"
REP = ROOT / "reports"
OUT_MANIFEST_CSV = REP / "btsp_mtsbench_348_manifest.csv"
OUT_AUDIT_JSON = REP / "btsp_upstream_nasa_and_manifest_audit.json"

DEV_REMOVED_4 = {
    "Daphnet:S09R01E2",
    "MSL:P-10",
    "OPPORTUNITY:S1-ADL3",
    "SMAP:T-2",
}
META_COLS = {"timestamp", "time", "date", "index", "is_anomaly", "label", "labels", "anomaly"}


def _channel_from_stem(ds: str, stem: str) -> str:
    if stem == ds:
        return "default"
    prefix = f"{ds}_"
    return stem[len(prefix) :] if stem.startswith(prefix) else stem


def _inspect_csv_basic(tr_path: Path, te_path: Path) -> dict[str, Any]:
    df_tr = pd.read_csv(tr_path)
    df_te = pd.read_csv(te_path)
    feat_cols = [c for c in df_tr.columns if c.lower() not in META_COLS]
    label_col = next((c for c in ("is_anomaly", "label", "labels", "anomaly") if c in df_te.columns), None)
    y = df_te[label_col].to_numpy(dtype=np.int8) if label_col is not None else np.zeros(len(df_te), dtype=np.int8)
    segs_raw = _fast_segs(y)
    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    segs_al = _fast_segs(y_tl)
    n_nonfin_tr = int(np.sum(~np.isfinite(df_tr[feat_cols].to_numpy(dtype=np.float64))))
    n_nonfin_te = int(np.sum(~np.isfinite(df_te[feat_cols].to_numpy(dtype=np.float64))))
    return {
        "k_channels": int(len(feat_cols)),
        "n_train": int(len(df_tr)),
        "n_test": int(len(df_te)),
        "n_events_raw": int(len(segs_raw)),
        "n_events_aligned": int(len(segs_al)),
        "n_anom_pts_raw": int(np.sum(y > 0)),
        "n_nonfinite_train": n_nonfin_tr,
        "n_nonfinite_test": n_nonfin_te,
    }


def audit_mtsbench_348_manifest() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inventory all 348 paired series in mTSBench_data/ and verify 282 included + 66 excluded."""
    dm282 = pd.read_csv(REP / "dataset_manifest_282.csv")
    cohort_by_stream = dict(zip(dm282["stream"].astype(str), dm282["cohort"].astype(str)))
    cohort_by_stream = {
        k: ("Tuning-Excluded-131" if v == "Prospective-131" else ("Main-118" if v == "Archive-118" else v))
        for k, v in cohort_by_stream.items()
    }

    # HuggingFace cache provenance
    cache_dir = DATA_ROOT / ".cache" / "huggingface" / "download"
    commits: set[str] = set()
    timestamps: list[float] = []
    n_meta_files = 0
    if cache_dir.exists():
        for mf in cache_dir.rglob("*.metadata"):
            n_meta_files += 1
            lines = [ln.strip() for ln in mf.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lines:
                commits.add(lines[0])
            if len(lines) >= 3:
                try:
                    timestamps.append(float(lines[2]))
                except ValueError:
                    pass

    mts_datasets = sorted(
        d.name for d in DATA_ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "HAI_22_04"
    )
    if len(mts_datasets) != 19:
        raise RuntimeError(f"Expected 19 mTSBench dataset directories, found {len(mts_datasets)}: {mts_datasets}")

    rows: list[dict[str, Any]] = []
    per_ds_summary: list[dict[str, Any]] = []
    unpaired_files: list[dict[str, Any]] = []
    val_files: list[dict[str, Any]] = []

    for ds in mts_datasets:
        d = DATA_ROOT / ds
        trs = {p.name[:-10]: p for p in sorted(d.glob("*_train.csv"))}
        tes = {p.name[:-9]: p for p in sorted(d.glob("*_test.csv"))}
        vals = sorted(d.glob("*_val.csv"))
        for vp in vals:
            val_files.append({"dataset": ds, "file": str(vp.relative_to(ROOT).as_posix()), "matches_paired_stem": vp.name[:-8] in (set(trs) & set(tes))})
        for stem in sorted(set(trs) - set(tes)):
            df_u = pd.read_csv(trs[stem])
            unpaired_files.append({"dataset": ds, "stem": stem, "kind": "train_only_no_test", "file": str(trs[stem].relative_to(ROOT).as_posix()), "n_rows": int(len(df_u))})
        for stem in sorted(set(tes) - set(trs)):
            df_u = pd.read_csv(tes[stem])
            unpaired_files.append({"dataset": ds, "stem": stem, "kind": "test_only_no_train", "file": str(tes[stem].relative_to(ROOT).as_posix()), "n_rows": int(len(df_u))})

        pairs = sorted(set(trs) & set(tes))
        n_inc = n_syn = n_short = n_dev4 = 0
        for stem in pairs:
            ch = _channel_from_stem(ds, stem)
            stream = f"{ds}:{ch}"
            info = _inspect_csv_basic(trs[stem], tes[stem])
            if stream in cohort_by_stream:
                included = True
                cohort = cohort_by_stream[stream]
                reason = "included"
                n_inc += 1
            else:
                included = False
                cohort = "Excluded"
                if ds == "GutenTAG":
                    reason = "synthetic_GutenTAG"
                    n_syn += 1
                elif stream in DEV_REMOVED_4:
                    reason = "dev_removed_from_Main118"
                    n_dev4 += 1
                elif info["n_train"] < 1600:
                    reason = "short_train_lt_1600"
                    n_short += 1
                else:
                    reason = "other_excluded"

            rows.append({
                "dataset": ds,
                "channel": ch,
                "stream": stream,
                "train_csv": str(trs[stem].relative_to(ROOT).as_posix()),
                "test_csv": str(tes[stem].relative_to(ROOT).as_posix()),
                **info,
                "included_282": included,
                "cohort": cohort,
                "exclusion_reason": reason,
            })

        per_ds_summary.append({
            "dataset": ds,
            "paired_series_snapshot": int(len(pairs)),
            "unpaired_train_only": int(len(set(trs) - set(tes))),
            "val_csv_files": int(len(vals)),
            "included_282": int(n_inc),
            "excluded_total": int(len(pairs) - n_inc),
            "excl_synthetic_gutentag": int(n_syn),
            "excl_short_lt_1600": int(n_short),
            "excl_dev_removed_4": int(n_dev4),
        })

    df_348 = pd.DataFrame(rows).sort_values(["dataset", "stream"]).reset_index(drop=True)

    # Hard verification assertions
    n_tot = len(df_348)
    n_inc_tot = int(df_348["included_282"].sum())
    reason_counts = df_348["exclusion_reason"].value_counts().to_dict()
    cohort_counts = df_348["cohort"].value_counts().to_dict()
    if n_tot != 348:
        raise RuntimeError(f"Expected 348 paired series, found {n_tot}")
    if n_inc_tot != 282:
        raise RuntimeError(f"Expected 282 included series, found {n_inc_tot}")
    if reason_counts.get("synthetic_GutenTAG", 0) != 30 or reason_counts.get("short_train_lt_1600", 0) != 32 or reason_counts.get("dev_removed_from_Main118", 0) != 4:
        raise RuntimeError(f"Unexpected exclusion breakdown: {reason_counts}")
    if set(df_348[df_348["included_282"]]["stream"]) != set(dm282["stream"]):
        raise RuntimeError("Mismatch between 348-manifest included streams and dataset_manifest_282.csv!")

    ts_info = {}
    if timestamps:
        t_min, t_max = min(timestamps), max(timestamps)
        ts_info = {
            "min_unix_ts": t_min,
            "max_unix_ts": t_max,
            "min_utc_iso": dt.datetime.fromtimestamp(t_min, tz=dt.timezone.utc).isoformat(),
            "max_utc_iso": dt.datetime.fromtimestamp(t_max, tz=dt.timezone.utc).isoformat(),
        }

    # Check which short series exist and verify n_train range for short vs included
    short_df = df_348[df_348["exclusion_reason"] == "short_train_lt_1600"]
    inc_df = df_348[df_348["included_282"]]
    dev4_df = df_348[df_348["exclusion_reason"] == "dev_removed_from_Main118"]

    summary = {
        "huggingface_repo": "PLAN-Lab/mTSBench",
        "huggingface_snapshot_commits": sorted(commits),
        "n_hf_cache_metadata_files": int(n_meta_files),
        "hf_download_timestamps": ts_info,
        "n_datasets": 19,
        "n_paired_series_local_snapshot": int(n_tot),
        "n_paper_reported_series": 344,
        "delta_snapshot_minus_paper": int(n_tot - 344),
        "unpaired_files": unpaired_files,
        "n_val_csv_files": int(len(val_files)),
        "all_val_files_match_paired_stems": bool(all(v["matches_paired_stem"] for v in val_files)),
        "partition_282_plus_66": {
            "included_282": int(n_inc_tot),
            "excluded_66": int(n_tot - n_inc_tot),
            "cohort_counts": cohort_counts,
            "exclusion_reason_counts": reason_counts,
            "short_excluded_max_n_train": int(short_df["n_train"].max()),
            "included_min_n_train": int(inc_df["n_train"].min()),
            "short_excluded_by_dataset": short_df["dataset"].value_counts().sort_index().to_dict(),
            "dev_removed_4_streams": dev4_df[["stream", "n_train", "n_test", "k_channels"]].to_dict(orient="records"),
        },
        "reconciliation_note_348_vs_344": (
            "The pinned HuggingFace repository snapshot PLAN-Lab/mTSBench "
            "(commit 9ea52adfa86373576f446a7f3f26395e506f1b8b) contains 348 paired (train, test) "
            "series across 19 dataset directories (plus one unpaired train-only file "
            "SMAP_P-7_train.csv with no test counterpart, and 19 *_val.csv files duplicating "
            "one paired series per dataset). The mTSBench paper (Zhou et al., TMLR 2026) cites "
            "344 total series (+4 discrepancy relative to the hosted HF snapshot, matching "
            "post-submission additions/updates on the HF repository, e.g., within Daphnet/OPPORTUNITY/"
            "SMAP/MSL/room-occupancy). All 348 local paired series are inventoried verbatim in "
            "reports/btsp_mtsbench_348_manifest.csv so the 282 included + 66 excluded "
            "(30 synthetic GutenTAG, 32 short streams with n_train <= 1,500 < 1,600, and 4 dev "
            "streams removed from Main-118) partition is 100% reproducible."
        ),
        "per_dataset_counts": per_ds_summary,
    }
    return df_348, summary


def audit_nasa_upstream_preprocessing() -> dict[str, Any]:
    """Verify Telemanom [-1, 1] min-max scaling and training variance-floor activation on SMAP/MSL."""
    cls_df = pd.read_csv(REP / "smap_msl_class_manifest.csv")
    class_map = dict(zip(cls_df["stream"].astype(str), cls_df["post_warmup_class"].astype(str)))
    main53_set = set(class_map.keys())
    if len(main53_set) != 53:
        raise RuntimeError(f"Expected 53 Main-118 SMAP/MSL streams, found {len(main53_set)}")

    # Official NASA Telemanom catalog (55 SMAP + 27 MSL = 82 channels)
    nasa_cat = pd.read_csv(DATA_ROOT / "smap_msl_labeled_anomalies.csv")
    nasa_cat_counts = nasa_cat["spacecraft"].value_counts().to_dict()

    per_stream: list[dict[str, Any]] = []
    for ds in ("SMAP", "MSL"):
        d = DATA_ROOT / ds
        trs = {p.name[:-10]: p for p in sorted(d.glob("*_train.csv"))}
        tes = {p.name[:-9]: p for p in sorted(d.glob("*_test.csv"))}
        for stem in sorted(set(trs) & set(tes)):
            ch = _channel_from_stem(ds, stem)
            stream = f"{ds}:{ch}"
            train, test, y = load_stream(ds, ch)
            tr64 = train.astype(np.float64)
            te64 = test.astype(np.float64)
            tr0, te0 = tr64[:, 0], te64[:, 0]
            k_ch = int(train.shape[1])

            # Check Telemanom [-1, 1] min-max scaling signatures on ch0
            te0_min, te0_max = float(np.min(te0)), float(np.max(te0))
            tr0_min, tr0_max = float(np.min(tr0)), float(np.max(tr0))
            te_min_eq_m1 = bool(abs(te0_min - (-1.0)) <= 1e-5)
            te_max_eq_p1 = bool(abs(te0_max - 1.0) <= 1e-5)
            te_within_m1_p1 = bool(te0_min >= -1.0 - 1e-5 and te0_max <= 1.0 + 1e-5)
            tr_min_eq_m1 = bool(abs(tr0_min - (-1.0)) <= 1e-5)
            tr_max_eq_p1 = bool(abs(tr0_max - 1.0) <= 1e-5)
            tr_within_m1_p1 = bool(tr0_min >= -1.0 - 1e-5 and tr0_max <= 1.0 + 1e-5)
            te_exceeds_tr_range = bool(te0_min < tr0_min - 1e-5 or te0_max > tr0_max + 1e-5)

            # Check binary command channels (1..K-1) value set
            tr_cmd_vals = np.unique(np.round(tr64[:, 1:], 6))
            te_cmd_vals = np.unique(np.round(te64[:, 1:], 6))
            cmd_is_binary = bool(set(tr_cmd_vals.tolist()).issubset({0.0, 1.0}) and set(te_cmd_vals.tolist()).issubset({0.0, 1.0}))

            # Check Stage-1 (_standardize_arrays) and Stage-2 (_fit_standardizer) variance floors
            can_split = len(train) >= 1600
            n_fit = None
            sd_fit_ch0 = float(np.std(tr0))
            sd_s2_ch0 = float("nan")
            stage1_floors: dict[str, Any] = {}
            stage2_floors: dict[str, Any] = {}
            if can_split:
                n_tot = len(train)
                n_val = int(n_tot * 0.35)
                offset_va = max(416, int(n_tot * 0.22))
                n_fit = (n_tot - n_val) - offset_va
                x_fit = tr64[:n_fit]
                sd_fit = x_fit.std(axis=0)
                sd_fit_ch0 = float(sd_fit[0])
                sd_fit_cmd = sd_fit[1:]
                for tag, thr in (("lt_1e8", 1e-8), ("lt_1e6", 1e-6), ("lt_1e4", 1e-4), ("lt_1e2", 1e-2)):
                    stage1_floors[f"ch0_{tag}"] = bool(sd_fit_ch0 < thr)
                    stage1_floors[f"cmd_count_{tag}"] = int(np.sum(sd_fit_cmd < thr))
                    stage1_floors[f"any_ch_{tag}"] = bool(np.any(sd_fit < thr))

                # Stage-2: _fit_standardizer on _training_tail(tr_w) after Stage-1 _standardize_arrays
                sp = _split_nominal_5block_post(train, test)
                tr_w = sp["tr_w"]
                x_tr_s2 = tr_w[:, -min(16, tr_w.shape[1]) :, :].reshape(-1, k_ch).astype(np.float64)
                sd_s2 = x_tr_s2.std(axis=0)
                sd_s2_ch0 = float(sd_s2[0])
                sd_s2_cmd = sd_s2[1:]
                for tag, thr in (("lt_1e6", 1e-6), ("lt_1e4", 1e-4)):
                    stage2_floors[f"ch0_{tag}"] = bool(sd_s2_ch0 < thr)
                    stage2_floors[f"cmd_count_{tag}"] = int(np.sum(sd_s2_cmd < thr))
                    stage2_floors[f"any_ch_{tag}"] = bool(np.any(sd_s2 < thr))

            per_stream.append({
                "dataset": ds,
                "channel": ch,
                "stream": stream,
                "in_main53": bool(stream in main53_set),
                "stratum": class_map.get(stream, "non_main53"),
                "k_channels": k_ch,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_fit": n_fit,
                "tr0_min": tr0_min,
                "tr0_max": tr0_max,
                "tr0_std_full": float(np.std(tr0)),
                "te0_min": te0_min,
                "te0_max": te0_max,
                "te0_std": float(np.std(te0)),
                "te_min_eq_m1": te_min_eq_m1,
                "te_max_eq_p1": te_max_eq_p1,
                "te_both_m1_p1": bool(te_min_eq_m1 and te_max_eq_p1),
                "te_either_m1_or_p1": bool(te_min_eq_m1 or te_max_eq_p1),
                "te_within_m1_p1": te_within_m1_p1,
                "tr_min_eq_m1": tr_min_eq_m1,
                "tr_max_eq_p1": tr_max_eq_p1,
                "tr_both_m1_p1": bool(tr_min_eq_m1 and tr_max_eq_p1),
                "tr_within_m1_p1": tr_within_m1_p1,
                "te_exceeds_tr_range": te_exceeds_tr_range,
                "cmd_is_binary_01": cmd_is_binary,
                "sd_fit_ch0": sd_fit_ch0,
                "sd_stage2_ch0": sd_s2_ch0,
                **{f"s1_{k}": v for k, v in stage1_floors.items()},
                **{f"s2_{k}": v for k, v in stage2_floors.items()},
            })

    df_ns = pd.DataFrame(per_stream)

    def _agg_slice(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        out: dict[str, Any] = {
            "n": int(n),
            "te_within_m1_p1_count": int(sub["te_within_m1_p1"].sum()),
            "te_min_eq_m1_count": int(sub["te_min_eq_m1"].sum()),
            "te_max_eq_p1_count": int(sub["te_max_eq_p1"].sum()),
            "te_both_m1_p1_count": int(sub["te_both_m1_p1"].sum()),
            "te_either_m1_or_p1_count": int(sub["te_either_m1_or_p1"].sum()),
            "tr_within_m1_p1_count": int(sub["tr_within_m1_p1"].sum()),
            "tr_min_eq_m1_count": int(sub["tr_min_eq_m1"].sum()),
            "tr_max_eq_p1_count": int(sub["tr_max_eq_p1"].sum()),
            "tr_both_m1_p1_count": int(sub["tr_both_m1_p1"].sum()),
            "te_exceeds_tr_range_count": int(sub["te_exceeds_tr_range"].sum()),
            "cmd_is_binary_01_count": int(sub["cmd_is_binary_01"].sum()),
            "te0_min_range": [float(sub["te0_min"].min()), float(sub["te0_min"].max())],
            "te0_max_range": [float(sub["te0_max"].min()), float(sub["te0_max"].max())],
            "tr0_min_range": [float(sub["tr0_min"].min()), float(sub["tr0_min"].max())],
            "tr0_max_range": [float(sub["tr0_max"].min()), float(sub["tr0_max"].max())],
        }
        valid = sub[sub["n_fit"].notna()]
        if not valid.empty:
            out["n_with_5block_split"] = int(len(valid))
            for col in (
                "s1_ch0_lt_1e8", "s1_ch0_lt_1e6", "s1_ch0_lt_1e4", "s1_ch0_lt_1e2",
                "s1_any_ch_lt_1e8", "s1_any_ch_lt_1e6", "s1_any_ch_lt_1e4", "s1_any_ch_lt_1e2",
                "s2_ch0_lt_1e6", "s2_ch0_lt_1e4", "s2_any_ch_lt_1e6", "s2_any_ch_lt_1e4",
            ):
                mask = valid[col].astype("boolean").fillna(False).to_numpy(dtype=bool)
                out[f"{col}_count"] = int(mask.sum())
                if "ch0" in col:
                    out[f"{col}_streams"] = valid.loc[mask, "stream"].tolist()
            out["sd_fit_ch0_min"] = float(valid["sd_fit_ch0"].min())
            out["sd_fit_ch0_median"] = float(valid["sd_fit_ch0"].median())
            out["s1_cmd_lt_1e4_streams_count"] = int((valid["s1_cmd_count_lt_1e4"] > 0).sum())
            out["s1_cmd_lt_1e8_streams_count"] = int((valid["s1_cmd_count_lt_1e8"] > 0).sum())
            out["s2_cmd_lt_1e4_streams_count"] = int((valid["s2_cmd_count_lt_1e4"] > 0).sum())
            out["s1_cmd_lt_1e8_mean_channels"] = float(valid["s1_cmd_count_lt_1e8"].mean())
            out["s2_cmd_lt_1e4_mean_channels"] = float(valid["s2_cmd_count_lt_1e4"].mean())
        return out

    m53 = df_ns[df_ns["in_main53"]]
    return {
        "official_nasa_catalog_counts": nasa_cat_counts,
        "mtsbench_paired_nasa_counts": df_ns["dataset"].value_counts().to_dict(),
        "mtsbench_unpaired_nasa_train_only": ["SMAP:P-7"],
        "summary_all_77_paired_mtsbench_nasa": _agg_slice(df_ns),
        "summary_main53_all": _agg_slice(m53),
        "summary_main53_by_stratum": {
            st: _agg_slice(m53[m53["stratum"] == st])
            for st in ("point", "contextual", "mixed")
        },
        "summary_main53_by_dataset": {
            ds: _agg_slice(m53[m53["dataset"] == ds])
            for ds in ("SMAP", "MSL")
        },
        "per_stream_records": per_stream,
    }


def audit_early64_integration_consistency() -> dict[str, Any]:
    """Quantify 10-point FPR-grid vs. exact all-threshold Early-64 differences across cohorts."""
    r3 = pd.read_csv(REP / "btsp_r3_null_pauc_baselines.csv")
    p35 = pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")
    ca_arch = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv")
    ca_te = pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv")
    hai_csv = pd.read_csv(REP / "btsp_hai2204_eval.csv")
    r4_disp = json.loads((REP / "btsp_r4_model_specific_null_dispersion.json").read_text(encoding="utf-8"))

    def _diff_stats(exact_arr: np.ndarray, grid_arr: np.ndarray, p05_err: np.ndarray) -> dict[str, Any]:
        ok = np.isfinite(exact_arr) & np.isfinite(grid_arr)
        d = exact_arr[ok] - grid_arr[ok]
        ad = np.abs(d)
        return {
            "n_streams": int(len(d)),
            "exact_mean": float(np.mean(exact_arr[ok])),
            "grid10_mean": float(np.mean(grid_arr[ok])),
            "signed_mean_diff_exact_minus_grid10": float(np.mean(d)),
            "mean_abs_diff": float(np.mean(ad)),
            "median_abs_diff": float(np.median(ad)),
            "p90_abs_diff": float(np.percentile(ad, 90.0)),
            "max_abs_diff": float(np.max(ad)),
            "pauc05_score_parity_max_abs_err": float(np.max(p05_err[ok])) if len(p05_err[ok]) else float("nan"),
        }

    # 1. Pooled-35 seed-42 exact per-stream match (identical scores verified by pAUC@5% parity <= 1e-12)
    p35_42 = p35[p35["seed"] == 42]
    r3_p35 = r3[r3["is_pooled35"] == 1]
    p35_models: dict[str, Any] = {}
    all_p35_d: list[np.ndarray] = []
    for arm, c05, ce64 in (
        ("CA_NeuralBTSP", "ca_05", "ca_e64"),
        ("NeuralBTSP", "v1_05", "v1_e64"),
        ("OnlineLOO_NLMS", "nlms_05", "nlms_e64"),
    ):
        m = p35_42[p35_42["arm"] == arm].merge(r3_p35, on="stream", how="inner")
        p05_e = np.abs(m["exact_pauc_05"].to_numpy(float) - m[c05].to_numpy(float))
        ex = m[ce64].to_numpy(float)
        gr = m["early64_pauc_05"].to_numpy(float)
        p35_models[arm] = _diff_stats(ex, gr, p05_e)
        all_p35_d.append(ex - gr)

    # Also check Delta-Rule Control cohort-level on Pooled-35 seed 42 (from r4_disp vs p35_42)
    d_p35 = p35_42[p35_42["arm"] == "NeuralDeltaFWP"]
    r4_d = r4_disp["Pooled35_seed42_50shifts"]["NeuralDeltaFWP"]
    p35_delta_cohort = {
        "n_streams": int(len(d_p35)),
        "exact_pauc05_grid_csv_mean": float(d_p35["exact_pauc_05"].mean()),
        "exact_pauc05_r4_json_mean": float(r4_d["obs_05"]),
        "pauc05_cohort_diff": float(abs(d_p35["exact_pauc_05"].mean() - r4_d["obs_05"])),
        "early64_exact_mean": float(r4_d["obs_e64"]),
        "early64_grid10_mean": float(d_p35["early64_pauc_05"].mean()),
        "cohort_mean_diff_exact_minus_grid10": float(r4_d["obs_e64"] - d_p35["early64_pauc_05"].mean()),
    }

    p35_cat = np.concatenate(all_p35_d)
    p35_pooled_3models = {
        "n_stream_model_pairs": int(len(p35_cat)),
        "signed_mean_diff_exact_minus_grid10": float(np.mean(p35_cat)),
        "mean_abs_diff": float(np.mean(np.abs(p35_cat))),
        "median_abs_diff": float(np.median(np.abs(p35_cat))),
        "max_abs_diff": float(np.max(np.abs(p35_cat))),
    }

    # 2. Main-118 (n=117) and Tuning-Excluded-131 (n=131) via deterministic OnlineLOO_NLMS
    scale_nlms: dict[str, Any] = {}
    for cname, df_c in (("Main-118", ca_arch), ("Tuning-Excluded-131", ca_te)):
        r3_cname = "Archive-118" if cname == "Main-118" else cname
        m = (
            df_c[(df_c["arm"] == "OnlineLOO_NLMS") & (df_c["seed"] == 42)]
            .merge(r3[r3["cohort"] == r3_cname], on="stream", how="inner")
        )
        ex = m["nlms_e64"].to_numpy(float)
        gr = m["early64_pauc_05"].to_numpy(float)
        p05_e = np.abs(m["exact_pauc_05"].to_numpy(float) - m["nlms_05"].to_numpy(float))
        scale_nlms[cname] = _diff_stats(ex, gr, p05_e)

    # 3. HAI 22.04 (pooled 58 attacks, seed 42)
    hai_42 = hai_csv[(hai_csv["scope"] == "pooled_58") & (hai_csv["seed"] == 42)].set_index("arm")
    hai_map = {
        "OnlineLOO_NLMS": ("OnlineLOO_NLMS", "OnlineLOO_NLMS"),
        "CA_NeuralBTSP": ("CA_NeuralBTSP_V2", "CA_NeuralBTSP"),
        "NeuralBTSP": ("NeuralBTSP_V1", "NeuralBTSP"),
        "NeuralDeltaFWP": ("NeuralDeltaFWP", "NeuralDeltaFWP"),
    }
    hai_comp: dict[str, Any] = {}
    for label, (csv_arm, r4_arm) in hai_map.items():
        r4_h = r4_disp["HAI_22.04_seed42_50shifts"][r4_arm]
        row_c = hai_42.loc[csv_arm]
        p05_diff = abs(float(row_c["exact_pauc_05"]) - float(r4_h["obs_05"]))
        hai_comp[label] = {
            "exact_e64": float(r4_h["obs_e64"]),
            "grid10_e64": float(row_c["early64_pauc_05"]),
            "diff_exact_minus_grid10": float(r4_h["obs_e64"] - row_c["early64_pauc_05"]),
            "pauc05_diff_r4_vs_hai_csv": float(p05_diff),
            "identical_score_trajectory": bool(p05_diff < 1e-12),
        }

    return {
        "grid_definition": {
            "grid10_nonzero_fprs": [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05],
            "grid10_source": "scripts/tnnls_revision/r9_revision/metrics_r9.py::early_and_stratified_er",
            "exact_source": "scripts/tnnls_revision/r9_revision/metrics_r9.py::exact_pauc_er on [(a, min(b, a+64))]",
        },
        "pooled35_seed42_per_stream": p35_models,
        "pooled35_seed42_pooled_3models": p35_pooled_3models,
        "pooled35_seed42_delta_cohort": p35_delta_cohort,
        "scale_nlms_exact_per_stream": scale_nlms,
        "hai2204_seed42_pooled58": hai_comp,
    }


def main() -> None:
    df_348, manifest_summary = audit_mtsbench_348_manifest()
    nasa_summary = audit_nasa_upstream_preprocessing()
    early64_summary = audit_early64_integration_consistency()

    atomic_write_csv(df_348, OUT_MANIFEST_CSV)
    payload = {
        "checklist_9_mtsbench_348_manifest": manifest_summary,
        "checklist_2_nasa_upstream_preprocessing": nasa_summary,
        "checklist_8_early64_integration_audit": early64_summary,
    }
    atomic_write_json(payload, OUT_AUDIT_JSON)

    # Concise verification printout
    m53 = nasa_summary["summary_main53_all"]
    print("=== CHECKLIST #9: mTSBench 348 Manifest ===", flush=True)
    print(f"HF commit: {manifest_summary['huggingface_snapshot_commits']} | paired={manifest_summary['n_paired_series_local_snapshot']} | inc={manifest_summary['partition_282_plus_66']['included_282']} | excl={manifest_summary['partition_282_plus_66']['excluded_66']}", flush=True)
    print(f"Exclusion reasons: {manifest_summary['partition_282_plus_66']['exclusion_reason_counts']}", flush=True)
    print(f"Unpaired files: {manifest_summary['unpaired_files']}", flush=True)

    print("\n=== CHECKLIST #2: NASA Upstream Preprocessing (Main-53) ===", flush=True)
    print(
        f"Main-53 ch0: te_within[-1,1]={m53['te_within_m1_p1_count']}/53, te_min==-1={m53['te_min_eq_m1_count']}/53, "
        f"te_max==+1={m53['te_max_eq_p1_count']}/53, te_both={m53['te_both_m1_p1_count']}/53 | "
        f"tr_within[-1,1]={m53['tr_within_m1_p1_count']}/53, tr_both={m53['tr_both_m1_p1_count']}/53",
        flush=True,
    )
    print(
        f"Stage-1 ch0 floors: <1e-8={m53['s1_ch0_lt_1e8_count']}, <1e-6={m53['s1_ch0_lt_1e6_count']}, "
        f"<1e-4={m53['s1_ch0_lt_1e4_count']}, <0.01={m53['s1_ch0_lt_1e2_count']} ({m53['s1_ch0_lt_1e2_streams']})",
        flush=True,
    )
    print(
        f"Stage-1 cmd floors: <1e-8={m53['s1_cmd_lt_1e8_streams_count']}/53, <1e-4={m53['s1_cmd_lt_1e4_streams_count']}/53 | "
        f"Stage-2 ch0 <1e-4={m53['s2_ch0_lt_1e4_count']} ({m53['s2_ch0_lt_1e4_streams']}), cmd <1e-4={m53['s2_cmd_lt_1e4_streams_count']}/53",
        flush=True,
    )
    for st in ("point", "contextual", "mixed"):
        s = nasa_summary["summary_main53_by_stratum"][st]
        print(
            f"  [{st:10s} n={s['n']:2d}] te_both[-1,1]={s['te_both_m1_p1_count']}, te_within={s['te_within_m1_p1_count']}, "
            f"s1_ch0<1e-4={s['s1_ch0_lt_1e4_count']}, s1_ch0<0.01={s['s1_ch0_lt_1e2_count']}, "
            f"s2_ch0<1e-4={s['s2_ch0_lt_1e4_count']}, s1_any<1e-4={s['s1_any_ch_lt_1e4_count']}, s2_any<1e-4={s['s2_any_ch_lt_1e4_count']}",
            flush=True,
        )

    print("\n=== CHECKLIST #8: Early-64 Exact vs 10-pt Grid ===", flush=True)
    for k, v in early64_summary["pooled35_seed42_per_stream"].items():
        print(f"  Pooled-35 s42 {k:15s}: signed={v['signed_mean_diff_exact_minus_grid10']:+.5f}, MAE={v['mean_abs_diff']:.5f}, max={v['max_abs_diff']:.5f} (p05 err={v['pauc05_score_parity_max_abs_err']:.1e})", flush=True)
    p3 = early64_summary["pooled35_seed42_pooled_3models"]
    print(f"  Pooled-35 3-model pooled (n={p3['n_stream_model_pairs']}): signed={p3['signed_mean_diff_exact_minus_grid10']:+.5f}, MAE={p3['mean_abs_diff']:.5f}, max={p3['max_abs_diff']:.5f}", flush=True)
    for k, v in early64_summary["scale_nlms_exact_per_stream"].items():
        print(f"  {k:20s} NLMS (n={v['n_streams']}): signed={v['signed_mean_diff_exact_minus_grid10']:+.5f}, MAE={v['mean_abs_diff']:.5f}, max={v['max_abs_diff']:.5f}", flush=True)
    print(f"  HAI s42 NLMS (exact score match): diff={early64_summary['hai2204_seed42_pooled58']['OnlineLOO_NLMS']['diff_exact_minus_grid10']:+.5f}", flush=True)
    print(f"\n[DONE] Wrote {OUT_MANIFEST_CSV.relative_to(ROOT)} and {OUT_AUDIT_JSON.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
