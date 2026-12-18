#!/usr/bin/env python3
"""Compare Frozen `FluidFlow_JEPA` Against Published SOTA Baselines on `archive118`, `ext37`, and `holdout131`."""

from __future__ import annotations

import glob
import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

FLUID_MODELS = ("FluidFlow_RelTrans", "FluidFlow_RePanel", "FluidFlow_ZCA_Softmax", "FluidFlow_LocalRe")
EXT118_MODELS = ("PCA-LinPred-LN", "NCAD", "DCdetector", "AnomalyTransformer", "TranAD", "CATCH", "TimesNet")
EXT37_DATASETS = {"smd", "exathlon", "psm", "creditcard"}
EXT37_MODELS = ("CATCH_FullCap", "AnomalyTransformer_FullCap")
HOLD131_MODELS = ("PCA-LinPred-LN", "CATCH", "NCAD")


def _load_csvs(patterns: list[str]) -> pd.DataFrame:
    frames = []
    for pat in patterns:
        for path in sorted(glob.glob(str(ROOT / pat))):
            frames.append(pd.read_csv(path, dtype={"dataset": str, "channel": str}))
    if not frames:
        raise FileNotFoundError(f"No CSV files matched patterns: {patterns}")
    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    return df


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, float(pvals[idx]) * m / float(rank))
        adj[idx] = val
        prev = val
    return [float(min(1.0, v)) for v in adj]


def _boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _cluster_stats(diffs: np.ndarray, datasets: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    ds_series = pd.Series(diffs).groupby(datasets).mean()
    ds_vals = ds_series.to_numpy(dtype=np.float64)
    g = len(ds_vals)
    if g < 2:
        return float("nan"), float("nan"), float("nan")
    obs = abs(float(np.mean(ds_vals)))
    if g <= 12:
        grid = np.array(list(itertools.product((-1.0, 1.0), repeat=g)), dtype=np.float64)
        perm_means = np.abs((grid * ds_vals[None, :]).mean(axis=1))
        p_c = float(np.mean(perm_means >= obs - 1e-12))
    else:
        p_c = float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    lo, hi = np.percentile(ds_vals[idx].mean(axis=1), [2.5, 97.5])
    return p_c, float(lo), float(hi)


def _stream_level_table(df: pd.DataFrame, rule: str, models: list[str], extra_cols: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df[(df["rule"] == rule) & (df["model"].isin(models))].copy()
    spot_pr = (
        df[(df["rule"] == "SPOT") & (df["model"].isin(models))]
        .groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"]
        .mean()
    )
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(
        spot_pr, on=["dataset", "stream", "seed", "model"], how="left"
    )
    s_avg = sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)
    cols = ["f1", "event_recall", "er_excess_perm", "hold_fpr", "test_fpr", "pr_auc", "pauc_er_05", "pauc_er_01"]
    if extra_cols:
        cols = cols + [c for c in extra_cols if c in s_avg.columns and c not in cols]
    tbl = s_avg.groupby("model", as_index=False)[cols].mean()
    n_map = s_avg.groupby("model")["stream"].nunique().to_dict()
    tbl["n_streams"] = tbl["model"].map(n_map)
    return s_avg, tbl.sort_values("pauc_er_05", ascending=False)


def _paired_vs_baselines(
    s_avg: pd.DataFrame,
    fluid_models: list[str],
    baselines: list[str],
    metrics: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fm in fluid_models:
        f_df = s_avg[s_avg["model"] == fm].set_index("stream")
        for col in metrics:
            raw_rows: list[dict[str, Any]] = []
            for bm in baselines:
                b_df = s_avg[s_avg["model"] == bm].set_index("stream")
                common = f_df.index.intersection(b_df.index)
                if len(common) < 2:
                    continue
                a = f_df.loc[common, col].to_numpy(dtype=np.float64)
                b = b_df.loc[common, col].to_numpy(dtype=np.float64)
                ds = f_df.loc[common, "dataset"].to_numpy()
                valid = np.isfinite(a) & np.isfinite(b)
                a, b, ds = a[valid], b[valid], ds[valid]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                ci_lo, ci_hi = _boot_ci(diff)
                p_c, cl_lo, cl_hi = _cluster_stats(diff, ds)
                raw_rows.append(
                    {
                        "fluid_model": fm,
                        "baseline": bm,
                        "metric": col,
                        "n_streams": int(len(a)),
                        "fluid_mean": float(np.mean(a)),
                        "baseline_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)),
                        "ci_low": ci_lo,
                        "ci_high": ci_hi,
                        "cluster_ci_low": cl_lo,
                        "cluster_ci_high": cl_hi,
                        "p_wilcoxon": pval,
                        "p_cluster": p_c,
                    }
                )
            if raw_rows:
                bh = _bh_adjust([r["p_wilcoxon"] for r in raw_rows])
                for r, pb in zip(raw_rows, bh):
                    r["p_bh"] = pb
                rows.extend(raw_rows)
    return rows


def _dataset_breakdown(s_avg: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = s_avg[s_avg["model"].isin(models)]
    per_ds = sub.groupby(["dataset", "model"], as_index=False)[["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1"]].mean()
    macro = per_ds.groupby("model", as_index=False)[["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1"]].mean()
    return per_ds, macro.sort_values("pauc_er_05", ascending=False)


def main() -> None:
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)

    # 1. Primary Benchmark (archive118)
    ff118 = _load_csvs(["reports/fluid_sota_arch118_shard*.csv"])
    ext6 = _load_csvs(["reports/r6_external_shard*.csv"])
    ext7 = _load_csvs(["reports/r7_recent_ext_shard*.csv"])
    df118 = pd.concat([ff118, ext6, ext7], ignore_index=True)

    models118 = list(FLUID_MODELS) + list(EXT118_MODELS)
    s118_cal, tbl118_cal = _stream_level_table(df118, "cal0.005", models118)
    _, tbl118_spot = _stream_level_table(df118, "SPOT", models118)
    assert int(tbl118_cal["n_streams"].min()) == 118 and int(tbl118_cal["n_streams"].max()) == 118

    per_ds118, macro118 = _dataset_breakdown(s118_cal, ["FluidFlow_RelTrans", "FluidFlow_RePanel", "NCAD", "DCdetector", "CATCH", "TimesNet", "AnomalyTransformer", "TranAD", "PCA-LinPred-LN"])
    contrasts118 = _paired_vs_baselines(
        s118_cal,
        ["FluidFlow_RelTrans", "FluidFlow_RePanel"],
        list(EXT118_MODELS),
        ["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "hold_fpr"],
    )

    print("=== ARCHIVE-118 OVERALL (p99.5 / cal0.005, n=118, 3 seeds) ===")
    print(tbl118_cal.to_string(index=False))
    print("\n=== ARCHIVE-118 9-DATASET MACRO AVERAGES ===")
    print(macro118.to_string(index=False))
    print("\n=== ARCHIVE-118 SPOT SUMMARY ===")
    print(tbl118_spot[["model", "event_recall", "er_excess_perm", "hold_fpr", "test_fpr", "pauc_er_05", "pauc_er_01"]].to_string(index=False))

    # 2. Never-Tuned Full-Capacity Transformers (ext37)
    fc37 = _load_csvs(["reports/r9_fullcap_ext37.csv"])
    ff37 = ff118[ff118["dataset"].str.lower().isin(EXT37_DATASETS)].copy()
    df37 = pd.concat([ff37, fc37], ignore_index=True)
    models37 = ["FluidFlow_RelTrans", "FluidFlow_RePanel", "FluidFlow_ZCA_Softmax", "FluidFlow_LocalRe", *EXT37_MODELS]
    s37_cal, tbl37_cal = _stream_level_table(df37, "cal0.005", models37, extra_cols=["exact_pauc_05", "exact_pauc_01", "params", "n_params"])
    assert int(tbl37_cal["n_streams"].min()) == 37 and int(tbl37_cal["n_streams"].max()) == 37
    contrasts37 = _paired_vs_baselines(
        s37_cal,
        ["FluidFlow_RelTrans", "FluidFlow_RePanel"],
        list(EXT37_MODELS),
        ["pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "event_recall", "er_excess_perm", "test_fpr", "hold_fpr"],
    )
    print("\n=== EXT-37 FULL-CAPACITY TRANSFORMERS (p99.5, n=37, 3 seeds) ===")
    print(tbl37_cal.to_string(index=False))

    # 3. Untouched Prospective Holdout (holdout131)
    ff131 = _load_csvs(["reports/fluid_sota_holdout131_shard*.csv"])
    ext131 = _load_csvs(["reports/r8_prospective_ext_shard*.csv"])
    df131 = pd.concat([ff131, ext131], ignore_index=True)
    models131 = list(FLUID_MODELS) + list(HOLD131_MODELS)
    s131_cal, tbl131_cal = _stream_level_table(df131, "cal0.005", models131)
    _, tbl131_spot = _stream_level_table(df131, "SPOT", models131)
    assert int(tbl131_cal["n_streams"].min()) == 131 and int(tbl131_cal["n_streams"].max()) == 131
    per_ds131, _ = _dataset_breakdown(s131_cal, models131)
    contrasts131 = _paired_vs_baselines(
        s131_cal,
        ["FluidFlow_RelTrans", "FluidFlow_RePanel"],
        list(HOLD131_MODELS),
        ["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "hold_fpr"],
    )

    print("\n=== HOLDOUT-131 OVERALL (p99.5 / cal0.005, n=131, 3 seeds) ===")
    print(tbl131_cal.to_string(index=False))
    print("\n=== HOLDOUT-131 PER DATASET ===")
    print(per_ds131.sort_values(["dataset", "pauc_er_05"], ascending=[True, False]).to_string(index=False))

    out = {
        "archive118_cal": tbl118_cal.to_dict("records"),
        "archive118_spot": tbl118_spot.to_dict("records"),
        "archive118_macro": macro118.to_dict("records"),
        "archive118_per_dataset": per_ds118.to_dict("records"),
        "archive118_contrasts": contrasts118,
        "ext37_cal": tbl37_cal.to_dict("records"),
        "ext37_contrasts": contrasts37,
        "holdout131_cal": tbl131_cal.to_dict("records"),
        "holdout131_spot": tbl131_spot.to_dict("records"),
        "holdout131_per_dataset": per_ds131.to_dict("records"),
        "holdout131_contrasts": contrasts131,
    }
    out_path = ROOT / "reports" / "fluid_vs_sota_summary.json"
    _atomic_write_json(out, out_path)
    print(f"\nSaved unified SOTA comparison -> {out_path}")


if __name__ == "__main__":
    main()
