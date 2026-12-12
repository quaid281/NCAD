#!/usr/bin/env python3
"""Unified R9 Statistical Aggregation: Non-JEPA Factorial, Exact/Early pAUC, Tail ACF, Full-Cap Ext37."""

from __future__ import annotations

import glob
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tnnls_revision.common_eval import atomic_write_json

EXT37_DATASETS = {"smd", "exathlon", "psm", "creditcard"}


def _bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray([1.0 if not math.isfinite(p) else p for p in pvals], dtype=np.float64)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, arr[idx] * m / float(rank_rev + 1))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _cluster_ci_and_signflip(ds_vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Dataset-clustered 95% bootstrap CI and exact two-sided sign-flip p-value."""
    v = np.asarray(ds_vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    g = len(v)
    if g < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    boots = v[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    obs = abs(float(np.mean(v)))
    if g <= 14:
        signs = np.array([1.0 if ((m >> k) & 1) else -1.0 for m in range(1 << g) for k in range(g)], dtype=np.float64).reshape(1 << g, g)
        perms = np.abs((signs * v[None, :]).mean(axis=1))
        p_c = float(np.mean(perms >= obs - 1e-12))
    else:
        p_c = float("nan")
    return float(lo), float(hi), p_c


def _stream_means(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    cols = [m for m in metrics if m in df.columns]
    return df.groupby(["dataset", "channel"], as_index=False)[cols].mean()


def _paired_contrast(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str,
    seed: int = 42,
) -> dict[str, float]:
    """Compute stream-level mean delta, Wilcoxon p, dataset-macro delta, cluster CI, sign-flip p."""
    m = pd.merge(
        df_a[["dataset", "channel", metric]],
        df_b[["dataset", "channel", metric]],
        on=["dataset", "channel"],
        suffixes=("_a", "_b"),
    )
    a = m[f"{metric}_a"].to_numpy(dtype=np.float64)
    b = m[f"{metric}_b"].to_numpy(dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 3:
        return {"n": float(valid.sum()), "delta": float("nan"), "p_raw": float("nan")}
    diff = a[valid] - b[valid]
    try:
        p_raw = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except ValueError:
        p_raw = 1.0

    sub = m.loc[valid, ["dataset"]].copy()
    sub["diff"] = diff
    ds_means = sub.groupby("dataset")["diff"].mean().to_numpy(dtype=np.float64)
    lo, hi, p_c = _cluster_ci_and_signflip(ds_means, seed=seed)
    return {
        "n": int(valid.sum()),
        "g": int(len(ds_means)),
        "mean_a": float(np.mean(a[valid])),
        "mean_b": float(np.mean(b[valid])),
        "delta": float(np.mean(diff)),
        "macro_delta": float(np.mean(ds_means)),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_c": p_c,
        "p_raw": p_raw,
        "n_pos_ds": int(np.sum(ds_means > 0)),
    }


def _summarize_model_block(df: pd.DataFrame, models: list[str], metrics: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mod in models:
        sub = df[df["model"] == mod]
        if sub.empty:
            continue
        sm = _stream_means(sub, metrics)
        ds = sm.groupby("dataset", as_index=False)[[m for m in metrics if m in sm.columns]].mean()
        out[mod] = {
            "n_streams": int(len(sm)),
            "stream_mean": {m: float(sm[m].mean()) for m in metrics if m in sm.columns},
            "macro_mean": {m: float(ds[m].mean()) for m in metrics if m in ds.columns},
        }
    return out


def main() -> None:
    rep = ROOT / "reports"
    fac_files = sorted(glob.glob(str(rep / "r9_factorial_shard*.csv")))
    tail_files = sorted(glob.glob(str(rep / "r9_factorial_tail_shard*.csv")))
    if not fac_files:
        raise FileNotFoundError("No r9_factorial_shard*.csv files found.")

    df_fac = pd.concat([pd.read_csv(f) for f in fac_files], ignore_index=True)
    df_tail = pd.concat([pd.read_csv(f) for f in tail_files], ignore_index=True) if tail_files else pd.DataFrame()

    metrics_fac = [
        "f1", "event_recall", "er_excess_perm", "test_fpr", "hold_fpr", "pr_auc",
        "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "exact_pauc_05_rand", "exact_pauc_01_rand",
        "pauc_exc_05", "pauc_exc_01",
        "early64_er_op", "early64_pauc_05", "early64_pauc_01",
        "early128_er_op", "early128_pauc_05", "early128_pauc_01",
        "dur_short_er_op", "dur_short_pauc_05", "dur_med_er_op", "dur_med_pauc_05", "dur_long_er_op", "dur_long_pauc_05",
    ]
    all_models = [
        "PCA3H_ZCA_Softmax", "PCA3H_RelTrans",
        "TCNObs3H_RawMSE", "TCNObs3H_ZCA_Softmax", "TCNObs3H_RelTrans",
        "1H_ZCA_Softmax", "1H_RelTrans",
        "Lite_ZCA_Softmax", "Lite_RelTrans", "Lite_Binary_Voting", "Lite_Binary_Voting_p995",
        "Lite_SSM", "Lite_SSM_Peer",
    ]
    summary: dict[str, Any] = {
        "factorial_118": _summarize_model_block(df_fac, all_models, metrics_fac),
    }

    # Contrasts on pAUC@5%, exact_pauc_05, pauc_exc_05, early64_pauc_05, early128_pauc_05, f1
    contrast_specs = [
        ("PCA3H_Rel_vs_Soft", "PCA3H_RelTrans", "PCA3H_ZCA_Softmax"),
        ("TCNObs3H_Rel_vs_Soft", "TCNObs3H_RelTrans", "TCNObs3H_ZCA_Softmax"),
        ("TCNObs3H_Rel_vs_MSE", "TCNObs3H_RelTrans", "TCNObs3H_RawMSE"),
        ("1H_Rel_vs_Soft", "1H_RelTrans", "1H_ZCA_Softmax"),
        ("Lite_Rel_vs_Soft", "Lite_RelTrans", "Lite_ZCA_Softmax"),
        ("LiteRel_vs_PCA3HRel", "Lite_RelTrans", "PCA3H_RelTrans"),
        ("LiteRel_vs_TCNObs3HRel", "Lite_RelTrans", "TCNObs3H_RelTrans"),
        ("LiteRel_vs_1HRel", "Lite_RelTrans", "1H_RelTrans"),
        ("LiteSoft_vs_PCA3HSoft", "Lite_ZCA_Softmax", "PCA3H_ZCA_Softmax"),
        ("LiteSoft_vs_TCNObs3HSoft", "Lite_ZCA_Softmax", "TCNObs3H_ZCA_Softmax"),
        ("LiteSoft_vs_1HSoft", "Lite_ZCA_Softmax", "1H_ZCA_Softmax"),
        ("LiteRel_vs_VotingDep", "Lite_RelTrans", "Lite_Binary_Voting"),
        ("LiteRel_vs_VotingP995", "Lite_RelTrans", "Lite_Binary_Voting_p995"),
        ("LiteSoft_vs_VotingP995", "Lite_ZCA_Softmax", "Lite_Binary_Voting_p995"),
    ]
    c_results: dict[str, Any] = {}
    for met in ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "pauc_exc_05", "early64_pauc_05", "early128_pauc_05", "early64_er_op", "f1", "test_fpr"):
        p_list: list[float] = []
        names_list: list[str] = []
        res_m: dict[str, dict[str, float]] = {}
        for cname, ma, mb in contrast_specs:
            sa = _stream_means(df_fac[df_fac["model"] == ma], [met])
            sb = _stream_means(df_fac[df_fac["model"] == mb], [met])
            r = _paired_contrast(sa, sb, met)
            res_m[cname] = r
            p_list.append(r["p_raw"])
            names_list.append(cname)
        p_bh = _bh_adjust(p_list)
        for cname, pv in zip(names_list, p_bh):
            res_m[cname]["p_bh"] = pv
        c_results[met] = res_m
    summary["contrasts_118"] = c_results

    # Interaction test: (Lite_Rel - Lite_Soft) - (NonJEPA_Rel - NonJEPA_Soft)
    interactions: dict[str, Any] = {}
    for base_name, ma, mb in (("PCA3H", "PCA3H_RelTrans", "PCA3H_ZCA_Softmax"), ("TCNObs3H", "TCNObs3H_RelTrans", "TCNObs3H_ZCA_Softmax"), ("1H", "1H_RelTrans", "1H_ZCA_Softmax")):
        l_rel = _stream_means(df_fac[df_fac["model"] == "Lite_RelTrans"], ["pauc_er_05"]).rename(columns={"pauc_er_05": "lr"})
        l_sft = _stream_means(df_fac[df_fac["model"] == "Lite_ZCA_Softmax"], ["pauc_er_05"]).rename(columns={"pauc_er_05": "ls"})
        o_rel = _stream_means(df_fac[df_fac["model"] == ma], ["pauc_er_05"]).rename(columns={"pauc_er_05": "or"})
        o_sft = _stream_means(df_fac[df_fac["model"] == mb], ["pauc_er_05"]).rename(columns={"pauc_er_05": "os"})
        mg = l_rel.merge(l_sft, on=["dataset", "channel"]).merge(o_rel, on=["dataset", "channel"]).merge(o_sft, on=["dataset", "channel"])
        mg["d_lite"] = mg["lr"] - mg["ls"]
        mg["d_other"] = mg["or"] - mg["os"]
        mg["inter"] = mg["d_lite"] - mg["d_other"]
        interactions[f"Lite_minus_{base_name}"] = {
            "mean_inter": float(mg["inter"].mean()),
            "p_wilcoxon": float(stats.wilcoxon(mg["inter"].dropna(), zero_method="wilcox").pvalue),
        }
    summary["backbone_head_interaction_pauc05"] = interactions

    # Exact vs Grid and Tie-break audit
    tie_audit: dict[str, Any] = {}
    for mod in ("Lite_RelTrans", "Lite_ZCA_Softmax", "Lite_Binary_Voting", "Lite_Binary_Voting_p995", "Lite_SSM", "Lite_SSM_Peer"):
        sm = _stream_means(df_fac[df_fac["model"] == mod], ["pauc_er_05", "exact_pauc_05", "exact_pauc_05_rand", "pauc_er_01", "exact_pauc_01", "exact_pauc_01_rand"])
        tie_audit[mod] = {
            "grid_05": float(sm["pauc_er_05"].mean()),
            "exact_05": float(sm["exact_pauc_05"].mean()),
            "exact_05_rand": float(sm["exact_pauc_05_rand"].mean()),
            "abs_diff_grid_exact_05": float(np.abs(sm["pauc_er_05"] - sm["exact_pauc_05"]).mean()),
            "grid_01": float(sm["pauc_er_01"].mean()),
            "exact_01": float(sm["exact_pauc_01"].mean()),
            "exact_01_rand": float(sm["exact_pauc_01_rand"].mean()),
        }
    summary["exact_and_tie_audit"] = tie_audit

    # Tail-exceedance autocorrelation summary
    if not df_tail.empty:
        t_sum: dict[str, Any] = {}
        t_cols = ["n_cal", "tau_score", "n_eff_score", "tau_tail_q95", "n_eff_tail_q95", "extremal_idx_q95", "mean_cluster_q95", "tau_tail_q98", "n_eff_tail_q98", "extremal_idx_q98", "mean_cluster_q98"]
        for mod in ("Lite_ZCA_Softmax", "Lite_RelTrans"):
            sm = _stream_means(df_tail[df_tail["model"] == mod], t_cols)
            t_sum[mod] = {
                c: {
                    "median": float(sm[c].median()),
                    "q25": float(sm[c].quantile(0.25)),
                    "q75": float(sm[c].quantile(0.75)),
                    "n_finite": int(sm[c].notna().sum()),
                }
                for c in t_cols if c in sm.columns
            }
        summary["tail_exceedance_acf"] = t_sum

    # Full-Capacity External Baselines on 37 Zero-Tuning External Streams
    ext_csv = rep / "r9_fullcap_ext37.csv"
    if ext_csv.exists():
        df_ext_fc = pd.read_csv(ext_csv)
        df_ext_fc = df_ext_fc[df_ext_fc["rule"] == "cal0.005"].copy()

        r7_ext = [pd.read_csv(f) for f in sorted(glob.glob(str(rep / "r7_recent_ext_shard*.csv")))]
        r6_ext = [pd.read_csv(f) for f in sorted(glob.glob(str(rep / "r6_external_shard*.csv")))]
        parts = [df_ext_fc]
        for d_other in r7_ext + r6_ext:
            sub = d_other[(d_other["dataset"].str.lower().isin(EXT37_DATASETS)) & (d_other["rule"] == "cal0.005")].copy()
            parts.append(sub)
        parts.append(df_fac[(df_fac["dataset"].str.lower().isin(EXT37_DATASETS)) & (df_fac["model"].isin(["Lite_RelTrans", "Lite_ZCA_Softmax"]))].copy())
        df_37 = pd.concat(parts, ignore_index=True)

        ext37_models = [
            "CATCH", "CATCH_FullCap",
            "AnomalyTransformer", "AnomalyTransformer_FullCap",
            "TimesNet", "TranAD", "NCAD",
            "Lite_ZCA_Softmax", "Lite_RelTrans",
        ]
        m37 = ["f1", "event_recall", "er_excess_perm", "test_fpr", "hold_fpr", "pr_auc", "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pauc_exc_05", "early64_pauc_05"]
        ext37_summary = _summarize_model_block(df_37, ext37_models, m37)

        # Contrasts on 37 streams
        pairs_37 = [
            ("LiteRel_vs_CATCH_FullCap", "Lite_RelTrans", "CATCH_FullCap"),
            ("LiteRel_vs_AT_FullCap", "Lite_RelTrans", "AnomalyTransformer_FullCap"),
            ("CATCH_FullCap_vs_RedCap", "CATCH_FullCap", "CATCH"),
            ("AT_FullCap_vs_RedCap", "AnomalyTransformer_FullCap", "AnomalyTransformer"),
        ]
        c37: dict[str, Any] = {}
        for met in ("pauc_er_05", "pauc_er_01", "f1", "test_fpr", "pr_auc", "event_recall", "er_excess_perm"):
            pl, nl, rm = [], [], {}
            for cn, ma, mb in pairs_37:
                r = _paired_contrast(
                    _stream_means(df_37[df_37["model"] == ma], [met]),
                    _stream_means(df_37[df_37["model"] == mb], [met]),
                    met,
                )
                rm[cn] = r
                pl.append(r["p_raw"])
                nl.append(cn)
            for cn, pv in zip(nl, _bh_adjust(pl)):
                rm[cn]["p_bh"] = pv
            c37[met] = rm
        summary["ext37_fullcap"] = {"models": ext37_summary, "contrasts": c37}

    atomic_write_json(summary, rep / "r9_unified_summary.json")
    print("[R9-ANALYZE] Wrote reports/r9_unified_summary.json cleanly.")


if __name__ == "__main__":
    main()
