#!/usr/bin/env python3
"""Unified Post-Bug-Fix Statistical Recomputation for NeuralBTSP TNNLS Revision.

Recomputes EVERY table summary, bold/underline winner, paired Wilcoxon test,
Holm-Bonferroni adjusted p-value, dataset-clustered bootstrap 95% CI, Tail FPR,
Spearman correlation, and switching contrast from the unified post-fix files:
  - reports/btsp_t3_nbtsp_sigmoid_{main118,te131,pooled35}.csv
  - reports/btsp_t3_{delta_matched,unbounded_matched}_pooled35.csv
  - reports/btsp_t3_hai2204_seeded.csv
  - reports/btsp_t3_switching_seeded.json
  - reports/btsp_postfix_{switching_companions,null_shift_table3c}.json
  - reports/btsp_postfix_{table4_ablations,table4_hsig,table5c_adapt_z,table6_smap_msl_3rules}.csv
  - untouched baseline CSVs/JSONs.

Outputs: ``reports/btsp_postfix_sync_summary.json``.
"""

from __future__ import annotations

import glob
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from scripts.btsp_postfix_stats_extras import compute_extras
from scripts.tnnls_revision.common_eval import atomic_write_json

REP = ROOT / "reports"
SEEDS_3 = (42, 123, 456)
CORE_COLS = ("exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr")


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj, run = [float("nan")] * m, 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(pvals[idx]):
            run = max(run, min(1.0, (m - rank) * float(pvals[idx])))
            adj[idx] = run
    return adj


def _cluster_boot(diffs: np.ndarray, datasets: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    uniq = np.unique(datasets)
    g = len(uniq)
    if g < 2:
        return {"n_datasets": int(g), "macro_diff": float(np.mean(diffs)) if len(diffs) else float("nan"),
                "macro_ci95_lo": float("nan"), "macro_ci95_hi": float("nan"),
                "stream_ci95_lo": float("nan"), "stream_ci95_hi": float("nan"), "p_cluster_signflip": float("nan")}
    ds_m = np.array([float(np.mean(diffs[datasets == u])) for u in uniq], dtype=np.float64)
    ds_s = np.array([float(np.sum(diffs[datasets == u])) for u in uniq], dtype=np.float64)
    ds_c = np.array([float(np.sum(datasets == u)) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    m_lo, m_hi = np.percentile(ds_m[idx].mean(axis=1), [2.5, 97.5])
    s_lo, s_hi = np.percentile(ds_s[idx].sum(axis=1) / ds_c[idx].sum(axis=1), [2.5, 97.5])
    obs = abs(float(np.mean(ds_m)))
    signs = (np.array(list(itertools.product((-1.0, 1.0), repeat=g)), dtype=np.float64)
             if g <= 14 else rng.choice((-1.0, 1.0), size=(10000, g)))
    return {
        "n_datasets": int(g), "macro_diff": float(np.mean(ds_m)),
        "macro_ci95_lo": float(m_lo), "macro_ci95_hi": float(m_hi),
        "stream_ci95_lo": float(s_lo), "stream_ci95_hi": float(s_hi),
        "p_cluster_signflip": float(np.mean(np.abs((signs * ds_m[None, :]).mean(axis=1)) >= obs - 1e-12)),
    }


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42, tol: float = 1e-12) -> dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff = av - bv
    n = int(len(diff))
    if n < 2:
        return {"n": n, "p_raw": float("nan")}
    p_raw = 1.0 if np.all(np.abs(diff) <= tol) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    wins, losses = int(np.sum(diff > tol)), int(np.sum(diff < -tol))
    return {
        "n": n, "cand_mean": float(np.mean(av)), "base_mean": float(np.mean(bv)),
        "cand_median": float(np.median(av)), "base_median": float(np.median(bv)),
        "diff_mean": float(np.mean(diff)), "diff_ci95": [float(lo), float(hi)],
        "wins": wins, "ties": n - wins - losses, "losses": losses, "p_raw": p_raw,
    }


def _winners(rows: list[dict[str, Any]], key_col: str, specs: list[tuple[str, bool, int]]) -> dict[str, Any]:
    """Identify bold (best rounded, ties all bolded) and underline (second if single best) winners."""
    out: dict[str, Any] = {}
    for col, higher, dec in specs:
        vals = [(str(r[key_col]), round(float(r[col]), dec), float(r[col])) for r in rows if col in r and np.isfinite(r[col])]
        if not vals:
            continue
        vals.sort(key=lambda x: (x[1], x[2]), reverse=higher)
        best_r = vals[0][1]
        bold = [v[0] for v in vals if v[1] == best_r]
        rem = [v for v in vals if v[1] != best_r]
        under = [v[0] for v in rem if v[1] == rem[0][1]] if (len(bold) == 1 and rem) else []
        out[col] = {"bold": bold, "underline": under, "best_val": best_r, "second_val": rem[0][1] if rem else None}
    return out


def _tail_fpr(arr: np.ndarray) -> dict[str, Any]:
    v = np.asarray(arr, dtype=np.float64)
    v = v[np.isfinite(v)]
    return {
        "n": int(len(v)), "mean_pct": float(100.0 * np.mean(v)), "median_pct": float(100.0 * np.median(v)),
        "p90_pct": float(100.0 * np.percentile(v, 90.0)), "p95_pct": float(100.0 * np.percentile(v, 95.0)),
        "max_pct": float(100.0 * np.max(v)),
        "n_gt_5pct": int(np.sum(v > 0.05)), "n_gt_10pct": int(np.sum(v > 0.10)),
    }


def _load_ext(pattern: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / pattern)))], ignore_index=True)
    df = df[df["rule"] == "cal0.005"].copy()
    if "stream" not in df.columns:
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    df["exact_pauc_05"] = df["pauc_er_05"]
    df["exact_pauc_01"] = df["pauc_er_01"]
    return df


# ==================== TABLE II: MAIN-118 & TE-131 + CORRELATIONS ====================

def compute_table2_and_corrs() -> dict[str, Any]:
    r2_sc = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    ca_arms = ["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]

    # Main-118 unified
    ca_a = pd.concat([
        pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv"),
        r2_sc[(r2_sc["suite"] == "archive118") & (r2_sc["arm"].isin(ca_arms))],
    ], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last").assign(model=lambda d: d["arm"])
    nb_a_old = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv")
    nb_a_new = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_main118.csv").assign(model="NeuralBTSP_Standalone")
    nopl_a = nb_a_old[nb_a_old["arm"] == "NeuralBTSP_NoPlast_Standalone"].assign(model="NeuralBTSP_NoPlast_Standalone")
    tn_a = pd.read_csv(REP / "tnnls_r5_timesnet_causal_archive118.csv").assign(model="TimesNet")
    r6_a = _load_ext("reports/r6_external_shard*.csv")
    r6_a = r6_a[r6_a["model"] != "TimesNet"]
    r7_a = _load_ext("reports/r7_recent_ext_shard*.csv")
    df_m118 = pd.concat([ca_a, nb_a_new, nopl_a, tn_a, r6_a, r7_a], ignore_index=True)

    # TE-131 unified
    ca_p = pd.concat([
        pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv"),
        r2_sc[(r2_sc["suite"] == "prospective131") & (r2_sc["arm"].isin(ca_arms))],
    ], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last").assign(model=lambda d: d["arm"])
    nb_p_old = pd.read_csv(REP / "nbtsp_scale_prospective131_real.csv")
    nb_p_new = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_te131.csv").assign(model="NeuralBTSP_Standalone")
    nopl_p = nb_p_old[nb_p_old["arm"] == "NeuralBTSP_NoPlast_Standalone"].assign(model="NeuralBTSP_NoPlast_Standalone")
    r7_p = _load_ext("reports/r7_prospective_shard*.csv")
    r8_p = _load_ext("reports/r8_prospective_ext_shard*.csv")
    df_te131 = pd.concat([ca_p, nb_p_new, nopl_p, r7_p, r8_p], ignore_index=True)

    def _summarize_suite(df_all: pd.DataFrame, order: list[str], fam4_cands: list[str]) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        tail_fpr: dict[str, Any] = {}
        top_outliers: dict[str, Any] = {}
        for m in order:
            sub = df_all[df_all["model"] == m]
            if sub.empty:
                continue
            s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
            bm = s.groupby("dataset", as_index=False).mean(numeric_only=True)
            rec: dict[str, Any] = {
                "model": m, "n_streams": int(len(s)), "n_rank_streams": int(s["exact_pauc_05"].notna().sum()),
                "pauc05": float(s["exact_pauc_05"].mean()), "macro_pauc05": float(bm["exact_pauc_05"].mean()),
                "pauc01": float(s["exact_pauc_01"].mean()), "event_recall": float(s["event_recall"].mean()),
                "f1": float(s["f1"].mean()), "test_fpr_pct": float(100.0 * s["test_fpr"].mean()),
                "hold_fpr_pct": float(100.0 * s["hold_fpr"].mean()),
                "early64_pauc05": float(s["early64_pauc_05"].mean()) if "early64_pauc_05" in s.columns else float("nan"),
                "max_abs_w": float(s["max_abs_w"].mean()) if "max_abs_w" in s.columns else float("nan"),
                "fit_sec_mean": float(s["fit_sec"].mean()) if "fit_sec" in s.columns else float("nan"),
                "score_sec_mean": float(s["score_sec"].mean()) if "score_sec" in s.columns else float("nan"),
            }
            rows.append(rec)
            if m in fam4_cands:
                tail_fpr[m] = _tail_fpr(s["test_fpr"].to_numpy())
                top_outliers[m] = s.sort_values("test_fpr", ascending=False).head(10)[["stream", "dataset", "test_fpr", "hold_fpr"]].to_dict("records")

        win_specs = [("pauc05", True, 3), ("macro_pauc05", True, 3), ("pauc01", True, 3),
                     ("event_recall", True, 3), ("f1", True, 3), ("test_fpr_pct", False, 2), ("hold_fpr_pct", False, 2)]

        # m=4 Holm families anchored on CA_NeuralBTSP_V2 and NeuralBTSP_Standalone
        families: dict[str, Any] = {}
        for anchor in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
            comps = [c for c in fam4_cands if c != anchor]
            cs = df_all[df_all["model"] == anchor].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
            fam_rows: list[dict[str, Any]] = []
            for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"):
                c_rows: list[dict[str, Any]] = []
                for base in comps:
                    bs = df_all[df_all["model"] == base].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
                    cm = cs.index.intersection(bs.index)
                    a, b = cs.loc[cm, col].to_numpy(float), bs.loc[cm, col].to_numpy(float)
                    ds = cs.loc[cm, "dataset"].astype(str).to_numpy()
                    ok = np.isfinite(a) & np.isfinite(b)
                    pw = _paired_wilcoxon(a[ok], b[ok], n_boot=2000, seed=42)
                    cb = _cluster_boot(a[ok] - b[ok], ds[ok], n_boot=2000, seed=42)
                    cb10k = _cluster_boot(a[ok] - b[ok], ds[ok], n_boot=10000, seed=42) if col == "exact_pauc_05" else {}
                    c_rows.append({"cand": anchor, "base": base, "metric": col, **pw, **cb,
                                   **({"macro_ci95_10k": [cb10k["macro_ci95_lo"], cb10k["macro_ci95_hi"]]} if cb10k else {})})
                for r, pa in zip(c_rows, _holm([r["p_raw"] for r in c_rows])):
                    r["p_holm_m4"] = pa
                fam_rows.extend(c_rows)
            families[f"vs_{anchor}_m4"] = fam_rows

        return {"table": rows, "winners": _winners(rows, "model", win_specs), "tail_fpr": tail_fpr, "top_outliers": top_outliers, "paired_families": families}

    m118_ord = ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone",
                "NCAD", "DCdetector", "PCA-LinPred-LN", "AnomalyTransformer", "TimesNet", "CATCH", "TranAD"]
    te131_ord = ["NeuralBTSP_Standalone", "CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone",
                 "NCAD", "CATCH", "PCA-LinPred-LN"]
    fam5 = ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone"]

    res_m118 = _summarize_suite(df_m118, m118_ord, fam5)
    res_te131 = _summarize_suite(df_te131, te131_ord, fam5)

    # TE-131 CICIDS subgroup breakdown
    cic = df_te131[df_te131["dataset"] == "cicids"].groupby(["model", "stream"], as_index=False).mean(numeric_only=True)
    res_te131["cicids_breakdown"] = {
        m: {"pauc05": float(g["exact_pauc_05"].mean()), "pauc01": float(g["exact_pauc_01"].mean()), "test_fpr_pct": float(100.0 * g["test_fpr"].mean())}
        for m, g in cic.groupby("model")
    }

    # Main-118 correlations: (1) R^2_st vs pAUC@5% & adaptation gain, (2) n_cal vs Hold/Test FPR
    m348 = pd.read_csv(REP / "btsp_mtsbench_348_manifest.csv")
    ncal_map = {
        str(r["stream"]): max(0, int(int(r["n_train"]) * 0.35) - 320 + 1) // 2
        for r in m348.to_dict("records") if pd.notna(r.get("n_train"))
    }
    nb_s = nb_a_new.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    nopl_s = nopl_a.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    ca_s = ca_a[ca_a["model"] == "CA_NeuralBTSP_V2"].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    m_nb = nb_s.merge(nopl_s[["stream", "exact_pauc_05", "test_fpr"]], on="stream", suffixes=("", "_nopl"))
    m_nb["delta_pauc_05"] = m_nb["exact_pauc_05"] - m_nb["exact_pauc_05_nopl"]
    m_nb["delta_fpr"] = m_nb["test_fpr"] - m_nb["test_fpr_nopl"]
    m_nb["n_cal"] = m_nb["stream"].map(ncal_map)
    ca_s["n_cal"] = ca_s["stream"].map(ncal_map)

    def _corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(x) & np.isfinite(y)
        sr, pr = stats.spearmanr(x[ok], y[ok]), stats.pearsonr(x[ok], y[ok])
        return {"n": int(np.sum(ok)), "spearman_r": float(sr.statistic), "spearman_p": float(sr.pvalue),
                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue)}

    corrs = {
        "NeuralBTSP_corrected_w_skill_vs_pauc05": _corr(m_nb["w_skill_r2"].to_numpy(), m_nb["exact_pauc_05"].to_numpy()),
        "NeuralBTSP_corrected_w_skill_vs_delta_pauc05": _corr(m_nb["w_skill_r2"].to_numpy(), m_nb["delta_pauc_05"].to_numpy()),
        "NeuralBTSP_corrected_w_skill_vs_test_fpr": _corr(m_nb["w_skill_r2"].to_numpy(), m_nb["test_fpr"].to_numpy()),
        "NeuralBTSP_corrected_ncal_vs_hold_fpr": _corr(m_nb["n_cal"].to_numpy(float), m_nb["hold_fpr"].to_numpy()),
        "NeuralBTSP_corrected_ncal_vs_test_fpr": _corr(m_nb["n_cal"].to_numpy(float), m_nb["test_fpr"].to_numpy()),
        "CA_NeuralBTSP_ncal_vs_hold_fpr": _corr(ca_s["n_cal"].to_numpy(float), ca_s["hold_fpr"].to_numpy()),
        "CA_NeuralBTSP_ncal_vs_test_fpr": _corr(ca_s["n_cal"].to_numpy(float), ca_s["test_fpr"].to_numpy()),
        "CA_NeuralBTSP_short_vs_long_cal_hold_fpr": {
            "short_lt1000_pct": float(100.0 * ca_s.loc[ca_s["n_cal"] < 1000, "hold_fpr"].mean()),
            "long_ge1000_pct": float(100.0 * ca_s.loc[ca_s["n_cal"] >= 1000, "hold_fpr"].mean()),
            "n_short": int((ca_s["n_cal"] < 1000).sum()), "n_long": int((ca_s["n_cal"] >= 1000).sum()),
        },
        "NeuralBTSP_corrected_short_vs_long_cal_hold_fpr": {
            "short_lt1000_pct": float(100.0 * m_nb.loc[m_nb["n_cal"] < 1000, "hold_fpr"].mean()),
            "long_ge1000_pct": float(100.0 * m_nb.loc[m_nb["n_cal"] >= 1000, "hold_fpr"].mean()),
        },
    }
    return {"main118": res_m118, "te131": res_te131, "main118_correlations": corrs}


# ==================== TABLES III(a,b,c) & IV ====================

def compute_table3_and_4() -> dict[str, Any]:
    can = pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")
    t3_nb = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_pooled35.csv")
    t3_unb = pd.read_csv(REP / "btsp_t3_unbounded_matched_pooled35.csv")
    t3_dlt = pd.read_csv(REP / "btsp_t3_delta_matched_pooled35.csv")
    pf_abl = pd.read_csv(REP / "btsp_postfix_table4_ablations.csv")
    pf_hsig = pd.read_csv(REP / "btsp_postfix_table4_hsig.csv")
    iso = pd.read_csv(REP / "tnnls_r2_ca_isolation.csv")
    clip_df = pd.read_csv(REP / "btsp_clipped_delta_pooled35.csv")
    hc_df = pd.read_csv(REP / "btsp_r2_hsig_clip_casingle_pooled35.csv")
    hsig_old = pd.read_csv(REP / "btsp_variant_h_sigeta_pooled35.csv")
    peer_old = pd.read_csv(REP / "btsp_peer_mask_ablation_pooled35.csv")
    gate_old = pd.read_csv(REP / "tnnls_r2_gate_matchedfpr.csv")

    # Table III(a) unified 8 online controls
    t3a_frames = [
        can[can["arm"].isin(["CA_NeuralBTSP", "BoundedRefNLMS", "OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA"])],
        t3_nb, t3_dlt,
    ]
    df_t3a = pd.concat(t3a_frames, ignore_index=True)
    t3a_order = ["CA_NeuralBTSP", "NeuralBTSP", "BoundedDeltaFWP", "NeuralDeltaFWP", "BoundedRefNLMS", "OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA"]
    t3a_rows = []
    for arm in t3a_order:
        sub = df_t3a[df_t3a["arm"] == arm]
        s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        t3a_rows.append({
            "arm": arm, "pauc05": float(s["exact_pauc_05"].mean()), "pauc01": float(s["exact_pauc_01"].mean()),
            "early64": float(s["early64_pauc_05"].mean()), "event_recall": float(s["event_recall"].mean()),
            "f1": float(s["f1"].mean()), "test_fpr_pct": float(100.0 * s["test_fpr"].mean()),
            "hold_fpr_pct": float(100.0 * s["hold_fpr"].mean()), "delay": float(s["mean_delay"].mean()),
            "max_abs_w": float(s["max_abs_w"].mean()), "global_max_abs_w": float(sub["max_abs_w"].max()),
        })
    t3a_wins = _winners(t3a_rows, "arm", [
        ("pauc05", True, 3), ("pauc01", True, 3), ("event_recall", True, 3), ("f1", True, 3),
        ("test_fpr_pct", False, 2), ("delay", False, 1), ("max_abs_w", False, 2),
    ])

    # Canonical 15-arm unified frame for m=14 Holm tests (updating NeuralBTSP, Delta controls, and sigmoid ablations)
    updated_arms = set(pf_abl["arm"].unique()) | {"UnboundedLMS", "BoundedDeltaFWP", "NeuralDeltaFWP"}
    keep_can = can[~can["arm"].isin(updated_arms)]
    df_can15 = pd.concat([
        keep_can,
        pf_abl[pf_abl["arm"].isin(["NeuralBTSP", "NoPlast", "NoPlateauGate", "NoCompetition", "FixedBiophys", "TrueSinglePop", "LinearLOO"])],
        t3_unb, t3_dlt,
    ], ignore_index=True)

    def _p35_family(df_src: pd.DataFrame, cand: str, bases: list[str], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
        s_all = df_src.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        cs = s_all[s_all["arm"] == cand].set_index("stream")
        out_r: list[dict[str, Any]] = []
        for col in metrics:
            m_rows = []
            for b in bases:
                bs = s_all[s_all["arm"] == b].set_index("stream")
                cm = cs.index.intersection(bs.index)
                a, bv = cs.loc[cm, col].to_numpy(float), bs.loc[cm, col].to_numpy(float)
                ds = cs.loc[cm, "dataset"].astype(str).to_numpy()
                ok = np.isfinite(a) & np.isfinite(bv)
                pw = _paired_wilcoxon(a[ok], bv[ok], n_boot=2000, seed=42)
                cb = _cluster_boot(a[ok] - bv[ok], ds[ok], n_boot=2000, seed=42)
                m_rows.append({"cand": cand, "base": b, "metric": col, "m": len(bases), **pw, **cb})
            for r, pa in zip(m_rows, _holm([r["p_raw"] for r in m_rows])):
                r["p_holm"] = pa
            out_r.extend(m_rows)
        return out_r

    all15 = [a for a in ("CA_NeuralBTSP", "NeuralBTSP", "NoPlast", "NoCompetition", "TrueSinglePop", "NoPlateauGate",
                         "UnboundedLMS", "FixedBiophys", "LinearLOO", "BoundedDeltaFWP", "NeuralDeltaFWP",
                         "OnlineLOO_NLMS", "BoundedRefNLMS", "OnlineLOO_RLS", "OnlinePAST_PCA") if a in set(df_can15["arm"])]
    p35_mets = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "max_abs_w")
    t3a_fam_ca = _p35_family(df_can15, "CA_NeuralBTSP", [a for a in all15 if a != "CA_NeuralBTSP"], p35_mets)
    t3a_fam_nb = _p35_family(df_can15, "NeuralBTSP", [a for a in all15 if a != "NeuralBTSP"], p35_mets)
    t3a_fam7_ca = _p35_family(df_t3a, "CA_NeuralBTSP", [a for a in t3a_order if a != "CA_NeuralBTSP"], p35_mets)
    t3a_fam7_nb = _p35_family(df_t3a, "NeuralBTSP", [a for a in t3a_order if a != "NeuralBTSP"], p35_mets)

    # Table IV unified rows (Part I, Part II reconciled H_sig hierarchy, Part III) + parity checks
    t4_frames = [
        pf_abl,
        t3_unb,
        pf_hsig[pf_hsig["arm"].isin(["V1Sig_RevisedP2Only", "V1_PerChanComp_RevisedP2_SigEta", "CA_Full", "CA_HardArgmin",
                                     "V1Sig_PerChanEtaOnly", "V1Sig_PerChanThetaOnly", "V1Sig_PerChanCompOnly"])],
        iso[iso["arm"] == "CA_BudgetMatched_s4"],
        clip_df[clip_df["arm"] == "CA_ClippedDelta_Scaled"],
        hc_df[hc_df["arm"].isin(["Hsig_Clip", "CA_SinglePop"])],
    ]
    df_t4 = pd.concat(t4_frames, ignore_index=True)
    t4_order = [
        "NeuralBTSP", "NoPlast", "NoPlateauGate", "NeuralBTSP_AllowSelf", "UnboundedLMS", "NoCompetition",
        "FixedBiophys", "TrueSinglePop", "LinearLOO",
        "CA_Full", "CA_BudgetMatched_s4", "V1Sig_RevisedP2Only", "V1_PerChanComp_RevisedP2_SigEta",
        "CA_ClippedDelta_Scaled", "Hsig_Clip",
        "CA_SinglePop", "CA_AllowSelf",
        "CA_HardArgmin", "V1Sig_PerChanEtaOnly", "V1Sig_PerChanThetaOnly", "V1Sig_PerChanCompOnly",
    ]
    t4_rows = []
    for arm in t4_order:
        sub = df_t4[df_t4["arm"] == arm]
        if sub.empty:
            continue
        s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        eta_zero = int((sub["learned_eta"] <= 1e-12).sum()) if "learned_eta" in sub.columns else 0
        t4_rows.append({
            "arm": arm, "n_rows": int(len(sub)), "n_params": float(s["n_params"].mean()) if "n_params" in s.columns else float("nan"),
            "pauc05": float(s["exact_pauc_05"].mean()), "pauc01": float(s["exact_pauc_01"].mean()),
            "early64": float(s["early64_pauc_05"].mean()), "event_recall": float(s["event_recall"].mean()),
            "f1": float(s["f1"].mean()), "test_fpr_pct": float(100.0 * s["test_fpr"].mean()),
            "hold_fpr_pct": float(100.0 * s["hold_fpr"].mean()), "max_abs_w": float(s["max_abs_w"].mean()),
            "p1_val_mse": float(s["p1_val_mse"].mean()) if "p1_val_mse" in s.columns else float("nan"),
            "stall_count": eta_zero, "stall_pct": float(100.0 * eta_zero / max(len(sub), 1)),
        })
    t4_display = [r for r in t4_rows if r["arm"] in set(t4_order[:17])]
    t4_wins = _winners(t4_display, "arm", [
        ("pauc05", True, 3), ("pauc01", True, 3), ("early64", True, 3),
        ("event_recall", True, 3), ("f1", True, 3), ("test_fpr_pct", False, 2), ("hold_fpr_pct", False, 2),
    ])

    # Parity verification of newly rerun anchors against existing saved artifacts
    def _max_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str = "exact_pauc_05") -> float:
        ma = df_a.groupby(["stream", "seed"])[col].mean()
        mb = df_b.groupby(["stream", "seed"])[col].mean()
        cm = ma.index.intersection(mb.index)
        return float(np.max(np.abs(ma.loc[cm] - mb.loc[cm]))) if len(cm) else float("nan")

    t4_parity = {
        "NeuralBTSP_vs_t3_pooled35": _max_diff(pf_abl[pf_abl["arm"] == "NeuralBTSP"], t3_nb),
        "NoPlast_vs_canonical": _max_diff(pf_abl[pf_abl["arm"] == "NoPlast"], can[can["arm"] == "NoPlast"]),
        "H_sig_vs_saved_sigeta": _max_diff(pf_hsig[pf_hsig["arm"] == "V1_PerChanComp_RevisedP2_SigEta"], hsig_old),
        "CA_Full_vs_saved_iso": _max_diff(pf_hsig[pf_hsig["arm"] == "CA_Full"], iso[iso["arm"] == "CA_Full"]),
        "CA_AllowSelf_vs_saved_peer": _max_diff(pf_abl[pf_abl["arm"] == "CA_AllowSelf"], peer_old[peer_old["arm"] == "CA_AllowSelf"]),
        "CA_HardArgmin_vs_saved_gate": _max_diff(pf_hsig[pf_hsig["arm"] == "CA_HardArgmin"], gate_old[gate_old["head"] == "CA_HardArgmin"]),
    }

    # Table IV paired contrasts (Part I vs NeuralBTSP; Part II/III vs CA_Full; Peer-Mask P1 MSE)
    t4_part1_vs_nb = _p35_family(
        df_t4, "NeuralBTSP",
        ["NoPlast", "NoPlateauGate", "NeuralBTSP_AllowSelf", "UnboundedLMS", "NoCompetition", "FixedBiophys", "TrueSinglePop", "LinearLOO", "V1Sig_RevisedP2Only"],
        ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "max_abs_w"),
    )
    t4_part2_vs_ca = _p35_family(
        df_t4, "CA_Full",
        ["NeuralBTSP", "CA_BudgetMatched_s4", "V1Sig_RevisedP2Only", "V1_PerChanComp_RevisedP2_SigEta",
         "CA_ClippedDelta_Scaled", "Hsig_Clip", "CA_SinglePop", "CA_AllowSelf", "CA_HardArgmin"],
        ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"),
    )
    # Peer-mask Phase-1 MSE paired Wilcoxon
    p1_peer = pf_abl[pf_abl["arm"] == "NeuralBTSP"].groupby("stream")["p1_val_mse"].mean()
    p1_self = pf_abl[pf_abl["arm"] == "NeuralBTSP_AllowSelf"].groupby("stream")["p1_val_mse"].mean()
    p1_cm = p1_peer.index.intersection(p1_self.index)
    p1_mse_test = _paired_wilcoxon(p1_self.loc[p1_cm].to_numpy(), p1_peer.loc[p1_cm].to_numpy())

    # Table III(b) HAI 22.04 unified (seeded t3 neural + deterministic NLMS/RLS/NoPlast + 3-seed max|W|)
    hai_old = pd.read_csv(REP / "btsp_hai2204_eval.csv")
    hai_new = pd.read_csv(REP / "btsp_t3_hai2204_seeded.csv")
    t3c_json = json.loads((REP / "btsp_postfix_null_shift_table3c.json").read_text(encoding="utf-8"))
    hai_diag_old = json.loads((REP / "btsp_r2_hai2204_diag.json").read_text(encoding="utf-8"))
    diag_mw = {r["arm"]: r["max_abs_w"] for r in hai_diag_old["pooled_58"]}
    hai_old_p58 = hai_old[hai_old["scope"] == "pooled_58"]
    hai_new_p58 = hai_new[hai_new["scope"] == "pooled_58"]
    hai_comb = pd.concat([
        hai_new_p58,
        hai_old_p58[hai_old_p58["arm"].isin(["OnlineLOO_RLS", "OnlineLOO_NLMS", "CA_NeuralBTSP_V2_NoPlast"])],
    ], ignore_index=True)
    hai_old_sc = hai_old_p58.groupby("arm")["score_sec"].mean().to_dict()
    hai_rows = []
    for arm in ("OnlineLOO_RLS", "NeuralBTSP_V1", "OnlineLOO_NLMS", "CA_NeuralBTSP_V2", "NeuralDeltaFWP", "CA_NeuralBTSP_V2_NoPlast"):
        g = hai_comb[hai_comb["arm"] == arm]
        mw_entry = t3c_json["HAI_22.04_3seed_max_abs_w"].get(arm)
        mw_mean = float(mw_entry["mean_max_abs_w"]) if mw_entry else float(diag_mw.get(arm, 0.0))
        mw_max = float(mw_entry["overall_max_abs_w"]) if mw_entry else float(diag_mw.get(arm, 0.0))
        hai_rows.append({
            "arm": arm,
            "pauc05": float(g["exact_pauc_05"].mean()), "pauc05_sd": float(g["exact_pauc_05"].std(ddof=1)),
            "pauc01": float(g["exact_pauc_01"].mean()), "pauc01_sd": float(g["exact_pauc_01"].std(ddof=1)),
            "event_recall": float(g["event_recall"].mean()), "event_recall_sd": float(g["event_recall"].std(ddof=1)),
            "caught_of_58": float(g["n_detected"].mean()), "caught_sd": float(g["n_detected"].std(ddof=1)),
            "f1": float(g["f1"].mean()), "f1_sd": float(g["f1"].std(ddof=1)),
            "test_fpr_pct": float(100.0 * g["test_fpr"].mean()), "hold_fpr_pct": float(100.0 * g["hold_fpr"].mean()),
            "delay": float(g["mean_delay"].mean()), "early64": float(g["early64_pauc_05"].mean()),
            "max_abs_w": mw_mean, "max_abs_w_overall_max": mw_max,
            "score_sec_uncontended": float(hai_old_sc.get(arm, float("nan"))),
            "speedup_batched_vs_rls": float(hai_old_sc["OnlineLOO_RLS"] / hai_old_sc[arm]) if arm in hai_old_sc else float("nan"),
        })
    hai_adapt = [r for r in hai_rows if r["arm"] != "CA_NeuralBTSP_V2_NoPlast"]
    hai_wins = _winners(hai_adapt, "arm", [
        ("pauc05", True, 3), ("pauc01", True, 3), ("event_recall", True, 3), ("caught_of_58", True, 1),
        ("f1", True, 3), ("test_fpr_pct", False, 2), ("delay", False, 1), ("max_abs_w", False, 2), ("score_sec_uncontended", False, 1),
    ])

    return {
        "table3a_pooled35": {"table": t3a_rows, "winners": t3a_wins, "fam14_vs_ca": t3a_fam_ca, "fam14_vs_nb": t3a_fam_nb, "fam7_vs_ca": t3a_fam7_ca, "fam7_vs_nb": t3a_fam7_nb},
        "table3b_hai2204": {"table": hai_rows, "winners": hai_wins},
        "table3c_null_shift": t3c_json,
        "table4_ablations": {"table": t4_rows, "winners": t4_wins, "parity_checks": t4_parity, "part1_vs_nb": t4_part1_vs_nb, "part2_vs_ca": t4_part2_vs_ca, "peer_mask_p1_mse": p1_mse_test},
    }


# ==================== TABLE V(c) ADAPTIVE THRESHOLDS ====================

def compute_table5c() -> dict[str, Any]:
    pf_5c = pd.read_csv(REP / "btsp_postfix_table5c_adapt_z.csv")
    old_5c = pd.read_csv(REP / "btsp_r2_adapt_z_and_episodes_pooled35.csv")
    df = pd.concat([pf_5c, old_5c[old_5c["model"] == "OnlineLOO_NLMS"]], ignore_index=True)

    mcols = ["exact_pauc_05_raw", "exact_pauc_01_raw", "exact_pauc_05_z", "exact_pauc_01_z",
             "event_recall", "f1", "test_fpr", "hold_fpr", "fp_ep_per_10k_nom", "ep_precision"]
    s_avg = df.groupby(["model", "rule", "dataset", "stream"], as_index=False)[mcols].mean(numeric_only=True)
    summary = []
    for m in ("CA_NeuralBTSP_V2", "NeuralBTSP_V1", "OnlineLOO_NLMS", "Frozen_NeuralBTSP"):
        rec: dict[str, Any] = {"model": m}
        for rule in ("Fixed_p995", "Adaptive_Ungated", "Adaptive_Gated"):
            g = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == rule)]
            rec[rule] = {
                "raw05": float(g["exact_pauc_05_raw"].mean()), "z05": float(g["exact_pauc_05_z"].mean()),
                "z01": float(g["exact_pauc_01_z"].mean()), "er": float(g["event_recall"].mean()),
                "fpr_pct": float(100.0 * g["test_fpr"].mean()), "fp10k": float(g["fp_ep_per_10k_nom"].mean()),
                "ep_prec_pct": float(100.0 * g["ep_precision"].mean()),
            }
        summary.append(rec)

    # Flattened rows for winner highlighting
    flat = [{
        "model": r["model"],
        "raw05": r["Fixed_p995"]["raw05"], "fix_er": r["Fixed_p995"]["er"], "fix_fpr": r["Fixed_p995"]["fpr_pct"], "fix_fp10k": r["Fixed_p995"]["fp10k"],
        "ung_z05": r["Adaptive_Ungated"]["z05"], "ung_z01": r["Adaptive_Ungated"]["z01"], "ung_er": r["Adaptive_Ungated"]["er"],
        "ung_fpr": r["Adaptive_Ungated"]["fpr_pct"], "ung_fp10k": r["Adaptive_Ungated"]["fp10k"],
        "gat_z05": r["Adaptive_Gated"]["z05"], "gat_fpr": r["Adaptive_Gated"]["fpr_pct"],
    } for r in summary]
    wins = _winners(flat, "model", [
        ("raw05", True, 3), ("fix_er", True, 3), ("fix_fpr", False, 2), ("fix_fp10k", False, 1),
        ("ung_z05", True, 3), ("ung_z01", True, 3), ("ung_er", True, 3), ("ung_fpr", False, 2), ("ung_fp10k", False, 1),
        ("gat_z05", True, 3), ("gat_fpr", False, 2),
    ])

    # Paired contrasts: Adaptive vs Fixed within each model
    contrasts = []
    for m in ("CA_NeuralBTSP_V2", "NeuralBTSP_V1", "OnlineLOO_NLMS", "Frozen_NeuralBTSP"):
        for ar in ("Adaptive_Ungated", "Adaptive_Gated"):
            a = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == ar)].set_index("stream")
            b = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == "Fixed_p995")].set_index("stream")
            cm = a.index.intersection(b.index)
            for col in ("exact_pauc_05_z", "exact_pauc_01_z", "event_recall", "test_fpr", "fp_ep_per_10k_nom"):
                contrasts.append({"model": m, "rule": ar, "metric": col, **_paired_wilcoxon(a.loc[cm, col].to_numpy(), b.loc[cm, col].to_numpy(), n_boot=2000)})

    # Parity check CA & Frozen vs historical CSV
    parity = {}
    for m in ("CA_NeuralBTSP_V2", "Frozen_NeuralBTSP"):
        a = pf_5c[(pf_5c["model"] == m) & (pf_5c["rule"] == "Fixed_p995")].set_index(["stream", "seed"])["test_fpr"]
        b = old_5c[(old_5c["model"] == m) & (old_5c["rule"] == "Fixed_p995")].set_index(["stream", "seed"])["test_fpr"]
        cm = a.index.intersection(b.index)
        parity[m] = float(np.max(np.abs(a.loc[cm] - b.loc[cm])))
    return {"table": summary, "winners": wins, "contrasts": contrasts, "parity_max_fpr_diff": parity}


# ==================== TABLE VI: SMAP+MSL 3-RULE & HOLM FAMILIES ====================

def compute_table6() -> dict[str, Any]:
    pf_t6 = pd.read_csv(REP / "btsp_postfix_table6_smap_msl_3rules.csv")
    old_p2 = pd.read_csv(REP / "btsp_pass2_raw_norm_audit.csv")
    sm = json.loads((REP / "btsp_smap_msl_point_vs_contextual.json").read_text(encoding="utf-8"))
    t3_m118 = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_main118.csv")
    meta_df = pd.DataFrame(sm["per_stream_metadata"]).set_index("stream")
    static_df = pd.DataFrame(sm["per_stream_metrics"])

    # Verify NeuralBTSP joint parity vs btsp_t3_nbtsp_sigmoid_main118.csv
    nb_j = pf_t6[(pf_t6["model"] == "NeuralBTSP_Standalone") & (pf_t6["scoring_rule"] == "joint")].set_index(["stream", "seed"])
    t3_s = t3_m118[t3_m118["dataset"].isin(["SMAP", "MSL"])].set_index(["stream", "seed"])
    cm_nb = nb_j.index.intersection(t3_s.index)
    nb_joint_parity = max(float(np.max(np.abs(nb_j.loc[cm_nb, c] - t3_s.loc[cm_nb, c]))) for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr"))

    # Check CA & Delta-Rule delta between freshly seeded matched run and historical btsp_pass2_raw_norm_audit.csv
    delta_vs_hist: dict[str, Any] = {}
    for m in ("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "NeuralBTSP_NoPlast_Standalone"):
        delta_vs_hist[m] = {}
        for cls in ("point", "contextual", "mixed"):
            for rule in ("joint", "raw_l2", "ch0_only"):
                g_new = pf_t6[(pf_t6["model"] == m) & (pf_t6["post_warmup_class"] == cls) & (pf_t6["scoring_rule"] == rule)].groupby("stream").mean(numeric_only=True)
                g_old = old_p2[(old_p2["model"] == m) & (old_p2["post_warmup_class"] == cls) & (old_p2["scoring_rule"] == rule)].groupby("stream").mean(numeric_only=True)
                delta_vs_hist[m][f"{cls}_{rule}"] = {
                    "new_p05": float(g_new["exact_pauc_05"].mean()), "old_p05": float(g_old["exact_pauc_05"].mean()),
                    "new_p01": float(g_new["exact_pauc_01"].mean()), "old_p01": float(g_old["exact_pauc_01"].mean()),
                    "new_er": float(g_new["event_recall"].mean()), "old_er": float(g_old["event_recall"].mean()),
                    "new_fpr_pct": float(100.0 * g_new["test_fpr"].mean()), "old_fpr_pct": float(100.0 * g_old["test_fpr"].mean()),
                }

    # Build unified 5-model 3-rule frame:
    # - Always use freshly rerun NeuralBTSP_Standalone (corrected sigmoid) & NeuralDeltaFWP (matched schedule)
    #   and OnlineLOO_NLMS (deterministic from old_p2).
    # - For CA_NeuralBTSP_V2 and NoPlast: verify historical vs seeded (report both; use historical CA to stay
    #   100% consistent with Table II Main-118 AND report seeded CA parity!).
    df_3r_seeded = pd.concat([pf_t6, old_p2[old_p2["model"] == "OnlineLOO_NLMS"]], ignore_index=True)
    df_3r_m118_aligned = pd.concat([
        pf_t6[pf_t6["model"] == "NeuralBTSP_Standalone"],
        old_p2[old_p2["model"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone"])],
    ], ignore_index=True)

    failing_4 = ("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3")
    winning_9 = ("MSL:F-8", "MSL:M-2", "MSL:M-3", "MSL:M-4", "MSL:M-5", "SMAP:E-10", "SMAP:E-11", "SMAP:F-3", "SMAP:P-1")

    def _summarize_3r(df_src: pd.DataFrame) -> dict[str, Any]:
        s_avg = df_src.groupby(["model", "scoring_rule", "post_warmup_class", "stream"], as_index=False).mean(numeric_only=True)
        strata_out: dict[str, Any] = {}
        for sname, mask in (
            ("point_36", s_avg["post_warmup_class"] == "point"),
            ("contextual_15", s_avg["post_warmup_class"] == "contextual"),
            ("mixed_2", s_avg["post_warmup_class"] == "mixed"),
            ("failing_4", s_avg["stream"].isin(failing_4)),
            ("winning_9", s_avg["stream"].isin(winning_9)),
            ("all_53", pd.Series(True, index=s_avg.index)),
        ):
            sub = s_avg[mask]
            strata_out[sname] = {}
            for m in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone"):
                strata_out[sname][m] = {}
                for rule in ("joint", "raw_l2", "ch0_only"):
                    g = sub[(sub["model"] == m) & (sub["scoring_rule"] == rule)]
                    strata_out[sname][m][rule] = {
                        "n": int(len(g)), "pauc05": float(g["exact_pauc_05"].mean()), "pauc01": float(g["exact_pauc_01"].mean()),
                        "early64_exact": float(g["early64_pauc_05_exact"].mean()), "er": float(g["event_recall"].mean()),
                        "f1": float(g["f1"].mean()), "test_fpr_pct": float(100.0 * g["test_fpr"].mean()),
                        "hold_fpr_pct": float(100.0 * g["hold_fpr"].mean()),
                    }
        # Rule-vs-rule m=5 Holm tests (raw_l2 vs joint, ch0_only vs joint, ch0_only vs raw_l2)
        rule_tests: dict[str, Any] = {}
        models_5 = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone")
        for cls in ("contextual", "point"):
            rule_tests[cls] = {}
            for r_a, r_b in (("raw_l2", "joint"), ("ch0_only", "joint"), ("ch0_only", "raw_l2")):
                for met in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
                    rows_t = []
                    for m in models_5:
                        ga = s_avg[(s_avg["post_warmup_class"] == cls) & (s_avg["model"] == m) & (s_avg["scoring_rule"] == r_a)].set_index("stream")[met]
                        gb = s_avg[(s_avg["post_warmup_class"] == cls) & (s_avg["model"] == m) & (s_avg["scoring_rule"] == r_b)].set_index("stream")[met]
                        cm = ga.index.intersection(gb.index)
                        rows_t.append({"model": m, **_paired_wilcoxon(ga.loc[cm].to_numpy(), gb.loc[cm].to_numpy())})
                    for r, pa in zip(rows_t, _holm([r["p_raw"] for r in rows_t])):
                        r["p_holm_m5"] = pa
                    rule_tests[cls][f"{r_a}_vs_{r_b}_{met}"] = rows_t
        return {"strata": strata_out, "rule_tests_m5": rule_tests}

    # Contextual & Point Holm families vs static baselines, input controls, matched controls, and analytical chance
    # using corrected NeuralBTSP (from pf_t6) + Table II Main-118 models
    s_pf = df_3r_m118_aligned[df_3r_m118_aligned["scoring_rule"] == "joint"].groupby(["model", "post_warmup_class", "stream"], as_index=False).mean(numeric_only=True)
    s_ch0 = df_3r_m118_aligned[df_3r_m118_aligned["scoring_rule"] == "ch0_only"].groupby(["model", "post_warmup_class", "stream"], as_index=False).mean(numeric_only=True)

    def _get_vec(cls: str, model: str, metric: str, rule: str = "joint") -> pd.Series:
        if model == "Null_IID":
            col = {"exact_pauc_05": "ana_rand_05", "exact_pauc_01": "ana_rand_01"}[metric]
            return meta_df[meta_df["post_warmup_class"] == cls][col].sort_index()
        src = s_ch0 if rule == "ch0_only" else s_pf
        sub = src[(src["post_warmup_class"] == cls) & (src["model"] == model)]
        if not sub.empty:
            return sub.set_index("stream")[metric].sort_index()
        st_sub = static_df[(static_df["post_warmup_class"] == cls) & (static_df["model"] == model)]
        return st_sub.set_index("stream")[metric].sort_index()

    static_7 = ["TimesNet", "TranAD", "AnomalyTransformer", "CATCH", "DCdetector", "NCAD", "PCA-LinPred-LN"]
    static_6 = static_7[:6]
    input_2 = ["Obs_Ch0_AbsZ", "Obs_MaxAbsZ"]
    matched_3 = ["NeuralBTSP_NoPlast_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS"]
    fams = {
        "F1b_all_static_7": static_7, "F1_static_deep_6": static_6,
        "F2_input_controls_2": input_2, "F3_matched_controls_3": matched_3,
        "F4_chance_1": ["Null_IID"],
        "F_omnibus_13": [*static_7, *input_2, *matched_3, "Null_IID"],
    }

    holm_t6: dict[str, Any] = {}
    for cls in ("contextual", "point"):
        holm_t6[cls] = {}
        for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
            holm_t6[cls][cand] = {}
            for met in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
                va = _get_vec(cls, cand, met, "joint")
                holm_t6[cls][cand][met] = {}
                for fname, comps in fams.items():
                    if met == "test_fpr" and "Null_IID" in comps:
                        continue
                    rlist = []
                    for b in comps:
                        vb = _get_vec(cls, b, met, "joint")
                        cm = va.index.intersection(vb.index)
                        rlist.append({"base": b, **_paired_wilcoxon(va.loc[cm].to_numpy(), vb.loc[cm].to_numpy())})
                    for r, pa in zip(rlist, _holm([r["p_raw"] for r in rlist])):
                        r["p_holm"] = pa
                    holm_t6[cls][cand][met][fname] = rlist
            # Target-aware ch0 vs chance & vs Obs_Ch0_AbsZ
            va0 = _get_vec(cls, cand, "exact_pauc_05", "ch0_only")
            holm_t6[cls][cand]["ch0_vs_chance_p05"] = _paired_wilcoxon(va0.to_numpy(), _get_vec(cls, "Null_IID", "exact_pauc_05").loc[va0.index].to_numpy())
            holm_t6[cls][cand]["ch0_vs_ObsCh0_p05"] = _paired_wilcoxon(va0.to_numpy(), _get_vec(cls, "Obs_Ch0_AbsZ", "exact_pauc_05").loc[va0.index].to_numpy())

    # Table VI bold/underline winners above the rule (9 models)
    t6_top9 = ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone",
               "PCA-LinPred-LN", "NCAD", "CATCH", "TimesNet"]
    t6_rows = []
    for m in t6_top9:
        t6_rows.append({
            "model": m,
            "pt_p05": float(_get_vec("point", m, "exact_pauc_05").mean()),
            "pt_p01": float(_get_vec("point", m, "exact_pauc_01").mean()),
            "pt_er": float(_get_vec("point", m, "event_recall").mean()),
            "pt_fpr": float(100.0 * _get_vec("point", m, "test_fpr").mean()),
            "cx_p05": float(_get_vec("contextual", m, "exact_pauc_05").mean()),
            "cx_p01": float(_get_vec("contextual", m, "exact_pauc_01").mean()),
            "cx_er": float(_get_vec("contextual", m, "event_recall").mean()),
            "cx_fpr": float(100.0 * _get_vec("contextual", m, "test_fpr").mean()),
        })
    t6_wins = _winners(t6_rows, "model", [
        ("pt_p05", True, 3), ("pt_p01", True, 3), ("pt_er", True, 3), ("pt_fpr", False, 2),
        ("cx_p05", True, 3), ("cx_p01", True, 3), ("cx_er", True, 3), ("cx_fpr", False, 2),
    ])

    return {
        "neuralbtsp_joint_parity_vs_t3_main118": nb_joint_parity,
        "seeded_vs_historical_deltas": delta_vs_hist,
        "main118_aligned_3rules": _summarize_3r(df_3r_m118_aligned),
        "fully_seeded_matched_3rules": _summarize_3r(df_3r_seeded),
        "table6_top9_winners": {"rows": t6_rows, "winners": t6_wins},
        "holm_families": holm_t6,
    }


# ==================== FIGURE 5: UNIFIED 12-MODEL SWITCHING STATS ====================

def compute_switching_stats() -> dict[str, Any]:
    t3 = json.loads((REP / "btsp_t3_switching_seeded.json").read_text(encoding="utf-8"))
    comp = json.loads((REP / "btsp_postfix_switching_companions.json").read_text(encoding="utf-8"))

    out: dict[str, Any] = {"parity_vs_t3": comp["parity_vs_btsp_t3_switching_seeded"]}
    for suite in ("aba_4000", "abcab_5800"):
        df_t3 = pd.DataFrame(t3[suite]["per_seed_rows"])
        df_cp = pd.DataFrame(comp[suite]["per_seed_rows"])
        df = pd.concat([df_t3, df_cp[df_cp["model"].isin(["Hsig_Clip", "CA_SinglePop", "BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh"])]], ignore_index=True)
        agg = {}
        for m, g in df.groupby("model"):
            agg[str(m)] = {
                "retA_pct": float(100.0 * g["return_a_burst100_fpr"].mean()),
                "retA_sd": float(100.0 * g["return_a_burst100_fpr"].std(ddof=1)),
                "retB_pct": float(100.0 * g["return_b_burst100_fpr"].mean()) if "return_b_burst100_fpr" in g.columns else float("nan"),
                "post_fault_pct": float(100.0 * g["post_fault_recovery_fpr"].mean()),
                "post_fault_sd": float(100.0 * g["post_fault_recovery_fpr"].std(ddof=1)),
                "fault_er": float(g["fault_event_recall"].mean()),
            }
        # Key paired Wilcoxon tests
        ca = df[df["model"] == "CA_NeuralBTSP"].sort_values("seed")
        bd = df[df["model"] == "BoundedDeltaFWP"].sort_values("seed")
        mets = ["return_a_burst100_fpr", "post_fault_recovery_fpr"] + (["return_b_burst100_fpr"] if suite == "abcab_5800" else [])
        vs_ca = []
        for other in ("CA_SinglePop", "Hsig_Clip", "BoundedDeltaFWP", "BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh",
                      "NoCompetition", "OnlineLOO_NLMS", "BoundedRefNLMS", "TrueSinglePop", "NeuralBTSP"):
            go = df[df["model"] == other].sort_values("seed")
            for met in mets:
                vs_ca.append({"cand": "CA_NeuralBTSP", "base": other, "metric": met, **_paired_wilcoxon(ca[met].to_numpy(), go[met].to_numpy(), n_boot=2000)})
        # Holm across 5 unmatched baselines on Return-A
        unmatched_5 = {"BoundedDeltaFWP", "NoCompetition", "OnlineLOO_NLMS", "BoundedRefNLMS", "TrueSinglePop"}
        idx_u5 = [i for i, r in enumerate(vs_ca) if r["base"] in unmatched_5 and r["metric"] == "return_a_burst100_fpr"]
        for i, pa in zip(idx_u5, _holm([vs_ca[i]["p_raw"] for i in idx_u5])):
            vs_ca[i]["p_holm_unmatched5"] = pa
        # Competition controls vs BoundedDeltaFWP
        comp_vs_bd = []
        for cand in ("BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh"):
            gc = df[df["model"] == cand].sort_values("seed")
            for met in mets:
                comp_vs_bd.append({"cand": cand, "base": "BoundedDeltaFWP", "metric": met, **_paired_wilcoxon(gc[met].to_numpy(), bd[met].to_numpy(), n_boot=2000)})
        out[suite] = {"aggregate": agg, "vs_CA_NeuralBTSP": vs_ca, "comp_controls_vs_BoundedDeltaFWP": comp_vs_bd}
    return out


def main() -> None:
    summary = {
        "table2_and_correlations": compute_table2_and_corrs(),
        "tables3_and_4": compute_table3_and_4(),
        "table5c_adaptive_thresholds": compute_table5c(),
        "table6_smap_msl": compute_table6(),
        "fig5_switching_unified": compute_switching_stats(),
    }
    summary["supplementary_audits"] = compute_extras(summary)
    out_path = REP / "btsp_postfix_sync_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[POSTFIX-STATS DONE] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
