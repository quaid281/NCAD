#!/usr/bin/env python3
"""Supplementary post-bug-fix statistical audits imported by analyze_btsp_postfix_stats.py.

Computes:
  1. UnboundedLMS peak-weight distribution (mean, median, IQR, p90, p95, max, cap hits)
     and 3-cap-stream vs. 32-stream decomposition vs. bounded NeuralBTSP.
  2. Table III(c) analytical random nulls + exact seed-42 observed parity checks.
  3. Main-118 & TE-131 paired tests vs. analytical chance and circular shift,
     CA_NeuralBTSP R^2_st correlations, and fit-time / max|W| telemetry.
  4. Table IV Peer-Mask Phase-1 MSE & FPR fold-ratios (both NeuralBTSP & CA) and
     Table V(c) m=4 Holm-adjusted adaptive-vs-fixed contrasts.
  5. Table VI contextual FPR range, fully-seeded-matched Holm families & winners,
     point-stream 3-outlier vs. 33-stream decomposition, and per-stream 4-failing breakdown.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (1.0 if not np.isfinite(pvals[i]) else pvals[i]))
    adj, run = [float("nan")] * m, 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(pvals[idx]):
            run = max(run, min(1.0, (m - rank) * float(pvals[idx])))
            adj[idx] = run
    return adj


def _pw(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> dict[str, Any]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    d = av - bv
    n = int(len(d))
    if n < 2:
        return {"n": n, "p_raw": float("nan")}
    p = 1.0 if np.all(np.abs(d) <= tol) else float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    return {
        "n": n, "cand_mean": float(np.mean(av)), "base_mean": float(np.mean(bv)),
        "diff_mean": float(np.mean(d)), "wins": int(np.sum(d > tol)), "losses": int(np.sum(d < -tol)),
        "p_raw": p,
    }


def _w_dist(df: pd.DataFrame) -> dict[str, Any]:
    w = df["max_abs_w"].to_numpy(float)
    s = df.groupby("stream")["max_abs_w"].mean().to_numpy(float)
    s_max = df.groupby("stream")["max_abs_w"].max()
    cap_rows = df[df["max_abs_w"] >= 9.99e5][["stream", "seed", "max_abs_w", "test_fpr", "exact_pauc_05"]]
    return {
        "n_runs": int(len(w)), "n_streams": int(len(s)),
        "per_run": {
            "mean": float(np.mean(w)), "median": float(np.median(w)),
            "p25": float(np.percentile(w, 25)), "p75": float(np.percentile(w, 75)),
            "p90": float(np.percentile(w, 90)), "p95": float(np.percentile(w, 95)),
            "max": float(np.max(w)),
            "n_hit_1e6_cap": int(np.sum(w >= 9.99e5)), "frac_hit_1e6_cap": float(np.mean(w >= 9.99e5)),
            "n_gt_100": int(np.sum(w > 100.0)), "n_gt_10": int(np.sum(w > 10.0)), "n_gt_2p5": int(np.sum(w > 2.5)),
        },
        "per_stream_mean": {
            "mean": float(np.mean(s)), "median": float(np.median(s)),
            "p25": float(np.percentile(s, 25)), "p75": float(np.percentile(s, 75)),
            "p90": float(np.percentile(s, 90)), "p95": float(np.percentile(s, 95)),
            "max": float(np.max(s)),
            "n_streams_any_seed_cap": int((s_max >= 9.99e5).sum()),
            "frac_streams_any_seed_cap": float((s_max >= 9.99e5).mean()),
            "n_streams_all_seeds_cap": int((df.groupby("stream")["max_abs_w"].min() >= 9.99e5).sum()),
        },
        "cap_hitting_runs": cap_rows.to_dict("records"),
    }


def compute_extras(summary_core: dict[str, Any]) -> dict[str, Any]:
    # 1. UnboundedLMS weight-growth distribution & 3-cap vs 32-noncap split
    t3_unb = pd.read_csv(REP / "btsp_t3_unbounded_matched_pooled35.csv")
    t3_nb = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_pooled35.csv")
    t3_dlt = pd.read_csv(REP / "btsp_t3_delta_matched_pooled35.csv")
    can = pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")
    cap_streams = set(t3_unb.loc[t3_unb["max_abs_w"] >= 9.99e5, "stream"].astype(str))

    u_s = t3_unb.groupby("stream", as_index=False).mean(numeric_only=True).set_index("stream")
    n_s = t3_nb.groupby("stream", as_index=False).mean(numeric_only=True).set_index("stream")
    noncap = sorted(set(u_s.index) - cap_streams)
    unb_split = {}
    for label, idxs in (("all_35", sorted(u_s.index)), ("noncap_32", noncap), ("cap_3", sorted(cap_streams))):
        unb_split[label] = {
            "n_streams": len(idxs),
            "unb_pauc05": float(u_s.loc[idxs, "exact_pauc_05"].mean()),
            "nb_pauc05": float(n_s.loc[idxs, "exact_pauc_05"].mean()),
            "unb_fpr_pct": float(100.0 * u_s.loc[idxs, "test_fpr"].mean()),
            "nb_fpr_pct": float(100.0 * n_s.loc[idxs, "test_fpr"].mean()),
            "unb_maxw_mean": float(u_s.loc[idxs, "max_abs_w"].mean()),
            "unb_maxw_median": float(u_s.loc[idxs, "max_abs_w"].median()),
            "nb_maxw_mean": float(n_s.loc[idxs, "max_abs_w"].mean()),
            "wilcoxon_pauc05": _pw(u_s.loc[idxs, "exact_pauc_05"].to_numpy(), n_s.loc[idxs, "exact_pauc_05"].to_numpy()),
            "wilcoxon_fpr": _pw(u_s.loc[idxs, "test_fpr"].to_numpy(), n_s.loc[idxs, "test_fpr"].to_numpy()),
            "wilcoxon_maxw": _pw(u_s.loc[idxs, "max_abs_w"].to_numpy(), n_s.loc[idxs, "max_abs_w"].to_numpy()),
        }
    unb_audit = {
        "UnboundedLMS": _w_dist(t3_unb),
        "NeuralBTSP_bounded": _w_dist(t3_nb),
        "NeuralDeltaFWP_matched": _w_dist(t3_dlt[t3_dlt["arm"] == "NeuralDeltaFWP"]),
        "OnlineLOO_RLS": _w_dist(can[can["arm"] == "OnlineLOO_RLS"]),
        "cap_vs_noncap_split": unb_split,
    }

    # 2. Table III(c) analytical nulls + exact seed-42 observed parity checks
    r3_null = json.loads((REP / "btsp_r3_null_pauc_summary.json").read_text(encoding="utf-8"))
    t3c = json.loads((REP / "btsp_postfix_null_shift_table3c.json").read_text(encoding="utf-8"))
    hai_new = pd.read_csv(REP / "btsp_t3_hai2204_seeded.csv")
    hai_s42 = hai_new[(hai_new["scope"] == "pooled_58") & (hai_new["seed"] == 42)].set_index("arm")
    p35_ref = {
        "CA_NeuralBTSP": can[(can["arm"] == "CA_NeuralBTSP") & (can["seed"] == 42)],
        "NeuralBTSP": t3_nb[t3_nb["seed"] == 42],
        "NeuralDeltaFWP": t3_dlt[(t3_dlt["arm"] == "NeuralDeltaFWP") & (t3_dlt["seed"] == 42)],
        "OnlineLOO_NLMS": can[(can["arm"] == "OnlineLOO_NLMS") & (can["seed"] == 42)],
    }
    t3c_parity = {
        "Pooled35_s42_obs05_abs_diff": {
            m: abs(float(t3c["Pooled35_seed42_50shifts"][m]["obs_05"]) - float(df["exact_pauc_05"].mean()))
            for m, df in p35_ref.items()
        },
        "HAI_s42_obs05_abs_diff": {
            k: abs(float(t3c["HAI_22.04_seed42_50shifts"][k]["obs_05"]) - float(hai_s42.loc[arm, "exact_pauc_05"]))
            for k, arm in (("NeuralBTSP", "NeuralBTSP_V1"), ("CA_NeuralBTSP", "CA_NeuralBTSP_V2"), ("NeuralDeltaFWP", "NeuralDeltaFWP"))
        },
        "analytical_nulls": {
            "Pooled35": {k: r3_null["mTSBench"]["Pooled-35"]["stream_mean"][k] for k in ("ana_rand_05", "ana_rand_01", "ana_rand_e64")},
            "HAI_22.04": {k: r3_null["HAI_22.04"][k] for k in ("ana_rand_05", "ana_rand_01", "ana_rand_e64")},
        },
    }

    # 3. Main-118 & TE-131 paired tests vs analytical chance & shift, CA R^2_st corr, fit_sec/max_w
    null_b = pd.read_csv(REP / "btsp_r3_null_pauc_baselines.csv")
    r2_sc = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    ca_a = pd.concat([pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv"), r2_sc[r2_sc["suite"] == "archive118"]], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    ca_p = pd.concat([pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv"), r2_sc[r2_sc["suite"] == "prospective131"]], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    nb_a = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_main118.csv")
    nb_p = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_te131.csv")
    nopl_a = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv").query("arm == 'NeuralBTSP_NoPlast_Standalone'")

    # CA R^2_st correlation (matching NeuralBTSP correlation structure)
    ca_s = ca_a[ca_a["arm"] == "CA_NeuralBTSP_V2"].groupby("stream", as_index=False).mean(numeric_only=True)
    nopl_s = nopl_a.groupby("stream", as_index=False).mean(numeric_only=True)
    m_ca = ca_s.merge(nopl_s[["stream", "exact_pauc_05"]], on="stream", suffixes=("", "_nopl"))
    m_ca["delta_pauc_05"] = m_ca["exact_pauc_05"] - m_ca["exact_pauc_05_nopl"]

    def _sp(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(x) & np.isfinite(y)
        sr = stats.spearmanr(x[ok], y[ok])
        return {"n": int(np.sum(ok)), "spearman_r": float(sr.statistic), "spearman_p": float(sr.pvalue)}

    vs_null_scale: dict[str, Any] = {}
    for sname, cohort, df_nb, df_ca in (("Main118", "Archive-118", nb_a, ca_a[ca_a["arm"] == "CA_NeuralBTSP_V2"]),
                                        ("TE131", "Tuning-Excluded-131", nb_p, ca_p[ca_p["arm"] == "CA_NeuralBTSP_V2"])):
        nb_m = df_nb.groupby("stream").mean(numeric_only=True)
        ca_m = df_ca.groupby("stream").mean(numeric_only=True)
        nu = null_b[null_b["cohort"] == cohort].set_index("stream")
        vs_null_scale[sname] = {}
        for mname, mm in (("NeuralBTSP_corrected", nb_m), ("CA_NeuralBTSP", ca_m)):
            cm = mm.index.intersection(nu.index)
            vs_null_scale[sname][mname] = {
                f"{mc}_vs_{nc}": _pw(mm.loc[cm, mc].to_numpy(), nu.loc[cm, nc].to_numpy())
                for mc, nc in (("exact_pauc_05", "ana_rand_05"), ("exact_pauc_01", "ana_rand_01"),
                               ("early64_pauc_05", "ana_rand_e64"), ("exact_pauc_05", "nlms_circ_05"),
                               ("exact_pauc_01", "nlms_circ_01"), ("early64_pauc_05", "nlms_circ_e64"))
            }

    scale_extra = {
        "CA_w_skill_r2_correlations": {
            "w_skill_vs_pauc05": _sp(m_ca["w_skill_r2"].to_numpy(), m_ca["exact_pauc_05"].to_numpy()),
            "w_skill_vs_delta_pauc05": _sp(m_ca["w_skill_r2"].to_numpy(), m_ca["delta_pauc_05"].to_numpy()),
            "w_skill_vs_test_fpr": _sp(m_ca["w_skill_r2"].to_numpy(), m_ca["test_fpr"].to_numpy()),
        },
        "Main118_ncal_vs_abs_hold_err": {
            "CA_NeuralBTSP": _sp(
                ca_s["stream"].map({str(r["stream"]): max(0, int(int(r["n_train"]) * 0.35) - 320 + 1) // 2 for r in pd.read_csv(REP / "btsp_mtsbench_348_manifest.csv").to_dict("records") if pd.notna(r.get("n_train"))}).to_numpy(float),
                np.abs(ca_s["hold_fpr"].to_numpy(float) - 0.005),
            ),
            "NeuralBTSP_corrected": _sp(
                nb_a.groupby("stream", as_index=False).mean(numeric_only=True)["stream"].map({str(r["stream"]): max(0, int(int(r["n_train"]) * 0.35) - 320 + 1) // 2 for r in pd.read_csv(REP / "btsp_mtsbench_348_manifest.csv").to_dict("records") if pd.notna(r.get("n_train"))}).to_numpy(float),
                np.abs(nb_a.groupby("stream", as_index=False).mean(numeric_only=True)["hold_fpr"].to_numpy(float) - 0.005),
            ),
        },
        "Main118_fit_and_maxw": {
            "NeuralBTSP_fit_sec": {"mean": float(nb_a["fit_sec"].mean()), "p95": float(np.percentile(nb_a["fit_sec"], 95)), "max": float(nb_a["fit_sec"].max())},
            "CA_fit_sec": {"mean": float(ca_a.loc[ca_a["arm"] == "CA_NeuralBTSP_V2", "fit_sec"].mean()), "max": float(ca_a.loc[ca_a["arm"] == "CA_NeuralBTSP_V2", "fit_sec"].max())},
            "NeuralBTSP_max_abs_w": float(nb_a.groupby("stream")["max_abs_w"].mean().mean()),
            "CA_max_abs_w": float(ca_a[ca_a["arm"] == "CA_NeuralBTSP_V2"].groupby("stream")["max_abs_w"].mean().mean()),
            "DeltaRule_max_abs_w": float(ca_a[ca_a["arm"] == "NeuralDeltaFWP"].groupby("stream")["max_abs_w"].mean().mean()),
        },
        "paired_vs_chance_and_shift": vs_null_scale,
    }

    # 4. Table IV Peer-Mask MSE & FPR fold-ratios + H_sig step contrasts + Table V(c) m=4 Holm
    pf_abl = pd.read_csv(REP / "btsp_postfix_table4_ablations.csv")
    pf_hsig = pd.read_csv(REP / "btsp_postfix_table4_hsig.csv")
    hsig_steps: dict[str, Any] = {}
    for label, a_df, b_df in (
        ("V1Sig_RevP2_vs_NeuralBTSP", pf_hsig[pf_hsig["arm"] == "V1Sig_RevisedP2Only"], pf_abl[pf_abl["arm"] == "NeuralBTSP"]),
        ("H_sig_vs_V1Sig_RevP2", pf_hsig[pf_hsig["arm"] == "V1_PerChanComp_RevisedP2_SigEta"], pf_hsig[pf_hsig["arm"] == "V1Sig_RevisedP2Only"]),
        ("H_sig_vs_NeuralBTSP", pf_hsig[pf_hsig["arm"] == "V1_PerChanComp_RevisedP2_SigEta"], pf_abl[pf_abl["arm"] == "NeuralBTSP"]),
        ("CA_Full_vs_H_sig", pf_hsig[pf_hsig["arm"] == "CA_Full"], pf_hsig[pf_hsig["arm"] == "V1_PerChanComp_RevisedP2_SigEta"]),
    ):
        a_s, b_s = a_df.groupby("stream").mean(numeric_only=True), b_df.groupby("stream").mean(numeric_only=True)
        cm = a_s.index.intersection(b_s.index)
        hsig_steps[label] = {c: _pw(a_s.loc[cm, c].to_numpy(), b_s.loc[cm, c].to_numpy()) for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "hold_fpr")}
    peer_ratios: dict[str, Any] = {}
    for label, base_df, self_df in (
        ("NeuralBTSP", pf_abl[pf_abl["arm"] == "NeuralBTSP"], pf_abl[pf_abl["arm"] == "NeuralBTSP_AllowSelf"]),
        ("CA_NeuralBTSP", pf_hsig[pf_hsig["arm"] == "CA_Full"], pf_abl[pf_abl["arm"] == "CA_AllowSelf"]),
    ):
        b_s = base_df.groupby("stream").mean(numeric_only=True)
        s_s = self_df.groupby("stream").mean(numeric_only=True)
        cm = b_s.index.intersection(s_s.index)
        p1_b, p1_s = float(b_s.loc[cm, "p1_val_mse"].mean()), float(s_s.loc[cm, "p1_val_mse"].mean())
        fp_b, fp_s = float(b_s.loc[cm, "test_fpr"].mean()), float(s_s.loc[cm, "test_fpr"].mean())
        peer_ratios[label] = {
            "p1_mse_peer": p1_b, "p1_mse_self": p1_s, "p1_mse_fold_reduction": p1_b / max(p1_s, 1e-12),
            "test_fpr_peer_pct": 100.0 * fp_b, "test_fpr_self_pct": 100.0 * fp_s, "test_fpr_fold_increase": fp_s / max(fp_b, 1e-12),
            "wilcoxon_p1_mse": _pw(s_s.loc[cm, "p1_val_mse"].to_numpy(), b_s.loc[cm, "p1_val_mse"].to_numpy()),
            "wilcoxon_test_fpr": _pw(s_s.loc[cm, "test_fpr"].to_numpy(), b_s.loc[cm, "test_fpr"].to_numpy()),
            "wilcoxon_pauc05": _pw(s_s.loc[cm, "exact_pauc_05"].to_numpy(), b_s.loc[cm, "exact_pauc_05"].to_numpy()),
        }

    # Table V(c) m=4 Holm across the 4 models per (rule, metric)
    t5_c = summary_core["table5c_adaptive_thresholds"]["contrasts"]
    t5_holm: dict[str, Any] = {}
    for rule in ("Adaptive_Ungated", "Adaptive_Gated"):
        for met in ("exact_pauc_05_z", "exact_pauc_01_z", "event_recall", "test_fpr", "fp_ep_per_10k_nom"):
            sub = [r for r in t5_c if r["rule"] == rule and r["metric"] == met]
            adjs = _holm([r["p_raw"] for r in sub])
            t5_holm[f"{rule}_{met}"] = [{**r, "p_holm_m4": pa} for r, pa in zip(sub, adjs)]

    # 5. Table VI extra audits: contextual FPR range, point 3-outlier split, per-stream failing 4, seeded-matched Holm
    pf_t6 = pd.read_csv(REP / "btsp_postfix_table6_smap_msl_3rules.csv")
    old_p2 = pd.read_csv(REP / "btsp_pass2_raw_norm_audit.csv")
    sm = json.loads((REP / "btsp_smap_msl_point_vs_contextual.json").read_text(encoding="utf-8"))
    meta_df = pd.DataFrame(sm["per_stream_metadata"]).set_index("stream")
    static_df = pd.DataFrame(sm["per_stream_metrics"])

    df_seeded = pd.concat([pf_t6, old_p2[old_p2["model"] == "OnlineLOO_NLMS"]], ignore_index=True)
    df_m118 = pd.concat([pf_t6[pf_t6["model"] == "NeuralBTSP_Standalone"],
                         old_p2[old_p2["model"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone"])]], ignore_index=True)

    # Contextual FPR range across 4 adaptive models
    adapt4 = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS")
    cx_range = {}
    for label, src in (("main118_aligned", df_m118), ("fully_seeded_matched", df_seeded)):
        vals = {
            m: float(100.0 * src[(src["model"] == m) & (src["scoring_rule"] == "joint") & (src["post_warmup_class"] == "contextual")].groupby("stream")["test_fpr"].mean().mean())
            for m in adapt4
        }
        cx_range[label] = {"per_model_pct": vals, "min_pct": min(vals.values()), "max_pct": max(vals.values())}

    # Point 3-outlier vs 33-stream FPR decomposition (CA top-3 SMAP point outliers)
    pt_s = df_m118[(df_m118["scoring_rule"] == "joint") & (df_m118["post_warmup_class"] == "point")].groupby(["model", "stream"], as_index=False)["test_fpr"].mean()
    ca_pt = pt_s[pt_s["model"] == "CA_NeuralBTSP_V2"].sort_values("test_fpr", ascending=False)
    out3 = list(ca_pt.head(3)["stream"])
    pt_decomp = {"ca_top3_outlier_streams": out3}
    for m in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP"):
        gm = pt_s[pt_s["model"] == m]
        pt_decomp[m] = {
            "top3_fpr_pct": float(100.0 * gm[gm["stream"].isin(out3)]["test_fpr"].mean()),
            "other33_fpr_pct": float(100.0 * gm[~gm["stream"].isin(out3)]["test_fpr"].mean()),
            "all36_fpr_pct": float(100.0 * gm["test_fpr"].mean()),
        }

    # Failing 4 contextual per-stream table (main118_aligned + matched DeltaRule)
    failing_4 = ("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3")
    f4_s = df_seeded[df_seeded["stream"].isin(failing_4)].groupby(["stream", "model", "scoring_rule"], as_index=False)[["exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr"]].mean()
    f4_table = f4_s.to_dict("records")

    # Fully-seeded-matched Holm families for CA & NeuralBTSP (to verify sensitivity to matched DeltaRule & seeded CA)
    s_j = df_seeded[df_seeded["scoring_rule"] == "joint"].groupby(["model", "post_warmup_class", "stream"], as_index=False).mean(numeric_only=True)
    def _gv(cls: str, model: str, met: str) -> pd.Series:
        if model == "Null_IID":
            return meta_df[meta_df["post_warmup_class"] == cls][{"exact_pauc_05": "ana_rand_05", "exact_pauc_01": "ana_rand_01"}[met]].sort_index()
        sub = s_j[(s_j["post_warmup_class"] == cls) & (s_j["model"] == model)]
        if not sub.empty:
            return sub.set_index("stream")[met].sort_index()
        return static_df[(static_df["post_warmup_class"] == cls) & (static_df["model"] == model)].set_index("stream")[met].sort_index()

    seeded_holm: dict[str, Any] = {}
    matched_3 = ["NeuralBTSP_NoPlast_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS"]
    static_7 = ["TimesNet", "TranAD", "AnomalyTransformer", "CATCH", "DCdetector", "NCAD", "PCA-LinPred-LN"]
    for cls in ("contextual", "point"):
        seeded_holm[cls] = {}
        for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
            seeded_holm[cls][cand] = {}
            for fname, comps in (("F1b_all_static_7", static_7), ("F3_matched_controls_3", matched_3), ("F4_chance_1", ["Null_IID"])):
                for met in ("exact_pauc_05", "test_fpr"):
                    if met == "test_fpr" and "Null_IID" in comps:
                        continue
                    va = _gv(cls, cand, met)
                    rl = [{"base": b, **_pw(va.loc[va.index.intersection(_gv(cls, b, met).index)].to_numpy(), _gv(cls, b, met).loc[va.index.intersection(_gv(cls, b, met).index)].to_numpy())} for b in comps]
                    for r, pa in zip(rl, _holm([r["p_raw"] for r in rl])):
                        r["p_holm"] = pa
                    seeded_holm[cls][cand][f"{fname}_{met}"] = rl

    return {
        "unbounded_weight_growth_distribution": unb_audit,
        "table3c_analytical_nulls_and_parity": t3c_parity,
        "scale_extra_audits": scale_extra,
        "table4_peer_mask_ratios": peer_ratios,
        "table4_hsig_step_contrasts": hsig_steps,
        "table5c_holm_m4": t5_holm,
        "table6_extra_audits": {
            "contextual_fpr_range": cx_range,
            "point_3outlier_vs_33_decomp": pt_decomp,
            "failing_4_per_stream": f4_table,
            "seeded_matched_holm_sensitivity": seeded_holm,
        },
    }
