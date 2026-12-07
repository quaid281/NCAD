#!/usr/bin/env python3
"""Path A Dev-19 Matched-Rate Evaluation & Unified Single-Pipeline Archive Audit.

Part 1 (--run-dev19): Evaluates all 7 matched-rate JEPA/Lite/MH1D controls across
the 19 non-GHL development streams (3 seeds, disjoint 4-block causal split) by
reusing run_r5_confound_and_chance_audit._run_stream_seed cleanly.

Part 2 (--analyze-only): Builds ONE unified single-pipeline summary JSON
(reports/path_a_unified_summary.json) consolidating:
  - Unified 118-stream archive table (r5 JEPA/Lite/MH1D + r5 NCAD/AT + archive ext)
  - Exact BH-adjusted p-values across the 4 primary matched contrasts + secondary
  - Exact archive 118-stream no-skill PR-AUC (mean/median prevalence)
  - OPPORTUNITY late-horizon anomaly-location diagnostic
  - Unified 3-seed screening cascade, 3-seed nested LODO cost routing, all 9 dataset
    exclusions, and dev19 matched-p99.5 comparison.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import W, _build_schedule, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import (
    SEEDS_3, _paired_summary, _run_stream_seed,
)
from scripts.tnnls_revision.run_r5_external_baselines import _split_nominal_dev_4block

METRIC_COLS = (
    "cal_rate", "hold_fpr", "test_fpr", "f1", "precision", "recall", "pr_auc",
    "event_recall", "er_perm", "er_excess_perm", "mean_delay", "delay_perm",
    "delay_gain_perm", "fa_ep_1k_test",
)
PRIMARY_CONTRASTS = (
    ("cal_effect_MH1D_p995_vs_SPOT", "MH1D_Softmax", "cal0.005", "MH1D_Softmax", "deployed"),
    ("matched_Lite_p995_vs_MH1D_p995", "Lite", "cal0.005", "MH1D_Softmax", "cal0.005"),
    ("peak_MH1D_Softmax_vs_PlainL2_p995", "MH1D_Softmax", "cal0.005", "MH1D_PlainL2", "cal0.005"),
    ("clean_ZCA_Mahal_vs_Raw_p995", "Lite_Mahal_L2", "cal0.005", "Lite_Raw_L2", "cal0.005"),
)
SECONDARY_CONTRASTS = (
    ("clean_vote_Quorum_vs_Mahal_p995", "Lite", "cal0.005", "Lite_Mahal_L2", "cal0.005"),
    ("zca_vs_softmax_Mahal_vs_MH1D_p995", "Lite_Mahal_L2", "cal0.005", "MH1D_Softmax", "cal0.005"),
    ("confounded_Lite_dep_vs_MH1D_SPOT", "Lite", "deployed", "MH1D_Softmax", "deployed"),
    ("budget1pct_MH1D_vs_Lite_f01", "MH1D_Softmax", "posthoc_f01", "Lite", "posthoc_f01"),
    ("fisher_vs_MH1D_p995", "Lite_Fisher", "cal0.005", "MH1D_Softmax", "cal0.005"),
)


def _bh_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = int(order[rank_idx])
        val = float(pvals[orig_i]) * m / (rank_idx + 1)
        running = min(running, val)
        adj[orig_i] = min(1.0, running)
    return [float(x) for x in adj]


def _frame_stats(df: pd.DataFrame) -> dict[str, Any]:
    out = {c: float(df[c].mean()) for c in METRIC_COLS if c in df.columns}
    out["n_streams"] = int(len(df))
    out["hold_fpr_med"] = float(df["hold_fpr"].median())
    out["test_fpr_med"] = float(df["test_fpr"].median())
    if "fa_ep_1k_test" in df.columns:
        out["fa_ep_1k_test_med"] = float(df["fa_ep_1k_test"].median())
    return out


def _compute_archive_prevalence_and_opp(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    rows = []
    opp_starts: list[float] = []
    opp_ends: list[float] = []
    for ds, ch in pairs:
        _, _, y = load_stream(ds, ch)
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        pi = float(np.mean(y_tl > 0))
        rows.append({"dataset": ds, "channel": ch, "pi": pi, "len": len(y_tl)})
        if ds == "OPPORTUNITY":
            idx = np.flatnonzero(y_tl > 0)
            if len(idx):
                opp_starts.append(float(idx[0] / len(y_tl)))
                opp_ends.append(float(idx[-1] / len(y_tl)))
    pdf = pd.DataFrame(rows)
    return {
        "overall_mean_pi": float(pdf["pi"].mean()),
        "overall_median_pi": float(pdf["pi"].median()),
        "per_dataset_pi": pdf.groupby("dataset")["pi"].mean().round(4).to_dict(),
        "opportunity_start_frac_min": float(min(opp_starts)) if opp_starts else float("nan"),
        "opportunity_start_frac_max": float(max(opp_starts)) if opp_starts else float("nan"),
        "opportunity_end_frac_max": float(max(opp_ends)) if opp_ends else float("nan"),
    }


def _nested_lodo_3seed(
    lite_df: pd.DataFrame, fb_df: pd.DataFrame, weights: tuple[float, ...],
) -> dict[str, Any]:
    """3-seed nested leave-one-dataset-out readiness gate routing."""
    ds_list = sorted(lite_df.index.get_level_values(0).unique())
    tau_f_grid = (0.02, 0.05, 0.08, 0.10, 1.0)
    tau_k_grid = (0.35, 0.50, 0.65, 1.0)
    gate_grid = [(-1.0, -1.0)] + [(a, b) for a in tau_f_grid for b in tau_k_grid]

    per_w: dict[str, Any] = {}
    per_ds_w3: dict[str, Any] = {}
    for w in weights:
        chosen_rows: list[pd.Series] = []
        acc_total = 0
        for hold_ds in ds_list:
            tr_mask = lite_df.index.get_level_values(0) != hold_ds
            te_mask = lite_df.index.get_level_values(0) == hold_ds
            best_j, best_g = 1e9, (-1.0, -1.0)
            tr_l, tr_f = lite_df.loc[tr_mask], fb_df.loc[tr_mask]
            for tf, tk in gate_grid:
                m_tr = (tr_l["n_cal"] >= 500) & (tr_l["hold_fpr"] <= tf) & (tr_l["ks_norm"] <= tk)
                er_tr = float(np.nanmean(np.where(m_tr, tr_l["event_recall"], tr_f["event_recall"])))
                fpr_tr = float(np.nanmean(np.where(m_tr, tr_l["test_fpr"], tr_f["test_fpr"])))
                j_tr = (1.0 - er_tr) + w * fpr_tr
                if j_tr < best_j - 1e-12:
                    best_j, best_g = j_tr, (tf, tk)
            tf, tk = best_g
            te_l, te_f = lite_df.loc[te_mask], fb_df.loc[te_mask]
            m_te = (te_l["n_cal"] >= 500) & (te_l["hold_fpr"] <= tf) & (te_l["ks_norm"] <= tk)
            ds_rows = [te_l.loc[ix] if use_l else te_f.loc[ix] for ix, use_l in zip(te_l.index, m_te)]
            chosen_rows.extend(ds_rows)
            acc_total += int(m_te.sum())
            if abs(w - 3.0) < 1e-9:
                ds_df = pd.DataFrame(ds_rows)
                per_ds_w3[hold_ds] = {
                    "acc": int(m_te.sum()), "n": int(len(te_l)), "gate": [tf, tk],
                    "er": float(ds_df["event_recall"].mean()), "f1": float(ds_df["f1"].mean()),
                    "test_fpr": float(ds_df["test_fpr"].mean()),
                }
        cdf = pd.DataFrame(chosen_rows)
        j_te = float((1.0 - cdf["event_recall"].mean()) + w * cdf["test_fpr"].mean())
        j_fb = float((1.0 - fb_df["event_recall"].mean()) + w * fb_df["test_fpr"].mean())
        per_w[f"w={w:g}"] = {
            "acc": acc_total, "n": int(len(lite_df)),
            "er": float(cdf["event_recall"].mean()),
            "er_excess_perm": float(cdf["er_excess_perm"].mean()),
            "f1": float(cdf["f1"].mean()),
            "test_fpr": float(cdf["test_fpr"].mean()),
            "test_fpr_med": float(cdf["test_fpr"].median()),
            "j_routed": j_te, "j_fallback": j_fb,
        }
    return {"by_weight": per_w, "per_ds_w3": per_ds_w3}


def _analyze_unified(rep: Path) -> dict[str, Any]:
    r5 = pd.concat([pd.read_csv(p) for p in sorted(rep.glob("r5_audit_118_shard*.csv"))], ignore_index=True)
    r5 = r5.drop_duplicates(subset=["dataset", "channel", "seed", "model", "rule"], keep="last")
    ext = pd.concat([pd.read_csv(p) for p in sorted(rep.glob("r5_ext_baselines_shard*.csv"))], ignore_index=True)
    ext = ext.drop_duplicates(subset=["suite", "dataset", "channel", "seed", "model", "mapping", "rule"], keep="last")
    arch_ext = pd.read_csv(rep / "archive_118_external_baselines.csv")

    sm = lambda mod, rule: r5[(r5["model"] == mod) & (r5["rule"] == rule)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)

    # 1. Unified Table IV(a): External baselines + Deployed JEPA + Matched p99.5 controls
    tab4_ext: dict[str, Any] = {}
    for m, grp in arch_ext[(arch_ext["mapping"] == "trailing") & (arch_ext["calibrator"] == "SPOT")].groupby("model"):
        g = grp.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        gb = arch_ext[(arch_ext["mapping"] == "smear") & (arch_ext["calibrator"] == "SPOT") & (arch_ext["model"] == m)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        tab4_ext[str(m)] = {
            "n_streams": int(len(g)), "f1": float(g["f1"].mean()), "event_recall": float(g["event_recall"].mean()),
            "pr_auc": float(g["pr_auc"].mean()), "hold_fpr": float(g["hold_fpr"].mean()),
            "test_fpr": float(g["test_fpr"].mean()), "test_fpr_med": float(g["test_fpr"].median()),
            "er_f01": float(g["er_f01"].mean()), "buf_f1": float(gb["f1"].mean()), "buf_er": float(gb["event_recall"].mean()),
        }
    for m in ("NCAD", "AnomalyTransformer"):
        g_dep = ext[(ext["suite"] == "archive118_5block") & (ext["mapping"] == "trailing") & (ext["rule"] == "deployed") & (ext["model"] == m)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        g_f01 = ext[(ext["suite"] == "archive118_5block") & (ext["mapping"] == "trailing") & (ext["rule"] == "posthoc_f01") & (ext["model"] == m)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        g_p995 = ext[(ext["suite"] == "archive118_5block") & (ext["mapping"] == "trailing") & (ext["rule"] == "cal0.005") & (ext["model"] == m)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        g_buf = ext[(ext["suite"] == "archive118_5block") & (ext["mapping"] == "smear") & (ext["rule"] == "deployed") & (ext["model"] == m)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        tab4_ext[m] = {
            **_frame_stats(g_dep), "er_f01": float(g_f01["event_recall"].mean()), "f1_f01": float(g_f01["f1"].mean()),
            "p995_er": float(g_p995["event_recall"].mean()), "p995_f1": float(g_p995["f1"].mean()),
            "p995_tFPR": float(g_p995["test_fpr"].mean()),
            "buf_f1": float(g_buf["f1"].mean()), "buf_er": float(g_buf["event_recall"].mean()),
        }

    tab4_jepa: dict[str, Any] = {}
    for rule in ("deployed", "cal0.005", "posthoc_f01"):
        tab4_jepa[rule] = {}
        for mod in ("Lite", "Lite_Mahal_L2", "Lite_Raw_L2", "Lite_MaxZ", "Lite_Fisher", "MH1D_Softmax", "MH1D_PlainL2"):
            sub = sm(mod, rule)
            if len(sub):
                tab4_jepa[rule][mod] = _frame_stats(sub)

    # 2. Primary & Secondary Paired Contrasts with exact BH adjustment across the 4 primary contrasts
    p_metrics = ("event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "mean_delay")
    primary_out: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in PRIMARY_CONTRASTS:
        primary_out[lbl] = _paired_summary(sm(ma, ra), sm(mb, rb), p_metrics)
    for col in ("event_recall", "er_excess_perm", "f1", "test_fpr"):
        raw_ps = [primary_out[lbl][col]["p_wilcoxon"] for lbl, *_ in PRIMARY_CONTRASTS]
        adj_ps = _bh_adjust(raw_ps)
        for (lbl, *_), adj_p in zip(PRIMARY_CONTRASTS, adj_ps):
            primary_out[lbl][col]["p_wilcoxon_bh"] = adj_p

    secondary_out: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in SECONDARY_CONTRASTS:
        secondary_out[lbl] = _paired_summary(sm(ma, ra), sm(mb, rb), p_metrics)

    # 3. Unified 3-seed screening cascade, hybrids, and 3-seed nested LODO
    lite_dep = sm("Lite", "deployed").set_index(["dataset", "channel"])
    lite_p995 = sm("Lite", "cal0.005").set_index(["dataset", "channel"])
    mh_spot = sm("MH1D_Softmax", "deployed").set_index(["dataset", "channel"])
    mh_p995 = sm("MH1D_Softmax", "cal0.005").set_index(["dataset", "channel"])

    s1 = lite_dep["n_cal"] >= 500
    s2 = s1 & (lite_dep["hold_fpr"] <= 0.05)
    s3 = s2 & (lite_dep["ks_norm"] <= 0.50)
    cascade = {
        "n_cal_ge_500": _frame_stats(lite_dep[s1].reset_index()),
        "plus_hfpr_le_5pct": _frame_stats(lite_dep[s2].reset_index()),
        "plus_dks_le_050": _frame_stats(lite_dep[s3].reset_index()),
        "screened_n49_mh1d_spot": _frame_stats(mh_spot[s3].reset_index()),
        "screened_n49_mh1d_p995": _frame_stats(mh_p995[s3].reset_index()),
        "screened_n49_lite_p995": _frame_stats(lite_p995[s3].reset_index()),
        "adequate_n59_mh1d_spot": _frame_stats(mh_spot[s1].reset_index()),
        "adequate_n59_mh1d_p995": _frame_stats(mh_p995[s1].reset_index()),
    }
    hybrids = {}
    for hname, fb in [("hybrid_lite_dep_mh1d_spot", mh_spot), ("hybrid_lite_dep_mh1d_p995", mh_p995)]:
        comb = pd.DataFrame([lite_dep.loc[ix] if acc else fb.loc[ix] for ix, acc in zip(lite_dep.index, s3)])
        hybrids[hname] = _frame_stats(comb)

    weights = (0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0, 20.0)
    lodo = {
        "fb_MH1D_SPOT": _nested_lodo_3seed(lite_dep, mh_spot, weights),
        "fb_MH1D_p995": _nested_lodo_3seed(lite_dep, mh_p995, weights),
    }

    # 4. Unified 3-seed per-dataset table & ALL 9 leave-one-dataset-out exclusions
    per_ds: dict[str, Any] = {}
    for ds in sorted(lite_dep.index.get_level_values(0).unique()):
        m = lite_dep.index.get_level_values(0) == ds
        ld, lp, ms, mp = lite_dep[m], lite_p995[m], mh_spot[m], mh_p995[m]
        per_ds[ds] = {
            "n": int(len(ld)), "k": int(round(float(ld["k_channels"].mean()))),
            "lite_dep_er": float(ld["event_recall"].mean()), "lite_dep_exc": float(ld["er_excess_perm"].mean()),
            "lite_dep_f1": float(ld["f1"].mean()), "lite_dep_dl": float(ld["mean_delay"].mean()),
            "lite_dep_hfpr": float(ld["hold_fpr"].mean()), "lite_dep_hfpr_p95": float(ld["hold_fpr"].quantile(0.95)),
            "lite_dep_le5": float((ld["hold_fpr"] <= 0.05).mean() * 100.0), "lite_dep_dks": float(ld["ks_norm"].mean()),
            "lite_dep_tfpr": float(ld["test_fpr"].mean()),
            "lite_p995_er": float(lp["event_recall"].mean()), "lite_p995_exc": float(lp["er_excess_perm"].mean()),
            "lite_p995_f1": float(lp["f1"].mean()), "lite_p995_tfpr": float(lp["test_fpr"].mean()),
            "mh_spot_er": float(ms["event_recall"].mean()), "mh_spot_exc": float(ms["er_excess_perm"].mean()),
            "mh_spot_f1": float(ms["f1"].mean()), "mh_spot_dl": float(ms["mean_delay"].mean()),
            "mh_p995_er": float(mp["event_recall"].mean()), "mh_p995_exc": float(mp["er_excess_perm"].mean()),
            "mh_p995_f1": float(mp["f1"].mean()), "mh_p995_tfpr": float(mp["test_fpr"].mean()),
            "mh_p995_dl": float(mp["mean_delay"].mean()),
        }

    # Cohort & all 9 exclusions (comparing matched Lite p99.5 vs MH1D p99.5 AND confounded Lite dep vs MH1D SPOT)
    zero_tune = {"SMD", "Exathlon", "PSM", "creditcard"}
    tuned_unseen = {"SMAP", "MSL", "Daphnet", "OPPORTUNITY"}
    exclusions: dict[str, Any] = {}
    for label, sub_ds in [
        ("zero_tune_4sets", zero_tune), ("gecco_1set", {"GECCO"}), ("tuned_unseen_4sets", tuned_unseen),
        *[(f"excl_{ds}", set(per_ds.keys()) - {ds}) for ds in sorted(per_ds.keys())],
    ]:
        sa_m = sm("Lite", "cal0.005"); sb_m = sm("MH1D_Softmax", "cal0.005")
        sa_c = sm("Lite", "deployed"); sb_c = sm("MH1D_Softmax", "deployed")
        sa_m = sa_m[sa_m["dataset"].isin(sub_ds)]; sb_m = sb_m[sb_m["dataset"].isin(sub_ds)]
        sa_c = sa_c[sa_c["dataset"].isin(sub_ds)]; sb_c = sb_c[sb_c["dataset"].isin(sub_ds)]
        exclusions[label] = {
            "n_eval": int(len(sa_m)),
            "matched_p995": _paired_summary(sa_m, sb_m, ("event_recall", "er_excess_perm", "f1", "test_fpr")),
            "confounded_spot": _paired_summary(sa_c, sb_c, ("event_recall", "er_excess_perm", "f1", "test_fpr")),
        }

    # 5. Archive no-skill PR-AUC & OPPORTUNITY anomaly locations
    pairs = sorted(r5[["dataset", "channel"]].drop_duplicates().itertuples(index=False, name=None))
    prev_info = _compute_archive_prevalence_and_opp(pairs)

    # 6. Dev19 matched-rate summary (if shards exist)
    dev_shards = sorted(rep.glob("path_a_dev19_shard*.csv"))
    dev19_summary: dict[str, Any] = {}
    if dev_shards:
        dev = pd.concat([pd.read_csv(p) for p in dev_shards], ignore_index=True)
        dev = dev.drop_duplicates(subset=["dataset", "channel", "seed", "model", "rule"], keep="last")
        dsm = lambda mod, rule: dev[(dev["model"] == mod) & (dev["rule"] == rule)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        dev19_summary["tables"] = {
            rule: {mod: _frame_stats(dsm(mod, rule)) for mod in ("Lite", "Lite_Mahal_L2", "Lite_Raw_L2", "Lite_MaxZ", "Lite_Fisher", "MH1D_Softmax", "MH1D_PlainL2") if len(dsm(mod, rule))}
            for rule in ("deployed", "cal0.005", "posthoc_f01")
        }
        dev19_summary["paired"] = {
            "dev19_Lite_p995_vs_MH1D_p995": _paired_summary(dsm("Lite", "cal0.005"), dsm("MH1D_Softmax", "cal0.005"), p_metrics),
            "dev19_Lite_dep_vs_MH1D_SPOT": _paired_summary(dsm("Lite", "deployed"), dsm("MH1D_Softmax", "deployed"), p_metrics),
            "dev19_MH1D_p995_vs_SPOT": _paired_summary(dsm("MH1D_Softmax", "cal0.005"), dsm("MH1D_Softmax", "deployed"), p_metrics),
            "dev19_Mahal_vs_Raw_p995": _paired_summary(dsm("Lite_Mahal_L2", "cal0.005"), dsm("Lite_Raw_L2", "cal0.005"), p_metrics),
            "dev19_Softmax_vs_PlainL2_p995": _paired_summary(dsm("MH1D_Softmax", "cal0.005"), dsm("MH1D_PlainL2", "cal0.005"), p_metrics),
        }

    return {
        "table4_external": tab4_ext, "table4_jepa": tab4_jepa,
        "primary_contrasts_bh": primary_out, "secondary_contrasts": secondary_out,
        "cascade": cascade, "hybrids": hybrids, "lodo_3seed": lodo,
        "per_dataset": per_ds, "exclusions": exclusions,
        "archive_prevalence": prev_info, "dev19_matched": dev19_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dev19", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    args = ap.parse_args()

    rep = ROOT / "reports"
    if args.run_dev19:
        out_csv = rep / (f"path_a_dev19_shard{args.shard_id}.csv" if args.num_shards > 1 else "path_a_dev19_smoke.csv")
        rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
        hj_rows: list[dict[str, Any]] = []
        done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"])) for r in rows if r["model"] == "Lite" and r["rule"] == "deployed"}

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sched = _build_schedule("dev19_4block")
        if args.max_streams > 0:
            sched = sched[: args.max_streams]
        if args.num_shards > 1:
            sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

        t0 = time.perf_counter()
        for idx, (ds, ch, _) in enumerate(sched, start=1):
            need = [sd for sd in SEEDS_3 if (ds, str(ch), sd) not in done]
            if not need:
                continue
            train, test, y = load_stream(ds, ch)
            tr_w, q_w, va_w, te_w, len_va = _split_nominal_dev_4block(train, test)
            sp = {
                "tr_w": tr_w, "val_mon_w": q_w, "va_w": va_w, "te_w": te_w,
                "len_va": len_va, "len_test": int(len(test)),
                "post_w": np.concatenate([q_w, va_w], axis=0),
                "q_start": 0, "q_end": len(q_w), "offset_va": len(q_w),
            }
            for sd in need:
                start_n = len(rows)
                _run_stream_seed(ds, str(ch), sd, sp, y, int(train.shape[1]), int(len(train)), device, rows, hj_rows)
                for r in rows[start_n:]:
                    r["suite"] = "dev19_4block"
                done.add((ds, str(ch), sd))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[DEV S{args.shard_id} {idx:2d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.analyze_only:
        summary = _analyze_unified(rep)
        out_json = rep / "path_a_unified_summary.json"
        atomic_write_json(summary, out_json)
        print(f"Saved unified Path A summary -> {out_json}")


if __name__ == "__main__":
    main()
