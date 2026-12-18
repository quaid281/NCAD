#!/usr/bin/env python3
"""Analyze Archive-118, Prospective-131, Onset/Duration, and Weak-Coupling Audits.

Produces:
  - reports/nbtsp_scale_audit_summary.json
  - reports/nbtsp_scale_audit_report.md
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import TwoPopNeuralBTSPModel
from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

CORE_METRICS = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay",
    "early64_er_op", "early64_pauc_05", "early128_er_op", "early128_pauc_05",
    "dur_short_er_op", "dur_short_pauc_05", "dur_med_er_op", "dur_long_er_op",
    "w_skill_r2", "learned_eta", "fit_sec", "score_sec",
)


def _atomic_write_text(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def _load_globs(pattern: str, rule_filter: str | None = None) -> pd.DataFrame:
    paths = sorted(glob.glob(str(ROOT / pattern)))
    if not paths:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if rule_filter is not None and "rule" in df.columns:
        df = df[df["rule"] == rule_filter].copy()
    if "stream" not in df.columns and {"dataset", "channel"}.issubset(df.columns):
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    for dst, src in (("exact_pauc_05", "pauc_er_05"), ("exact_pauc_01", "pauc_er_01")):
        if dst not in df.columns and src in df.columns:
            df[dst] = df[src]
    return df


def _stream_agg(df: pd.DataFrame, group_cols: list[str], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    if df.empty:
        return []
    g_cols = list(dict.fromkeys(group_cols + ["dataset", "stream"]))
    s_avg = df.groupby(g_cols, as_index=False).mean(numeric_only=True)
    avail = [m for m in metrics if m in s_avg.columns]
    agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in avail}}
    return s_avg.groupby(group_cols, as_index=False).agg(**agg).to_dict("records")


def _paired_vs(
    cand_df: pd.DataFrame, base_df: pd.DataFrame, cand_label: str, base_label: str, metrics: tuple[str, ...],
) -> list[dict[str, Any]]:
    if cand_df.empty or base_df.empty:
        return []
    c_s = cand_df.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
    b_s = base_df.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
    common = c_s.index.intersection(b_s.index)
    if len(common) < 2:
        return []
    out: list[dict[str, Any]] = []
    for col in metrics:
        if col not in c_s.columns or col not in b_s.columns:
            continue
        a = c_s.loc[common, col].to_numpy(dtype=np.float64)
        b = b_s.loc[common, col].to_numpy(dtype=np.float64)
        ds = c_s.loc[common, "dataset"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        a, b, ds = a[ok], b[ok], ds[ok]
        if len(a) < 2:
            continue
        diff = a - b
        pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
        ds_means = pd.Series(diff).groupby(ds).mean().to_numpy(dtype=np.float64)
        p_c, ci_lo, ci_hi = _clustered_inference(ds_means)
        out.append({
            "comparison": f"{cand_label} vs {base_label}", "metric": col,
            "n_streams": int(len(a)), "n_datasets": int(len(ds_means)),
            "cand_mean": float(np.mean(a)), "base_mean": float(np.mean(b)),
            "diff_mean": float(np.mean(diff)), "p_wilcoxon": pval,
            "p_clustered": p_c, "ci95_lo": ci_lo, "ci95_hi": ci_hi,
        })
    return out


def _weak_coupling_audit(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    s_avg = df[df["arm"] == "NeuralBTSP_Standalone"].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    n_avg = df[df["arm"] == "NeuralBTSP_NoPlast_Standalone"].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    merged = s_avg.merge(n_avg[["stream", "exact_pauc_05", "test_fpr"]], on="stream", suffixes=("", "_nopl"), how="left")
    merged["delta_pauc_05"] = merged["exact_pauc_05"] - merged["exact_pauc_05_nopl"]
    merged["delta_fpr"] = merged["test_fpr"] - merged["test_fpr_nopl"]
    bins = [
        ("low_lt_0.15", merged["w_skill_r2"] < 0.15),
        ("mid_0.15_0.50", (merged["w_skill_r2"] >= 0.15) & (merged["w_skill_r2"] < 0.50)),
        ("high_ge_0.50", merged["w_skill_r2"] >= 0.50),
    ]
    cols = ["exact_pauc_05", "event_recall", "f1", "test_fpr", "early64_er_op", "w_skill_r2", "learned_eta", "delta_pauc_05", "delta_fpr"]
    bin_rows = [
        {"bin": bname, "n_streams": int(mask.sum()), **{c: float(merged.loc[mask, c].mean()) for c in cols if c in merged.columns}}
        for bname, mask in bins if mask.any()
    ]
    corrs: dict[str, dict[str, float]] = {}
    for target in ("exact_pauc_05", "event_recall", "f1", "early64_er_op", "test_fpr", "delta_pauc_05", "delta_fpr"):
        if target not in merged.columns:
            continue
        x, y = merged["w_skill_r2"].to_numpy(dtype=np.float64), merged[target].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if np.sum(ok) >= 5:
            sr, pr = stats.spearmanr(x[ok], y[ok]), stats.pearsonr(x[ok], y[ok])
            corrs[target] = {
                "spearman_r": float(sr.statistic), "spearman_p": float(sr.pvalue),
                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue), "n": int(np.sum(ok)),
            }
    return {"w_skill_bins": bin_rows, "w_skill_correlations": corrs}


def _metro_univariate_probe(seeds: tuple[int, ...] = (42, 123, 456)) -> list[dict[str, Any]]:
    """Evaluate real K=1 fallback on metro traffic_volume channel under identical 5-block parity."""
    train, test, y = load_stream("metro", "traffic-volume")
    sp = _split_nominal_5block_post(train[:, :1], test[:, :1])
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
    sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
    eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = TwoPopNeuralBTSPModel(input_dim=1).to(dev)
        tel = m.fit_two_phase(tr_w, sel_w, q_w, dev, seed=sd)
        for arm, en in (("NeuralBTSP_NoPlast_Standalone", False), ("NeuralBTSP_Standalone", True)):
            cb, _ = m.score_block(eval_blks["cal"], enable_plasticity=en)
            hb, _ = m.score_block(eval_blks["hold"], enable_plasticity=en)
            tb, te_info = m.score_block(eval_blks["te"], enable_plasticity=en)
            c_pt, h_pt, t_pt = _to_trailing_points(cb, hb, tb, sp["len_va"], sp["len_test"])
            tau = max(float(_rate_threshold(c_pt, 0.005)), 1e-6)
            cu, hu, tu = c_pt / tau, h_pt / tau, t_pt / tau
            th = float(_rate_threshold(cu, 0.005))
            pred = (tu > th).astype(np.int8)
            pauc = exact_pauc_er(tu, y_tl, segs, max_fprs=(0.05, 0.01))
            strat = early_and_stratified_er(tu, y_tl, segs, th)
            er, dl = _fast_event_stats(segs, pred)
            tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
            f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            rows.append({
                "stream": "metro:traffic-volume[ch0_K1]", "k_channels": 1, "seed": sd, "arm": arm,
                "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er), "f1": f1,
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "hold_fpr": float(np.mean(hu > th)) if len(hu) else float("nan"),
                "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                "early64_er_op": float(strat["early64_er_op"]),
                "w_skill_r2": float(tel["w_skill_r2"]),
                "learned_eta": float(tel["learned_eta"]) if en else 0.0,
                "max_abs_w": float(te_info["max_abs_w"]),
            })
        del m
    return rows


def _fmt_row(r: dict[str, Any], name_col: str) -> str:
    return (
        f"| {r[name_col]} | {int(r['n_streams'])} | "
        f"{r.get('exact_pauc_05', float('nan')):.3f} | {r.get('exact_pauc_01', float('nan')):.3f} | "
        f"{r.get('event_recall', float('nan')):.3f} | {r.get('f1', float('nan')):.3f} | "
        f"{r.get('test_fpr', float('nan')):.4f} | {r.get('hold_fpr', float('nan')):.4f} | "
        f"{r.get('early64_er_op', float('nan')):.3f} | {r.get('dur_short_er_op', float('nan')):.3f} | "
        f"{r.get('dur_long_er_op', float('nan')):.3f} |"
    )


def _build_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Neural BTSP Scale, Onset-vs-Duration, and Failure-Mode Audit", "",
        "Standalone `TwoPopNeuralBTSPModel` (`NeuralBTSP_Standalone` vs `NeuralBTSP_NoPlast_Standalone`) "
        "evaluated across Archive-118 (`118` streams, `9` datasets) and untouched Prospective-131 (`131` streams, `3` datasets) "
        "under strict 5-block causality, trailing point alignment, and independent `X_cal` `p99.5` thresholding.", "",
    ]
    for suite_key, title in (
        ("archive118", "1. Archive-118 Overall & Baseline Comparison"),
        ("prospective131", "2. Untouched Prospective-131 Overall & Baseline Comparison"),
    ):
        sec = summary[suite_key]
        lines.extend([
            f"## {title}", "",
            "| Model / Arm | Streams | pAUC@5% | pAUC@1% | Event Recall | F1 | Test FPR | Hold FPR | Early64 ER | Short ER | Long ER |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        lines.extend(_fmt_row(r, "arm") for r in sec["standalone_overall"])
        lines.extend(_fmt_row(r, "model") for r in sec["baselines_overall"])
        lines.extend(["", "### Key Paired Contrasts (Stream-Averaged Wilcoxon & Dataset-Clustered Sign-Flip)", ""])
        keep_c = {"exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "early64_er_op", "dur_short_er_op", "dur_long_er_op"}
        for c in sec["contrasts"]:
            if c["metric"] in keep_c:
                lines.append(
                    f"- `{c['comparison']}` [{c['metric']}]: diff={c['diff_mean']:+.4f} "
                    f"(cand={c['cand_mean']:.4f}, base={c['base_mean']:.4f}, n={c['n_streams']}, "
                    f"p_wil={c['p_wilcoxon']:.3e}, p_c={c['p_clustered']:.4f}, 95% CI [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}])"
                )
        lines.append("")

    lines.extend([
        "## 3. Onset-Delay (Early-64/128) & Duration-Stratified Analysis", "",
        "| Suite | Model / Arm | Early64 ER | Early64 pAUC5 | Early128 ER | Early128 pAUC5 | Short ER | Short pAUC5 | Med ER | Long ER | Point F1 | Test FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for suite_key in ("archive118", "prospective131"):
        sec = summary[suite_key]
        rows_od = [(r["arm"], r) for r in sec["standalone_overall"]]
        rows_od.extend((r["model"], r) for r in sec["baselines_overall"] if pd.notna(r.get("early64_er_op", float("nan"))))
        for mname, r in rows_od:
            lines.append(
                f"| {suite_key} | {mname} | {r.get('early64_er_op', float('nan')):.3f} | {r.get('early64_pauc_05', float('nan')):.3f} | "
                f"{r.get('early128_er_op', float('nan')):.3f} | {r.get('early128_pauc_05', float('nan')):.3f} | "
                f"{r.get('dur_short_er_op', float('nan')):.3f} | {r.get('dur_short_pauc_05', float('nan')):.3f} | "
                f"{r.get('dur_med_er_op', float('nan')):.3f} | {r.get('dur_long_er_op', float('nan')):.3f} | "
                f"{r.get('f1', float('nan')):.3f} | {r.get('test_fpr', float('nan')):.4f} |"
            )

    lines.extend([
        "", "## 4. Weak-Coupling & Univariate Failure-Mode Audit", "",
        "Neither Archive-118 (`K in [9, 55]`) nor Prospective-131 (`K in [2, 72]`) contains native `K=1` streams; "
        "`MITDB` and `SVDB` (`K=2`) test minimal single-peer coupling, `Daphnet` (`K=9`) tests weak/regime-switching coupling, "
        "and `metro` (`K=5` in `dev19` plus an explicit `K=1` single-channel slice) tests the univariate causal EMA path.", "",
    ])
    for suite_key in ("archive118", "prospective131"):
        wc = summary[suite_key]["weak_coupling"]
        lines.append(f"### {suite_key}: `w_skill_r2` Stratification & Correlations")
        for b in wc.get("w_skill_bins", []):
            lines.append(
                f"- `{b['bin']}` (n={b['n_streams']}): pAUC@5%={b['exact_pauc_05']:.3f}, ER={b['event_recall']:.3f}, "
                f"F1={b['f1']:.3f}, FPR={b['test_fpr']:.4f}, Early64={b['early64_er_op']:.3f}, "
                f"eta={b['learned_eta']:.3f}, delta_pAUC={b['delta_pauc_05']:+.3f}, delta_FPR={b['delta_fpr']:+.4f}"
            )
        for tgt, st in wc.get("w_skill_correlations", {}).items():
            lines.append(f"- Corr(`w_skill_r2`, `{tgt}`): Spearman r={st['spearman_r']:+.3f} (p={st['spearman_p']:.2e}), Pearson r={st['pearson_r']:+.3f}")
        lines.append("")

    lines.append("### Metro (`dev19` K=5 and Explicit K=1 Causal EMA Slice)")
    for row in summary["metro_audit"]:
        lines.append(
            f"- `{row['stream']}` [{row['arm']}]: pAUC@5%={row['exact_pauc_05']:.3f}, ER={row['event_recall']:.3f}, "
            f"F1={row['f1']:.3f}, FPR={row['test_fpr']:.4f}, w_skill_r2={row['w_skill_r2']:.3f}, eta={row['learned_eta']:.3f}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze NBTSP scale, onset/duration, and failure modes.")
    parser.add_argument("--a118", type=str, default="reports/nbtsp_scale_archive118_real.csv")
    parser.add_argument("--p131", type=str, default="reports/nbtsp_scale_prospective131_real.csv")
    args = parser.parse_args()

    df_a, df_p = pd.read_csv(ROOT / args.a118), pd.read_csv(ROOT / args.p131)
    r9_a = _load_globs("reports/r9_factorial_shard*.csv", rule_filter="cal0.005")
    r9_a = r9_a[r9_a["model"].isin(["Lite_RelTrans", "Lite_ZCA_Softmax", "TCNObs3H_RelTrans", "PCA3H_RelTrans"])].copy()
    r6_a = _load_globs("reports/r6_external_shard*.csv", rule_filter="cal0.005")
    r7_rec = _load_globs("reports/r7_recent_ext_shard*.csv", rule_filter="cal0.005")
    sd_a = pd.read_csv(ROOT / "reports/btsp_staticdual_archive118_real.csv")
    sd_a["model"] = sd_a["arm"] + "_" + sd_a["head"]
    base_a = pd.concat([r9_a, r6_a, r7_rec, sd_a[sd_a["arm"] == "BTSP_StaticDual"]], ignore_index=True)

    base_p = pd.concat([
        _load_globs("reports/r7_prospective_shard*.csv", rule_filter="cal0.005"),
        _load_globs("reports/r8_prospective_ext_shard*.csv", rule_filter="cal0.005"),
    ], ignore_index=True)

    def _suite_block(df_s: pd.DataFrame, base_df: pd.DataFrame, ref_models: tuple[str, ...]) -> dict[str, Any]:
        cand, nopl = df_s[df_s["arm"] == "NeuralBTSP_Standalone"], df_s[df_s["arm"] == "NeuralBTSP_NoPlast_Standalone"]
        contrasts = _paired_vs(cand, nopl, "NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone", CORE_METRICS)
        for m in ref_models:
            contrasts.extend(_paired_vs(cand, base_df[base_df["model"] == m], "NeuralBTSP_Standalone", m, CORE_METRICS))
        return {
            "standalone_overall": _stream_agg(df_s, ["arm"], CORE_METRICS),
            "standalone_per_dataset": _stream_agg(df_s, ["dataset", "arm"], CORE_METRICS),
            "baselines_overall": _stream_agg(base_df, ["model"], CORE_METRICS),
            "baselines_per_dataset": _stream_agg(base_df, ["dataset", "model"], CORE_METRICS),
            "contrasts": contrasts,
            "weak_coupling": _weak_coupling_audit(df_s),
        }

    dev19 = pd.read_csv(ROOT / "reports/neural_btsp_dev19_real.csv")
    metro_k5 = dev19[(dev19["dataset"] == "metro") & (dev19["arm"].isin(["NeuralBTSP_Standalone", "LJEPA_Base"]))].groupby(
        ["stream", "arm"], as_index=False
    ).mean(numeric_only=True)
    metro_k5["early64_er_op"] = float("nan")
    metro_k1 = pd.DataFrame(_metro_univariate_probe()).groupby(["stream", "arm"], as_index=False).mean(numeric_only=True)
    summary: dict[str, Any] = {
        "archive118": _suite_block(df_a, base_a, ("Lite_RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN")),
        "prospective131": _suite_block(df_p, base_p, ("Lite_128Dial_RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN")),
        "metro_audit": pd.concat([metro_k5, metro_k1], ignore_index=True).to_dict("records"),
    }
    atomic_write_json(summary, ROOT / "reports/nbtsp_scale_audit_summary.json")
    _atomic_write_text(_build_report(summary), ROOT / "reports/nbtsp_scale_audit_report.md")
    print("Wrote reports/nbtsp_scale_audit_summary.json and reports/nbtsp_scale_audit_report.md", flush=True)


if __name__ == "__main__":
    main()
