#!/usr/bin/env python3
"""Dev-19 Freeze Ablation & Untouched Archive-118 Evaluation for SafePMIDiffAD.

Stages:
  1. `dev19_ablate`: Trains SafePMIDiffADModel once per (stream, seed) on dev19 and runs
     ablation, classical control comparison, and +-30-50% sensitivity sweeps.
  2. `archive118`: Evaluates the frozen dev19 arm across all 118 untouched streams.
  3. `analyze_arch118`: Compares frozen SafePMIDiffAD vs SOTA & FluidFlow on archive118.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: load src.models before scripts.tnnls_revision.common_eval / src.scoring.
from src.models.candidates.pmi_safe_ad import (
    CausalClamp1D,
    ChannelClampSaliency,
    fit_and_extract_stream,
    score_split_blocks,
)

from scripts.analyze_fluid_vs_sota import _bh_adjust, _dataset_breakdown, _paired_vs_baselines
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456)
METRIC_COLS = (
    "f1", "precision", "recall", "pr_auc", "event_recall", "er_perm", "er_excess_perm",
    "exact_pauc_05", "exact_pauc_01", "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test", "n_params",
)
RENAME_COLS = {
    "f1": "Pt-F1", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC",
    "event_recall": "ER", "er_excess_perm": "Exc. ER", "exact_pauc_05": "pA@5", "exact_pauc_01": "pA@1",
    "hold_fpr": "hFPR", "test_fpr": "tFPR", "fa_ep_1k_test": "FA ep/1k", "fa_burst_test": "FA burst len",
}


def _dev19_specs() -> list[tuple[str, str, dict[str, Any]]]:
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("PMI_Safe_Raw", "raw_scalar", {"key": "pmi_plus_cond"}),
        ("PMI_Safe_Clamp", "clamp1d", {"key": "pmi_plus_cond"}),
        ("PMI_Safe_PurePMI_Raw", "raw_scalar", {"key": "pure_pmi"}),
        ("PMI_Safe_PurePMI_Clamp", "clamp1d", {"key": "pure_pmi"}),
        ("PMI_Safe_ChClamp", "ch_panel", {}),
        ("PMI_Safe_ChClamp_L2", "ch_panel", {"use_saliency": False}),
        ("PMI_Safe_ChRaw", "ch_panel", {"use_clamp": False}),
        ("Classical_PMI_Raw", "cls_raw", {}),
        ("Classical_PMI_Clamp", "cls_clamp", {}),
    ]
    for beta in (0.970, 0.992):
        specs.append((f"PMI_Safe_Clamp_beta_{beta:.3f}", "clamp1d", {"key": "pmi_plus_cond", "beta": beta}))
        specs.append((f"PMI_Safe_ChClamp_beta_{beta:.3f}", "ch_panel", {"beta": beta}))
    for qp, tag in ((90.0, "90"), (97.5, "97.5")):
        specs.append((f"PMI_Safe_Clamp_qp_{tag}", "clamp1d", {"key": "pmi_plus_cond", "q_pct": qp}))
        specs.append((f"PMI_Safe_ChClamp_qp_{tag}", "ch_panel", {"q_pct": qp}))
    for tau_s in (0.30, 0.75):
        specs.append((f"PMI_Safe_ChClamp_taus_{tau_s:.2f}", "ch_panel", {"tau_s": tau_s}))
    for alpha in (0.25, 0.75):
        specs.append((f"PMI_Safe_ChClamp_alpha_{alpha:.2f}", "ch_panel", {"alpha": alpha}))
    return specs


def _score_spec(ext: dict[str, Any], kind: str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n_cal_w = int(ext["n_cal_w"])
    neu, cls = ext["neural"], ext["classical"]
    if kind == "raw_scalar":
        k = str(cfg["key"])
        return neu["va"][k].astype(np.float32), neu["te"][k].astype(np.float32)
    if kind == "cls_raw":
        return cls["va"].astype(np.float32), cls["te"].astype(np.float32)
    if kind == "cls_clamp":
        p = CausalClamp1D().fit(cls["sel"], cls["q"])
        return score_split_blocks(p, cls["va"], cls["te"], n_cal_w)
    if kind == "clamp1d":
        k = str(cfg["key"])
        kw = {p: v for p, v in cfg.items() if p != "key"}
        p = CausalClamp1D(**kw).fit(neu["sel"][k], neu["q"][k])
        return score_split_blocks(p, neu["va"][k], neu["te"][k], n_cal_w)
    p = ChannelClampSaliency(**cfg).fit(neu["sel"]["pmi_ch"], neu["q"]["pmi_ch"])
    return score_split_blocks(p, neu["va"]["pmi_ch"], neu["te"]["pmi_ch"], n_cal_w)


def _record_arm(
    name: str,
    va_s: np.ndarray,
    te_s: np.ndarray,
    sp: dict[str, Any],
    ds: str,
    ch: str,
    k_ch: int,
    t_nom: int,
    sd: int,
    n_params: int,
    seed_dt: float,
    y: np.ndarray,
    cache: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"] = y_tl
        cache["segs"] = segs
        cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    if cache["has_both"]:
        ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
        ep05, ep01 = float(ep["exact_pauc_05"]), float(ep["exact_pauc_01"])
    else:
        ep05, ep01 = float("nan"), float("nan")
    meta = {
        "dataset": str(ds), "channel": str(ch), "k_channels": int(k_ch), "t_nom": int(t_nom),
        "seed": int(sd), "n_cal": float(len(sp["va_w"]) // 2), "n_params": int(n_params),
        "seed_time_s": float(seed_dt), "exact_pauc_05": ep05, "exact_pauc_01": ep01,
    }
    eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def _stream_rule_table(df: pd.DataFrame, rule: str, models: list[str] | None = None) -> pd.DataFrame:
    sub = df[df["rule"] == rule].copy()
    if models is not None:
        sub = sub[sub["model"].isin(models)]
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _dev19_contrasts(df: pd.DataFrame) -> list[dict[str, Any]]:
    pairs = [
        ("PMI_Safe_Clamp", ("PMI_Safe_Raw", "Classical_PMI_Clamp")),
        ("PMI_Safe_PurePMI_Clamp", ("PMI_Safe_PurePMI_Raw", "Classical_PMI_Clamp")),
        ("PMI_Safe_ChClamp", ("PMI_Safe_ChRaw", "PMI_Safe_ChClamp_L2", "PMI_Safe_Clamp", "Classical_PMI_Clamp")),
    ]
    tests = [("cal0.005", ("test_fpr", "exact_pauc_05", "f1", "er_excess_perm")), ("posthoc_f01", ("f1", "er_excess_perm")), ("SPOT", ("pr_auc",))]
    out: list[dict[str, Any]] = []
    for base, comps in pairs:
        raw: list[dict[str, Any]] = []
        for rule, cols in tests:
            s_avg = _stream_rule_table(df, rule, [base, *comps])
            b_df = s_avg[s_avg["model"] == base].set_index("stream")
            for col in cols:
                for comp in comps:
                    c_df = s_avg[s_avg["model"] == comp].set_index("stream")
                    common = b_df.index.intersection(c_df.index)
                    diff = (b_df.loc[common, col] - c_df.loc[common, col]).to_numpy(dtype=np.float64)
                    diff = diff[np.isfinite(diff)]
                    if len(diff) < 2:
                        continue
                    pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                    raw.append({
                        "base": base, "comparator": comp, "rule": rule, "metric": col,
                        "base_mean": float(np.mean(b_df.loc[common, col])), "comp_mean": float(np.mean(c_df.loc[common, col])),
                        "diff_mean": float(np.mean(diff)), "p_wilcoxon": pval,
                    })
        for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
            r["p_bh"] = pb
        out.extend(raw)
    return out


def _sensitivity_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    cal_avg = _stream_rule_table(df, "cal0.005").groupby("model", as_index=False).mean(numeric_only=True).set_index("model")
    f01_avg = _stream_rule_table(df, "posthoc_f01").groupby("model", as_index=False).mean(numeric_only=True).set_index("model")
    sweeps = [
        ("PMI_Safe_Clamp", "beta", ["PMI_Safe_Clamp_beta_0.970", "PMI_Safe_Clamp", "PMI_Safe_Clamp_beta_0.992"]),
        ("PMI_Safe_Clamp", "q_pct", ["PMI_Safe_Clamp_qp_90", "PMI_Safe_Clamp", "PMI_Safe_Clamp_qp_97.5"]),
        ("PMI_Safe_ChClamp", "beta", ["PMI_Safe_ChClamp_beta_0.970", "PMI_Safe_ChClamp", "PMI_Safe_ChClamp_beta_0.992"]),
        ("PMI_Safe_ChClamp", "q_pct", ["PMI_Safe_ChClamp_qp_90", "PMI_Safe_ChClamp", "PMI_Safe_ChClamp_qp_97.5"]),
        ("PMI_Safe_ChClamp", "tau_s", ["PMI_Safe_ChClamp_taus_0.30", "PMI_Safe_ChClamp", "PMI_Safe_ChClamp_taus_0.75"]),
        ("PMI_Safe_ChClamp", "alpha", ["PMI_Safe_ChClamp_alpha_0.25", "PMI_Safe_ChClamp", "PMI_Safe_ChClamp_alpha_0.75"]),
    ]
    rows: list[dict[str, Any]] = []
    for base, param, mods in sweeps:
        c_sub = cal_avg.loc[[m for m in mods if m in cal_avg.index]]
        f_sub = f01_avg.loc[[m for m in mods if m in f01_avg.index]]
        if len(c_sub) < 2:
            continue
        rows.append({
            "base": base, "param": param,
            "tFPR_range": float(c_sub["test_fpr"].max() - c_sub["test_fpr"].min()),
            "pA5_range": float(c_sub["exact_pauc_05"].max() - c_sub["exact_pauc_05"].min()),
            "PRAUC_range": float(c_sub["pr_auc"].max() - c_sub["pr_auc"].min()),
            "f01_PtF1_range": float(f_sub["f1"].max() - f_sub["f1"].min()),
            "cal_ExcER_range": float(c_sub["er_excess_perm"].max() - c_sub["er_excess_perm"].min()),
        })
    return rows


def summarize_dev19(out_csv: Path, summary_json: Path) -> None:
    df_dv = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    frames = [df_dv]
    for extra, mods in (
        (ROOT / "reports" / "candidates_dev19_bakeoff.csv", ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped", "CATCH", "TimesNet")),
        (ROOT / "reports" / "fluid_sota_dev19.csv", ("FluidFlow_RelTrans", "FluidFlow_RePanel")),
    ):
        if extra.exists():
            e = pd.read_csv(extra, dtype={"dataset": str, "channel": str})
            frames.append(e[e["model"].isin(mods)].copy())
    df_all = pd.concat(frames, ignore_index=True)
    df_all["stream"] = df_all["dataset"].astype(str) + ":" + df_all["channel"].astype(str)
    df_dv["stream"] = df_dv["dataset"].astype(str) + ":" + df_dv["channel"].astype(str)

    payload: dict[str, Any] = {"rules": {}, "contrasts": _dev19_contrasts(df_dv), "sensitivity": _sensitivity_summary(df_dv)}
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    core = [
        "PMI_Safe_Raw", "PMI_Safe_Clamp", "PMI_Safe_PurePMI_Raw", "PMI_Safe_PurePMI_Clamp",
        "PMI_Safe_ChClamp", "PMI_Safe_ChClamp_L2", "PMI_Safe_ChRaw", "Classical_PMI_Raw", "Classical_PMI_Clamp",
        "PMI_DiffAD_Raw", "PMI_DiffAD_Clamped", "FluidFlow_RelTrans", "FluidFlow_RePanel", "CATCH", "TimesNet",
    ]
    for rule in ("cal0.005", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df_all, rule)
        cols = [c for c in METRIC_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean().rename(columns=RENAME_COLS)
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        payload["rules"][rule] = tbl.sort_values("pA@5", ascending=False).to_dict("records")
        view = tbl[tbl["model"].isin(core)].sort_values("pA@5", ascending=False)
        print(f"\n=== DEV-19 SAFE-PMI ABLATION & BASELINES ({rule}) ===")
        print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    print("\n=== DROP-ONE & CLASSICAL CONTROL WILCOXON + BH-FDR (dev19, n=19) ===")
    print(pd.DataFrame(payload["contrasts"]).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    print("\n=== SENSITIVITY SWEEP RANGES (+-30-50% over dev19) ===")
    print(pd.DataFrame(payload["sensitivity"]).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    atomic_write_json(payload, summary_json)
    print(f"\nSaved -> {summary_json}", flush=True)


def run_stage_eval(streams: list[tuple[str, str]], specs: list[tuple[str, str, dict[str, Any]]], seeds: tuple[int, ...], out_csv: Path, tag: str) -> None:
    rows: list[dict[str, Any]] = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), sp[0]) in done for sd in seeds for sp in specs):
            continue
        train, test, y = load_stream(ds, ch)
        sp_split = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        cache: dict[str, Any] = {}
        for sd in seeds:
            if all((str(ds), str(ch), int(sd), sp[0]) in done for sp in specs):
                continue
            ts = time.perf_counter()
            ext = fit_and_extract_stream(sp_split["tr_w"], sp_split["val_mon_w"], sp_split["post_w"], sp_split["te_w"], sp_split, k_ch, int(sd), device)
            seed_dt = float(time.perf_counter() - ts)
            for name, kind, cfg in specs:
                if (str(ds), str(ch), int(sd), name) in done:
                    continue
                va_s, te_s = _score_spec(ext, kind, cfg)
                _record_arm(name, va_s, te_s, sp_split, ds, ch, k_ch, t_nom, int(sd), int(ext["n_params"]), seed_dt, y, cache, rows)
                done.add((str(ds), str(ch), int(sd), name))
            del ext
            gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[{tag} {idx:3d}/{len(streams)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


def analyze_archive118(arch_csv: Path, summary_json: Path, focal_arm: str) -> None:
    import glob
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    pats = [str(arch_csv), str(ROOT / "reports" / "fluid_sota_arch118_shard*.csv"), str(ROOT / "reports" / "r6_external_shard*.csv"), str(ROOT / "reports" / "r7_recent_ext_shard*.csv")]
    frames = [pd.read_csv(p, dtype={"dataset": str, "channel": str}) for pat in pats for p in sorted(glob.glob(pat) if "*" in pat else [pat]) if Path(p).exists()]
    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    sota = ["FluidFlow_RelTrans", "FluidFlow_RePanel", "CATCH", "TimesNet", "TranAD", "NCAD", "DCdetector", "AnomalyTransformer", "PCA-LinPred-LN"]
    models = [focal_arm, "PMI_Safe_Raw", "Classical_PMI_Clamp", *sota]
    out: dict[str, Any] = {"rules": {}, "contrasts": {}, "macro9": {}}
    cols = ["f1", "precision", "recall", "pr_auc", "event_recall", "er_perm", "er_excess_perm", "pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test"]
    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df, rule, models)
        tbl = s_avg.groupby("model", as_index=False)[[c for c in cols if c in s_avg.columns]].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        exp_n = 118 if rule in ("cal0.005", "SPOT") else int(tbl["n_streams"].max())
        assert exp_n >= 117 and int(tbl["n_streams"].min()) == exp_n and int(tbl["n_streams"].max()) == exp_n, f"Stream mismatch for {rule}: {tbl[['model', 'n_streams']]}"
        out["rules"][rule] = tbl.sort_values("pauc_er_05", ascending=False).to_dict("records")
        out["contrasts"][rule] = _paired_vs_baselines(s_avg, [focal_arm], [m for m in models if m != focal_arm], ["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1", "pr_auc"])
        _, macro = _dataset_breakdown(s_avg, models)
        out["macro9"][rule] = macro.to_dict("records")
        print(f"\n=== ARCHIVE-118 ({rule}, n=118) ===")
        print(tbl.sort_values("pauc_er_05", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
        if rule in ("cal0.005", "posthoc_f01"):
            print(f"\n=== ARCHIVE-118 9-DATASET MACRO ({rule}) ===")
            print(macro.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
            c_df = pd.DataFrame(out["contrasts"][rule])
            print(f"\n=== ARCHIVE-118 PAIRED CONTRASTS + CLUSTER CIs ({rule}, base={focal_arm}) ===")
            print(c_df[["baseline", "metric", "fluid_mean", "baseline_mean", "diff_mean", "cluster_ci_low", "cluster_ci_high", "p_wilcoxon", "p_bh"]].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    atomic_write_json(out, summary_json)
    print(f"\nSaved -> {summary_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("dev19_ablate", "archive118", "analyze_arch118"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--arm", choices=("PMI_Safe_Clamp", "PMI_Safe_ChClamp", "PMI_Safe_PurePMI_Clamp"), default="PMI_Safe_Clamp")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds)

    if args.stage == "dev19_ablate":
        out_csv = args.out or (ROOT / "reports" / "pmi_safe_dev19_ablation.csv")
        run_stage_eval(load_streams_19(), _dev19_specs(), seeds, out_csv, "PSAFE-D19")
        summarize_dev19(out_csv, ROOT / "reports" / "pmi_safe_dev19_summary.json")
    elif args.stage == "archive118":
        out_csv = args.out or (ROOT / "reports" / "pmi_safe_arch118.csv")
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        streams = [(d, c) for d, c in (tuple(ln.strip().split(":")) for ln in lines if ln.strip()) if (d.lower(), c) not in DEVELOPMENT_STREAMS]
        arm_spec = {"PMI_Safe_Clamp": ("clamp1d", {"key": "pmi_plus_cond"}), "PMI_Safe_PurePMI_Clamp": ("clamp1d", {"key": "pure_pmi"}), "PMI_Safe_ChClamp": ("ch_panel", {})}[args.arm]
        specs = [(args.arm, arm_spec[0], arm_spec[1]), ("PMI_Safe_Raw", "raw_scalar", {"key": "pmi_plus_cond"}), ("Classical_PMI_Clamp", "cls_clamp", {})]
        run_stage_eval(streams, specs, seeds, out_csv, "PSAFE-A118")
    else:
        arch_csv = args.out or (ROOT / "reports" / "pmi_safe_arch118.csv")
        analyze_archive118(arch_csv, ROOT / "reports" / "pmi_safe_arch118_summary.json", args.arm)


if __name__ == "__main__":
    main()
