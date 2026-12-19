#!/usr/bin/env python3
"""Dev-19 Bake-Off, Ablation & Frozen Archive-118 / Holdout-131 Evaluation for `fluid_ad`.

Evaluates 3 genuinely non-JEPA fluid-mechanics neural anomaly detectors (`HelmholtzFluid`,
`SpectralNS`, `BrenierFlow`) plus 2 input-matched classical controls (`Classical_Fluid64`,
`Classical_SpectralH1`) on trailing 64-step windows under strict dev-only freezing.
"""

from __future__ import annotations

import argparse
import gc
import glob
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

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.models.fluid_ad import (
    FLUID_AD_EXTRACTORS,
    TailMatchedUnion,
    extract_classical_fluid64,
    extract_classical_spectral_h1,
    score_split_blocks,
)
from src.models.fluid_ad._common import slice_post_blocks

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
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456)
ALL_MODELS = ("HelmholtzFluid", "SpectralNS", "BrenierFlow")
METRIC_COLS = (
    "f1", "precision", "recall", "pr_auc", "event_recall", "er_perm", "er_excess_perm",
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test", "n_params",
)
RENAME_COLS = {
    "f1": "Pt-F1", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC",
    "event_recall": "ER", "er_excess_perm": "Exc. ER",
    "pauc_er_05": "pA@5", "pauc_er_01": "pA@1", "exact_pauc_05": "ex_pA@5", "exact_pauc_01": "ex_pA@1",
    "hold_fpr": "hFPR", "test_fpr": "tFPR", "fa_ep_1k_test": "FA ep/1k", "fa_burst_test": "FA burst",
}
ARM_CFGS: dict[str, dict[str, Any]] = {
    "Max": {"fusion": "max", "use_clamp": True, "mode": "both"},
    "Sum": {"fusion": "sum", "use_clamp": True, "mode": "both"},
    "ShockOnly": {"fusion": "max", "use_clamp": True, "mode": "shock_only"},
    "StateOnly": {"fusion": "max", "use_clamp": True, "mode": "state_only"},
    "NoClamp": {"fusion": "max", "use_clamp": False, "mode": "both"},
}
SWEEP_CFGS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("beta_0.970", {"beta": 0.970}),
    ("beta_0.992", {"beta": 0.992}),
    ("qp_90", {"q_pct": 90.0}),
    ("qp_97.5", {"q_pct": 97.5}),
    ("qs_90", {"q_scale": 90.0}),
    ("qs_99", {"q_scale": 99.0}),
)


def _discover_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "dev19":
        return load_streams_19()
    if suite == "archive118":
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        return [
            (d, c)
            for d, c in (tuple(ln.strip().split(":")) for ln in lines if ln.strip())
            if (d.lower(), c) not in DEVELOPMENT_STREAMS
        ]
    if suite == "holdout131":
        return discover_prospective_streams()
    raise ValueError(f"Unknown suite '{suite}'.")


def _score_obs(obs: dict[str, dict[str, np.ndarray]], n_cal_w: int, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    sc = TailMatchedUnion(**cfg).fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    return score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)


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
        cache["y_tl"], cache["segs"] = y_tl, segs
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


def run_eval_loop(
    streams: list[tuple[str, str]],
    models: tuple[str, ...],
    arms: tuple[str, ...],
    include_sweeps: bool,
    include_classical: bool,
    seeds: tuple[int, ...],
    out_csv: Path,
    tag: str,
) -> None:
    rows: list[dict[str, Any]] = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    model_arm_specs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for m in models:
        specs = [(f"{m}_{a}", dict(ARM_CFGS[a])) for a in arms]
        if include_sweeps:
            for stag, scfg in SWEEP_CFGS:
                specs.append((f"{m}_Max_{stag}", {**ARM_CFGS["Max"], **scfg}))
        model_arm_specs[m] = specs

    cls_names = ("Classical_Fluid64_Max", "Classical_SpectralH1_Max") if include_classical else ()
    all_expected = [n for m in models for n, _ in model_arm_specs[m]] + list(cls_names)

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), name) in done for sd in seeds for name in all_expected):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        cache: dict[str, Any] = {}
        cls_obs_cache: dict[str, tuple[dict[str, dict[str, np.ndarray]], int]] = {}

        for sd in seeds:
            if all((str(ds), str(ch), int(sd), name) in done for name in all_expected):
                continue
            mean_tr_ref: np.ndarray | None = None
            std_tr_ref: np.ndarray | None = None
            for m in models:
                specs = model_arm_specs[m]
                if all((str(ds), str(ch), int(sd), name) in done for name, _ in specs):
                    continue
                ts = time.perf_counter()
                ext = FLUID_AD_EXTRACTORS[m](sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, int(sd), device)
                dt = float(time.perf_counter() - ts)
                mean_tr_ref, std_tr_ref = ext["mean_tr"], ext["std_tr"]
                for name, cfg in specs:
                    if (str(ds), str(ch), int(sd), name) in done:
                        continue
                    va_s, te_s = _score_obs(ext["obs"], int(ext["n_cal_w"]), cfg)
                    _record_arm(name, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), int(ext["n_params"]), dt, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), name))
                del ext
                gc.collect()

            if include_classical and any((str(ds), str(ch), int(sd), cname) not in done for cname in cls_names):
                if not cls_obs_cache:
                    from src.models.fluid_ad._common import MAX_TRAIN_WINDOWS, TRAIL_LEN, _stride_cap, compute_safe_scaler, slice_trailing
                    if mean_tr_ref is None or std_tr_ref is None:
                        tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
                        mean_tr_ref, std_tr_ref = compute_safe_scaler(tr_sub)
                    splits, n_cal_w = slice_post_blocks(sp["post_w"], sp["te_w"], sp, TRAIL_LEN)
                    for cname, cfn in (("Classical_Fluid64_Max", extract_classical_fluid64), ("Classical_SpectralH1_Max", extract_classical_spectral_h1)):
                        c_obs = {k: cfn(v, mean_tr_ref, std_tr_ref, TRAIL_LEN) for k, v in splits.items()}
                        cls_obs_cache[cname] = (c_obs, n_cal_w)
                for cname in cls_names:
                    if (str(ds), str(ch), int(sd), cname) in done:
                        continue
                    c_obs, n_cal_w = cls_obs_cache[cname]
                    va_s, te_s = _score_obs(c_obs, n_cal_w, ARM_CFGS["Max"])
                    _record_arm(cname, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), 0, 0.0, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), cname))

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[{tag} {idx:3d}/{len(streams)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


def _stream_rule_table(df: pd.DataFrame, rule: str, models: list[str] | None = None) -> pd.DataFrame:
    sub = df[df["rule"] == rule].copy()
    if models is not None:
        sub = sub[sub["model"].isin(models)]
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _dev19_contrasts(df: pd.DataFrame) -> list[dict[str, Any]]:
    pairs = [
        ("HelmholtzFluid_Max", ("HelmholtzFluid_ShockOnly", "HelmholtzFluid_StateOnly", "HelmholtzFluid_NoClamp", "HelmholtzFluid_Sum", "Classical_Fluid64_Max")),
        ("SpectralNS_Max", ("SpectralNS_ShockOnly", "SpectralNS_StateOnly", "SpectralNS_NoClamp", "SpectralNS_Sum", "Classical_SpectralH1_Max")),
        ("BrenierFlow_Max", ("BrenierFlow_ShockOnly", "BrenierFlow_StateOnly", "BrenierFlow_NoClamp", "BrenierFlow_Sum", "Classical_Fluid64_Max")),
    ]
    tests = [("cal0.005", ("test_fpr", "pauc_er_05", "f1", "er_excess_perm")), ("posthoc_f01", ("f1", "er_excess_perm")), ("SPOT", ("pr_auc",))]
    out: list[dict[str, Any]] = []
    for base, comps in pairs:
        raw: list[dict[str, Any]] = []
        for rule, cols in tests:
            s_avg = _stream_rule_table(df, rule, [base, *comps])
            b_df = s_avg[s_avg["model"] == base].set_index("stream")
            if b_df.empty:
                continue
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


def _dev19_sensitivity(df: pd.DataFrame) -> list[dict[str, Any]]:
    cal_avg = _stream_rule_table(df, "cal0.005").groupby("model", as_index=False).mean(numeric_only=True).set_index("model")
    f01_avg = _stream_rule_table(df, "posthoc_f01").groupby("model", as_index=False).mean(numeric_only=True).set_index("model")
    rows: list[dict[str, Any]] = []
    for m in ALL_MODELS:
        base = f"{m}_Max"
        for param, tags in (("beta", ("beta_0.970", "beta_0.992")), ("q_pct", ("qp_90", "qp_97.5")), ("q_scale", ("qs_90", "qs_99"))):
            mods = [x for x in (f"{base}_{tags[0]}", base, f"{base}_{tags[1]}") if x in cal_avg.index]
            if len(mods) < 2:
                continue
            c_sub, f_sub = cal_avg.loc[mods], f01_avg.loc[mods]
            rows.append({
                "base": base, "param": param,
                "tFPR_range": float(c_sub["test_fpr"].max() - c_sub["test_fpr"].min()),
                "pA5_range": float(c_sub["pauc_er_05"].max() - c_sub["pauc_er_05"].min()),
                "PRAUC_range": float(c_sub["pr_auc"].max() - c_sub["pr_auc"].min()),
                "f01_PtF1_range": float(f_sub["f1"].max() - f_sub["f1"].min()),
            })
    return rows


def summarize_dev19(out_csv: Path, summary_json: Path) -> None:
    df_dv = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    frames = [df_dv]
    for extra, mods in (
        (ROOT / "reports" / "fluid_sota_dev19.csv", ("FluidFlow_RelTrans", "FluidFlow_RePanel")),
        (ROOT / "reports" / "candidates_dev19_bakeoff.csv", ("CATCH", "TimesNet")),
        (ROOT / "reports" / "pmi_safe_dev19_ablation.csv", ("PMI_Safe_Clamp", "PMI_Safe_Raw")),
    ):
        if extra.exists():
            e = pd.read_csv(extra, dtype={"dataset": str, "channel": str})
            frames.append(e[e["model"].isin(mods)].copy())
    df_all = pd.concat(frames, ignore_index=True)
    df_all["stream"] = df_all["dataset"].astype(str) + ":" + df_all["channel"].astype(str)
    df_dv["stream"] = df_dv["dataset"].astype(str) + ":" + df_dv["channel"].astype(str)

    payload: dict[str, Any] = {"rules": {}, "contrasts": _dev19_contrasts(df_dv), "sensitivity": _dev19_sensitivity(df_dv)}
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 250)
    core = [f"{m}_{a}" for m in ALL_MODELS for a in ARM_CFGS] + [
        "Classical_Fluid64_Max", "Classical_SpectralH1_Max",
        "FluidFlow_RelTrans", "FluidFlow_RePanel", "PMI_Safe_Clamp", "PMI_Safe_Raw", "CATCH", "TimesNet",
    ]
    for rule in ("cal0.005", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df_all, rule)
        cols = [c for c in METRIC_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean().rename(columns=RENAME_COLS)
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        payload["rules"][rule] = tbl.sort_values("pA@5", ascending=False).to_dict("records")
        view = tbl[tbl["model"].isin(core)].sort_values("pA@5", ascending=False)
        print(f"\n=== DEV-19 FLUID-AD BAKEOFF & BASELINES ({rule}) ===")
        print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    print("\n=== DROP-ONE & CLASSICAL CONTROL WILCOXON + BH-FDR (dev19, n=19) ===")
    print(pd.DataFrame(payload["contrasts"]).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    print("\n=== SENSITIVITY SWEEP RANGES (+-30-50% over dev19) ===")
    print(pd.DataFrame(payload["sensitivity"]).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    atomic_write_json(payload, summary_json)
    print(f"\nSaved -> {summary_json}", flush=True)


def analyze_suite(suite_csv: Path, summary_json: Path, focal_arms: list[str], suite: str) -> None:
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 250)
    if suite == "archive118":
        pats = [
            str(suite_csv), str(ROOT / "reports" / "pmi_safe_arch118.csv"),
            str(ROOT / "reports" / "fluid_sota_arch118_shard*.csv"),
            str(ROOT / "reports" / "r6_external_shard*.csv"), str(ROOT / "reports" / "r7_recent_ext_shard*.csv"),
        ]
        sota = ["FluidFlow_RelTrans", "FluidFlow_RePanel", "PMI_Safe_Clamp", "CATCH", "TimesNet", "TranAD", "NCAD", "DCdetector", "AnomalyTransformer", "PCA-LinPred-LN"]
        min_exp = 117
        full_n = 118
    else:
        pats = [str(suite_csv), str(ROOT / "reports" / "fluid_sota_holdout131_shard*.csv"), str(ROOT / "reports" / "r8_prospective_ext_shard*.csv")]
        sota = ["FluidFlow_RelTrans", "FluidFlow_RePanel", "CATCH", "NCAD", "PCA-LinPred-LN"]
        min_exp = 130
        full_n = 131

    frames = [pd.read_csv(p, dtype={"dataset": str, "channel": str}) for pat in pats for p in sorted(glob.glob(pat) if "*" in pat else [pat]) if Path(p).exists()]
    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    new_models = sorted(pd.read_csv(suite_csv, dtype={"dataset": str, "channel": str})["model"].unique().tolist())
    models = list(dict.fromkeys([*new_models, *sota]))
    cols = ["f1", "precision", "recall", "pr_auc", "event_recall", "er_perm", "er_excess_perm", "pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test"]
    out: dict[str, Any] = {"rules": {}, "contrasts": {}, "macro": {}}

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df, rule, models)
        tbl = s_avg.groupby("model", as_index=False)[[c for c in cols if c in s_avg.columns]].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        exp_n = full_n if rule in ("cal0.005", "SPOT") else int(tbl["n_streams"].max())
        assert exp_n >= min_exp and int(tbl["n_streams"].min()) == exp_n and int(tbl["n_streams"].max()) == exp_n, f"Stream mismatch for {rule}: {tbl[['model', 'n_streams']]}"
        out["rules"][rule] = tbl.sort_values("pauc_er_05", ascending=False).to_dict("records")
        out["contrasts"][rule] = _paired_vs_baselines(s_avg, focal_arms, [m for m in models if m not in focal_arms], ["pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr", "f1", "pr_auc"])
        _, macro = _dataset_breakdown(s_avg, models)
        out["macro"][rule] = macro.to_dict("records")
        print(f"\n=== {suite.upper()} ({rule}, n={exp_n}) ===")
        print(tbl.sort_values("pauc_er_05", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
        if rule in ("cal0.005", "posthoc_f01"):
            print(f"\n=== {suite.upper()} DATASET MACRO ({rule}) ===")
            print(macro.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
            c_df = pd.DataFrame(out["contrasts"][rule])
            print(f"\n=== {suite.upper()} PAIRED CONTRASTS + CLUSTER CIs ({rule}) ===")
            print(c_df[["fluid_model", "baseline", "metric", "fluid_mean", "baseline_mean", "diff_mean", "cluster_ci_low", "cluster_ci_high", "p_wilcoxon", "p_bh"]].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    atomic_write_json(out, summary_json)
    print(f"\nSaved -> {summary_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("dev19_bakeoff", "summarize_dev19", "archive118", "analyze_arch118", "holdout131", "analyze_hold131"))
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    ap.add_argument("--arms", nargs="+", choices=tuple(ARM_CFGS.keys()), default=list(ARM_CFGS.keys()))
    ap.add_argument("--focal", nargs="+", default=["SpectralNS_Max"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--no-classical", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds)

    if args.stage == "dev19_bakeoff":
        out_csv = args.out or (ROOT / "reports" / "fluid_ad_dev19_ablation.csv")
        run_eval_loop(_discover_streams("dev19"), tuple(args.models), tuple(args.arms), True, not args.no_classical, seeds, out_csv, "FLUIDAD-D19")
        summarize_dev19(out_csv, ROOT / "reports" / "fluid_ad_dev19_summary.json")
    elif args.stage == "summarize_dev19":
        summarize_dev19(args.out or (ROOT / "reports" / "fluid_ad_dev19_ablation.csv"), ROOT / "reports" / "fluid_ad_dev19_summary.json")
    elif args.stage == "archive118":
        out_csv = args.out or (ROOT / "reports" / "fluid_ad_arch118.csv")
        run_eval_loop(_discover_streams("archive118"), tuple(args.models), tuple(args.arms), False, not args.no_classical, seeds, out_csv, "FLUIDAD-A118")
    elif args.stage == "analyze_arch118":
        analyze_suite(args.out or (ROOT / "reports" / "fluid_ad_arch118.csv"), ROOT / "reports" / "fluid_ad_arch118_summary.json", args.focal, "archive118")
    elif args.stage == "holdout131":
        out_csv = args.out or (ROOT / "reports" / "fluid_ad_holdout131.csv")
        run_eval_loop(_discover_streams("holdout131"), tuple(args.models), tuple(args.arms), False, not args.no_classical, seeds, out_csv, "FLUIDAD-H131")
    else:
        analyze_suite(args.out or (ROOT / "reports" / "fluid_ad_holdout131.csv"), ROOT / "reports" / "fluid_ad_holdout131_summary.json", args.focal, "holdout131")


if __name__ == "__main__":
    main()
