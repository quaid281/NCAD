#!/usr/bin/env python3
"""Dev-19 Bake-Off & Knockout Ablation Runner for Fluid V2 Iteration 2.

Evaluates `GalileanLESClosure` and `GalileanVAMPKoopman` plus all knockout
ablations STRICTLY on Dev-19 (`n=19`, seeds `{42, 123, 456}`) under
`[INV-FROZEN-DEV-ONLY]`, writing strictly to `reports/fluid_v2_iter2_dev19.{csv,json}`.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
import src.models.fluid_v2 as fluid_v2

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.tnnls_revision.common_eval import _series, atomic_write_csv, atomic_write_json, load_streams_19
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT: tuple[int, ...] = (42, 123, 456)
SMOKE_MAX_TIME_S: float = 12.0
SMOKE_MAX_PARAMS: int = 100_000
SMOKE_MAX_SHIFT_ERR: float = 1e-5

ITER2_ABLATIONS: dict[str, tuple[str, ...]] = {
    "GalileanLESClosure": ("full", "zero_pred", "plain_mlp", "no_shear"),
    "GalileanVAMPKoopman": ("full", "identity_flow", "plain_mlp", "untrained_rand", "uncentered"),
}
ITER2_MODELS: tuple[str, ...] = tuple(ITER2_ABLATIONS.keys())
REF_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "reports/fluid_v2_dev19.csv",
        (
            "Unwhitened_MultiLagDiff_ZeroPred",
            "RidgeWhitened_MultiLagDiff_ZeroPred",
            "CausalTwoSided_ZeroPred",
            "KoopmanIMEX",
            "MoriZwanzigGLE",
            "GenericFlowAD",
        ),
    ),
    ("reports/fluid_sota_dev19.csv", ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel")),
    (
        "reports/option_a_dev19.csv",
        ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"),
    ),
    ("reports/fluid_ad_v4_dev19_ablation.csv", ("SpectralNS_ShockOnly",)),
    ("reports/candidates_dev19_bakeoff.csv", ("TimesNet", "CATCH")),
)
EXTERNAL_COMPARATORS: tuple[str, ...] = (
    "Unwhitened_MultiLagDiff_ZeroPred",
    "RidgeWhitened_MultiLagDiff_ZeroPred",
    "FluidFlow_ZCA_Softmax",
    "FluidFlow_RelTrans",
    "FluidFlow_RePanel",
    "Centered_AE",
    "Centered_MultiLagDiff_ZeroPred",
    "Centered_HelmholtzFluid",
    "Centered_BrenierFlow",
    "KoopmanIMEX",
    "MoriZwanzigGLE",
    "GenericFlowAD",
    "TimesNet",
    "CATCH",
)
SUMMARY_COLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "precision", "recall",
    "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params", "seed_time_s",
)
CONTRAST_METRICS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr",
)


def _arm_name(model_name: str, ablation: str) -> str:
    return model_name if ablation == "full" else f"{model_name}_{ablation}"


def _get_iter2_runners() -> dict[str, Callable[..., tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]]]:
    runners = getattr(fluid_v2, "FLUID_V2_RUNNERS", {})
    missing = [m for m in ITER2_MODELS if m not in runners]
    if missing:
        raise RuntimeError(f"Missing Iteration-2 runners in `src.models.fluid_v2.FLUID_V2_RUNNERS`: {missing}")
    return {m: runners[m] for m in ITER2_MODELS}


def _unpack_output(
    scores_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    meta: dict[str, float],
    model_name: str,
    ablation: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    canon = _arm_name(model_name, ablation)
    if canon in scores_dict:
        va_s, te_s = scores_dict[canon]
    elif model_name in scores_dict:
        va_s, te_s = scores_dict[model_name]
    elif len(scores_dict) == 1:
        va_s, te_s = next(iter(scores_dict.values()))
    else:
        raise KeyError(f"Ambiguous keys {list(scores_dict.keys())} for {model_name} (ablation={ablation}).")
    n_params = int(round(float(meta.get("n_params", meta.get("params", 0.0)))))
    return va_s, te_s, n_params


def _record_scores(
    arm: str,
    va_scores: np.ndarray,
    te_scores: np.ndarray,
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
    va_arr = np.asarray(va_scores, dtype=np.float32).reshape(-1)
    te_arr = np.asarray(te_scores, dtype=np.float32).reshape(-1)
    exp_va = int(len(sp["post_w"][int(sp["offset_va"]) :]))
    exp_te = int(len(sp["te_w"]))
    if len(va_arr) != exp_va or len(te_arr) != exp_te:
        raise RuntimeError(f"Length mismatch for {arm} on {ds}:{ch}: va={len(va_arr)}/{exp_va}, te={len(te_arr)}/{exp_te}")
    if not (np.all(np.isfinite(va_arr)) and np.all(np.isfinite(te_arr))):
        raise RuntimeError(f"Non-finite anomaly scores for {arm} on {ds}:{ch} seed={sd}.")

    v_s, t_s, tm = _series((va_arr, te_arr), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"], cache["segs"] = y_tl, segs
        cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01)) if cache["has_both"] else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
    meta = {
        "dataset": str(ds),
        "channel": str(ch),
        "k_channels": int(k_ch),
        "t_nom": int(t_nom),
        "seed": int(sd),
        "n_cal": float(len(sp["va_w"]) // 2),
        "n_params": int(n_params),
        "seed_time_s": float(seed_dt),
        "exact_pauc_05": float(ep["exact_pauc_05"]),
        "exact_pauc_01": float(ep["exact_pauc_01"]),
    }
    eval_curve_and_rules(meta, arm, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_smoke(models: tuple[str, ...], device: torch.device) -> dict[str, Any]:
    """1-stream RTX 5090 smoke check (`Daphnet:S01R01E1`): < 12s, < 100k params, +15 sigma <= 1e-5, finite."""
    ds, ch = load_streams_19()[0]
    train, test, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    va_w = sp["post_w"][int(sp["offset_va"]) :]
    rng = np.random.default_rng(42)
    off_het = (15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32)
    n_probe = min(256, len(sp["te_w"]))
    te_base = np.ascontiguousarray(sp["te_w"][:n_probe], dtype=np.float32)
    te_probe = np.concatenate([te_base, te_base + off_het], axis=0)
    sp_probe = dict(sp)
    sp_probe["te_w"] = te_probe

    runners = _get_iter2_runners()
    out: dict[str, Any] = {"stream": f"{ds}:{ch}", "k_channels": k_ch, "models": {}}
    for m in models:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        ts = time.perf_counter()
        scores_dict, meta = runners[m](sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, 42, device, ablation="full")
        dt = float(time.perf_counter() - ts)
        va_s, te_s, n_params = _unpack_output(scores_dict, meta, m, "full")

        p_scores, _ = runners[m](sp["tr_w"], sp["val_mon_w"], sp["post_w"], te_probe, sp_probe, k_ch, 42, device, ablation="full")
        _, te_p, _ = _unpack_output(p_scores, meta, m, "full")
        shift_err = float(np.max(np.abs(te_p[:n_probe] - te_p[n_probe:])))
        vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
        finite = bool(np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s)) and np.all(np.isfinite(te_p)))
        rec = {
            "n_params": n_params,
            "time_s": dt,
            "peak_vram_mb": vram_mb,
            "shift15_max_diff": shift_err,
            "all_finite": finite,
            "va_len_ok": len(va_s) == len(va_w),
            "te_len_ok": len(te_s) == len(sp["te_w"]),
            "speed_ok": dt < SMOKE_MAX_TIME_S,
            "params_ok": n_params < SMOKE_MAX_PARAMS,
            "shift_ok": shift_err <= SMOKE_MAX_SHIFT_ERR,
        }
        out["models"][m] = rec
        flag = "OK" if rec["speed_ok"] else f"WARN(>{SMOKE_MAX_TIME_S:.0f}s)"
        print(
            f"[SMOKE-I2] {m:22s} | params={n_params:6d} | time={dt:5.2f}s ({flag}) | "
            f"peakVRAM={vram_mb:6.1f}MB | shift15={shift_err:.2e} | finite={finite}",
            flush=True,
        )
        if not (rec["all_finite"] and rec["va_len_ok"] and rec["te_len_ok"] and rec["params_ok"] and rec["shift_ok"]):
            raise AssertionError(f"Iteration-2 smoke violation for {m}: {rec}")
        gc.collect()
    return out


def run_dev19(
    jobs: list[tuple[str, str]],
    seeds: tuple[int, ...],
    out_csv: Path,
    resume: bool,
    device: torch.device,
) -> pd.DataFrame:
    """Serialized single-process RTX 5090 Dev-19 runner with per-stream atomic checkpointing."""
    streams = load_streams_19()
    if len(streams) != 19:
        raise RuntimeError(f"Expected 19 Dev-19 streams, got {len(streams)}.")
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
        for r in rows
        if r.get("rule") == "cal0.005"
    }
    expected = [_arm_name(m, ab) for m, ab in jobs]
    runners = _get_iter2_runners()
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), arm) in done for sd in seeds for arm in expected):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        cache: dict[str, Any] = {}

        for sd in seeds:
            for m, ab in jobs:
                arm = _arm_name(m, ab)
                if (str(ds), str(ch), int(sd), arm) in done:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                scores_dict, meta = runners[m](
                    sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, int(sd), device, ablation=ab
                )
                dt = float(time.perf_counter() - ts)
                va_s, te_s, n_params = _unpack_output(scores_dict, meta, m, ab)
                _record_scores(arm, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, y, cache, rows)
                done.add((str(ds), str(ch), int(sd), arm))
                del scores_dict, meta, va_s, te_s

        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[ITER2 D19 {idx:2d}/19] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)

    return pd.DataFrame(rows)


def _stream_rule_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    sub = df[df["rule"] == rule].copy()
    if sub.empty:
        return sub
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _paired_tests(s_avg: pd.DataFrame, focals: list[str], comp_map: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for focal in focals:
        f_df = s_avg[s_avg["model"] == focal].set_index("stream")
        if f_df.empty:
            continue
        comps = [c for c in comp_map.get(focal, []) if c != focal]
        for col in CONTRAST_METRICS:
            if col not in f_df.columns:
                continue
            raw: list[dict[str, Any]] = []
            for comp in comps:
                c_df = s_avg[s_avg["model"] == comp].set_index("stream")
                common = f_df.index.intersection(c_df.index)
                if len(common) < 2 or col not in c_df.columns:
                    continue
                a = f_df.loc[common, col].to_numpy(dtype=np.float64)
                b = c_df.loc[common, col].to_numpy(dtype=np.float64)
                ds = f_df.loc[common, "dataset"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                a, b, ds = a[ok], b[ok], ds[ok]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
                p_cl, cl_lo, cl_hi = _cluster_stats(diff, ds, n_boot=4000, seed=42)
                raw.append(
                    {
                        "focal": focal, "comparator": comp, "metric": col, "n_streams": int(len(a)),
                        "focal_mean": float(np.mean(a)), "comp_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)), "ci95_low": lo, "ci95_high": hi,
                        "cluster_ci_low": cl_lo, "cluster_ci_high": cl_hi,
                        "p_wilcoxon": pval, "p_cluster": p_cl,
                    }
                )
            for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
                r["p_bh"] = float(pb)
            rows.extend(raw)
    return rows


def summarize_iter2(out_csv: Path, summary_json: Path, seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Merge Iteration-2 results with verified Dev-19 references and compute exact tables & Wilcoxon contrasts."""
    if not out_csv.exists():
        raise FileNotFoundError(f"Iteration-2 CSV not found: {out_csv}")
    df_new = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    dev19_streams = {f"{d}:{c}" for d, c in load_streams_19()}
    new_models = set(df_new["model"].unique().tolist())

    frames = [df_new]
    loaded_refs: list[dict[str, Any]] = []
    for rel_path, keep in REF_SPECS:
        p = ROOT / rel_path
        keep_eff = [m for m in keep if m not in new_models]
        if p.exists() and keep_eff:
            ref = pd.read_csv(p, dtype={"dataset": str, "channel": str})
            ref["stream"] = ref["dataset"].astype(str) + ":" + ref["channel"].astype(str)
            sub = ref[ref["model"].isin(keep_eff) & ref["stream"].isin(dev19_streams)].copy()
            if not sub.empty:
                frames.append(sub)
                loaded_refs.append({"source": rel_path, "models": sorted(sub["model"].unique().tolist())})

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all[df_all["stream"].isin(dev19_streams)].copy()

    payload: dict[str, Any] = {
        "meta": {
            "suite": "dev19_iter2", "n_streams": len(dev19_streams), "seeds": list(seeds), "n_boot": 4000,
            "device": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu",
            "loaded_refs": loaded_refs,
            "models_n_streams_cal005": df_all[df_all["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict(),
        },
        "rules": {}, "per_dataset": {}, "macro_dataset": {}, "key_streams": {},
        "contrasts_external": {}, "contrasts_knockout": {},
    }

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    fmt = lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df_all, rule)
        if s_avg.empty:
            continue
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        sort_col = "pauc_er_05" if (rule in ("cal0.005", "SPOT") and tbl["pauc_er_05"].notna().any()) else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")

        present = set(tbl["model"].tolist())
        per_ds, macro = _dataset_breakdown(s_avg, sorted(present))
        payload["per_dataset"][rule] = per_ds.to_dict("records")
        payload["macro_dataset"][rule] = macro.to_dict("records")

        focals = [m for m in ITER2_MODELS if m in present]
        ext_map = {f: [c for c in (*EXTERNAL_COMPARATORS, *ITER2_MODELS) if c in present and c != f] for f in focals}
        ko_map = {f: [_arm_name(f, ab) for ab in ITER2_ABLATIONS[f] if ab != "full" and _arm_name(f, ab) in present] for f in focals}
        payload["contrasts_external"][rule] = _paired_tests(s_avg, focals, ext_map)
        payload["contrasts_knockout"][rule] = _paired_tests(s_avg, focals, ko_map)

        show = [
            c for c in (
                "model", "n_streams", "n_params", "seed_time_s",
                "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
            ) if c in tbl.columns
        ]
        print(f"\n=== DEV-19 FLUID V2 ITER2 ({rule}) ===")
        print(tbl[show].to_string(index=False, float_format=fmt))

        if rule == "cal0.005":
            piv = per_ds.pivot(index="model", columns="dataset", values="pauc_er_05")
            piv["Macro6"] = piv.mean(axis=1)
            print("\n=== DEV-19 ITER2 PER-DATASET pA@5 (cal0.005) ===")
            print(piv.sort_values("Macro6", ascending=False).to_string(float_format=fmt))

            ks = s_avg[s_avg["stream"].isin(["Genesis:default", "Daphnet:S03R02E0", "MSL:C-1", "SMAP:A-7", "SMAP:A-2"])]
            ks_piv = ks.pivot(index="model", columns="stream", values="pauc_er_05")
            payload["key_streams"][rule] = ks_piv.reset_index().to_dict("records")
            print("\n=== KEY DIAGNOSTIC STREAMS pA@5 (cal0.005) ===")
            print(ks_piv.to_string(float_format=fmt))

            ko_df = pd.DataFrame(payload["contrasts_knockout"][rule])
            if not ko_df.empty:
                sub_k = ko_df[ko_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "f1", "test_fpr"])]
                print("\n=== ITER2 KNOCKOUT CONTRASTS (cal0.005) ===")
                print(sub_k[["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_cluster"]].to_string(index=False, float_format=fmt))

            ex_df = pd.DataFrame(payload["contrasts_external"][rule])
            if not ex_df.empty:
                kcomp = {"Unwhitened_MultiLagDiff_ZeroPred", "FluidFlow_ZCA_Softmax", "FluidFlow_RelTrans", "Centered_AE", *ITER2_MODELS}
                sub_e = ex_df[ex_df["comparator"].isin(kcomp) & ex_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "test_fpr"])]
                print("\n=== ITER2 EXTERNAL CONTRASTS (cal0.005) ===")
                print(sub_e[["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_cluster"]].to_string(index=False, float_format=fmt))

    atomic_write_json(payload, summary_json)
    print(f"\nSaved Iteration-2 summary JSON -> {summary_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=("smoke", "full_models", "ablations", "all", "summarize"))
    ap.add_argument("--models", nargs="+", choices=ITER2_MODELS, default=list(ITER2_MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fluid_v2_iter2_dev19.csv")
    ap.add_argument("--summary", type=Path, default=ROOT / "reports" / "fluid_v2_iter2_dev19.json")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    models = tuple(args.models)
    resume = not args.no_resume

    if args.mode == "smoke":
        run_smoke(models, device)
        return
    if args.mode == "summarize":
        summarize_iter2(args.out, args.summary, seeds, device)
        return

    jobs: list[tuple[str, str]] = []
    if args.mode in ("full_models", "all"):
        jobs.extend((m, "full") for m in models)
    if args.mode in ("ablations", "all"):
        jobs.extend((m, ab) for m in models for ab in ITER2_ABLATIONS[m] if ab != "full")

    run_dev19(jobs=jobs, seeds=seeds, out_csv=args.out, resume=resume, device=device)
    summarize_iter2(args.out, args.summary, seeds, device)


if __name__ == "__main__":
    main()
