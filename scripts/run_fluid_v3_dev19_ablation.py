#!/usr/bin/env python3
"""Dev-19 Ablation Runner for Fluid V3 (`src/models/fluid_v3/`).

Evaluates all 8 Fluid V3 arms (10 scored outputs including `_Native` 0-post-hoc
heads) STRICTLY on Dev-19 (`n=19`, seeds `{42, 123, 456}`) under
`[INV-FROZEN-DEV-ONLY]`, checkpointing atomically per stream to
`reports/fluid_v3_dev19.{csv,json}`.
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

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
import src.models.fluid_v3 as fluid_v3

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.tnnls_revision.common_eval import _series, atomic_write_csv, atomic_write_json, load_streams_19
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT: tuple[int, ...] = (42, 123, 456)
SMOKE_MAX_TIME_S: float = 10.0
SMOKE_MAX_PARAMS: int = 65_000
SMOKE_MAX_SHIFT_ERR: float = 1e-5
SMOKE_MIN_UNCENTERED_ERR: float = 1e-2

V3_ARMS: tuple[str, ...] = (
    "Base_MSE_MLP",
    "SpontStoch_ES",
    "HeteroSpherical_vMF",
    "Crouzeix_NonNormal",
    "Crouzeix_NormalOnly",
    "Longhorn_OnlineSSM",
    "Longhorn_Hetero_vMF",
    "Uncentered_MSE",
    "Untrained_Rand",
)
V3_1_ARMS: tuple[str, ...] = (
    "Base_MSE_MLP",
    "SpontStoch_ES",
    "HeteroSpherical_vMF",
    "Longhorn_OnlineSSM",
    "Longhorn_Hetero_vMF",
    "Uncentered_MSE",
    "Untrained_Rand",
)
NATIVE_ARMS: frozenset[str] = frozenset({"SpontStoch_ES", "HeteroSpherical_vMF", "Longhorn_Hetero_vMF"})
DIAGNOSTIC_STREAMS: tuple[str, ...] = (
    "Daphnet:S03R02E0",
    "Genesis:default",
    "MSL:C-1",
    "MSL:D-14",
    "SMAP:A-1",
    "SMAP:A-2",
    "SMAP:A-7",
)

REF_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reports/fluid_v2_dev19.csv", ("Unwhitened_MultiLagDiff_ZeroPred", "RidgeWhitened_MultiLagDiff_ZeroPred")),
    ("reports/fluid_sota_dev19.csv", ("FluidFlow_ZCA_Softmax", "FluidFlow_RelTrans", "FluidFlow_RePanel")),
    ("reports/option_a_dev19.csv", ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_HelmholtzFluid")),
    (
        "reports/fluid_v2_iter2_dev19.csv",
        ("GalileanVAMPKoopman", "GalileanVAMPKoopman_identity_flow", "GalileanLESClosure"),
    ),
    ("reports/candidates_dev19_bakeoff.csv", ("TimesNet", "CATCH")),
)
EXTERNAL_COMPARATORS: tuple[str, ...] = (
    "Unwhitened_MultiLagDiff_ZeroPred",
    "Centered_MultiLagDiff_ZeroPred",
    "FluidFlow_ZCA_Softmax",
    "FluidFlow_RelTrans",
    "FluidFlow_RePanel",
    "Centered_HelmholtzFluid",
    "Centered_AE",
    "GalileanVAMPKoopman_identity_flow",
    "GalileanLESClosure",
)
SUMMARY_COLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "precision", "recall",
    "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params", "seed_time_s",
)
CONTRAST_METRICS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01",
    "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
)


def _expected_keys(arm: str) -> tuple[str, ...]:
    return (arm, f"{arm}_Native") if arm in NATIVE_ARMS else (arm,)


def _extract_n_params(meta: dict[str, Any]) -> int:
    return int(round(float(meta.get("n_params", meta.get("params", 0.0)))))


def _record_scores(
    score_name: str,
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
        raise RuntimeError(
            f"Length mismatch for {score_name} on {ds}:{ch}: va={len(va_arr)}/{exp_va}, te={len(te_arr)}/{exp_te}"
        )
    if not (np.all(np.isfinite(va_arr)) and np.all(np.isfinite(te_arr))):
        raise RuntimeError(f"Non-finite anomaly scores for {score_name} on {ds}:{ch} seed={sd}.")

    v_s, t_s, tm = _series((va_arr, te_arr), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"], cache["segs"] = y_tl, segs
        cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    ep = (
        exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
        if cache["has_both"]
        else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
    )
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
    eval_curve_and_rules(meta, score_name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_smoke(arms: tuple[str, ...], device: torch.device) -> dict[str, Any]:
    """1-stream RTX 5090 smoke check (`Daphnet:S01R01E1`, seed 42): <10s, <65k params, +15 sigma, finite."""
    ds, ch = load_streams_19()[0]
    train, test, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    va_w = sp["post_w"][int(sp["offset_va"]) :]

    ch_std = np.maximum(np.std(sp["tr_w"].reshape(-1, k_ch), axis=0), 1e-3).astype(np.float32)
    off_15s = (15.0 * ch_std).reshape(1, 1, k_ch)
    n_probe = min(256, len(sp["te_w"]))
    te_base = np.ascontiguousarray(sp["te_w"][:n_probe], dtype=np.float32)
    te_probe = np.concatenate([te_base, te_base + off_15s], axis=0)
    sp_probe = dict(sp)
    sp_probe["te_w"] = te_probe

    out: dict[str, Any] = {"stream": f"{ds}:{ch}", "k_channels": k_ch, "arms": {}}
    slow_arms: list[str] = []
    for arm in arms:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        ts = time.perf_counter()
        scores_dict, meta = fluid_v3.fit_and_score_stream(
            sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, 42, device, arm=arm
        )
        dt = float(time.perf_counter() - ts)
        n_params = _extract_n_params(meta)

        exp_keys = _expected_keys(arm)
        missing_keys = [k for k in exp_keys if k not in scores_dict]
        if missing_keys:
            raise AssertionError(f"Smoke missing expected score keys for {arm}: {missing_keys} (got {list(scores_dict)})")

        torch.manual_seed(42)
        p_scores, _ = fluid_v3.fit_and_score_stream(
            sp["tr_w"], sp["val_mon_w"], sp["post_w"], te_probe, sp_probe, k_ch, 42, device, arm=arm
        )
        vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if (device.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )

        key_shift: dict[str, float] = {}
        key_shift_abs: dict[str, float] = {}
        native_min: dict[str, float] = {}
        all_finite = True
        lengths_ok = True
        nonneg_native_ok = True
        for k in exp_keys:
            va_s, te_s = scores_dict[k]
            _, te_p = p_scores[k]
            va_a = np.asarray(va_s, dtype=np.float32).reshape(-1)
            te_a = np.asarray(te_s, dtype=np.float32).reshape(-1)
            tp_a = np.asarray(te_p, dtype=np.float32).reshape(-1)
            all_finite = all_finite and bool(np.all(np.isfinite(va_a)) and np.all(np.isfinite(te_a)) and np.all(np.isfinite(tp_a)))
            lengths_ok = lengths_ok and (len(va_a) == len(va_w)) and (len(te_a) == len(sp["te_w"]))
            diff = np.abs(tp_a[:n_probe] - tp_a[n_probe:])
            key_shift_abs[k] = float(np.max(diff))
            key_shift[k] = float(np.max(diff / np.maximum(1.0, np.abs(tp_a[:n_probe]))))
            if k.endswith("_Native"):
                min_v = float(min(np.min(va_a), np.min(te_a)))
                native_min[k] = min_v
                nonneg_native_ok = nonneg_native_ok and (min_v >= -1e-6)

        max_shift = max(key_shift.values())
        is_uncentered = arm == "Uncentered_MSE"
        shift_ok = (max_shift > SMOKE_MIN_UNCENTERED_ERR) if is_uncentered else (max_shift <= SMOKE_MAX_SHIFT_ERR)
        speed_ok = dt < SMOKE_MAX_TIME_S
        params_ok = n_params < SMOKE_MAX_PARAMS
        if not speed_ok:
            slow_arms.append(f"{arm}({dt:.2f}s)")

        rec = {
            "n_params": n_params,
            "time_s": dt,
            "peak_vram_mb": vram_mb,
            "shift15_rel_by_key": key_shift,
            "shift15_abs_by_key": key_shift_abs,
            "shift15_max_rel_diff": max_shift,
            "native_min_by_key": native_min,
            "all_finite": all_finite,
            "lengths_ok": lengths_ok,
            "nonneg_native_ok": nonneg_native_ok,
            "speed_ok": speed_ok,
            "params_ok": params_ok,
            "shift_ok": shift_ok,
        }
        out["arms"][arm] = rec
        spd_flag = "OK" if speed_ok else f"SLOW(>{SMOKE_MAX_TIME_S:.0f}s)"
        sh_str = ", ".join(f"{k}={v:.2e}(abs={key_shift_abs[k]:.2e})" for k, v in key_shift.items())
        nat_str = f" | nat_min={native_min}" if native_min else ""
        print(
            f"[SMOKE-V3] {arm:20s} | params={n_params:5d} | time={dt:5.2f}s ({spd_flag}) | "
            f"VRAM={vram_mb:6.1f}MB | +15s=[{sh_str}]{nat_str} | finite={all_finite}",
            flush=True,
        )
        if not (all_finite and lengths_ok and nonneg_native_ok and params_ok and shift_ok):
            raise AssertionError(f"Fluid V3 smoke invariant violation for {arm}: {rec}")
        gc.collect()

    out["slow_arms"] = slow_arms
    if slow_arms:
        print(f"[SMOKE-V3 WARNING] Arms exceeding {SMOKE_MAX_TIME_S:.1f}s: {slow_arms}", flush=True)
    return out


def run_dev19(
    arms: tuple[str, ...],
    seeds: tuple[int, ...],
    out_csv: Path,
    resume: bool,
    device: torch.device,
) -> pd.DataFrame:
    """Serialized single-process RTX 5090 Dev-19 runner with per-stream atomic checkpointing."""
    streams = load_streams_19()
    if len(streams) != 19:
        raise RuntimeError(f"Expected exactly 19 Dev-19 streams, got {len(streams)}.")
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
    expected_all = [k for arm in arms for k in _expected_keys(arm)]
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), k) in done for sd in seeds for k in expected_all):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        cache: dict[str, Any] = {}

        for sd in seeds:
            for arm in arms:
                exp_keys = _expected_keys(arm)
                if all((str(ds), str(ch), int(sd), k) in done for k in exp_keys):
                    continue
                torch.manual_seed(int(sd))
                ts = time.perf_counter()
                scores_dict, meta = fluid_v3.fit_and_score_stream(
                    sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, int(sd), device, arm=arm
                )
                dt = float(time.perf_counter() - ts)
                n_params = _extract_n_params(meta)
                for k in exp_keys:
                    if k not in scores_dict:
                        raise KeyError(f"Missing expected output key `{k}` from arm `{arm}` on {ds}:{ch} seed={sd}.")
                    if (str(ds), str(ch), int(sd), k) in done:
                        continue
                    va_s, te_s = scores_dict[k]
                    _record_scores(k, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), k))
                del scores_dict, meta

        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if (device.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        print(
            f"[V3 D19 {idx:2d}/19] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)",
            flush=True,
        )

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


def summarize_v3(
    out_csv: Path, summary_json: Path, seeds: tuple[int, ...], device: torch.device, suite_tag: str = "dev19_fluid_v3_1"
) -> dict[str, Any]:
    """Merge Fluid V3 Dev-19 results with verified references and compute exact tables & Wilcoxon contrasts."""
    if not out_csv.exists():
        raise FileNotFoundError(f"Fluid V3 CSV not found: {out_csv}")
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
    v3_ordered = [k for arm in V3_ARMS for k in _expected_keys(arm) if k in new_models]

    payload: dict[str, Any] = {
        "meta": {
            "suite": suite_tag, "n_streams": len(dev19_streams), "seeds": list(seeds), "n_boot": 4000,
            "device": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu",
            "loaded_refs": loaded_refs,
            "v3_models": v3_ordered,
            "models_n_streams_cal005": df_all[df_all["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict(),
        },
        "rules": {}, "per_dataset": {}, "macro_dataset": {}, "key_streams": {},
        "contrasts_internal": {}, "contrasts_external": {},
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

        focals = [m for m in v3_ordered if m in present]
        int_map: dict[str, list[str]] = {}
        for f in focals:
            comps = [c for c in ("Base_MSE_MLP", "Uncentered_MSE", "Untrained_Rand") if c in present and c != f]
            if f == "Crouzeix_NonNormal" and "Crouzeix_NormalOnly" in present:
                comps.append("Crouzeix_NormalOnly")
            if f in ("Longhorn_Hetero_vMF", "Longhorn_Hetero_vMF_Native"):
                comps.extend(c for c in ("Longhorn_OnlineSSM", "HeteroSpherical_vMF", "HeteroSpherical_vMF_Native") if c in present and c != f and c not in comps)
            if f in NATIVE_ARMS and f"{f}_Native" in present:
                comps.append(f"{f}_Native")
            int_map[f] = comps
        ext_map = {f: [c for c in EXTERNAL_COMPARATORS if c in present and c != f] for f in focals}
        payload["contrasts_internal"][rule] = _paired_tests(s_avg, focals, int_map)
        payload["contrasts_external"][rule] = _paired_tests(s_avg, focals, ext_map)

        show = [
            c for c in (
                "model", "n_streams", "n_params", "seed_time_s",
                "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
            ) if c in tbl.columns
        ]
        print(f"\n=== DEV-19 FLUID V3 ({rule}) ===")
        print(tbl[show].to_string(index=False, float_format=fmt))

        if rule == "cal0.005":
            piv = per_ds.pivot(index="model", columns="dataset", values="pauc_er_05")
            piv["Macro6"] = piv.mean(axis=1)
            print("\n=== DEV-19 FLUID V3 PER-DATASET pA@5 (cal0.005) ===")
            print(piv.sort_values("Macro6", ascending=False).to_string(float_format=fmt))

            ks = s_avg[s_avg["stream"].isin(DIAGNOSTIC_STREAMS)]
            ks_piv = ks.pivot(index="model", columns="stream", values="pauc_er_05")
            ks_cols = [c for c in DIAGNOSTIC_STREAMS if c in ks_piv.columns]
            ks_piv = ks_piv[ks_cols]
            payload["key_streams"][rule] = ks_piv.reset_index().to_dict("records")
            print("\n=== KEY DIAGNOSTIC STREAMS pA@5 (cal0.005) ===")
            print(ks_piv.to_string(float_format=fmt))

            int_df = pd.DataFrame(payload["contrasts_internal"][rule])
            if not int_df.empty:
                sub_i = int_df[int_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "f1", "test_fpr"])]
                print("\n=== V3 INTERNAL KNOCKOUT CONTRASTS (cal0.005) ===")
                print(
                    sub_i[
                        ["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_cluster"]
                    ].to_string(index=False, float_format=fmt)
                )

            ext_df = pd.DataFrame(payload["contrasts_external"][rule])
            if not ext_df.empty:
                kcomp = {"Unwhitened_MultiLagDiff_ZeroPred", "FluidFlow_ZCA_Softmax", "FluidFlow_RelTrans"}
                sub_e = ext_df[ext_df["comparator"].isin(kcomp) & ext_df["metric"].isin(["pauc_er_05", "pauc_er_01", "pr_auc", "test_fpr"])]
                print("\n=== V3 EXTERNAL CONTRASTS (cal0.005) ===")
                print(
                    sub_e[
                        ["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_cluster"]
                    ].to_string(index=False, float_format=fmt)
                )

    atomic_write_json(payload, summary_json)
    print(f"\nSaved Fluid V3 summary JSON -> {summary_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=("smoke", "run", "summarize"))
    ap.add_argument("--suite", choices=("v3", "v3_1"), default="v3_1")
    ap.add_argument("--arms", nargs="+", choices=V3_ARMS, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    arms = tuple(args.arms) if args.arms is not None else (V3_1_ARMS if args.suite == "v3_1" else V3_ARMS)
    tag = "fluid_v3_1_dev19" if args.suite == "v3_1" else "fluid_v3_dev19"
    out_csv = args.out if args.out is not None else ROOT / "reports" / f"{tag}.csv"
    summary_json = args.summary if args.summary is not None else ROOT / "reports" / f"{tag}.json"
    suite_tag = f"dev19_fluid_{args.suite}"
    resume = not args.no_resume

    if args.mode == "smoke":
        run_smoke(arms, device)
        return
    if args.mode == "summarize":
        summarize_v3(out_csv, summary_json, seeds, device, suite_tag=suite_tag)
        return

    run_dev19(arms=arms, seeds=seeds, out_csv=out_csv, resume=resume, device=device)
    summarize_v3(out_csv, summary_json, seeds, device, suite_tag=suite_tag)


if __name__ == "__main__":
    main()
