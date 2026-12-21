#!/usr/bin/env python3
"""Second-Pass IEEE TNNLS Review GPU controls (Experiments A, B, C).

Strictly `[INV-FROZEN-DEV-ONLY]` — all alpha selections are frozen on Dev-19 ONLY before
evaluating untouched Archive-118 (n=118) and Holdout-131 (n=131).

Experiments:
  - Exp A: Scale-controlled sphere ablation (Dev-19 alpha sweep -> frozen 249-stream eval)
  - Exp B: Dev-19 window-length sensitivity (W in {32, 64, 128, 256} + K=9 latency + step recovery)
  - Exp C: Probe S3 perturbation-geometry consistency (ambient vs sphere-renorm vs pre-sphere tangent)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.models.invariant_attractor import DEFAULT_WIN_LEN

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    THEORETICAL_CEILING_1E3,
    WINDOW_GRID,
    contrasts_full,
    encode_pre_sphere_std,
    fit_scale_norm_resolvent,
    fit_shared_vicreg_encoder,
    lift_dict,
    make_tr_windows,
    record_with_diag,
    run_exp_b_latency_and_step,
    run_exp_c_probe_s3,
)
from scripts.analyze_fluid_vs_sota import _dataset_breakdown
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, SUITE_N
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import load_stream
from scripts.run_quotient_reviewer_ablations import SUMMARY_COLS, _read_csv, _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

DEV19_CSV = REPORTS / "quotient_rev3_scale_sphere_dev19.csv"
ARCH118_CSV = REPORTS / "quotient_rev3_scale_sphere_arch118.csv"
HOLDOUT131_CSV = REPORTS / "quotient_rev3_scale_sphere_holdout131.csv"
WINDOW_CSV = REPORTS / "quotient_rev3_window_dev19.csv"
OUT_JSON = REPORTS / "quotient_rev3_controls.json"

ALPHA_GRID: tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
ALPHA_LABELS: dict[float, str] = {
    1e-3: "1e-3", 3e-3: "3e-3", 1e-2: "1e-2", 3e-2: "3e-2", 1e-1: "1e-1", 3e-1: "3e-1", 1.0: "1",
}
GEOM_KEYS: tuple[str, ...] = ("QuotSphere", "NoSphere", "UnitSphere")
MATCHED_NO_SPHERE_U: float = 0.031
FMT = lambda x: f"{x:.4f}" if isinstance(x, float) and math.isfinite(x) else str(x)  # noqa: E731


# --------------------------------------------------------------------------------------------
# Experiment A: Scale-Controlled Sphere Ablation (Step A1 Dev-19 Sweep -> Step A2 Frozen 249)
# --------------------------------------------------------------------------------------------
def _dev19_arm_specs() -> list[tuple[str, str, str, float]]:
    specs: list[tuple[str, str, str, float]] = [
        ("QuotSphere_Fixed1e3", "QuotSphere", "fixed", DEFAULT_U),
        ("NoSphere_Fixed1e3", "NoSphere", "fixed", DEFAULT_U),
        ("UnitSphere_Fixed1e3", "UnitSphere", "fixed", DEFAULT_U),
        ("NoSphere_TraceNorm", "NoSphere", "trace_norm", DEFAULT_U),
        ("NoSphere_Matched31e3", "NoSphere", "fixed", MATCHED_NO_SPHERE_U),
    ]
    for g in GEOM_KEYS:
        for a in ALPHA_GRID:
            specs.append((f"{g}_Alpha_{ALPHA_LABELS[a]}", g, "scale_norm", a))
    return specs


def _frozen_arm_specs(frozen_cfg: dict[str, Any]) -> list[tuple[str, str, str, float]]:
    a_star = frozen_cfg["alpha_star"]
    a_sh = float(frozen_cfg["alpha_shared"])
    return [
        ("QuotSphere_Fixed1e3", "QuotSphere", "fixed", DEFAULT_U),
        ("NoSphere_Fixed1e3", "NoSphere", "fixed", DEFAULT_U),
        ("UnitSphere_Fixed1e3", "UnitSphere", "fixed", DEFAULT_U),
        ("QuotSphere_ScaleNorm", "QuotSphere", "scale_norm", float(a_star["QuotSphere"])),
        ("NoSphere_ScaleNorm", "NoSphere", "scale_norm", float(a_star["NoSphere"])),
        ("UnitSphere_ScaleNorm", "UnitSphere", "scale_norm", float(a_star["UnitSphere"])),
        ("NoSphere_TraceNorm", "NoSphere", "trace_norm", DEFAULT_U),
        ("NoSphere_Matched31e3", "NoSphere", "fixed", MATCHED_NO_SPHERE_U),
        ("QuotSphere_SharedAlpha", "QuotSphere", "scale_norm", a_sh),
        ("NoSphere_SharedAlpha", "NoSphere", "scale_norm", a_sh),
        ("UnitSphere_SharedAlpha", "UnitSphere", "scale_norm", a_sh),
    ]


def run_exp_a_suite(
    suite: str, out_csv: Path, arm_specs: list[tuple[str, str, str, float]],
    seeds: tuple[int, ...], device: torch.device, *, resume: bool = True, max_streams: Optional[int] = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]
    arm_names = [a[0] for a in arm_specs]
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists()) else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        todo_seeds = [int(sd) for sd in seeds if any((str(ds), str(ch), int(sd), a) not in done for a in arm_names)]
        if not todo_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp, tr64 = _split_nominal_5block_post(train, test), make_tr64_windows(train)
        va_w, k_ch, t_nom = sp["post_w"][int(sp["offset_va"]) :], int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd in todo_seeds:
            model, fit_dt = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN)
            n_params = int(model.encoder_params)
            ts = time.perf_counter()
            tr_lat = lift_dict(encode_pre_sphere_std(model, tr64, device))
            va_lat = lift_dict(encode_pre_sphere_std(model, va_w, device))
            te_lat = lift_dict(encode_pre_sphere_std(model, sp["te_w"], device))
            enc_dt = float(time.perf_counter() - ts)
            for arm, g_key, mode, val in arm_specs:
                if (str(ds), str(ch), sd, arm) in done:
                    continue
                t_a = time.perf_counter()
                mem, diag = fit_scale_norm_resolvent(tr_lat[g_key], mode=mode, u_or_alpha=val)
                va_s, te_s = mem.score_latents(va_lat[g_key]), mem.score_latents(te_lat[g_key])
                arm_dt = fit_dt + enc_dt / float(len(arm_specs)) + float(time.perf_counter() - t_a)
                record_with_diag(arm, va_s, te_s, diag, sp, ds, ch, k_ch, t_nom, sd, n_params, arm_dt, y, cache, rows)
                done.add((str(ds), str(ch), sd, arm))
            del model, tr_lat, va_lat, te_lat
        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(f"[EXP-A {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


def select_dev19_frozen_alphas(df_dev: pd.DataFrame) -> dict[str, Any]:
    """Select ONE frozen alpha* per geometry strictly on Dev-19 (max pA@5, tie-break lower tFPR)."""
    if "stream" not in df_dev.columns:
        df_dev = df_dev.copy()
        df_dev["stream"] = df_dev["dataset"].astype(str) + ":" + df_dev["channel"].astype(str)
    s_avg = _stream_rule_table(df_dev, "cal0.005")
    cols = ["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "cov_trace", "cov_trace_over_d", "reg_u_eff"]
    by_m = {str(r["model"]): r for r in s_avg.groupby("model", as_index=False)[cols].mean().to_dict("records")}

    trace_stats = {
        g: {
            "dim": 32 if g == "QuotSphere" else 31,
            "mean_cov_trace": float(by_m[f"{g}_Fixed1e3"]["cov_trace"]),
            "mean_cov_trace_over_d": float(by_m[f"{g}_Fixed1e3"]["cov_trace_over_d"]),
        }
        for g in GEOM_KEYS
    }
    alpha_shared = DEFAULT_U / max(trace_stats["QuotSphere"]["mean_cov_trace_over_d"], 1e-12)
    alpha_star: dict[str, float] = {}
    sweep_rows: list[dict[str, Any]] = []
    for g in GEOM_KEYS:
        cands = []
        for a in ALPHA_GRID:
            r = by_m[f"{g}_Alpha_{ALPHA_LABELS[a]}"]
            rec = {"geometry": g, "alpha": float(a), **{k: float(r[k]) for k in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "reg_u_eff")}}
            sweep_rows.append(rec)
            cands.append(rec)
        best_p5 = max(c["pauc_er_05"] for c in cands)
        best = min([c for c in cands if abs(c["pauc_er_05"] - best_p5) <= 1e-6], key=lambda c: c["test_fpr"])
        alpha_star[g] = float(best["alpha"])

    return {
        "selection_rule": "Dev-19 cal0.005 stream-averaged max pA@5 (tie-break <=1e-6: lower tFPR)",
        "alpha_grid": list(ALPHA_GRID), "alpha_star": alpha_star, "alpha_shared": float(alpha_shared),
        "dev19_trace_stats": trace_stats, "dev19_sweep": sweep_rows,
    }


# --------------------------------------------------------------------------------------------
# Experiment B: Dev-19 Window-Length Sensitivity (W in {32, 64, 128, 256})
# --------------------------------------------------------------------------------------------
def run_exp_b_window_dev19(
    seeds: tuple[int, ...], device: torch.device, *, resume: bool = True, max_streams: Optional[int] = None
) -> pd.DataFrame:
    streams = _discover_suite_streams("dev19")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = (
        pd.read_csv(WINDOW_CSV, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and WINDOW_CSV.exists()) else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        todo = [(int(sd), int(w_len)) for sd in seeds for w_len in WINDOW_GRID if (str(ds), str(ch), int(sd), f"QuotZCA_W{w_len}") not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        va_w, k_ch, t_nom = sp["post_w"][int(sp["offset_va"]) :], int(train.shape[1]), int(len(train))
        tr_by_w = {w_len: make_tr_windows(train, w_len) for w_len in {w for _, w in todo}}
        del train, test
        cache: dict[str, Any] = {}
        for sd, w_len in todo:
            arm = f"QuotZCA_W{w_len}"
            ts = time.perf_counter()
            model, _ = fit_shared_vicreg_encoder(tr_by_w[w_len], k_ch, sd, device, win_len=w_len)
            z_tr = lift_dict(encode_pre_sphere_std(model, tr_by_w[w_len], device, win_len=w_len))["QuotSphere"]
            mem, diag = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=DEFAULT_U)
            va_s = mem.score_latents(lift_dict(encode_pre_sphere_std(model, va_w, device, win_len=w_len))["QuotSphere"])
            te_s = mem.score_latents(lift_dict(encode_pre_sphere_std(model, sp["te_w"], device, win_len=w_len))["QuotSphere"])
            diag["win_len"] = float(w_len)
            record_with_diag(arm, va_s, te_s, diag, sp, ds, ch, k_ch, t_nom, sd, int(model.encoder_params), float(time.perf_counter() - ts), y, cache, rows)
            done.add((str(ds), str(ch), sd, arm))
            del model, z_tr, mem, va_s, te_s
        del sp, tr_by_w, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), WINDOW_CSV)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(f"[EXP-B WIN-DEV19 {idx:2d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Parity Verification, Table Summaries & Atomic Master JSON Builder
# --------------------------------------------------------------------------------------------
def _summarize_suite(
    suite: str, df: pd.DataFrame, focals: list[str], comps_map: dict[str, list[str]], title: str
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    if "max_score_all" in df.columns:
        cal_raw = df[df["rule"] == "cal0.005"]
        out["score_ceiling_check"] = {
            "theoretical_ceiling_1e3": THEORETICAL_CEILING_1E3,
            "per_model_max_score": {str(k): float(v) for k, v in cal_raw.groupby("model")["max_score_all"].max().items()},
            "per_model_mean_trace": {str(k): float(v) for k, v in cal_raw.groupby("model")["cov_trace"].mean().items()},
            "per_model_mean_trace_over_d": {str(k): float(v) for k, v in cal_raw.groupby("model")["cov_trace_over_d"].mean().items()},
            "per_model_mean_u_eff": {str(k): float(v) for k, v in cal_raw.groupby("model")["reg_u_eff"].mean().items()},
        }
        q_max = out["score_ceiling_check"]["per_model_max_score"].get("QuotSphere_Fixed1e3")
        if q_max is not None:
            out["score_ceiling_check"]["quot_fixed1e3_max_observed"] = q_max
            out["score_ceiling_check"]["quot_fixed1e3_below_ceiling"] = bool(q_max <= THEORETICAL_CEILING_1E3 + 1e-6)

    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        tbl = tbl.sort_values("pauc_er_05", ascending=False)
        per_ds, macro = _dataset_breakdown(s_avg, tbl["model"].tolist())
        blk: dict[str, Any] = {
            "overall": tbl.to_dict("records"),
            ("macro9" if suite == "archive118" else ("macro3" if suite == "holdout131" else "macro_dev")): macro.to_dict("records"),
            "per_dataset": per_ds.to_dict("records"),
            "contrasts": contrasts_full(s_avg, focals, comps_map),
        }
        if suite == "archive118":
            blk["ex_smap"] = s_avg[s_avg["dataset"] != "SMAP"].groupby("model", as_index=False)[cols].mean().sort_values("pauc_er_05", ascending=False).to_dict("records")
            blk["gecco"] = s_avg[s_avg["dataset"] == "GECCO"][["model", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr"]].sort_values("test_fpr").to_dict("records")
        elif suite == "holdout131":
            for gkey, ds_set in (("ecg_125", ("MITDB", "SVDB")), ("cicids_6", ("cicids",))):
                blk[gkey] = s_avg[s_avg["dataset"].isin(ds_set)].groupby("model", as_index=False)[cols].mean().sort_values("pauc_er_05", ascending=False).to_dict("records")
        out["rules"][rule] = blk
        show = [c for c in ("model", "n_streams", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "seed_time_s") if c in tbl]
        print(f"\n=== {title} ({rule}) ===\n{tbl[show].to_string(index=False, float_format=FMT)}", flush=True)
    return out


def _verify_parity_vs_rev2(suite: str, df_new: pd.DataFrame) -> dict[str, Any]:
    ref_csv = REPORTS / f"quotient_rev_geom_prec_{'arch118' if suite == 'archive118' else suite}.csv"
    if not ref_csv.exists():
        return {"checked": False}
    ref_df = _read_csv(ref_csv)
    pairs = (
        ("QuotSphere_Fixed1e3", "Geom_QuotientSphere_Resolvent"),
        ("NoSphere_Fixed1e3", "Geom_NoSphere_Resolvent"),
        ("UnitSphere_Fixed1e3", "Geom_UnitSphere_Resolvent"),
    )
    out: dict[str, Any] = {"checked": True, "arms": {}}
    for new_m, ref_m in pairs:
        m = df_new[df_new["model"] == new_m].merge(ref_df[ref_df["model"] == ref_m], on=["stream", "seed", "rule"], suffixes=("_new", "_ref"))
        mr, ms = m[m["rule"] == "cal0.005"], m[m["rule"] == "SPOT"]
        diffs = {
            k: float(np.max(np.abs(mr.loc[ok, f"{k}_new"] - mr.loc[ok, f"{k}_ref"]))) if (ok := mr[f"{k}_new"].notna() & mr[f"{k}_ref"].notna()).any() else float("nan")
            for k in ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr", "f1")
        }
        sp_diffs = {
            k: float(np.max(np.abs(ms.loc[ok, f"{k}_new"] - ms.loc[ok, f"{k}_ref"]))) if (ok := ms[f"{k}_new"].notna() & ms[f"{k}_ref"].notna()).any() else float("nan")
            for k in ("pauc_er_05", "pauc_er_01")
        }
        fin_cal, fin_sp = [v for v in diffs.values() if math.isfinite(v)], [v for v in sp_diffs.values() if math.isfinite(v)]
        out["arms"][new_m] = {
            "n_pairs": int(len(mr)), "max_abs_diff_cal005": max(fin_cal) if fin_cal else float("nan"),
            "spot_pauc_max_abs_diff": max(fin_sp) if fin_sp else float("nan"), "per_metric": diffs,
        }
    rev2_j = json.loads((REPORTS / "quotient_reviewer_ablations.json").read_text(encoding="utf-8"))
    ref_ov = {r["model"]: r for r in rev2_j["suite1_geometry_precision"][suite]["rules"]["cal0.005"]["overall"]}
    got_ov = _stream_rule_table(df_new, "cal0.005").groupby("model").mean(numeric_only=True).loc["QuotSphere_Fixed1e3"]
    json_diffs = {k: abs(float(got_ov[k]) - float(ref_ov["Geom_QuotientSphere_Resolvent"][k])) for k in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "test_fpr", "hold_fpr", "f1")}
    out["vs_rev2_json_quot_max_diff"] = max(json_diffs.values())
    out["vs_rev2_json_quot_per_metric"] = json_diffs
    return out


def build_master_summary(
    seeds: tuple[int, ...], exp_b_aux: Optional[dict[str, Any]] = None, exp_c_res: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload: dict[str, Any] = {
        "meta": {
            "seeds": list(seeds), "default_win_len": DEFAULT_WIN_LEN, "default_u": DEFAULT_U,
            "theoretical_ceiling_1e3": THEORETICAL_CEILING_1E3,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "exp_a_scale_controlled_sphere": {},
        "exp_b_window_sensitivity_dev19": {},
        "exp_c_probe_s3_geometry": exp_c_res if exp_c_res is not None else prev.get("exp_c_probe_s3_geometry"),
    }

    if DEV19_CSV.exists():
        df_dev = _read_csv(DEV19_CSV)
        payload["exp_a_scale_controlled_sphere"]["dev19_selection"] = select_dev19_frozen_alphas(df_dev)
        comps_d = {"QuotSphere_Fixed1e3": [m for m in df_dev["model"].unique() if m != "QuotSphere_Fixed1e3"]}
        payload["exp_a_scale_controlled_sphere"]["dev19"] = {
            "parity_vs_rev2": _verify_parity_vs_rev2("dev19", df_dev),
            **_summarize_suite("dev19", df_dev, ["QuotSphere_Fixed1e3"], comps_d, "EXP-A DEV-19 SWEEP"),
        }

    for su, csv_p in (("archive118", ARCH118_CSV), ("holdout131", HOLDOUT131_CSV)):
        if not csv_p.exists():
            continue
        df_s = _read_csv(csv_p)
        non_q = [m for m in sorted(df_s["model"].unique()) if not m.startswith("QuotSphere_")]
        focals = ["QuotSphere_Fixed1e3", "QuotSphere_ScaleNorm"]
        comps_map = {"QuotSphere_Fixed1e3": non_q + ["QuotSphere_ScaleNorm"], "QuotSphere_ScaleNorm": non_q + ["QuotSphere_Fixed1e3"]}
        payload["exp_a_scale_controlled_sphere"][su] = {
            "parity_vs_rev2": _verify_parity_vs_rev2(su, df_s),
            **_summarize_suite(su, df_s, focals, comps_map, f"EXP-A {su.upper()}"),
        }

    max_obs: dict[str, float] = {}
    for su, csv_p in (("dev19", DEV19_CSV), ("archive118", ARCH118_CSV), ("holdout131", HOLDOUT131_CSV)):
        if csv_p.exists():
            sub = _read_csv(csv_p)
            sub = sub[(sub["rule"] == "cal0.005") & (sub["model"] == "QuotSphere_Fixed1e3")]
            if not sub.empty and "max_score_all" in sub.columns:
                max_obs[su] = float(sub["max_score_all"].max())
    if max_obs:
        gmax = max(max_obs.values())
        payload["exp_a_scale_controlled_sphere"]["global_score_ceiling_verification"] = {
            "theoretical_ceiling_1e3": THEORETICAL_CEILING_1E3, "per_suite_max_observed": max_obs,
            "global_max_observed": gmax, "verified_below_ceiling": bool(gmax <= THEORETICAL_CEILING_1E3 + 1e-6),
        }

    if WINDOW_CSV.exists():
        df_w = _read_csv(WINDOW_CSV)
        w_parity: dict[str, Any] = {"checked": False}
        if DEV19_CSV.exists():
            d_ref = _read_csv(DEV19_CSV)
            m = df_w[df_w["model"] == "QuotZCA_W64"].merge(d_ref[d_ref["model"] == "QuotSphere_Fixed1e3"], on=["stream", "seed", "rule"], suffixes=("_w", "_a"))
            mr = m[m["rule"] == "cal0.005"]
            w_diffs = [
                float(np.max(np.abs(mr.loc[ok, f"{k}_w"] - mr.loc[ok, f"{k}_a"])))
                for k in ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr", "f1")
                if (ok := mr[f"{k}_w"].notna() & mr[f"{k}_a"].notna()).any()
            ]
            w_parity = {"checked": True, "n_pairs": int(len(mr)), "max_abs_diff_cal005": max(w_diffs) if w_diffs else float("nan")}
        prev_b = prev.get("exp_b_window_sensitivity_dev19", {})
        aux = exp_b_aux if exp_b_aux is not None else {k: prev_b.get(k) for k in ("latency_k9", "step_recovery_agg", "step_recovery_max_err") if k in prev_b}
        payload["exp_b_window_sensitivity_dev19"] = {
            "window_grid": list(WINDOW_GRID), "receptive_field": 43, "parity_w64_vs_exp_a": w_parity,
            **_summarize_suite("dev19", df_w, ["QuotZCA_W64"], {"QuotZCA_W64": [f"QuotZCA_W{w}" for w in WINDOW_GRID if w != 64]}, "EXP-B DEV-19 WINDOW"),
            **(aux or {}),
        }

    clean = _sanitize_json(payload)
    atomic_write_json(clean, OUT_JSON)
    print(f"\n[REV3-JSON] Saved atomically -> {OUT_JSON}", flush=True)
    return clean


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("exp_a_dev19", "exp_a_arch118", "exp_a_holdout131", "exp_b_window", "exp_c_s3", "summarize", "all"), default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds, resume = tuple(int(s) for s in args.seeds), not bool(args.no_resume)
    phases = ("exp_c_s3", "exp_b_window", "exp_a_dev19", "exp_a_arch118", "exp_a_holdout131", "summarize") if args.phase == "all" else (args.phase,)
    print(f"[REV3-CONTROLS] device={device} phases={phases} seeds={seeds} resume={resume}", flush=True)
    exp_b_aux, exp_c_res, frozen_cfg = None, None, None

    for ph in phases:
        if ph == "exp_c_s3":
            exp_c_res = run_exp_c_probe_s3(seeds, device)
            build_master_summary(seeds, exp_b_aux=exp_b_aux, exp_c_res=exp_c_res)
        elif ph == "exp_b_window":
            run_exp_b_window_dev19(seeds, device, resume=resume, max_streams=args.max_streams)
            exp_b_aux = run_exp_b_latency_and_step(seeds, device)
            build_master_summary(seeds, exp_b_aux=exp_b_aux, exp_c_res=exp_c_res)
        elif ph == "exp_a_dev19":
            df_dev = run_exp_a_suite("dev19", DEV19_CSV, _dev19_arm_specs(), seeds, device, resume=resume, max_streams=args.max_streams)
            frozen_cfg = select_dev19_frozen_alphas(df_dev)
            print(f"[DEV19-FROZEN-SELECTION] alpha_star={frozen_cfg['alpha_star']} alpha_shared={frozen_cfg['alpha_shared']:.6f}", flush=True)
            build_master_summary(seeds, exp_b_aux=exp_b_aux, exp_c_res=exp_c_res)
        elif ph in ("exp_a_arch118", "exp_a_holdout131"):
            if frozen_cfg is None:
                if not DEV19_CSV.exists():
                    raise FileNotFoundError(f"Run exp_a_dev19 first to freeze Dev-19 alphas ({DEV19_CSV}).")
                frozen_cfg = select_dev19_frozen_alphas(_read_csv(DEV19_CSV))
            su = "archive118" if ph == "exp_a_arch118" else "holdout131"
            run_exp_a_suite(su, ARCH118_CSV if su == "archive118" else HOLDOUT131_CSV, _frozen_arm_specs(frozen_cfg), seeds, device, resume=resume, max_streams=args.max_streams)
            build_master_summary(seeds, exp_b_aux=exp_b_aux, exp_c_res=exp_c_res)
        elif ph == "summarize":
            build_master_summary(seeds, exp_b_aux=exp_b_aux, exp_c_res=exp_c_res)


if __name__ == "__main__":
    main()
