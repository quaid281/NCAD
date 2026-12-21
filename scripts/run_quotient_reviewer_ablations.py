#!/usr/bin/env python3
"""GPU targeted ablations & synthetic probes for Galilean Quotient TNNLS Major Revision.

Strictly `[INV-FROZEN-DEV-ONLY]` — zero hyperparameter tuning. Reuses exact 5-block
chronological splits, 64-step isolation gaps, seeds {42, 123, 456}, `cal0.005`, static
`SPOT`, and `_record_scores` / `_paired_tests` from the frozen benchmark pipeline.

Phases:
  - `suite1_dev19` / `suite1_arch118` / `suite1_holdout131`: 7 Geometry x Precision arms
  - `suite2_arch118` / `suite2_holdout131`: 3 Classical / Non-Learned centered W=64 controls
  - `suite3_probes`: 4 Targeted Synthetic Stress Probes (S1-S4)
  - `summarize`: Parity verification + complete tables + paired stats -> atomic JSON
  - `all`: Full end-to-end execution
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
from src.models.invariant_attractor import DEFAULT_WIN_LEN  # noqa: F401

from scripts._quotient_rev_models import (
    CLASSICAL_ARMS,
    GEOM_PREC_ARMS,
    CenteredRawPCAScorer,
    GeomPrecBundle,
    Handcrafted7StatScorer,
    RocketRandConvScorer,
)
from scripts._quotient_rev_probes import run_all_suite3_probes
from scripts.analyze_fluid_vs_sota import _dataset_breakdown
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _paired_tests, _record_scores, _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, SUITE_N, _holm
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

REPORTS = ROOT / "reports"
S1_CSVS: dict[str, Path] = {
    "dev19": REPORTS / "quotient_rev_geom_prec_dev19.csv",
    "archive118": REPORTS / "quotient_rev_geom_prec_arch118.csv",
    "holdout131": REPORTS / "quotient_rev_geom_prec_holdout131.csv",
}
S2_CSVS: dict[str, Path] = {
    "archive118": REPORTS / "quotient_rev_classical_arch118.csv",
    "holdout131": REPORTS / "quotient_rev_classical_holdout131.csv",
}
OUT_JSON = REPORTS / "quotient_reviewer_ablations.json"
PAIR_METRICS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc",
    "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr",
)
SUMMARY_COLS: tuple[str, ...] = (*PAIR_METRICS, "n_params", "seed_time_s")
FMT = lambda x: f"{x:.4f}" if isinstance(x, float) and math.isfinite(x) else str(x)  # noqa: E731


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    return int(obj) if isinstance(obj, np.integer) else (bool(obj) if isinstance(obj, np.bool_) else obj)


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"dataset": str, "channel": str})
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    return df


# --------------------------------------------------------------------------------------------
# Suite 1 Runner: 7 Geometry x Precision Arms from 1 Shared VICReg Encoder Fit
# --------------------------------------------------------------------------------------------
def run_suite1(
    suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: Optional[int] = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]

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
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        todo_seeds = [int(sd) for sd in seeds if any((str(ds), str(ch), int(sd), a) not in done for a in GEOM_PREC_ARMS)]
        if not todo_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        va_w = sp["post_w"][int(sp["offset_va"]) :]
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd in todo_seeds:
            bundle = GeomPrecBundle(tr64, k_ch, sd, device)
            ts = time.perf_counter()
            va_all = bundle.score_all(va_w)
            te_all = bundle.score_all(sp["te_w"])
            dt_sc = float(time.perf_counter() - ts) / float(len(GEOM_PREC_ARMS))
            for arm in GEOM_PREC_ARMS:
                if (str(ds), str(ch), sd, arm) in done:
                    continue
                _record_scores(
                    arm, va_all[arm], te_all[arm], sp, ds, ch, k_ch, t_nom,
                    sd, bundle.n_params, bundle.fit_time_s + dt_sc, y, cache, rows,
                )
                done.add((str(ds), str(ch), sd, arm))
            del bundle, va_all, te_all
        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(
            f"[S1-GP {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} "
            f"({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)",
            flush=True,
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Suite 2 Runner: 3 Classical / Non-Learned Centered W=64 Controls (0 Backprop)
# --------------------------------------------------------------------------------------------
def run_suite2(
    suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: Optional[int] = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]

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
    t0 = time.perf_counter()
    det_arms = ("Ctrl_CenteredRawPCA_ZCA", "Ctrl_Handcrafted7Stat_ZCA")
    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), arm) in done for sd in seeds for arm in CLASSICAL_ARMS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        va_w = sp["post_w"][int(sp["offset_va"]) :]
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}

        # Deterministic zero-backprop controls: fit & score ONCE per stream, record across seeds
        for arm, cls in (("Ctrl_CenteredRawPCA_ZCA", CenteredRawPCAScorer), ("Ctrl_Handcrafted7Stat_ZCA", Handcrafted7StatScorer)):
            todo_sd = [int(sd) for sd in seeds if (str(ds), str(ch), int(sd), arm) not in done]
            if not todo_sd:
                continue
            ts = time.perf_counter()
            sc = cls(tr64, device)
            va_s, te_s = sc.score_windows(va_w), sc.score_windows(sp["te_w"])
            dt = float(time.perf_counter() - ts)
            for sd in todo_sd:
                _record_scores(arm, va_s, te_s, sp, ds, ch, k_ch, t_nom, sd, sc.n_params, dt, y, cache, rows)
                done.add((str(ds), str(ch), sd, arm))
            del sc, va_s, te_s

        # Seeded ROCKET random causal convolutions: fit & score per seed
        arm_rk = "Ctrl_ROCKET_RandConv_ZCA"
        for sd in seeds:
            if (str(ds), str(ch), int(sd), arm_rk) in done:
                continue
            ts = time.perf_counter()
            rk = RocketRandConvScorer(tr64, k_ch, int(sd), device)
            va_s, te_s = rk.score_windows(va_w), rk.score_windows(sp["te_w"])
            dt = float(time.perf_counter() - ts)
            _record_scores(arm_rk, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), rk.n_params, dt, y, cache, rows)
            done.add((str(ds), str(ch), int(sd), arm_rk))
            del rk, va_s, te_s

        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(
            f"[S2-CL {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} "
            f"({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)",
            flush=True,
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Statistical Summary, Parity Verification & Atomic JSON Master Builder
# --------------------------------------------------------------------------------------------
def _contrasts_with_holm(s_avg: pd.DataFrame, focals: list[str], comps_map: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows = _paired_tests(s_avg, focals, comps_map, metrics=PAIR_METRICS)
    for key in {(r["focal"], r["metric"]) for r in rows}:
        grp = [r for r in rows if (r["focal"], r["metric"]) == key]
        for r, ph in zip(grp, _holm([float(g["p_wilcoxon"]) for g in grp])):
            r["p_holm"] = float(ph)
            r["family_size"] = len(grp)
    return rows


def _summarize_suite_table(
    suite: str, df: pd.DataFrame, focals: list[str], comps_map: dict[str, list[str]], title: str
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[cols].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        tbl = tbl.sort_values("pauc_er_05", ascending=False)
        models = tbl["model"].tolist()
        per_ds, macro = _dataset_breakdown(s_avg, models)
        blk: dict[str, Any] = {
            "overall": tbl.to_dict("records"),
            ("macro9" if suite == "archive118" else ("macro3" if suite == "holdout131" else "macro_dev")): macro.to_dict("records"),
            "per_dataset": per_ds.to_dict("records"),
            "contrasts": _contrasts_with_holm(s_avg, focals, comps_map),
        }
        if suite == "archive118":
            ex = s_avg[s_avg["dataset"] != "SMAP"].groupby("model", as_index=False)[cols].mean().sort_values("pauc_er_05", ascending=False)
            ge = s_avg[s_avg["dataset"] == "GECCO"][["model", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr"]]
            blk["ex_smap"], blk["gecco"] = ex.to_dict("records"), ge.sort_values("test_fpr").to_dict("records")
        elif suite == "holdout131":
            for gkey, ds_set in (("ecg_125", ("MITDB", "SVDB")), ("cicids_6", ("cicids",))):
                sub_g = s_avg[s_avg["dataset"].isin(ds_set)]
                blk[gkey] = sub_g.groupby("model", as_index=False)[cols].mean().sort_values("pauc_er_05", ascending=False).to_dict("records")
        out["rules"][rule] = blk
        show = [c for c in ("model", "n_streams", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr") if c in tbl]
        print(f"\n=== {title} ({rule}) ===\n{tbl[show].to_string(index=False, float_format=FMT)}", flush=True)
    return out


def _verify_parity(suite: str, df_s1: pd.DataFrame) -> dict[str, Any]:
    ref_map = {
        "archive118": REPORTS / "invariant_attractor_arch118.csv",
        "holdout131": REPORTS / "invariant_attractor_holdout131.csv",
    }
    if suite == "dev19":
        d3 = json.loads((REPORTS / "invariant_attractor_dev19_3seed.json").read_text(encoding="utf-8"))
        ref_r = [r for r in d3["rules"]["cal0.005"] if r["model"] == "Control_QuotientGaussian"][0]
        got_r = _stream_rule_table(df_s1, "cal0.005").groupby("model").mean(numeric_only=True).loc["Geom_QuotientSphere_Resolvent"]
        diffs = {k: abs(float(got_r[k]) - float(ref_r[k])) for k in ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr")}
        return {"mode": "dev19_gpu_vs_cpu_mean", "max_abs_diff": max(diffs.values()), "per_metric_diff": diffs}

    ref_df = _read_csv(ref_map[suite])
    ref_c = ref_df[ref_df["model"] == "Control_QuotientGaussian"]
    got_c = df_s1[df_s1["model"] == "Geom_QuotientSphere_Resolvent"]
    m = got_c.merge(ref_c, on=["stream", "seed", "rule"], suffixes=("_new", "_ref"))
    by_rule: dict[str, dict[str, float]] = {}
    for rule in ("cal0.005", "SPOT"):
        mr = m[m["rule"] == rule]
        by_rule[rule] = {}
        for k in ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr", "f1"):
            ok = mr[f"{k}_new"].notna() & mr[f"{k}_ref"].notna()
            by_rule[rule][k] = float(np.max(np.abs(mr.loc[ok, f"{k}_new"] - mr.loc[ok, f"{k}_ref"]))) if ok.any() else float("nan")
    cal_max = max(v for v in by_rule["cal0.005"].values() if math.isfinite(v))
    spot_pauc_max = max(by_rule["SPOT"]["pauc_er_05"], by_rule["SPOT"]["pauc_er_01"])
    return {
        "mode": f"{suite}_exact_per_stream_seed", "n_pairs_cal005": int((m["rule"] == "cal0.005").sum()),
        "cal005_max_abs_diff": cal_max, "spot_pauc_max_abs_diff": spot_pauc_max,
        "passed_1e5": bool(cal_max <= 1e-5 and spot_pauc_max <= 1e-5), "by_rule": by_rule,
    }


def build_master_summary(seeds: tuple[int, ...], s3_payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    s3_use = s3_payload if s3_payload is not None else existing.get("suite3_synthetic_probes")
    payload: dict[str, Any] = {
        "meta": {
            "seeds": list(seeds), "win_len": DEFAULT_WIN_LEN, "reg_u": 1e-3,
            "suite1_arms": list(GEOM_PREC_ARMS), "suite2_arms": list(CLASSICAL_ARMS),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "suite1_geometry_precision": {},
        "suite2_classical_controls": {},
        "suite3_synthetic_probes": s3_use,
    }

    focal_s1 = "Geom_QuotientSphere_Resolvent"
    comps_s1 = {focal_s1: [a for a in GEOM_PREC_ARMS if a != focal_s1]}
    for su, csv_p in S1_CSVS.items():
        if csv_p.exists():
            df = _read_csv(csv_p)
            parity = _verify_parity(su, df)
            print(f"\n[PARITY {su.upper()}] {parity}", flush=True)
            payload["suite1_geometry_precision"][su] = {
                "parity_vs_Control_QuotientGaussian": parity,
                **_summarize_suite_table(su, df, [focal_s1], comps_s1, f"SUITE 1 {su.upper()}"),
            }

    for su, csv_p in S2_CSVS.items():
        if not csv_p.exists():
            continue
        df_cl = _read_csv(csv_p)
        streams = set(df_cl["stream"].unique())
        ref_paths = (
            (REPORTS / f"invariant_attractor_{'arch118' if su == 'archive118' else 'holdout131'}.csv", ("Control_QuotientGaussian", "Gem1_QuotientScoreAttractor")),
            (REPORTS / f"quotient_rand_{'arch118' if su == 'archive118' else 'holdout131'}.csv", ("Control_QuotientGaussian_FrozenEnc",)),
        )
        frames = [df_cl]
        for rp, keep in ref_paths:
            if rp.exists():
                rdf = _read_csv(rp)
                frames.append(rdf[rdf["model"].isin(keep) & rdf["stream"].isin(streams)].copy())
        df_m = pd.concat(frames, ignore_index=True)
        focals_s2 = ["Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc"]
        comps_s2 = {f: list(CLASSICAL_ARMS) for f in focals_s2}
        payload["suite2_classical_controls"][su] = _summarize_suite_table(su, df_m, focals_s2, comps_s2, f"SUITE 2 {su.upper()}")

    clean = _sanitize_json(payload)
    atomic_write_json(clean, OUT_JSON)
    print(f"\n[MASTER-JSON] Saved atomically -> {OUT_JSON}", flush=True)
    return clean


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--phase",
        choices=("suite1_dev19", "suite1_arch118", "suite1_holdout131", "suite2_arch118", "suite2_holdout131", "suite3_probes", "summarize", "all"),
        default="all",
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    resume = not bool(args.no_resume)
    phases = (
        ("suite3_probes", "suite1_dev19", "suite1_arch118", "suite1_holdout131", "suite2_arch118", "suite2_holdout131", "summarize")
        if args.phase == "all"
        else (args.phase,)
    )
    print(f"[REV-ABLATIONS] device={device} phases={phases} seeds={seeds} resume={resume}", flush=True)
    s3_res: Optional[dict[str, Any]] = None
    for ph in phases:
        if ph.startswith("suite1_"):
            su = {"suite1_dev19": "dev19", "suite1_arch118": "archive118", "suite1_holdout131": "holdout131"}[ph]
            run_suite1(su, S1_CSVS[su], seeds, device, resume=resume, max_streams=args.max_streams)
        elif ph.startswith("suite2_"):
            su = {"suite2_arch118": "archive118", "suite2_holdout131": "holdout131"}[ph]
            run_suite2(su, S2_CSVS[su], seeds, device, resume=resume, max_streams=args.max_streams)
        elif ph == "suite3_probes":
            s3_res = run_all_suite3_probes(seeds, device)
            build_master_summary(seeds, s3_payload=s3_res)
        elif ph == "summarize":
            build_master_summary(seeds, s3_payload=s3_res)


if __name__ == "__main__":
    main()
