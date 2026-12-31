#!/usr/bin/env python3
"""Frozen Stage 3 One-Shot Confirmatory Runner: Untouched Holdout-131 (Prospective-131).

Strictly fail-closed:
  1. Verifies exact SHA-256 digests in ``configs/incomp_quantile_mh_frozen.json`` before running.
  2. Loads exact 131 ``Prospective-131`` streams (47 MITDB, 78 SVDB, 6 cicids), cross-checked
     against ``discover_prospective_streams()``, enforcing 0 overlap with Dev-19 / Main-118 / GHL / HAI.
  3. Runs all 6 frozen Option A arms (default seed=42, epochs=20) with per-(stream,seed) atomic
     CSV checkpointing and ``--resume`` deduplication, then writes stream-first seed-averaged
     overall, Macro3, width-stratified (K<=10 / 11..35 / K>=36), and 13-pair Wilcoxon + 95% CI stats.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.incompressible_flow import IncompQuantileMHSuite

from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG,
    DEFAULT_OUT_DIR,
    KEY_PAIRS,
    SUMMARY_METRICS,
    _eval_arm_clean,
    build_suite_from_config,
    dedupe_rows,
    load_and_verify_config,
    load_main118_resume_state,
    load_main118_streams,
    paired_wilcoxon_bootstrap,
)
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import DEVELOPMENT_STREAMS, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

EXPECTED_HOLDOUT_N: int = 131
EXPECTED_HOLDOUT_DATASETS: frozenset[str] = frozenset({"MITDB", "SVDB", "cicids"})


def load_holdout131_ordered(cfg: dict[str, Any], root: Path = ROOT) -> list[tuple[str, str]]:
    """Load exact 131 Holdout-131 (Prospective-131) streams with fail-closed disjointness checks."""
    manifest_path = root / cfg["cohorts"]["main118"]["manifest_csv"]
    df = pd.read_csv(manifest_path, dtype={"dataset": str, "channel": str})
    sub = df[df["cohort"] == "Prospective-131"]
    streams = [(str(r["dataset"]), str(r["channel"])) for r in sub[["dataset", "channel"]].to_dict("records")]
    disc = discover_prospective_streams()
    if len(streams) != EXPECTED_HOLDOUT_N or set(streams) != set(disc):
        raise RuntimeError(f"Holdout-131 manifest mismatch: csv={len(streams)}, disc={len(disc)}, expected={EXPECTED_HOLDOUT_N}")
    ds_set = {ds for ds, _ in streams}
    if ds_set != EXPECTED_HOLDOUT_DATASETS:
        raise RuntimeError(f"Unexpected Holdout-131 datasets: {sorted(ds_set)}")
    main118 = set(load_main118_streams(cfg, root))
    for ds, ch in streams:
        if (ds, ch) in main118 or (ds.lower(), ch) in DEVELOPMENT_STREAMS or ds.lower() in ("ghl", "hai_22_04"):
            raise ValueError(f"DISJOINTNESS VIOLATION: non-Holdout stream in Holdout-131 list: {ds}:{ch}")
    return streams


def summarize_holdout131(df: pd.DataFrame, cfg: dict[str, Any], elapsed_sec: float) -> dict[str, Any]:
    """Stream-first seed-averaging before overall, Macro3, width-strata, and paired tests."""
    present = [c for c in SUMMARY_METRICS if c in df.columns]
    df_s = df.groupby(["stream", "dataset", "k_channels", "arm", "rule"], as_index=False)[present].mean()
    n_boot = int(cfg["protocol"]["bootstrap_resamples"])
    b_seed = int(cfg["protocol"]["bootstrap_seed"])
    strata = cfg["cohorts"]["main118"]["width_strata"]
    out: dict[str, Any] = {
        "cohort": "Holdout-131",
        "n_streams": int(df_s["stream"].nunique()),
        "seeds": sorted(int(s) for s in df["seed"].unique()),
        "n_rows": int(len(df)),
        "elapsed_sec": float(elapsed_sec),
        "rules": {},
    }
    for rule in cfg["protocol"]["threshold_rules"]:
        sub = df_s[df_s["rule"] == rule]
        per_ds = sub.groupby(["dataset", "arm"], as_index=False)[present].mean()
        w_dict: dict[str, Any] = {}
        for label, (k_lo, k_hi) in strata.items():
            ws = sub[(sub["k_channels"] >= int(k_lo)) & (sub["k_channels"] <= int(k_hi))]
            n_st = int(ws["stream"].nunique())
            if n_st == 0:
                w_dict[label] = {"n_streams": 0, "means": [], "paired": []}
            else:
                w_dict[label] = {
                    "n_streams": n_st,
                    "means": ws.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                    "paired": [paired_wilcoxon_bootstrap(ws, a, b, n_boot=n_boot, boot_seed=b_seed) for a, b in KEY_PAIRS],
                }
        out["rules"][rule] = {
            "overall_stream_mean": sub.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "macro3_dataset_mean": per_ds.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            "per_dataset": per_ds.to_dict("records"),
            "width_strata": w_dict,
            "paired_overall": [paired_wilcoxon_bootstrap(sub, a, b, n_boot=n_boot, boot_seed=b_seed) for a, b in KEY_PAIRS],
        }
    return out


def run_holdout131(cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path, *, resume: bool = True) -> dict[str, Any]:
    """Run all 6 frozen arms across the canonical 131 Holdout-131 streams with atomic checkpointing."""
    streams = load_holdout131_ordered(cfg)
    sl = int(cfg["protocol"]["align_slice"])
    out_csv = out_dir / "incomp_quantile_mh_holdout131_results.csv"
    sum_json = out_dir / "incomp_quantile_mh_holdout131_summary.json"
    rows, done = load_main118_resume_state(out_csv) if resume else ([], set())
    t_all = time.perf_counter()
    print(f"[Holdout-131] {len(streams)} streams x seeds={seeds} (resumed={len(done)} pairs) device={device}", flush=True)

    for idx, (ds, ch) in enumerate(streams, start=1):
        sname = f"{ds}:{ch}"
        todo = [sd for sd in seeds if (sname, int(sd)) not in done]
        if not todo:
            continue
        train, test, y_full = load_stream(ds, ch)
        n_tot = len(train)
        n_val = int(n_tot * 0.35)
        n_fit = (n_tot - n_val) - max(416, int(n_tot * 0.22))
        x_fit = np.ascontiguousarray(train[:n_fit], dtype=np.float64)
        x_va = np.ascontiguousarray(train[-n_val:], dtype=np.float64)
        x_te = np.ascontiguousarray(test, dtype=np.float64)
        h_s = (len(x_va) - sl) // 2
        y_tl = (y_full[sl:] > 0).astype(np.int8)
        k_ch = int(train.shape[1])
        spec = {"cohort": "Holdout-131", "stream": sname, "dataset": ds, "k_channels": k_ch, "y_tl": y_tl, "segs": _fast_segs(y_tl)}
        del train, test, y_full

        for sd in todo:
            t0 = time.perf_counter()
            suite = build_suite_from_config(cfg, sd, device).fit([x_fit])
            dt_fit, p_counts = float(time.perf_counter() - t0), suite.arm_param_counts
            va_arms = suite.score_all_arms(x_va)
            te_arms = suite.score_all_arms(x_te)
            brief: dict[str, float] = {}
            for arm in IncompQuantileMHSuite.ARM_NAMES:
                extra = {"n_params": int(p_counts[arm]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
                ev = _eval_arm_clean(spec, sd, arm, va_arms[arm][sl:][:h_s], va_arms[arm][sl:][h_s + S :], te_arms[arm][sl:], extra)
                rows.extend(ev)
                brief[arm] = float(ev[0]["vus_pr"])
            rows = dedupe_rows(rows, ("stream", "seed", "arm", "rule"))
            done.add((sname, int(sd)))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(
                f"[{idx:03d}/131] {sname:16s} (K={k_ch:2d}, sd={sd}, {time.perf_counter()-t0:.1f}s) VUS-PR: "
                f"IQ={brief['IncompQuantile_MH']:.3f} NQ={brief['AdditiveNICE_Quantile_MH']:.3f} IR={brief['IncompRaw_MH']:.3f} "
                f"SQ={brief['UnconstrainedQuantileConv']:.3f} SM={brief['UnconstrainedMomentConv']:.3f} RS={brief['UnconstrainedConv_ResOnly']:.3f}",
                flush=True,
            )
            del suite, va_arms, te_arms
            gc.collect()
        del x_fit, x_va, x_te, y_tl, spec
        gc.collect()

    summary = summarize_holdout131(pd.DataFrame(rows), cfg, time.perf_counter() - t_all)
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[Holdout-131] DONE in {time.perf_counter()-t_all:.1f}s -> {sum_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Frozen one-shot Holdout-131 confirmatory runner.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    cfg = load_and_verify_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    run_holdout131(cfg, list(args.seeds), device, args.out_dir, resume=args.resume)


if __name__ == "__main__":
    main()
