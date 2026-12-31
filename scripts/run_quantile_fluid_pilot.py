#!/usr/bin/env python3
"""Proposal 1 v3 3-Seed Confirmation Pilot: Helmholtz-Decoupled Lagrangian Dilatation + Bulk Barotropic Energy.

Strictly [INV-FROZEN-DEV-ONLY] (hard quarantine blocking Main-118, Holdout-131, HAI test2..4, GHL 21..48):
Evaluates all 9 arms across all 24 quarantined dev streams (Dev-19 + HAI:test1 + GHL-dev4) over multiple seeds
(default: 42, 123, 456; epochs=20), averaging seeds within each stream BEFORE paired Wilcoxon + 95% bootstrap CIs
per AGENTS.md.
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

import src.models  # noqa: F401
from src.models.quantile_fluid import (
    BrenierContinuityNet,
    QuantileFluidProbeSuite,
    UnconstrainedQuantileNet,
)

from scripts.run_laminar_paired_benchmarks import S
from scripts.run_open_fluid_pilot import (
    ALLOWED_GHL_DEV_STREAMS,
    FORBIDDEN_HAI_FILES,
    _build_dev_specs,
    _eval_arm,
    _paired_summary,
)
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json

REPORTS = ROOT / "reports"
SUMMARY_METRICS: tuple[str, ...] = (
    "vus_pr",
    "vus_roc",
    "auroc",
    "pA@5",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
    "brenier_val_gain",
    "fit_sec",
)
PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("BrenierDilat_Coupled", "UnconstrainedConv_ResOnly"),
    ("BrenierDilat_Coupled", "UnconstrainedQuantileConv_StripPhys"),
    ("BrenierDilat_Coupled", "UnconstrainedMomentConv_StripPhys"),
    ("BrenierDilat_Coupled", "UnconstrainedConv_Plus_LogIQR_StripPhys"),
    ("BrenierDilat_Coupled", "MarginalFluid_W2_Baro_0NN"),
    ("BrenierDilat_TotalEnergy", "UnconstrainedConv_ResOnly"),
    ("BrenierDilat_TotalEnergy", "UnconstrainedQuantileConv_StripPhys"),
    ("BrenierDilat_TotalEnergy", "UnconstrainedMomentConv_StripPhys"),
    ("BrenierDilat_KineticOnly", "UnconstrainedQuantileConv_StripPhys"),
    ("BrenierDilat_KineticOnly", "UnconstrainedMomentConv_StripPhys"),
    ("BrenierDilat_KineticOnly", "UnconstrainedConv_ResOnly"),
    ("UnconstrainedQuantileConv_StripPhys", "UnconstrainedMomentConv_StripPhys"),
    ("UnconstrainedQuantileConv_StripPhys", "UnconstrainedConv_ResOnly"),
)


def _verify_quarantine(specs: list[dict[str, Any]]) -> None:
    """Fail-closed quarantine guard locking exactly 24 dev streams (19 Dev-19 + HAI:test1 + 4 GHL-dev4)."""
    assert len(specs) == 24, f"Expected 24 quarantined dev streams, got {len(specs)}"
    dev19 = [s["stream"] for s in specs if s["cohort"] == "Dev-19"]
    hai = [s["stream"] for s in specs if s["cohort"] == "HAI-dev1"]
    ghl = [s["stream"] for s in specs if s["cohort"] == "GHL-dev4"]
    assert len(dev19) == 19, f"Expected 19 Dev-19 streams, got {len(dev19)}"
    assert hai == ["HAI_22_04:test1"], f"Quarantine violation on HAI: {hai}"
    expected_ghl = sorted(f"GHL:{ch}" for ch in ALLOWED_GHL_DEV_STREAMS)
    assert sorted(ghl) == expected_ghl, f"Quarantine violation on GHL: {ghl}"
    for s in specs:
        for bad_f in FORBIDDEN_HAI_FILES:
            assert bad_f.replace(".csv", "") not in s["stream"] or s["dataset"] != "HAI_22_04"


def _build_summary(
    df: pd.DataFrame,
    *,
    n_streams: int,
    seeds: list[int],
    epochs: int,
    elapsed: float,
) -> dict[str, Any]:
    """Aggregate seeds within each stream FIRST, then compute cohort means and paired Wilcoxon + 95% CIs."""
    metric_cols = [c for c in SUMMARY_METRICS if c in df.columns]
    # Independent statistical unit = telemetry stream: average across seeds within (cohort, stream, arm, rule)
    df_stream = (
        df.groupby(["cohort", "stream", "dataset", "arm", "rule"], as_index=False)[metric_cols]
        .mean()
    )

    param_parity = {}
    for k in (1, 10, 60):
        p_bren = sum(p.numel() for p in BrenierContinuityNet(k, 8, hidden=48).parameters())
        p_sq = sum(p.numel() for p in UnconstrainedQuantileNet(k, 9, hidden=48).parameters())
        param_parity[f"K={k}"] = {"brenier_v3": p_bren, "strip_q": p_sq, "ratio": round(p_bren / p_sq, 4)}

    summary: dict[str, Any] = {
        "n_streams": int(n_streams),
        "seeds": [int(s) for s in seeds],
        "n_seeds": len(seeds),
        "epochs": int(epochs),
        "elapsed_sec": float(elapsed),
        "aggregation_protocol": "Seeds averaged within each (cohort, stream, arm, rule) BEFORE cohort averaging and paired Wilcoxon + 95% bootstrap CIs (2000 resamples, independent unit = stream).",
        "param_parity": param_parity,
        "quarantine": {
            "forbidden_hai_files": list(FORBIDDEN_HAI_FILES),
            "allowed_ghl_dev": list(ALLOWED_GHL_DEV_STREAMS),
        },
        "cohorts": {},
        "per_seed_cohorts": {},
        "paired_dev19": {},
        "paired_all24": {},
    }

    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        summary["cohorts"][cohort] = {}
        summary["per_seed_cohorts"][cohort] = {}
        for rule in ("cal0.005", "SPOT"):
            sub_st = df_stream[(df_stream["cohort"] == cohort) & (df_stream["rule"] == rule)]
            grp = (
                sub_st.groupby("arm")[metric_cols]
                .mean()
                .reset_index()
                .sort_values("vus_pr", ascending=False)
            )
            # Compute cross-seed std of cohort means for transparency
            sub_raw = df[(df["cohort"] == cohort) & (df["rule"] == rule)]
            by_seed = sub_raw.groupby(["seed", "arm"])[["vus_pr", "vus_roc", "f1"]].mean().reset_index()
            seed_std = by_seed.groupby("arm")[["vus_pr", "vus_roc", "f1"]].std(ddof=0).rename(
                columns={"vus_pr": "seed_std_vus_pr", "vus_roc": "seed_std_vus_roc", "f1": "seed_std_f1"}
            )
            grp = grp.merge(seed_std, on="arm", how="left")
            summary["cohorts"][cohort][rule] = grp.to_dict(orient="records")

            per_seed_map: dict[str, list[dict[str, Any]]] = {}
            for sd in seeds:
                sd_sub = sub_raw[sub_raw["seed"] == sd]
                sd_grp = (
                    sd_sub.groupby("arm")[["vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr"]]
                    .mean()
                    .reset_index()
                    .sort_values("vus_pr", ascending=False)
                )
                per_seed_map[str(sd)] = sd_grp.to_dict(orient="records")
            summary["per_seed_cohorts"][cohort][rule] = per_seed_map

    for rule in ("cal0.005", "SPOT"):
        df_dev = df_stream[(df_stream["cohort"] == "Dev-19") & (df_stream["rule"] == rule)]
        summary["paired_dev19"][rule] = [_paired_summary(df_dev, a, b) for a, b in PAIRED_COMPARISONS]
        df_all = df_stream[df_stream["rule"] == rule]
        summary["paired_all24"][rule] = [_paired_summary(df_all, a, b) for a, b in PAIRED_COMPARISONS]

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out-prefix", type=str, default="quantile_fluid_v3_3seed")
    args = parser.parse_args()

    out_csv = REPORTS / f"{args.out_prefix}_results.csv"
    out_json = REPORTS / f"{args.out_prefix}_summary.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[quantile_fluid_v3] device={device}, seeds={args.seeds}, epochs={args.epochs}", flush=True)
    specs = _build_dev_specs()
    _verify_quarantine(specs)
    print(
        f"[quantile_fluid_v3] Verified {len(specs)} quarantined dev streams "
        f"(19 Dev-19 + 1 HAI-dev1 + 4 GHL-dev4) x {len(args.seeds)} seeds = {len(specs) * len(args.seeds)} runs",
        flush=True,
    )

    t_all = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    run_idx = 0
    total_runs = len(specs) * len(args.seeds)

    for idx, spec in enumerate(specs, start=1):
        sl = int(spec["align_slice"])
        for seed in args.seeds:
            run_idx += 1
            t0 = time.perf_counter()
            suite = QuantileFluidProbeSuite(seed=seed, epochs=args.epochs, device=device).fit(spec["x_fit_segments"])
            dt_fit = float(time.perf_counter() - t0)

            if spec["x_va_raw"] is not None:
                h_s = int(spec["h_s"])
                va_arms = suite.score_all_arms(spec["x_va_raw"])
                te_arms = suite.score_all_arms(spec["x_te_raw"])
                cal_map = {k: v[sl:][:h_s] for k, v in va_arms.items()}
                hold_map = {k: v[sl:][h_s + S :] for k, v in va_arms.items()}
                te_map = {k: v[sl:] for k, v in te_arms.items()}
            else:
                cal_a = suite.score_all_arms(spec["x_cal_raw"])
                hold_a = suite.score_all_arms(spec["x_hold_raw"])
                te_a = suite.score_all_arms(spec["x_te_raw"])
                cal_map = {k: v[sl:] for k, v in cal_a.items()}
                hold_map = {k: v[sl:] for k, v in hold_a.items()}
                te_map = {k: v[sl:] for k, v in te_a.items()}

            n_cont = int(np.sum(suite.cont_fluid_mask_)) if suite.cont_fluid_mask_ is not None else 0
            extra = {
                "n_cont_fluid_cols": n_cont,
                "brenier_val_gain": float(suite.brenier_val_gain_),
                "strip_q_val_gain": float(suite.strip_q_val_gain_),
                "strip_m_val_gain": float(suite.strip_m_val_gain_),
                "fit_sec": dt_fit,
            }
            brief = {}
            brief_roc = {}
            for arm_name in QuantileFluidProbeSuite.ARM_NAMES:
                ev = _eval_arm(spec, seed, arm_name, cal_map[arm_name], hold_map[arm_name], te_map[arm_name], extra)
                all_rows.extend(ev)
                brief[arm_name] = ev[0]["vus_pr"]
                brief_roc[arm_name] = ev[0]["vus_roc"]

            atomic_write_csv(pd.DataFrame(all_rows), out_csv)
            dt_run = time.perf_counter() - t0
            if spec["cohort"] == "GHL-dev4":
                print(
                    f"[{run_idx:02d}/{total_runs}] ({idx:02d}/24 s={seed}) {spec['cohort']:8s} {spec['stream']} "
                    f"({dt_run:.1f}s) VUS-ROC: Kin={brief_roc['BrenierDilat_KineticOnly']:.3f} | "
                    f"Cpl={brief_roc['BrenierDilat_Coupled']:.3f} | TotE={brief_roc['BrenierDilat_TotalEnergy']:.3f} | "
                    f"Baro={brief_roc['BrenierDilat_BaroOnly']:.3f} | StripQ={brief_roc['UnconstrainedQuantileConv_StripPhys']:.3f} | "
                    f"Mom={brief_roc['UnconstrainedMomentConv_StripPhys']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[{run_idx:02d}/{total_runs}] ({idx:02d}/24 s={seed}) {spec['cohort']:8s} {spec['stream']} "
                    f"(K={spec['k_channels']}, {dt_run:.1f}s) VUS-PR: Cpl={brief['BrenierDilat_Coupled']:.3f} | "
                    f"TotE={brief['BrenierDilat_TotalEnergy']:.3f} | Kin={brief['BrenierDilat_KineticOnly']:.3f} | "
                    f"Baro={brief['BrenierDilat_BaroOnly']:.3f} | StripQ={brief['UnconstrainedQuantileConv_StripPhys']:.3f} | "
                    f"Mom={brief['UnconstrainedMomentConv_StripPhys']:.3f} | Res={brief['UnconstrainedConv_ResOnly']:.3f}",
                    flush=True,
                )
            del suite
            gc.collect()

    df = pd.DataFrame(all_rows)
    elapsed = float(time.perf_counter() - t_all)
    summary = _build_summary(df, n_streams=len(specs), seeds=list(args.seeds), epochs=args.epochs, elapsed=elapsed)
    atomic_write_json(_sanitize_json(summary), out_json)

    print(f"\n[quantile_fluid_v3] COMPLETE in {elapsed:.1f}s -> {out_json}", flush=True)
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        print(f"\n=== {cohort} (3-seed stream-averaged, cal0.005) ===")
        for r in summary["cohorts"][cohort]["cal0.005"]:
            print(
                f"  {r['arm']:40s} VUS-PR={r['vus_pr']:.4f} (+-{r['seed_std_vus_pr']:.4f})  "
                f"VUS-ROC={r['vus_roc']:.4f}  pA@5={r['pA@5']:.4f}  ER={r['event_recall']:.4f}  "
                f"F1={r['f1']:.4f}  tFPR={r['test_fpr']:.4f}"
            )


if __name__ == "__main__":
    main()
