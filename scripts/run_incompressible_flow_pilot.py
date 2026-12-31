#!/usr/bin/env python3
"""1-Seed Kill-Fast Pilot: Proposal 2 Incompressible Divergence-Free Feature Flow vs Strip-the-Physics Controls.

Strictly [INV-FROZEN-DEV-ONLY]: evaluates all 6 matched arms across the 24 quarantined
development streams (Dev-19 + HAI_22_04:test1 + GHL-dev4) on a shared float64
CausalStateSplitter with identical causal splits and identical cal0.005 + SPOT rules:
  1. IncompStream_Trained       : Coordinate-free Cayley-vorticity + traceless strain + symplectic shear
  2. AdditiveNICE_StripPhys     : Equal-capacity coordinate-split additive coupling flow (NICE)
  3. UnconstrainedEnc_Trained   : Equal-width K_s trained encoder WITHOUT det J == 1
  4. UnconstrainedEnc_Untrained : Equal-width K_s untrained random encoder
  5. Classical_DiagZ_0NN        : Fair 0-NN input-matched per-sensor max-z baseline
  6. UnconstrainedConv_ResOnly  : Step-2 baseline via AnchoredFlowBackbone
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
from src.models.incompressible_flow import IncompressibleFlowSuite

from scripts.run_laminar_paired_benchmarks import S
from scripts.run_open_fluid_pilot import (
    ALLOWED_GHL_DEV_STREAMS,
    FORBIDDEN_HAI_FILES,
    _build_dev_specs,
    _compute_hai_test1_localization,
    _eval_arm,
    _paired_summary,
)
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json

REPORTS = ROOT / "reports"
OUT_CSV = REPORTS / "incompressible_flow_pilot_results.csv"
OUT_LOC_CSV = REPORTS / "incompressible_flow_pilot_hai_loc.csv"
OUT_JSON = REPORTS / "incompressible_flow_pilot_summary.json"


def _verify_quarantine(specs: list[dict[str, Any]]) -> None:
    """Fail-closed quarantine guard ensuring only the 24 approved dev streams run."""
    assert len(specs) == 24, f"Expected 24 dev streams, got {len(specs)}."
    for sp in specs:
        if sp["dataset"] == "HAI_22_04":
            assert sp["channel"] == "test1", f"Forbidden HAI split: {sp['channel']}"
            assert f"{sp['channel']}.csv" not in FORBIDDEN_HAI_FILES
        elif sp["dataset"] == "GHL":
            assert sp["channel"] in ALLOWED_GHL_DEV_STREAMS, f"Forbidden GHL stream: {sp['channel']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"[incompressible_flow_pilot] device={device}, seed={args.seed}, epochs={args.epochs}", flush=True)
    specs = _build_dev_specs()
    _verify_quarantine(specs)
    print(f"[incompressible_flow_pilot] Loaded {len(specs)} quarantined dev streams (19 Dev-19 + 1 HAI-dev1 + 4 GHL-dev4)", flush=True)

    t_all = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        t0 = time.perf_counter()
        sl = int(spec["align_slice"])
        suite = IncompressibleFlowSuite(seed=args.seed, epochs=args.epochs, device=device).fit(spec["x_fit_segments"])
        dt_fit = float(time.perf_counter() - t0)
        p_counts = suite.arm_param_counts

        if spec["x_va_raw"] is not None:
            h_s = int(spec["h_s"])
            va_arms = suite.score_all_arms(spec["x_va_raw"])
            te_arms, te_ps = suite.score_all_arms(spec["x_te_raw"], return_per_sensor=True)
            assert isinstance(va_arms, dict) and isinstance(te_arms, dict)
            cal_map = {k: v[sl:][:h_s] for k, v in va_arms.items()}
            hold_map = {k: v[sl:][h_s + S :] for k, v in va_arms.items()}
            te_map = {k: v[sl:] for k, v in te_arms.items()}
        else:
            cal_a = suite.score_all_arms(spec["x_cal_raw"])
            hold_a = suite.score_all_arms(spec["x_hold_raw"])
            te_a, te_ps = suite.score_all_arms(spec["x_te_raw"], return_per_sensor=True)
            assert isinstance(cal_a, dict) and isinstance(hold_a, dict) and isinstance(te_a, dict)
            cal_map = {k: v[sl:] for k, v in cal_a.items()}
            hold_map = {k: v[sl:] for k, v in hold_a.items()}
            te_map = {k: v[sl:] for k, v in te_a.items()}

        brief: dict[str, float] = {}
        brief_roc: dict[str, float] = {}
        for arm_name in IncompressibleFlowSuite.ARM_NAMES:
            extra = {
                "n_params": int(p_counts[arm_name]),
                "fit_sec": dt_fit,
                **{k: float(v) for k, v in suite.metrics_fit_.items()},
            }
            ev = _eval_arm(spec, args.seed, arm_name, cal_map[arm_name], hold_map[arm_name], te_map[arm_name], extra)
            all_rows.extend(ev)
            brief[arm_name] = ev[0]["vus_pr"]
            brief_roc[arm_name] = ev[0]["vus_roc"]

        if spec["dataset"] == "HAI_22_04":
            for arm_name, ps_arr in te_ps.items():
                loc_rows.extend(
                    _compute_hai_test1_localization(
                        arm_name, args.seed, ps_arr[sl:], spec["feat_cols"], spec["segs"]
                    )
                )

        atomic_write_csv(pd.DataFrame(all_rows), OUT_CSV)
        if loc_rows:
            atomic_write_csv(pd.DataFrame(loc_rows), OUT_LOC_CSV)

        if spec["cohort"] == "GHL-dev4":
            print(
                f"[{idx:02d}/{len(specs)}] {spec['cohort']:8s} {spec['stream']} ({time.perf_counter()-t0:.1f}s) VUS-ROC: "
                f"Incomp={brief_roc['IncompStream_Trained']:.3f} | NICE={brief_roc['AdditiveNICE_StripPhys']:.3f} | "
                f"EncTr={brief_roc['UnconstrainedEnc_Trained']:.3f} | EncUn={brief_roc['UnconstrainedEnc_Untrained']:.3f} | "
                f"DiagZ={brief_roc['Classical_DiagZ_0NN']:.3f} | Res={brief_roc['UnconstrainedConv_ResOnly']:.3f}",
                flush=True,
            )
        else:
            print(
                f"[{idx:02d}/{len(specs)}] {spec['cohort']:8s} {spec['stream']} (K={spec['k_channels']}, {time.perf_counter()-t0:.1f}s) VUS-PR: "
                f"Incomp={brief['IncompStream_Trained']:.3f} | NICE={brief['AdditiveNICE_StripPhys']:.3f} | "
                f"EncTr={brief['UnconstrainedEnc_Trained']:.3f} | EncUn={brief['UnconstrainedEnc_Untrained']:.3f} | "
                f"DiagZ={brief['Classical_DiagZ_0NN']:.3f} | Res={brief['UnconstrainedConv_ResOnly']:.3f}",
                flush=True,
            )
        del suite
        gc.collect()

    df = pd.DataFrame(all_rows)
    elapsed = float(time.perf_counter() - t_all)
    summary: dict[str, Any] = {
        "n_streams": len(specs),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "elapsed_sec": elapsed,
        "quarantine": {
            "forbidden_hai_files": list(FORBIDDEN_HAI_FILES),
            "allowed_ghl_dev": list(ALLOWED_GHL_DEV_STREAMS),
        },
        "cohorts": {},
        "paired_dev19": {},
    }

    cols_mean = ["vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr", "hold_fpr", "n_params", "fit_sec"]
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        summary["cohorts"][cohort] = {}
        for rule in ("cal0.005", "SPOT"):
            sub = df[(df["cohort"] == cohort) & (df["rule"] == rule)]
            grp = (
                sub.groupby("arm")[cols_mean]
                .mean()
                .reset_index()
                .sort_values("vus_pr", ascending=False)
            )
            summary["cohorts"][cohort][rule] = grp.to_dict(orient="records")

    pairs = [
        ("IncompStream_Trained", "AdditiveNICE_StripPhys"),
        ("IncompStream_Trained", "UnconstrainedEnc_Trained"),
        ("IncompStream_Trained", "UnconstrainedEnc_Untrained"),
        ("IncompStream_Trained", "Classical_DiagZ_0NN"),
        ("IncompStream_Trained", "UnconstrainedConv_ResOnly"),
        ("AdditiveNICE_StripPhys", "UnconstrainedEnc_Trained"),
        ("AdditiveNICE_StripPhys", "UnconstrainedConv_ResOnly"),
        ("UnconstrainedEnc_Trained", "UnconstrainedEnc_Untrained"),
    ]
    for rule in ("cal0.005", "SPOT"):
        df_dev = df[(df["cohort"] == "Dev-19") & (df["rule"] == rule)]
        summary["paired_dev19"][rule] = [_paired_summary(df_dev, a, b) for a, b in pairs]

    if loc_rows:
        df_loc = pd.DataFrame(loc_rows)
        summary["hai_localization"] = (
            df_loc.groupby("arm")[["top1_hit", "top3_hit", "top5_hit", "mrr"]]
            .mean()
            .reset_index()
            .sort_values("top3_hit", ascending=False)
            .to_dict(orient="records")
        )

    atomic_write_json(_sanitize_json(summary), OUT_JSON)
    print(f"\n[incompressible_flow_pilot] COMPLETE in {elapsed:.1f}s -> {OUT_JSON}", flush=True)
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        print(f"\n=== {cohort} (cal0.005) ===")
        for r in summary["cohorts"][cohort]["cal0.005"]:
            print(
                f"  {r['arm']:30s} VUS-PR={r['vus_pr']:.4f}  VUS-ROC={r['vus_roc']:.4f}  "
                f"pA@5={r['pA@5']:.4f}  ER={r['event_recall']:.4f}  F1={r['f1']:.4f}  "
                f"tFPR={r['test_fpr']:.4f}  params={int(r['n_params'])}"
            )


if __name__ == "__main__":
    main()
