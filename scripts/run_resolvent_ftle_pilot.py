#!/usr/bin/env python3
"""Option A Pilot: Resolvent-FTLE-Ducros Continuum Jacobian Invariants on Unconstrained Flow Maps.

Strictly [INV-FROZEN-DEV-ONLY] (quarantines Main-118, Holdout-131, HAI test2..4, GHL 21..48):
Fits ONE unconstrained Step-2 multi-horizon flow backbone (`UnconstrainedConv_Anchored`) per stream
(zero forward-pass handicap!) and evaluates all 11 arms in one pass across 24 quarantined dev streams
(Dev-19 + HAI:test1 + GHL-dev4, seed=42), knocking out every continuum Jacobian invariant against:
  - `UnconstrainedConv_ResOnly` (Step-2 `0.3912` Dev-19 / `0.3555` HAI bar)
  - `Jac_Frob_StripPhys_Only` & `Res_Plus_JacFrob_StripPhys` (unstructured Jacobian norm control)
  - `SlidingLinear_NonNormal_Sornette` (0-NN classical control, arXiv:2607.14786)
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
from src.models.resolvent_ftle import ResolventFTLEProbeSuite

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
OUT_CSV = REPORTS / "resolvent_ftle_pilot_results.csv"
OUT_JSON = REPORTS / "resolvent_ftle_pilot_summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[resolvent_ftle_pilot] device={device}, seed={args.seed}, epochs={args.epochs}", flush=True)
    specs = _build_dev_specs()
    print(f"[resolvent_ftle_pilot] Loaded {len(specs)} quarantined dev streams (19 Dev-19 + 1 HAI-dev1 + 4 GHL-dev4)", flush=True)

    t_all = time.perf_counter()
    all_rows: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        t0 = time.perf_counter()
        sl = int(spec["align_slice"])
        suite = ResolventFTLEProbeSuite(seed=args.seed, epochs=args.epochs, device=device).fit(spec["x_fit_segments"])
        dt_fit = float(time.perf_counter() - t0)
        bb = suite.backbone
        val_rel_gain = (
            (bb.val_loss_anchor_ - bb.val_loss_best_) / max(bb.val_loss_anchor_, 1e-12)
            if (np.isfinite(bb.val_loss_anchor_) and np.isfinite(bb.val_loss_best_))
            else 0.0
        )

        # Score all 11 arms in ONE pass per split
        if spec["x_va_raw"] is not None:
            h_s = int(spec["h_s"])
            va_arms, _ = suite.score_all_arms(spec["x_va_raw"])
            te_arms, _ = suite.score_all_arms(spec["x_te_raw"])
            cal_map = {k: v[sl:][:h_s] for k, v in va_arms.items()}
            hold_map = {k: v[sl:][h_s + S :] for k, v in va_arms.items()}
            te_map = {k: v[sl:] for k, v in te_arms.items()}
        else:
            cal_a, _ = suite.score_all_arms(spec["x_cal_raw"])
            hold_a, _ = suite.score_all_arms(spec["x_hold_raw"])
            te_a, _ = suite.score_all_arms(spec["x_te_raw"])
            cal_map = {k: v[sl:] for k, v in cal_a.items()}
            hold_map = {k: v[sl:] for k, v in hold_a.items()}
            te_map = {k: v[sl:] for k, v in te_a.items()}

        extra = {
            "n_nl_params": bb.n_nl_params,
            "best_epoch": int(bb.best_epoch_),
            "val_rel_gain": float(val_rel_gain),
            "fit_sec": dt_fit,
        }
        brief = {}
        for arm_name in ResolventFTLEProbeSuite.ARM_NAMES:
            ev = _eval_arm(spec, args.seed, arm_name, cal_map[arm_name], hold_map[arm_name], te_map[arm_name], extra)
            all_rows.extend(ev)
            brief[arm_name] = ev[0]["vus_pr"]

        atomic_write_csv(pd.DataFrame(all_rows), OUT_CSV)
        print(
            f"[{idx:02d}/{len(specs)}] {spec['cohort']:8s} {spec['stream']} (K={spec['k_channels']}, gain={val_rel_gain:+.2f}, {time.perf_counter()-t0:.1f}s): "
            f"Res={brief['UnconstrainedConv_ResOnly']:.3f} | +FTLE={brief['Res_Plus_FTLE_Dilat']:.3f} | "
            f"+NN={brief['Res_Plus_NonNormal_Ducros']:.3f} | Rec={brief['Res_Receptivity_Propagated']:.3f} | "
            f"+Frob={brief['Res_Plus_JacFrob_StripPhys']:.3f} | FTLE0={brief['Jac_FTLE_Only']:.3f} | Sor={brief['SlidingLinear_NonNormal_Sornette']:.3f}",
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

    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        summary["cohorts"][cohort] = {}
        for rule in ("cal0.005", "SPOT"):
            sub = df[(df["cohort"] == cohort) & (df["rule"] == rule)]
            grp = (
                sub.groupby("arm")[["vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr", "hold_fpr", "val_rel_gain"]]
                .mean()
                .reset_index()
                .sort_values("vus_pr", ascending=False)
            )
            summary["cohorts"][cohort][rule] = grp.to_dict(orient="records")

    df_dev = df[(df["cohort"] == "Dev-19") & (df["rule"] == "cal0.005")]
    pairs = [
        ("Res_Plus_FTLE_Dilat", "UnconstrainedConv_ResOnly"),
        ("Res_Plus_FTLE_Dilat", "Res_Plus_JacFrob_StripPhys"),
        ("Res_Plus_NonNormal_Ducros", "UnconstrainedConv_ResOnly"),
        ("Res_Plus_NonNormal_Ducros", "Res_Plus_JacFrob_StripPhys"),
        ("Res_Receptivity_Propagated", "UnconstrainedConv_ResOnly"),
        ("Jac_FTLE_Only", "Jac_Frob_StripPhys_Only"),
        ("Jac_NonNormal_Only", "SlidingLinear_NonNormal_Sornette"),
        ("Jac_Ducros_Only", "Jac_Frob_StripPhys_Only"),
    ]
    summary["paired_dev19"]["cal0.005"] = [_paired_summary(df_dev, a, b) for a, b in pairs]

    atomic_write_json(_sanitize_json(summary), OUT_JSON)
    print(f"\n[resolvent_ftle_pilot] COMPLETE in {elapsed:.1f}s -> {OUT_JSON}", flush=True)
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        print(f"\n=== {cohort} (cal0.005) ===")
        for r in summary["cohorts"][cohort]["cal0.005"]:
            print(
                f"  {r['arm']:34s} VUS-PR={r['vus_pr']:.4f}  VUS-ROC={r['vus_roc']:.4f}  "
                f"pA@5={r['pA@5']:.4f}  ER={r['event_recall']:.4f}  F1={r['f1']:.4f}  tFPR={r['test_fpr']:.4f}"
            )


if __name__ == "__main__":
    main()
