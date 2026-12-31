#!/usr/bin/env python3
"""Option A Unified Dev-24 Confirmation Runner: Multi-Horizon Quantile Continuity + Cauchy-Stokes det J == 1.

Strictly [INV-FROZEN-DEV-ONLY]: evaluates all 6 matched arms across the 24 quarantined
development streams (Dev-19 + HAI_22_04:test1 + GHL-dev4) with multi-seed stream-first
averaging before paired Wilcoxon + 95% bootstrap CIs:
  1. IncompQuantile_MH         : Unified multi-horizon Q_t(u) continuity + Cauchy-Stokes det J == 1 flow
  2. AdditiveNICE_Quantile_MH  : Strip-the-Physics #1: multi-horizon Q_t(u) + axis-aligned NICE det J == 1
  3. IncompRaw_MH              : Ablation #2: multi-horizon Cauchy-Stokes det J == 1 on Eulerian x_t ONLY
  4. UnconstrainedQuantileConv : Phase 1 3-seed winner: multi-horizon Q_t(u) WITHOUT det J == 1 flow
  5. UnconstrainedMomentConv   : Non-fluid rolling [mean, std, min, max] multi-horizon control
  6. UnconstrainedConv_ResOnly : Step-2 baseline via AnchoredFlowBackbone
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
COLS_MEAN: list[str] = [
    "vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr", "hold_fpr", "n_params", "fit_sec",
]
PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("IncompQuantile_MH", "AdditiveNICE_Quantile_MH"),
    ("IncompQuantile_MH", "IncompRaw_MH"),
    ("IncompQuantile_MH", "UnconstrainedQuantileConv"),
    ("IncompQuantile_MH", "UnconstrainedMomentConv"),
    ("IncompQuantile_MH", "UnconstrainedConv_ResOnly"),
    ("AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv"),
    ("IncompRaw_MH", "UnconstrainedConv_ResOnly"),
    ("UnconstrainedQuantileConv", "UnconstrainedMomentConv"),
    ("UnconstrainedQuantileConv", "UnconstrainedConv_ResOnly"),
)


def _verify_quarantine(specs: list[dict[str, Any]]) -> None:
    """Fail-closed quarantine guard ensuring only the 24 approved dev streams run."""
    assert len(specs) == 24, f"Expected 24 dev streams, got {len(specs)}."
    for sp in specs:
        if sp["dataset"] == "HAI_22_04":
            assert sp["channel"] == "test1", f"Forbidden HAI split: {sp['channel']}"
            assert f"{sp['channel']}.csv" not in FORBIDDEN_HAI_FILES
        elif sp["dataset"] == "GHL":
            assert sp["channel"] in ALLOWED_GHL_DEV_STREAMS, f"Forbidden GHL stream: {sp['channel']}"


def _build_summary(
    df: pd.DataFrame,
    loc_rows: list[dict[str, Any]],
    *,
    n_streams: int,
    seeds: list[int],
    epochs: int,
    elapsed: float,
) -> dict[str, Any]:
    """Build exact stream-first seed-averaged cohort summary and paired Wilcoxon stats per AGENTS.md."""
    df_stream = df.groupby(["cohort", "stream", "arm", "rule"], as_index=False)[COLS_MEAN].mean()
    summary: dict[str, Any] = {
        "n_streams": int(n_streams),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "elapsed_sec": float(elapsed),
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
            grp = sub_st.groupby("arm")[COLS_MEAN].mean().reset_index().sort_values("vus_pr", ascending=False)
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

    if loc_rows:
        df_loc = pd.DataFrame(loc_rows)
        loc_by_seed = df_loc.groupby(["seed", "arm"])[["top1_hit", "top3_hit", "top5_hit", "mrr"]].mean().reset_index()
        loc_mean = loc_by_seed.groupby("arm")[["top1_hit", "top3_hit", "top5_hit", "mrr"]].mean().reset_index()
        loc_std = loc_by_seed.groupby("arm")[["top3_hit", "mrr"]].std(ddof=0).rename(
            columns={"top3_hit": "seed_std_top3_hit", "mrr": "seed_std_mrr"}
        )
        summary["hai_localization"] = (
            loc_mean.merge(loc_std, on="arm", how="left")
            .sort_values("top3_hit", ascending=False)
            .to_dict(orient="records")
        )
    return summary


def _load_existing_rows(
    out_csv: Path, out_loc_csv: Path, *, resume: bool, seed_from: str | None, valid_streams: set[str], valid_seeds: set[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and deduplicate existing checkpoint rows (or seed-from verified single-seed CSVs)."""
    src_csv = out_csv if (resume and out_csv.exists()) else None
    src_loc = out_loc_csv if (resume and out_loc_csv.exists()) else None
    if src_csv is None and seed_from:
        cand_csv = REPORTS / f"{seed_from}_results.csv"
        cand_loc = REPORTS / f"{seed_from}_hai_loc.csv"
        if cand_csv.exists():
            src_csv = cand_csv
            src_loc = cand_loc if cand_loc.exists() else None

    rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []
    if src_csv is not None:
        df_prev = pd.read_csv(src_csv)
        assert int(df_prev.isna().sum().sum()) == 0, f"NaNs detected in seed/resume file {src_csv}"
        df_prev = df_prev[df_prev["stream"].isin(valid_streams) & df_prev["seed"].isin(valid_seeds)]
        df_prev = df_prev.drop_duplicates(subset=["stream", "seed", "arm", "rule"], keep="last")
        rows = df_prev.to_dict(orient="records")
    if src_loc is not None:
        df_loc = pd.read_csv(src_loc)
        assert int(df_loc.isna().sum().sum()) == 0, f"NaNs detected in loc file {src_loc}"
        df_loc = df_loc[df_loc["seed"].isin(valid_seeds)]
        df_loc = df_loc.drop_duplicates(subset=["attack_id", "seed", "arm"], keep="last")
        loc_rows = df_loc.to_dict(orient="records")
    return rows, loc_rows


def _completed_pairs(rows: list[dict[str, Any]], loc_rows: list[dict[str, Any]], n_arms: int) -> set[tuple[str, int]]:
    """Return `(stream, seed)` pairs that already have complete rows (and HAI loc rows if HAI)."""
    if not rows:
        return set()
    df_r = pd.DataFrame(rows)
    counts = df_r.groupby(["stream", "seed"]).size()
    loc_counts = pd.DataFrame(loc_rows).groupby("seed").size() if loc_rows else pd.Series(dtype=int)
    done: set[tuple[str, int]] = set()
    for (st, sd), cnt in counts.items():
        if int(cnt) < 2 * n_arms:
            continue
        if st == "HAI_22_04:test1" and int(loc_counts.get(int(sd), 0)) < 35:
            continue
        done.add((str(st), int(sd)))
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--out-prefix", type=str, default="incomp_quantile_mh_dev24_3seed")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed-from", type=str, default=None)
    args = parser.parse_args()

    out_csv = REPORTS / f"{args.out_prefix}_results.csv"
    out_loc_csv = REPORTS / f"{args.out_prefix}_hai_loc.csv"
    out_json = REPORTS / f"{args.out_prefix}_summary.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    specs = _build_dev_specs()
    _verify_quarantine(specs)
    valid_streams = {sp["stream"] for sp in specs}
    all_rows, loc_rows = _load_existing_rows(
        out_csv, out_loc_csv, resume=args.resume, seed_from=args.seed_from,
        valid_streams=valid_streams, valid_seeds={int(s) for s in args.seeds},
    )
    done_pairs = _completed_pairs(all_rows, loc_rows, len(IncompQuantileMHSuite.ARM_NAMES))
    if all_rows:
        atomic_write_csv(pd.DataFrame(all_rows), out_csv)
    if loc_rows:
        atomic_write_csv(pd.DataFrame(loc_rows), out_loc_csv)

    total_runs = len(specs) * len(args.seeds)
    print(
        f"[incomp_quantile_mh_dev24] device={device}, seeds={args.seeds}, epochs={args.epochs}, "
        f"done={len(done_pairs)}/{total_runs} -> {out_csv.name}",
        flush=True,
    )

    t_all = time.perf_counter()
    run_idx = 0
    for idx, spec in enumerate(specs, start=1):
        sl = int(spec["align_slice"])
        for seed in args.seeds:
            run_idx += 1
            if (spec["stream"], int(seed)) in done_pairs:
                continue
            t0 = time.perf_counter()
            suite = IncompQuantileMHSuite(seed=seed, epochs=args.epochs, device=device).fit(spec["x_fit_segments"])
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

            brief, brief_roc = {}, {}
            for arm_name in IncompQuantileMHSuite.ARM_NAMES:
                extra = {"n_params": int(p_counts[arm_name]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
                ev = _eval_arm(spec, seed, arm_name, cal_map[arm_name], hold_map[arm_name], te_map[arm_name], extra)
                all_rows.extend(ev)
                brief[arm_name], brief_roc[arm_name] = ev[0]["vus_pr"], ev[0]["vus_roc"]

            if spec["dataset"] == "HAI_22_04":
                for arm_name, ps_arr in te_ps.items():
                    loc_rows.extend(_compute_hai_test1_localization(arm_name, seed, ps_arr[sl:], spec["feat_cols"], spec["segs"]))

            df_ckpt = pd.DataFrame(all_rows).drop_duplicates(subset=["stream", "seed", "arm", "rule"], keep="last")
            atomic_write_csv(df_ckpt, out_csv)
            if loc_rows:
                df_lckpt = pd.DataFrame(loc_rows).drop_duplicates(subset=["attack_id", "seed", "arm"], keep="last")
                atomic_write_csv(df_lckpt, out_loc_csv)

            dt_run = time.perf_counter() - t0
            if spec["cohort"] == "GHL-dev4":
                print(
                    f"[{run_idx:02d}/{total_runs}] ({idx:02d}/24 s={seed}) {spec['cohort']:8s} {spec['stream']} ({dt_run:.1f}s) VUS-ROC: "
                    f"IncompQ={brief_roc['IncompQuantile_MH']:.3f} | NICEQ={brief_roc['AdditiveNICE_Quantile_MH']:.3f} | "
                    f"IncompR={brief_roc['IncompRaw_MH']:.3f} | StripQ={brief_roc['UnconstrainedQuantileConv']:.3f} | "
                    f"Mom={brief_roc['UnconstrainedMomentConv']:.3f} | Res={brief_roc['UnconstrainedConv_ResOnly']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"[{run_idx:02d}/{total_runs}] ({idx:02d}/24 s={seed}) {spec['cohort']:8s} {spec['stream']} (K={spec['k_channels']}, {dt_run:.1f}s) VUS-PR: "
                    f"IncompQ={brief['IncompQuantile_MH']:.3f} | NICEQ={brief['AdditiveNICE_Quantile_MH']:.3f} | "
                    f"IncompR={brief['IncompRaw_MH']:.3f} | StripQ={brief['UnconstrainedQuantileConv']:.3f} | "
                    f"Mom={brief['UnconstrainedMomentConv']:.3f} | Res={brief['UnconstrainedConv_ResOnly']:.3f}",
                    flush=True,
                )
            del suite
            gc.collect()

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["stream", "seed", "arm", "rule"], keep="last")
    atomic_write_csv(df, out_csv)
    if loc_rows:
        df_loc_final = pd.DataFrame(loc_rows).drop_duplicates(subset=["attack_id", "seed", "arm"], keep="last")
        atomic_write_csv(df_loc_final, out_loc_csv)
        loc_rows = df_loc_final.to_dict(orient="records")

    elapsed = float(time.perf_counter() - t_all)
    summary = _build_summary(df, loc_rows, n_streams=len(specs), seeds=[int(s) for s in args.seeds], epochs=args.epochs, elapsed=elapsed)
    atomic_write_json(_sanitize_json(summary), out_json)

    print(f"\n[incomp_quantile_mh_dev24] COMPLETE in {elapsed:.1f}s -> {out_json}", flush=True)
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        print(f"\n=== {cohort} (3-seed stream-averaged, cal0.005) ===")
        for r in summary["cohorts"][cohort]["cal0.005"]:
            print(
                f"  {r['arm']:28s} VUS-PR={r['vus_pr']:.4f} (+-{r['seed_std_vus_pr']:.4f})  "
                f"VUS-ROC={r['vus_roc']:.4f}  pA@5={r['pA@5']:.4f}  ER={r['event_recall']:.4f}  "
                f"F1={r['f1']:.4f}  tFPR={r['test_fpr']:.4f}"
            )


if __name__ == "__main__":
    main()
