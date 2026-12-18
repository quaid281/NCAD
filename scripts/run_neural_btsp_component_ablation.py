#!/usr/bin/env python3
"""Full Architectural Component Ablation for standalone TwoPopNeuralBTSPModel.

Evaluates 7 standalone variants per (stream, seed) under strict 5-block
causality and independent X_cal p99.5 calibration (variants 1-5 & 7 share the
exact same Phase-1 checkpoint per (stream, seed)):
  1. Full           : TwoPopNeuralBTSPModel standalone (enable_plasticity=True).
  2. NoPlasticity   : Same model with plasticity disabled (eta == 0).
  3. PlasticOnly    : Forces mix_g = 1.0 (d_eff == d_pl; single plastic pop).
  4. NoPlateauGate  : Forces g_plat = 1.0 (always-on plasticity).
  5. UnboundedLMS   : Linear Hebbian/LMS w_dec + drive_w (1e6 overflow cap).
  6. LinearLOO      : Pure linear off-diagonal LOO CA3 encoder.
  7. FixedBiophys   : Skips Phase-2 BPTT meta-learning (initial biophys params).
"""

from __future__ import annotations

import argparse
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

from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)
from src.models.neural_btsp_ablations import ABLATION_VARIANTS, fit_all_ablation_variants

CONTRAST_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (v, "Full") for v in ABLATION_VARIANTS if v != "Full"
)

SUMMARY_METRICS: list[str] = [
    "exact_pauc_05",
    "exact_pauc_01",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
    "mean_delay",
    "early64_er_op",
    "early64_pauc_05",
    "early128_er_op",
    "early128_pauc_05",
    "dur_short_pauc_05",
    "dur_med_pauc_05",
    "dur_long_pauc_05",
    "learned_eta",
    "learned_theta",
    "w_skill_r2",
    "max_abs_w",
    "mean_plat_gate",
    "nonfinite_rate",
    "p1_val_mse",
    "p2_meta_mse",
]


def _score_variant_points(
    model: torch.nn.Module,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], float]:
    """Score `(cal, hold, te)` blocks and map to strictly causal trailing points."""
    t0 = time.perf_counter()
    raw: dict[str, np.ndarray] = {}
    te_info: dict[str, float] = {"max_abs_w": 0.0, "mean_plat_gate": 0.0}
    max_w_all = 0.0
    for blk, bw in eval_blks.items():
        sd, info = model.score_block(bw)  # type: ignore[operator]
        raw[blk] = sd
        mw = float(info.get("max_abs_w", 0.0))
        if np.isfinite(mw):
            max_w_all = max(max_w_all, mw)
        else:
            max_w_all = float("inf")
        if blk == "te":
            te_info = info
    te_info["max_abs_w"] = max_w_all
    cal_pt, hold_pt, te_pt = _to_trailing_points(raw["cal"], raw["hold"], raw["te"], len_va, len_test)
    score_sec = time.perf_counter() - t0
    return cal_pt, hold_pt, te_pt, te_info, score_sec


def _eval_variant_stream(
    arm: str,
    cal_pt: np.ndarray,
    hold_pt: np.ndarray,
    te_pt: np.ndarray,
    meta: dict[str, Any],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    diag: dict[str, float],
) -> dict[str, Any]:
    """Evaluate calibrated metrics and early/duration-stratified ER for one variant."""
    all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
    nonfinite_rate = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) > 0 else 0.0
    if nonfinite_rate > 0.0:
        cal_s = np.nan_to_num(cal_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        hold_s = np.nan_to_num(hold_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        te_s = np.nan_to_num(te_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
    else:
        cal_s, hold_s, te_s = cal_pt, hold_pt, te_pt

    tau = max(float(_rate_threshold(cal_s, 0.005)), 1e-6)
    cu, hu, tu = cal_s / tau, hold_s / tau, te_s / tau
    th = float(_rate_threshold(cu, 0.005))

    hold_fpr = float(np.mean(hu > th)) if len(hu) else float("nan")
    pred = (tu > th).astype(np.int8)
    pauc = exact_pauc_er(tu, y_tl, segs_real, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(tu, y_tl, segs_real, th_op=th)

    tp = int(np.sum((pred > 0) & pos_real))
    fp = int(np.sum((pred > 0) & nom_real))
    fn = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)

    return {
        **meta,
        "arm": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er),
        "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        **strat,
        **diag,
        "nonfinite_rate": nonfinite_rate,
    }


def _paired_contrasts(df: pd.DataFrame, metrics: list[str]) -> list[dict[str, Any]]:
    """Compute stream-averaged paired Wilcoxon & dataset-clustered 95% CIs vs Full."""
    if df.empty:
        return []
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    for cand_arm, base_arm in CONTRAST_PAIRS:
        cand = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
        base = s_avg[s_avg["arm"] == base_arm].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        for col in metrics:
            a = cand.loc[common, col].to_numpy(dtype=np.float64)
            b = base.loc[common, col].to_numpy(dtype=np.float64)
            ds_col = cand.loc[common, "dataset"].to_numpy()
            valid = np.isfinite(a) & np.isfinite(b)
            a, b, ds_v = a[valid], b[valid], ds_col[valid]
            if len(a) < 2:
                continue
            diff = a - b
            pval = (
                1.0
                if np.all(np.abs(diff) < 1e-12)
                else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            )
            ds_means = pd.Series(diff).groupby(ds_v).mean().to_numpy(dtype=np.float64)
            p_c, ci_lo, ci_hi = _clustered_inference(ds_means)
            rows.append(
                {
                    "comparison": f"{cand_arm} vs {base_arm}",
                    "metric": col,
                    "n_streams": int(len(a)),
                    "n_datasets": int(len(ds_means)),
                    "cand_mean": float(np.mean(a)),
                    "base_mean": float(np.mean(b)),
                    "diff_mean": float(np.mean(diff)),
                    "p_wilcoxon": pval,
                    "p_clustered": p_c,
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                }
            )
    return rows


def _build_summary(real_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate stream-averaged summary tables and paired contrasts vs Full."""
    if real_df.empty:
        return {"overall_real": [], "per_dataset_real": [], "contrasts_vs_full": []}
    s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in SUMMARY_METRICS}}
    overall = s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records")
    per_ds = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records")
    return {
        "overall_real": overall,
        "per_dataset_real": per_ds,
        "contrasts_vs_full": _paired_contrasts(real_df, SUMMARY_METRICS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Component ablation for TwoPopNeuralBTSPModel.")
    parser.add_argument("--suite", choices=("dev19", "ghl14", "act11", "rem24"), default="act11")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (
        args.out_prefix if args.out_prefix else f"reports/nbtsp_comp_ablation_{args.suite}"
    )
    out_real = Path(f"{out_prefix}_real.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        real_df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(real_df, out_real)
        atomic_write_json(_build_summary(real_df), out_json)
        print(f"Merged {len(parts)} shards -> {len(real_df)} rows", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")

    real_rows: list[dict[str, Any]] = (
        pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    )
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_unified_streams(args.suite, args.streams)
    if args.limit is not None:
        streams = streams[: args.limit]
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in args.seeds for a in ABLATION_VARIANTS):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        sel_end = int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)

        full_pauc = 0.0
        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in ABLATION_VARIANTS):
                continue

            t_fit0 = time.perf_counter()
            models = fit_all_ablation_variants(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
            batch_fit_sec = time.perf_counter() - t_fit0

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            for arm in ABLATION_VARIANTS:
                if (s_key, sd, arm) in done_keys:
                    continue
                m = models[arm]
                cal_pt, hold_pt, te_pt, te_info, score_sec = _score_variant_points(
                    m, eval_blks, len_va, len_test
                )
                n_params = int(sum(p.numel() for p in m.parameters()))
                diag = {
                    **m.telemetry_,  # type: ignore[arg-type]
                    **te_info,
                    "fit_sec": batch_fit_sec / float(len(ABLATION_VARIANTS)),
                    "score_sec": score_sec,
                    "n_params": n_params,
                }
                row = _eval_variant_stream(
                    arm, cal_pt, hold_pt, te_pt, meta, y_tl, segs_real, pos_real, nom_real, diag
                )
                real_rows.append(row)
                done_keys.add((s_key, sd, arm))
                if arm == "Full":
                    full_pauc = float(row["exact_pauc_05"])
            del models

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        print(
            f"[CompAbl S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} "
            f"Full_pAUC05={full_pauc:.3f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
