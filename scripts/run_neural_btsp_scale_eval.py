#!/usr/bin/env python3
"""Full-scale evaluation of standalone TwoPopNeuralBTSPModel on Archive-118 & Prospective-131.

Evaluates two standalone arms per (stream, seed) under strict 5-block causality,
trailing point mapping, and independent X_cal p99.5 calibration:
  1. NeuralBTSP_NoPlast_Standalone : TwoPopNeuralBTSPModel (enable_plasticity=False)
  2. NeuralBTSP_Standalone         : TwoPopNeuralBTSPModel (enable_plasticity=True)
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

# Import src.models before src.scoring-importing modules to avoid circular import in src.scoring.
from src.models import TwoPopNeuralBTSPModel
from scripts.run_btsp_asymet_validation import _load_suite_streams
from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

ARMS = ("NeuralBTSP_NoPlast_Standalone", "NeuralBTSP_Standalone")
SUMMARY_METRICS = (
    "exact_pauc_05",
    "exact_pauc_01",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
    "mean_delay",
    "early64_er_op",
    "early64_pauc_05",
    "early64_pauc_01",
    "early128_er_op",
    "early128_pauc_05",
    "early128_pauc_01",
    "dur_short_er_op",
    "dur_short_pauc_05",
    "dur_med_er_op",
    "dur_med_pauc_05",
    "dur_long_er_op",
    "dur_long_pauc_05",
    "learned_eta",
    "learned_theta",
    "w_skill_r2",
    "max_abs_w",
    "mean_plat_gate",
    "fit_sec",
    "score_sec",
    "n_params",
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _score_standalone_points(
    model: TwoPopNeuralBTSPModel,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    enable_plasticity: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Score `(cal, hold, te)` via somatic ``d_eff`` and map to trailing points."""
    d_raw: dict[str, np.ndarray] = {}
    te_info: dict[str, float] = {"max_abs_w": 0.0, "mean_plat_gate": 0.0}
    for blk, bw in eval_blks.items():
        sd, info = model.score_block(bw, enable_plasticity=enable_plasticity)
        d_raw[blk] = sd
        if blk == "te":
            te_info = info
    cal_pt, hold_pt, te_pt = _to_trailing_points(d_raw["cal"], d_raw["hold"], d_raw["te"], len_va, len_test)
    return cal_pt, hold_pt, te_pt, te_info


def _eval_arm_row(
    arm: str,
    cal_u: np.ndarray,
    hold_u: np.ndarray,
    te_u: np.ndarray,
    meta: dict[str, Any],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    diag: dict[str, float | int],
) -> dict[str, Any]:
    """Compute point, event, exact-pAUC, and early/duration-stratified metrics."""
    th = float(_rate_threshold(cal_u, 0.005))
    hold_fpr = float(np.mean(hold_u > th)) if len(hold_u) else float("nan")
    pred = (te_u > th).astype(np.int8)
    pauc = exact_pauc_er(te_u, y_tl, segs_real, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_u, y_tl, segs_real, th)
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
    }


def _paired_contrasts(df: pd.DataFrame, metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    cand = s_avg[s_avg["arm"] == "NeuralBTSP_Standalone"].set_index("stream")
    base = s_avg[s_avg["arm"] == "NeuralBTSP_NoPlast_Standalone"].set_index("stream")
    common = base.index.intersection(cand.index)
    if len(common) < 2:
        return []
    rows: list[dict[str, Any]] = []
    for col in metrics:
        if col not in cand.columns or col not in base.columns:
            continue
        a = cand.loc[common, col].to_numpy(dtype=np.float64)
        b = base.loc[common, col].to_numpy(dtype=np.float64)
        ds_col = cand.loc[common, "dataset"].to_numpy()
        valid = np.isfinite(a) & np.isfinite(b)
        a, b, ds_v = a[valid], b[valid], ds_col[valid]
        if len(a) < 2:
            continue
        diff = a - b
        pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
        ds_means = pd.Series(diff).groupby(ds_v).mean().to_numpy(dtype=np.float64)
        p_c, ci_lo, ci_hi = _clustered_inference(ds_means)
        rows.append(
            {
                "comparison": "NeuralBTSP_Standalone vs NeuralBTSP_NoPlast_Standalone",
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
    if real_df.empty:
        return {"overall_real": [], "per_dataset_real": [], "contrasts_real": []}
    s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    avail = [m for m in SUMMARY_METRICS if m in s_r.columns]
    agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in avail}}
    return {
        "overall_real": s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records"),
        "per_dataset_real": s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records"),
        "contrasts_real": _paired_contrasts(real_df, SUMMARY_METRICS),
    }


def _resolve_suite(suite: str) -> list[tuple[str, str]]:
    if suite == "archive118":
        return _load_suite_streams("archive118")
    if suite == "prospective131":
        return discover_prospective_streams(("cicids", "MITDB", "SVDB"))
    raise ValueError(f"Unsupported suite: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale evaluation of standalone TwoPopNeuralBTSPModel.")
    parser.add_argument("--suite", choices=("archive118", "prospective131"), default="archive118")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_prefix = ROOT / (args.out_prefix if args.out_prefix else f"reports/nbtsp_scale_{args.suite}")
    out_real = Path(f"{out_prefix}_real.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        if not parts:
            raise FileNotFoundError(f"No shard CSVs matching {out_prefix.name}_shard*_real.csv in {out_prefix.parent}")
        merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(merged, out_real)
        atomic_write_json(_build_summary(merged), out_json)
        print(f"Merged {len(parts)} shards -> {len(merged)} rows in {out_real}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_suite(args.suite)
    if args.limit is not None:
        streams = streams[: max(0, int(args.limit))]
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, arm) not in done_keys for sd in args.seeds for arm in ARMS):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        sel_end = int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        cal_w_blk, hold_w_blk = va_w[:n_cal_w], va_w[n_cal_w:]

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)
        eval_blks = {"cal": cal_w_blk, "hold": hold_w_blk, "te": te_w}

        last_tel: dict[str, float] = {}
        last_fit_sec = 0.0
        for sd in args.seeds:
            if not any((s_key, sd, arm) not in done_keys for arm in ARMS):
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            nbtsp = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            n_params = int(sum(p.numel() for p in nbtsp.parameters()))

            _sync_cuda(device)
            t_fit0 = time.perf_counter()
            tel = nbtsp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
            _sync_cuda(device)
            fit_sec = time.perf_counter() - t_fit0
            last_tel, last_fit_sec = tel, fit_sec

            meta = {"stream": s_key, "dataset": ds, "channel": ch, "k_channels": k_ch, "seed": sd}
            for arm, enable_pl in (("NeuralBTSP_NoPlast_Standalone", False), ("NeuralBTSP_Standalone", True)):
                if (s_key, sd, arm) in done_keys:
                    continue
                _sync_cuda(device)
                t_sc0 = time.perf_counter()
                cb, hb, tb, info = _score_standalone_points(nbtsp, eval_blks, len_va, len_test, enable_pl)
                _sync_cuda(device)
                score_sec = time.perf_counter() - t_sc0

                tau = max(float(_rate_threshold(cb, 0.005)), 1e-6)
                diag: dict[str, float | int] = {
                    "learned_eta": float(tel["learned_eta"]) if enable_pl else 0.0,
                    "learned_theta": float(tel["learned_theta"]),
                    "w_skill_r2": float(tel["w_skill_r2"]),
                    "max_abs_w": float(info["max_abs_w"]),
                    "mean_plat_gate": float(info["mean_plat_gate"]),
                    "fit_sec": float(fit_sec),
                    "score_sec": float(score_sec),
                    "n_params": n_params,
                }
                row = _eval_arm_row(
                    arm, cb / tau, hb / tau, tb / tau, meta, y_tl, segs_real, pos_real, nom_real, diag
                )
                real_rows.append(row)
                done_keys.add((s_key, sd, arm))

            del nbtsp

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        print(
            f"[NBTSP-SCALE {args.suite} S{args.shard_idx} {idx:3d}/{len(streams)}] {s_key} "
            f"eta={last_tel.get('learned_eta', 0.0):.3f} R2={last_tel.get('w_skill_r2', 0.0):.2f} "
            f"fit={last_fit_sec:.2f}s ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
