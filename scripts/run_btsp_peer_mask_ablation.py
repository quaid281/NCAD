#!/usr/bin/env python3
"""Peer-only off-diagonal mask ablation on Pooled-35 for NeuralBTSP and CA-NeuralBTSP.

Evaluates self-visible mixing (``allow_self=True``, Phase-1 backbone retrained from scratch
from the identical seed initialization) across Pooled-35 (ACT11 + REM24 = 35 multivariate
streams, seeds {42, 123, 456}) under strict 5-block causality and independent X_cal p99.5
calibration, and computes paired Wilcoxon + dataset-clustered 95% CIs against the bitwise-
verified frozen ``allow_self=False`` baselines saved on disk. Does not change defaults.
"""

from __future__ import annotations

import argparse
import gc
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

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel

from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_neural_btsp_component_ablation import SUMMARY_METRICS, _eval_variant_stream, _score_variant_points
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SELF_ARMS: tuple[str, str] = ("NeuralBTSP_AllowSelf", "CA_AllowSelf")
PAIRS: tuple[tuple[str, str], ...] = (
    ("NeuralBTSP_AllowSelf", "NeuralBTSP_PeerOnly"),
    ("CA_AllowSelf", "CA_PeerOnly"),
)


def _load_saved_peer_only(streams: list[tuple[str, str]], seeds: tuple[int, ...]) -> pd.DataFrame:
    """Load bitwise-verified allow_self=False Pooled-35 baselines from Table IV CSVs."""
    s_set = {f"{ds}:{ch}" for ds, ch in streams}
    v1_df = pd.concat(
        [
            pd.read_csv(ROOT / "reports/nbtsp_comp_ablation_act11_real.csv"),
            pd.read_csv(ROOT / "reports/nbtsp_comp_ablation_rem24_real.csv"),
        ],
        ignore_index=True,
    )
    v1_df = v1_df[(v1_df["arm"] == "Full") & (v1_df["stream"].isin(s_set)) & (v1_df["seed"].isin(seeds))].copy()
    v1_df["arm"] = "NeuralBTSP_PeerOnly"

    ca_df = pd.read_csv(ROOT / "reports/tnnls_r2_ca_isolation.csv")
    ca_df = ca_df[(ca_df["arm"] == "CA_Full") & (ca_df["stream"].isin(s_set)) & (ca_df["seed"].isin(seeds))].copy()
    ca_df["arm"] = "CA_PeerOnly"
    return pd.concat([v1_df, ca_df], ignore_index=True)


def _paired_contrasts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Stream-averaged paired Wilcoxon & dataset-clustered 95% CIs (AllowSelf vs PeerOnly)."""
    if df.empty:
        return []
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    for cand_arm, base_arm in PAIRS:
        cand = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
        base = s_avg[s_avg["arm"] == base_arm].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        for col in SUMMARY_METRICS:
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
            p_w = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            ds_means = pd.Series(diff).groupby(ds_v).mean().to_numpy(dtype=np.float64)
            p_c, ci_lo, ci_hi = _clustered_inference(ds_means)
            rows.append({
                "comparison": f"{cand_arm} vs {base_arm}",
                "metric": col,
                "n_streams": int(len(a)),
                "n_datasets": int(len(ds_means)),
                "cand_mean": float(np.mean(a)),
                "base_mean": float(np.mean(b)),
                "diff_mean": float(np.mean(diff)),
                "p_wilcoxon": p_w,
                "p_clustered": p_c,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            })
    return rows


def _build_summary(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"overall_real": [], "per_dataset_real": [], "contrasts": []}
    s_r = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    cols = [m for m in (*SUMMARY_METRICS, "n_params", "fit_sec", "score_sec") if m in s_r.columns]
    agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in cols}}
    overall = s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records")
    per_ds = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records")
    return {"overall_real": overall, "per_dataset_real": per_ds, "contrasts": _paired_contrasts(df)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--out-prefix", type=str, default="reports/btsp_peer_mask_ablation_pooled35")
    args = ap.parse_args(argv)

    all_streams = list(ACT11_STREAMS) + list(REM24_STREAMS)
    if int(args.limit) > 0:
        all_streams = all_streams[: int(args.limit)]
    seeds = tuple(int(s) for s in args.seeds)
    out_prefix = ROOT / args.out_prefix
    out_csv = Path(f"{out_prefix}.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*.csv"))
        self_df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        peer_df = _load_saved_peer_only(all_streams, seeds)
        full_df = pd.concat([peer_df, self_df], ignore_index=True)
        atomic_write_csv(full_df, out_csv)
        summary = _build_summary(full_df)
        atomic_write_json(summary, out_json)
        print(f"[PEER MERGE] {len(parts)} shards -> {len(self_df)} self rows + {len(peer_df)} saved peer rows", flush=True)
        for r in summary["overall_real"]:
            print(
                f"  {r['arm']:22s} params={r['n_params']:5.0f} pA5={r['exact_pauc_05']:.3f} pA1={r['exact_pauc_01']:.3f} "
                f"E64={r['early64_pauc_05']:.3f} ER={r['event_recall']:.3f} F1={r['f1']:.3f} "
                f"tFPR={r['test_fpr']*100:.2f}% hFPR={r['hold_fpr']*100:.2f}% maxW={r['max_abs_w']:.2f} "
                f"p1_mse={r['p1_val_mse']:.4f}",
                flush=True,
            )
        return

    shard_csv = Path(f"{out_prefix}_shard{args.shard_idx}.csv") if args.num_shards > 1 else out_csv
    streams = [s for i, s in enumerate(all_streams) if i % args.num_shards == args.shard_idx] if args.num_shards > 1 else all_streams
    rows: list[dict[str, Any]] = (
        pd.read_csv(shard_csv).to_dict("records") if (not args.no_resume and shard_csv.exists()) else []
    )
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, arm) not in done for sd in seeds for arm in SELF_ARMS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)
        del train, test

        for sd in seeds:
            if not any((s_key, sd, arm) not in done for arm in SELF_ARMS):
                continue
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": int(sd)}
            t_f1 = time.perf_counter()
            torch.manual_seed(sd)
            np.random.seed(sd)
            v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, allow_self=True)
            v1.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, p1_epochs=30, p2_epochs=45, seed=sd)
            fit_v1 = float(time.perf_counter() - t_f1)

            if (s_key, sd, "NeuralBTSP_AllowSelf") not in done:
                cal_pt, hold_pt, te_pt, te_info, sc_sec = _score_variant_points(v1, eval_blks, len_va, len_test)
                diag = {
                    **v1.telemetry_, **te_info, "fit_sec": fit_v1, "score_sec": sc_sec,
                    "n_params": int(sum(p.numel() for p in v1.parameters())),
                }
                rows.append(_eval_variant_stream(
                    "NeuralBTSP_AllowSelf", cal_pt, hold_pt, te_pt, meta, y_tl, segs_real, pos_real, nom_real, diag
                ))
                done.add((s_key, sd, "NeuralBTSP_AllowSelf"))

            if (s_key, sd, "CA_AllowSelf") not in done:
                t_fca = time.perf_counter()
                torch.manual_seed(sd)
                np.random.seed(sd)
                ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch, allow_self=True)
                ca.fit_two_phase(
                    tr_w, sel_w_blk, q_w_blk, device, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=v1
                )
                fit_ca = float(time.perf_counter() - t_fca)
                cal_pt, hold_pt, te_pt, te_info, sc_sec = _score_variant_points(ca, eval_blks, len_va, len_test)
                diag = {
                    **ca.telemetry_, **te_info, "fit_sec": fit_ca, "score_sec": sc_sec,
                    "n_params": int(ca.param_count()),
                }
                rows.append(_eval_variant_stream(
                    "CA_AllowSelf", cal_pt, hold_pt, te_pt, meta, y_tl, segs_real, pos_real, nom_real, diag
                ))
                done.add((s_key, sd, "CA_AllowSelf"))
                del ca
            del v1

        del sp, tr_w, post_w, va_w, te_w, eval_blks, y, y_tl
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), shard_csv)
        print(f"[PEER S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key:26s} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        peer_df = _load_saved_peer_only(all_streams, seeds)
        full_df = pd.concat([peer_df, pd.DataFrame(rows)], ignore_index=True)
        atomic_write_csv(full_df, out_csv)
        atomic_write_json(_build_summary(full_df), out_json)


if __name__ == "__main__":
    main()
