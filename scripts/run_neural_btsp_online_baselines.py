#!/usr/bin/env python3
"""Benchmark TwoPopNeuralBTSPModel against matched online-adaptive & FWP baselines.

Evaluates five standalone arms under strict 5-block causality and independent
X_cal p99.5 calibration:
  1. NeuralBTSP_Standalone : Full TwoPopNeuralBTSPModel (enable_plasticity=True).
  2. OnlineLOO_NLMS        : Classical LOO cross-channel Normalized LMS.
  3. OnlineLOO_RLS         : Classical LOO Sherman-Morrison RLS.
  4. OnlinePAST_PCA        : Yang (1995) PAST adaptive PCA subspace tracker.
  5. NeuralDeltaFWP        : Matched-capacity Neural DeltaNet sharing frozen Phase-1 CA3.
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
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    OnlineLOO_RLS,
    OnlinePAST_PCA,
)
from src.scoring.evt_calibrator import compute_excess_kurtosis

ARMS = (
    "NeuralBTSP_Standalone",
    "OnlineLOO_NLMS",
    "OnlineLOO_RLS",
    "OnlinePAST_PCA",
    "NeuralDeltaFWP",
)
CONTRAST_PAIRS = (
    ("NeuralBTSP_Standalone", "OnlineLOO_NLMS"),
    ("NeuralBTSP_Standalone", "OnlineLOO_RLS"),
    ("NeuralBTSP_Standalone", "OnlinePAST_PCA"),
    ("NeuralBTSP_Standalone", "NeuralDeltaFWP"),
)
SUMMARY_METRICS = [
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1",
    "test_fpr", "hold_fpr", "mean_delay",
    "early64_pauc_05", "early128_pauc_05",
    "dur_short_pauc_05", "dur_med_pauc_05", "dur_long_pauc_05",
    "max_abs_w",
]


def _score_trailing_points(
    model: Any,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    extra_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    kw = extra_kwargs or {}
    d_raw: dict[str, np.ndarray] = {}
    te_info: dict[str, float] = {}
    for blk, bw in eval_blks.items():
        sd, info = model.score_block(bw, **kw)
        d_raw[blk] = sd
        if blk == "te":
            te_info = info
    cd_pt, hd_pt, td_pt = _to_trailing_points(d_raw["cal"], d_raw["hold"], d_raw["te"], len_va, len_test)
    return cd_pt, hd_pt, td_pt, te_info


def _eval_arm_points(
    arm: str,
    cal_u: np.ndarray,
    hold_u: np.ndarray,
    te_u: np.ndarray,
    meta: dict[str, Any],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    diag: dict[str, float],
) -> tuple[dict[str, Any], float]:
    th = float(_rate_threshold(cal_u, 0.005))
    hold_fpr = float(np.mean(hold_u > th)) if len(hold_u) else float("nan")
    kurt = float(compute_excess_kurtosis(cal_u)) if len(cal_u) > 10 else 0.0
    pred = (te_u > th).astype(np.int8)
    pauc = exact_pauc_er(te_u, y_tl, segs_real, max_fprs=(0.05, 0.01))
    es = early_and_stratified_er(te_u, y_tl, segs_real, th_op=th, early_windows=(64, 128))
    tp = int(np.sum((pred > 0) & pos_real))
    fp = int(np.sum((pred > 0) & nom_real))
    fn = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)
    row = {
        **meta,
        "arm": arm,
        "head": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er),
        "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        **es,
        **diag,
    }
    return row, kurt


def _paired_contrasts(df: pd.DataFrame, metrics: list[str]) -> list[dict[str, Any]]:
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


def _build_summary(real_df: pd.DataFrame, repr_df: pd.DataFrame) -> dict[str, Any]:
    overall_real, per_ds_real, ghl_sub = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        present_m = [m for m in SUMMARY_METRICS if m in s_r.columns]
        agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in present_m}}
        overall_real = s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records")
        per_ds_real = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records")
        ghl = s_r[s_r["dataset"] == "GHL"].copy()
        if not ghl.empty:
            ghl["ghl_fault_type"] = np.where(ghl["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault")
            ghl_sub = ghl.groupby(["ghl_fault_type", "arm"], as_index=False).agg(**agg).to_dict("records")
    overall_repr = (
        repr_df.groupby(["arm", "dataset", "stream"], as_index=False)
        .mean(numeric_only=True)
        .groupby("arm", as_index=False)
        .mean(numeric_only=True)
        .to_dict("records")
        if not repr_df.empty
        else []
    )
    return {
        "overall_real": overall_real,
        "overall_repr": overall_repr,
        "per_dataset_real": per_ds_real,
        "ghl_subgroups": ghl_sub,
        "contrasts_real": _paired_contrasts(real_df, SUMMARY_METRICS),
    }


def _run_classical_baselines_for_stream(
    k_ch: int,
    tr_w: np.ndarray,
    sel_w_blk: np.ndarray,
    q_w_blk: np.ndarray,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = {}
    for arm, cls in (
        ("OnlineLOO_NLMS", OnlineLOO_NLMS),
        ("OnlineLOO_RLS", OnlineLOO_RLS),
        ("OnlinePAST_PCA", OnlinePAST_PCA),
    ):
        mdl = cls(input_dim=k_ch)
        tel = mdl.fit(tr_w, sel_w_blk, q_w_blk)
        cp, hp, tp, inf = _score_trailing_points(mdl, eval_blks, len_va, len_test)
        out[arm] = (cp, hp, tp, {**tel, **inf})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TwoPopNeuralBTSPModel vs online-adaptive baselines.")
    parser.add_argument("--suite", choices=("dev19", "ghl14", "act11", "rem24"), default="act11")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out_prefix if args.out_prefix else f"reports/nbtsp_online_baselines_{args.suite}")
    out_real = Path(f"{out_prefix}_real.csv")
    out_repr = Path(f"{out_prefix}_repr.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        real_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        repr_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_repr.csv"))
        real_df = pd.concat([pd.read_csv(p) for p in real_parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        repr_df = pd.concat([pd.read_csv(p) for p in repr_parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(real_df, out_real)
        atomic_write_csv(repr_df, out_repr)
        atomic_write_json(_build_summary(real_df, repr_df), out_json)
        print(f"Merged {len(real_parts)} shards -> real={len(real_df)}, repr={len(repr_df)}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")
        out_repr = Path(f"{out_prefix}_shard{args.shard_idx}_repr.csv")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    repr_rows: list[dict[str, Any]] = pd.read_csv(out_repr).to_dict("records") if out_repr.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_unified_streams(args.suite, args.streams)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in args.seeds for a in ARMS):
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

        need_cls = any(
            (s_key, sd, a) not in done_keys
            for sd in args.seeds
            for a in ("OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA")
        )
        cls_cache = (
            _run_classical_baselines_for_stream(k_ch, tr_w, sel_w_blk, q_w_blk, eval_blks, len_va, len_test)
            if need_cls
            else {}
        )

        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in ARMS):
                continue

            arm_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []
            for arm, res in cls_cache.items():
                arm_data.append((arm, res[0], res[1], res[2], res[3]))

            need_neural = any((s_key, sd, a) not in done_keys for a in ("NeuralBTSP_Standalone", "NeuralDeltaFWP"))
            if need_neural:
                nbtsp = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
                tel_b = nbtsp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
                cp_b, hp_b, tp_b, inf_b = _score_trailing_points(
                    nbtsp, eval_blks, len_va, len_test, {"enable_plasticity": True}
                )
                arm_data.append(("NeuralBTSP_Standalone", cp_b, hp_b, tp_b, {**tel_b, **inf_b}))

                fwp = NeuralDeltaFWP(input_dim=k_ch).to(device)
                tel_f = fwp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd, phase1_source=nbtsp)
                cp_f, hp_f, tp_f, inf_f = _score_trailing_points(fwp, eval_blks, len_va, len_test)
                arm_data.append(("NeuralDeltaFWP", cp_f, hp_f, tp_f, {**tel_f, **inf_f}))
                del nbtsp, fwp

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            for arm, cu, hu, tu, diag in arm_data:
                if (s_key, sd, arm) in done_keys:
                    continue
                row, kurt = _eval_arm_points(arm, cu, hu, tu, meta, y_tl, segs_real, pos_real, nom_real, diag)
                real_rows.append(row)
                repr_rows.append({**meta, "arm": arm, "cal_kurtosis": kurt, **diag})
                done_keys.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(f"[OnlineBaselines S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
