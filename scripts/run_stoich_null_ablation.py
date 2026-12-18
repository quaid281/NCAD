#!/usr/bin/env python3
"""Benchmark Proposal 2 (BTSP_Stoichiometric_NullSpace) vs. Proposal 1 and LJEPA_Base.

Evaluates four arms on one frozen LJEPA_Base per (stream, seed) under strict
5-block causality and independent per-tier X_cal p99.5 calibration:
  1. LJEPA_Base             : Protected Tier-1 baseline (RelTrans).
  2. TwoTier_SignedIF       : Proposal 1 full-space Signed Conformal LIF.
  3. TwoTier_Stoich_Pure    : Proposal 2 pure (no rank-1 fallback).
  4. TwoTier_Stoich_Adaptive: Proposal 2 with rank-1 fallback (max_top1_var=0.80).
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

from scripts.run_btsp_crosswin_ablation import _clustered_inference, _extract_z_ctx
from scripts.run_laminar_paired_benchmarks import C, S, W, _fast_val_checkpoint_train, load_stream
from scripts.run_signed_if_ablation import _score_two_tier_points
from scripts.run_two_tier_ablation import _resolve_streams, _to_trailing_points
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json, compute_rankme
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.config import CSMConfig
from src.models.btsp_laminar_jepa import build_btsp_laminar_model
from src.scoring import BTSPSignedIFMemory, BTSPStoichNullIFMemory, TwoTierRelTransPanel
from src.scoring.laminar_panel import stabilize_whitened_subblocks

ARMS = ("LJEPA_Base", "TwoTier_SignedIF", "TwoTier_Stoich_Pure", "TwoTier_Stoich_Adaptive")
CONTRAST_PAIRS = (
    ("TwoTier_SignedIF", "LJEPA_Base"),
    ("TwoTier_Stoich_Pure", "LJEPA_Base"),
    ("TwoTier_Stoich_Adaptive", "LJEPA_Base"),
    ("TwoTier_Stoich_Pure", "TwoTier_SignedIF"),
    ("TwoTier_Stoich_Adaptive", "TwoTier_SignedIF"),
    ("TwoTier_Stoich_Adaptive", "TwoTier_Stoich_Pure"),
)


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


def _build_summary(real_df: pd.DataFrame, repr_df: pd.DataFrame) -> dict[str, Any]:
    metrics = [
        "exact_pauc_05", "exact_pauc_01", "event_recall", "f1",
        "test_fpr", "hold_fpr", "mean_delay", "tier1_er", "tier1_fpr",
        "tier2_er", "tier2_fpr", "union_er", "union_fpr",
    ]
    overall_real, per_ds_real, ghl_subgroups = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        agg_spec = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in metrics}}
        overall_real = s_r.groupby(["arm"], as_index=False).agg(**agg_spec).to_dict("records")
        per_ds_real = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg_spec).to_dict("records")
        ghl_rows = s_r[s_r["dataset"] == "GHL"].copy()
        if not ghl_rows.empty:
            ghl_rows["ghl_fault_type"] = np.where(
                ghl_rows["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault"
            )
            ghl_subgroups = (
                ghl_rows.groupby(["ghl_fault_type", "arm"], as_index=False).agg(**agg_spec).to_dict("records")
            )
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
        "ghl_subgroups": ghl_subgroups,
        "contrasts_real": _paired_contrasts(real_df, metrics),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Proposal 2 Stoichiometric Null-Space.")
    parser.add_argument("--suite", choices=("ghl14", "dev19", "act11"), default="ghl14")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out if args.out else f"reports/stoich_null_{args.suite}")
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
    streams = _resolve_streams(args.suite, args.streams)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in args.seeds for a in ARMS):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, post_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["va_w"], sp["te_w"]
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

        m_p1 = BTSPSignedIFMemory(context_len=C, vel_lag=64, gamma=0.999, kappa=0.05, max_macro_drift=0.15).fit(
            tr_w, sel_w_blk, q_w_blk, tr_step=16
        )
        m_pure = BTSPStoichNullIFMemory(context_len=C, max_top1_var=None, max_macro_drift=0.15).fit(
            tr_w, sel_w_blk, q_w_blk, tr_step=16
        )
        m_adapt = BTSPStoichNullIFMemory(context_len=C, max_top1_var=0.80, max_macro_drift=0.15).fit(
            tr_w, sel_w_blk, q_w_blk, tr_step=16
        )

        s_p1 = {blk: m_p1.transform_block(bw, step=1)[1] for blk, bw in eval_blks.items()}
        s_pure = {blk: m_pure.transform_block(bw, step=1)[1] for blk, bw in eval_blks.items()}
        s_adapt = {blk: m_adapt.transform_block(bw, step=1)[1] for blk, bw in eval_blks.items()}

        armed_p1 = bool(m_p1.eligible_ and m_p1.w_if_ >= 0.05)
        armed_pure = bool(m_pure.eligible_ and m_pure.w_if_ >= 0.05)
        armed_adapt = bool(m_adapt.eligible_ and m_adapt.w_if_ >= 0.05)

        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in ARMS):
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
            base_model = build_btsp_laminar_model(k_ch, "LJEPA_Base", device=device)
            _fast_val_checkpoint_train(base_model, tr_w, val_mon_w, cfg, device, epochs=args.epochs, patience=4)
            base_model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=1024)

            z_cal = _extract_z_ctx(base_model, cal_w_blk)
            z_hold = _extract_z_ctx(base_model, hold_w_blk)
            rankme_ctx = float(compute_rankme(np.concatenate([z_cal, z_hold], axis=0)))

            sel_r, sel_w = base_model.extract_raw_and_whitened_residuals(sel_w_blk, context_len=C, batch_size=2048)
            q_r, q_w = base_model.extract_raw_and_whitened_residuals(q_w_blk, context_len=C, batch_size=2048)
            va_r, va_w_raw = base_model.extract_raw_and_whitened_residuals(va_w, context_len=C, batch_size=2048)
            te_r, te_w_raw = base_model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048)
            del base_model

            va_ew, te_ew = stabilize_whitened_subblocks(va_w_raw, te_w_raw, va_r, te_r, n_cal_w, q_w, q_r)
            sel_ew, _ = stabilize_whitened_subblocks(sel_w, va_w_raw[:2], sel_r, va_r[:2], n_cal_w, q_w, q_r)
            q_ew, _ = stabilize_whitened_subblocks(q_w, va_w_raw[:2], q_r, va_r[:2], n_cal_w, q_w, q_r)

            t1_panel = TwoTierRelTransPanel(slow_mode="static").fit(sel_ew, q_ew, None, None, tier2_armed=False)
            s1_cal = t1_panel.fast_panel_.score_windows(va_ew[:n_cal_w])  # type: ignore[union-attr]
            s1_hold = t1_panel.fast_panel_.score_windows(va_ew[n_cal_w:])  # type: ignore[union-attr]
            s1_te = t1_panel.fast_panel_.score_windows(te_ew)  # type: ignore[union-attr]
            cal1_pt, hold1_pt, te1_pt = _to_trailing_points(s1_cal, s1_hold, s1_te, len_va, len_test)

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            specs = [
                ("LJEPA_Base", None, 0, False, 0.0, 0),
                ("TwoTier_SignedIF", s_p1 if armed_p1 else None, int(armed_p1), False, m_p1.w_if_, int(np.sum(m_p1.act_mask_)) if m_p1.act_mask_ is not None else 0),
                ("TwoTier_Stoich_Pure", s_pure if armed_pure else None, int(armed_pure), m_pure.used_null_space_, m_pure.w_if_, m_pure.n_null_modes_),
                ("TwoTier_Stoich_Adaptive", s_adapt if armed_adapt else None, int(armed_adapt), m_adapt.used_null_space_, m_adapt.w_if_, m_adapt.n_null_modes_),
            ]
            for arm, t2_win, t2_flag, used_ns, w_val, n_modes in specs:
                if (s_key, sd, arm) in done_keys:
                    continue
                row, kurt = _score_two_tier_points(
                    arm, t1_panel, cal1_pt, hold1_pt, te1_pt, t2_win,
                    meta, len_va, len_test, y_tl, segs_real, pos_real, nom_real,
                )
                real_rows.append(row)
                repr_rows.append(
                    {
                        **meta,
                        "arm": arm,
                        "rankme_ctx": rankme_ctx,
                        "cal_kurtosis": kurt,
                        "macro_drift": float(m_adapt.macro_drift_),
                        "top1_var": float(m_adapt.top1_var_),
                        "erank": float(m_adapt.erank_),
                        "used_null_space": int(used_ns),
                        "n_null_modes": int(n_modes),
                        "w_if": float(w_val),
                        "tier2_armed": t2_flag,
                    }
                )
                done_keys.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(
            f"[STOICH S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} armed={armed_adapt} "
            f"ns={m_adapt.used_null_space_} top1={m_adapt.top1_var_:.2f} modes={m_adapt.n_null_modes_} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
