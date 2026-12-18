#!/usr/bin/env python3
"""Benchmark TwoPopNeuralBTSPModel against LJEPA_Base & non-plastic ablation.

Evaluates four arms on one frozen LJEPA_Base and one TwoPopNeuralBTSPModel per
(stream, seed) under strict 5-block causality and independent X_cal p99.5 calibration:
  1. LJEPA_Base            : Protected Tier-1 baseline (RelTrans).
  2. NeuralBTSP_NoPlast    : Tier-1 + TwoPopNeuralBTSPModel (enable_plasticity=False).
  3. NeuralBTSP            : Tier-1 + full TwoPopNeuralBTSPModel (enable_plasticity=True).
  4. NeuralBTSP_Standalone : TwoPopNeuralBTSPModel (enable_plasticity=True) alone.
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
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json, compute_rankme
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from src.config import CSMConfig
from src.models import TwoPopNeuralBTSPModel
from src.models.btsp_laminar_jepa import build_btsp_laminar_model
from src.scoring import TwoTierRelTransPanel
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import stabilize_whitened_subblocks

ARMS = ("LJEPA_Base", "NeuralBTSP_NoPlast", "NeuralBTSP", "NeuralBTSP_Standalone")
CONTRAST_PAIRS = (
    ("NeuralBTSP", "LJEPA_Base"),
    ("NeuralBTSP_NoPlast", "LJEPA_Base"),
    ("NeuralBTSP", "NeuralBTSP_NoPlast"),
    ("NeuralBTSP_Standalone", "LJEPA_Base"),
)


def _btsp_somatic_points(
    model: TwoPopNeuralBTSPModel,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    enable_plasticity: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Score `(cal, hold, te)` blocks via somatic ``d_eff`` and map to trailing points."""
    d_raw = {}
    te_info: dict[str, float] = {"max_abs_w": 0.0, "mean_plat_gate": 0.0}
    for blk, bw in eval_blks.items():
        sd, info = model.score_block(bw, enable_plasticity=enable_plasticity)
        d_raw[blk] = sd
        if blk == "te":
            te_info = info

    cd_pt, hd_pt, td_pt = _to_trailing_points(d_raw["cal"], d_raw["hold"], d_raw["te"], len_va, len_test)
    return cd_pt, hd_pt, td_pt, te_info


def _eval_unified_stream(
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
    metrics = [
        "exact_pauc_05", "exact_pauc_01", "event_recall", "f1",
        "test_fpr", "hold_fpr", "mean_delay", "learned_eta", "learned_theta",
        "w_skill_r2", "max_abs_w", "mean_plat_gate",
    ]
    overall_real, per_ds_real, ghl_sub = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in metrics}}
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
        "contrasts_real": _paired_contrasts(real_df, metrics),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TwoPopNeuralBTSPModel.")
    parser.add_argument("--suite", choices=("dev19", "ghl14", "act11", "rem24"), default="dev19")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out_prefix if args.out_prefix else f"reports/neural_btsp_{args.suite}")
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

        last_tel: dict[str, float] = {}
        last_inf_pl: dict[str, float] = {}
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
            tau_t1 = max(float(_rate_threshold(cal1_pt, 0.005)), 1e-6)

            nbtsp = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            tel = nbtsp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
            cb_n, hb_n, tb_n, inf_nopl = _btsp_somatic_points(nbtsp, eval_blks, len_va, len_test, enable_plasticity=False)
            cb_p, hb_p, tb_p, inf_pl = _btsp_somatic_points(nbtsp, eval_blks, len_va, len_test, enable_plasticity=True)
            del nbtsp

            last_tel, last_inf_pl = tel, inf_pl
            w_sk = float(tel["w_skill_r2"])
            tau_bn = max(float(_rate_threshold(cb_n, 0.005)), 1e-6)
            tau_bp = max(float(_rate_threshold(cb_p, 0.005)), 1e-6)

            c1n, h1n, t1n = cal1_pt / tau_t1, hold1_pt / tau_t1, te1_pt / tau_t1
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            arm_data = [
                ("LJEPA_Base", c1n, h1n, t1n, {"learned_eta": 0.0, "learned_theta": tel["learned_theta"], "w_skill_r2": 0.0, "max_abs_w": 0.0, "mean_plat_gate": 0.0}),
                ("NeuralBTSP_NoPlast", np.maximum(c1n, w_sk * (cb_n / tau_bn)), np.maximum(h1n, w_sk * (hb_n / tau_bn)), np.maximum(t1n, w_sk * (tb_n / tau_bn)), {"learned_eta": 0.0, "learned_theta": tel["learned_theta"], "w_skill_r2": w_sk, **inf_nopl}),
                ("NeuralBTSP", np.maximum(c1n, w_sk * (cb_p / tau_bp)), np.maximum(h1n, w_sk * (hb_p / tau_bp)), np.maximum(t1n, w_sk * (tb_p / tau_bp)), {"learned_eta": tel["learned_eta"], "learned_theta": tel["learned_theta"], "w_skill_r2": w_sk, **inf_pl}),
                ("NeuralBTSP_Standalone", cb_p / tau_bp, hb_p / tau_bp, tb_p / tau_bp, {"learned_eta": tel["learned_eta"], "learned_theta": tel["learned_theta"], "w_skill_r2": w_sk, **inf_pl}),
            ]
            for arm, cu, hu, tu, diag in arm_data:
                if (s_key, sd, arm) in done_keys:
                    continue
                row, kurt = _eval_unified_stream(arm, cu, hu, tu, meta, y_tl, segs_real, pos_real, nom_real, diag)
                real_rows.append(row)
                repr_rows.append({**meta, "arm": arm, "rankme_ctx": rankme_ctx, "cal_kurtosis": kurt, **diag})
                done_keys.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(
            f"[NBTSP S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} eta={last_tel.get('learned_eta', 0.0):.3f} "
            f"R2={last_tel.get('w_skill_r2', 0.0):.2f} |W|={last_inf_pl.get('max_abs_w', 0.0):.2f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
