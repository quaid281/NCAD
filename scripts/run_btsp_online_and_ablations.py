#!/usr/bin/env python3
"""Evaluate NeuralBTSP component ablations and matched online-adaptive baselines.

Evaluates 10 arms per (stream, seed) under strict 5-block causality and
independent X_cal p99.5 calibration without altering frozen default
TwoPopNeuralBTSPModel behavior:
  - NeuralBTSP_Full    : Exact frozen standalone TwoPopNeuralBTSPModel.
  - Abl_NoPlast        : Same checkpoint with online plasticity disabled.
  - Abl_SinglePop      : Plastic-only CA1 population (no stabilized mix).
  - Abl_UngatedPlat    : Constant plateau gate (g_plat = 1.0).
  - Abl_UnboundedHebb  : Linear delta weights without Milstein-Magee bounds.
  - Abl_WithVdScore    : Somatic d_eff + whitened apical voltage V_d readout.
  - Abl_FixedBiophys   : Fixed biophysical constants (skip Phase-2 meta-BPTT).
  - Online_LOO_NLMS    : Zero-self-leakage LOO normalized LMS over asinh(x).
  - Online_LOO_RLS     : Zero-self-leakage LOO stabilized forgetting RLS.
  - Adaptive_EWMA_PCA  : Minor-subspace PCA vector with causal EWMA tracking.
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
from scripts.run_neural_btsp_ablation import _btsp_somatic_points, _eval_unified_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.models import TwoPopNeuralBTSPModel
from src.scoring import (
    AdaptiveEWMAPCABaseline,
    OnlineLOONLMSBaseline,
    OnlineLOORLSBaseline,
)

ARMS = (
    "NeuralBTSP_Full",
    "Abl_NoPlast",
    "Abl_SinglePop",
    "Abl_UngatedPlat",
    "Abl_UnboundedHebb",
    "Abl_WithVdScore",
    "Abl_FixedBiophys",
    "Online_LOO_NLMS",
    "Online_LOO_RLS",
    "Adaptive_EWMA_PCA",
)


def _paired_contrasts(df: pd.DataFrame, metrics: list[str]) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    if "NeuralBTSP_Full" not in set(s_avg["arm"]):
        return []
    base = s_avg[s_avg["arm"] == "NeuralBTSP_Full"].set_index("stream")
    rows: list[dict[str, Any]] = []
    for cand_arm in ARMS:
        if cand_arm == "NeuralBTSP_Full":
            continue
        cand = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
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
                    "comparison": f"{cand_arm} vs NeuralBTSP_Full",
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
    return {
        "overall_real": overall_real,
        "per_dataset_real": per_ds_real,
        "ghl_subgroups": ghl_sub,
        "contrasts_real": _paired_contrasts(real_df, metrics),
    }


def _score_online_classical(
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    """Fit and score deterministic matched online classical controls once per stream."""
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = {}
    specs = [
        ("Online_LOO_NLMS", OnlineLOONLMSBaseline()),
        ("Online_LOO_RLS", OnlineLOORLSBaseline()),
        ("Adaptive_EWMA_PCA", AdaptiveEWMAPCABaseline()),
    ]
    for arm, model in specs:
        model.fit(tr_w, sel_w, q_w)
        c_pt, h_pt, t_pt = _to_trailing_points(
            model.score_windows(eval_blks["cal"]),
            model.score_windows(eval_blks["hold"]),
            model.score_windows(eval_blks["te"]),
            len_va,
            len_test,
        )
        diag = {
            "learned_eta": float(model.best_param_),
            "learned_theta": 0.0,
            "w_skill_r2": 0.0,
            "max_abs_w": 0.0,
            "mean_plat_gate": 0.0,
        }
        out[arm] = (c_pt, h_pt, t_pt, diag)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NeuralBTSP ablations and online adaptive baselines.")
    parser.add_argument("--suite", choices=("dev19", "ghl14", "act11", "rem24"), default="act11")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out_prefix if args.out_prefix else f"reports/btsp_abl_online_{args.suite}")
    out_real = Path(f"{out_prefix}_real.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        real_df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(real_df, out_real)
        atomic_write_json(_build_summary(real_df), out_json)
        print(f"Merged {len(parts)} shards -> real={len(real_df)}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_unified_streams(args.suite, args.streams)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    ablation_specs = [
        ("Abl_SinglePop", {"single_pop": True}),
        ("Abl_UngatedPlat", {"ungated_plateau": True}),
        ("Abl_UnboundedHebb", {"unbounded_hebbian": True}),
        ("Abl_WithVdScore", {"score_vd": True}),
        ("Abl_FixedBiophys", {"skip_meta_bptt": True}),
    ]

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
        cal_w_blk, hold_w_blk = va_w[:n_cal_w], va_w[n_cal_w:]

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)
        eval_blks = {"cal": cal_w_blk, "hold": hold_w_blk, "te": te_w}

        classical_cache = _score_online_classical(tr_w, sel_w_blk, q_w_blk, eval_blks, len_va, len_test)
        last_tel: dict[str, float] = {}
        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in ARMS):
                continue

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            arm_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = []

            base_btsp = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            tel_full = base_btsp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
            last_tel = tel_full
            p1_state = {k: v.detach().cpu().clone() for k, v in base_btsp.state_dict().items()}
            # Reset Phase-2 parameters inside p1_state to clean initial defaults for fair Phase-2 ablations
            p1_state["logit_lam_d"].fill_(2.4)
            p1_state["logit_lam_p"].fill_(2.6)
            p1_state["logit_lam_e"].fill_(1.6)
            p1_state["raw_eta"].fill_(0.08)
            p1_state["raw_theta"].fill_(-0.3)
            p1_state["raw_rho"].fill_(-4.5)

            cb_f, hb_f, tb_f, inf_f = _btsp_somatic_points(base_btsp, eval_blks, len_va, len_test, enable_plasticity=True)
            cb_n, hb_n, tb_n, inf_n = _btsp_somatic_points(base_btsp, eval_blks, len_va, len_test, enable_plasticity=False)
            arm_data.append(("NeuralBTSP_Full", cb_f, hb_f, tb_f, {**tel_full, **inf_f}))
            arm_data.append(("Abl_NoPlast", cb_n, hb_n, tb_n, {**tel_full, "learned_eta": 0.0, **inf_n}))
            del base_btsp

            for arm, kw in ablation_specs:
                abl_m = TwoPopNeuralBTSPModel(input_dim=k_ch, **kw).to(device)
                abl_m.load_state_dict({k: v.to(device) for k, v in p1_state.items()})
                tel_a = abl_m.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd, run_phase1=False)
                ca, ha, ta, inf_a = _btsp_somatic_points(abl_m, eval_blks, len_va, len_test, enable_plasticity=True)
                arm_data.append((arm, ca, ha, ta, {**tel_a, **inf_a}))
                del abl_m

            for arm, (cc, hc, tc, diag_c) in classical_cache.items():
                arm_data.append((arm, cc, hc, tc, diag_c))

            for arm, cu, hu, tu, diag in arm_data:
                if (s_key, sd, arm) in done_keys:
                    continue
                row, _ = _eval_unified_stream(arm, cu, hu, tu, meta, y_tl, segs_real, pos_real, nom_real, diag)
                real_rows.append(row)
                done_keys.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        print(
            f"[ABL-ONL S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} eta={last_tel.get('learned_eta', 0.0):.3f} "
            f"R2={last_tel.get('w_skill_r2', 0.0):.2f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
