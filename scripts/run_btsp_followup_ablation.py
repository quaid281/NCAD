#!/usr/bin/env python3
"""Benchmark BTSP Follow-Up Ablations: CAM (Idea A), Delta-FWP (Idea B), and Synergy.

Evaluates four arms on one frozen LJEPA_Base trained per (stream, seed) under
identical 5-block strict causality, resolvent whitening, and p99.5 trailing
calibration:
  1. LJEPA_Base        : Standard 3-horizon local L-JEPA baseline.
  2. BTSP_CAM          : Frozen LJEPA_Base + k-WTA Wu-Maass CAM (Idea A).
  3. BTSP_DeltaFWP     : Frozen LJEPA_Base + plateau-gated delta-FWP (Idea B).
  4. BTSP_CAM_DeltaFWP : Synergy (CAM novelty distance + pi_fam-gated delta-FWP).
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

from scripts.run_btsp_crosswin_ablation import (
    _clustered_inference,
    _extract_z_ctx,
    _load_suite_streams,
)
from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    W,
    _fast_val_checkpoint_train,
    load_stream,
)
from scripts.tnnls_revision.common_eval import (
    _rate_threshold,
    atomic_write_csv,
    atomic_write_json,
    compute_rankme,
)
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)
from src.config import CSMConfig
from src.models.btsp_laminar_jepa import build_btsp_laminar_model
from src.scoring import BTSPContentAddressableMemory, BTSPDeltaFWPMemory
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import DualTimescaleRelTransPanel

ARMS = ("LJEPA_Base", "BTSP_CAM", "BTSP_DeltaFWP", "BTSP_CAM_DeltaFWP")
HEADS = ("RelTrans", "ZCA_Softmax")
CONTRAST_PAIRS = (
    ("BTSP_CAM", "LJEPA_Base"),
    ("BTSP_DeltaFWP", "LJEPA_Base"),
    ("BTSP_CAM_DeltaFWP", "LJEPA_Base"),
    ("BTSP_CAM_DeltaFWP", "BTSP_CAM"),
    ("BTSP_CAM_DeltaFWP", "BTSP_DeltaFWP"),
)


def _score_trailing_head(
    cal_s_w: np.ndarray,
    hold_s_w: np.ndarray,
    te_s_w: np.ndarray,
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
) -> dict[str, float]:
    """Aggregate independent causal window scores and compute metrics."""
    va_s_w = np.concatenate([cal_s_w, hold_s_w], axis=0).astype(np.float32)
    vp, vm = aggregate_vector_stream(va_s_w[:, None], len_va, C, S, "trailing")
    tp, tm = aggregate_vector_stream(te_s_w[:, None], len_test, C, S, "trailing")
    v_s = vp[vm, 0]
    half = len(v_s) // 2
    cal_pt, hold_pt = v_s[:half], v_s[half + S :]
    th = _rate_threshold(cal_pt, 0.005)
    hold_fpr = float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan")
    kurt = float(compute_excess_kurtosis(cal_pt)) if len(cal_pt) > 10 else 0.0

    t_s = tp[tm, 0]
    pred = (t_s > th).astype(np.int8)
    pauc = exact_pauc_er(t_s, y_tl, segs_real, max_fprs=(0.05, 0.01))
    tp_cnt = int(np.sum((pred > 0) & pos_real))
    fp_cnt = int(np.sum((pred > 0) & nom_real))
    fn_cnt = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp_cnt + fp_cnt + fn_cnt
    f1 = float(2 * tp_cnt / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)
    return {
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er),
        "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        "cal_kurtosis": kurt,
    }


def _nominal_cal_gate(blk_map: dict[str, np.ndarray]) -> float:
    """Suppress slow auxiliary cues when cal shifts outside (sel, q) nominal envelope."""
    ref = np.concatenate([blk_map["sel"], blk_map["q"]], axis=0)
    p95_ref = float(np.percentile(ref, 95))
    r_50 = float(np.percentile(blk_map["cal"], 50)) / max(p95_ref, 0.15)
    r_95 = float(np.percentile(blk_map["cal"], 95)) / max(p95_ref, 0.25)
    g50 = float(np.clip(1.0 - max(0.0, r_50 - 1.15) / 0.60, 0.0, 1.0))
    g95 = float(np.clip(1.0 - max(0.0, r_95 - 1.80) / 1.00, 0.0, 1.0))
    return g50 * g95


def _evaluate_arm_heads(
    arm: str,
    blocks_fast: dict[str, np.ndarray],
    blocks_slow_rel: dict[str, np.ndarray] | None,
    blocks_slow_scalar: dict[str, np.ndarray] | None,
    blocks_cam: dict[str, np.ndarray] | None,
    slow_weight: float,
    meta: dict[str, Any],
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    real_rows: list[dict[str, Any]],
) -> tuple[float, float, float]:
    """Evaluate RelTrans and ZCA_Softmax heads strictly resetting causal state per block."""
    sel_f, q_f = blocks_fast["sel"], blocks_fast["q"]

    fwp_cal_gate = _nominal_cal_gate(blocks_slow_scalar) if (blocks_slow_scalar is not None and slow_weight > 0.0) else 1.0
    eff_slow_weight = float(slow_weight * fwp_cal_gate)
    cam_cal_gate = _nominal_cal_gate(blocks_cam) if blocks_cam is not None else 1.0

    if blocks_slow_rel is not None and eff_slow_weight > 0.0:
        panel_rel = DualTimescaleRelTransPanel().fit(
            sel_f, q_f, blocks_slow_rel["sel"], blocks_slow_rel["q"], slow_weight=eff_slow_weight
        )
        rel_scores = {
            blk: panel_rel.score_windows(blocks_fast[blk], blocks_slow_rel[blk]).astype(np.float32)
            for blk in ("cal", "hold", "te")
        }
    else:
        panel_rel = DualTimescaleRelTransPanel().fit(sel_f, q_f, None, None, slow_weight=0.0)
        rel_scores = {
            blk: panel_rel.score_windows(blocks_fast[blk]).astype(np.float32)
            for blk in ("cal", "hold", "te")
        }

    if blocks_cam is not None and cam_cal_gate > 0.0:
        rel_scores = {
            blk: np.maximum(rel_scores[blk], cam_cal_gate * blocks_cam[blk]).astype(np.float32)
            for blk in ("cal", "hold", "te")
        }

    # ZCA_Softmax branch calibrated strictly via (sel, q) 99th percentiles.
    zca_ref = np.concatenate(
        [
            saliency_rms_np(sel_f.reshape(len(sel_f), -1)),
            saliency_rms_np(q_f.reshape(len(q_f), -1)),
        ],
        axis=0,
    )
    zca_scale = max(float(np.percentile(zca_ref, 99.0)), 1e-4)
    zca_scores = {
        blk: (saliency_rms_np(blocks_fast[blk].reshape(len(blocks_fast[blk]), -1)) / zca_scale).astype(
            np.float32
        )
        for blk in ("cal", "hold", "te")
    }
    if blocks_slow_scalar is not None and eff_slow_weight > 0.0:
        slow_ref = np.concatenate([blocks_slow_scalar["sel"], blocks_slow_scalar["q"]], axis=0)
        slow_scale = max(float(np.percentile(slow_ref, 99.0)), 1e-4)
        for blk in ("cal", "hold", "te"):
            s_slow_norm = (eff_slow_weight * blocks_slow_scalar[blk] / slow_scale).astype(np.float32)
            zca_scores[blk] = np.maximum(zca_scores[blk], s_slow_norm).astype(np.float32)
    if blocks_cam is not None and cam_cal_gate > 0.0:
        for blk in ("cal", "hold", "te"):
            zca_scores[blk] = np.maximum(zca_scores[blk], cam_cal_gate * blocks_cam[blk]).astype(np.float32)

    zca_kurt = 0.0
    for head, blk_map in (("RelTrans", rel_scores), ("ZCA_Softmax", zca_scores)):
        res = _score_trailing_head(
            blk_map["cal"], blk_map["hold"], blk_map["te"],
            len_va, len_test, y_tl, segs_real, pos_real, nom_real,
        )
        if head == "ZCA_Softmax":
            zca_kurt = res["cal_kurtosis"]
        real_rows.append(
            {
                **meta,
                "arm": arm,
                "head": head,
                "exact_pauc_05": res["exact_pauc_05"],
                "exact_pauc_01": res["exact_pauc_01"],
                "event_recall": res["event_recall"],
                "f1": res["f1"],
                "test_fpr": res["test_fpr"],
                "hold_fpr": res["hold_fpr"],
                "mean_delay": res["mean_delay"],
            }
        )
    return zca_kurt, cam_cal_gate, fwp_cal_gate


def _paired_contrasts(
    df: pd.DataFrame, group_cols: list[str], metrics: list[str]
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(group_cols + ["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    grp_iter = [("", s_avg)] if not group_cols else list(s_avg.groupby(group_cols))
    for grp_key, g in grp_iter:
        grp_meta = (
            {c: v for c, v in zip(group_cols, grp_key if isinstance(grp_key, tuple) else (grp_key,))}
            if group_cols
            else {}
        )
        for cand_arm, base_arm in CONTRAST_PAIRS:
            cand = g[g["arm"] == cand_arm].set_index("stream")
            base = g[g["arm"] == base_arm].set_index("stream")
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
                        **grp_meta,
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
    overall_real, per_ds_real, ghl_subgroups = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["head", "arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        agg_spec = {
            "n_streams": ("stream", "count"),
            "exact_pauc_05": ("exact_pauc_05", "mean"),
            "exact_pauc_01": ("exact_pauc_01", "mean"),
            "event_recall": ("event_recall", "mean"),
            "f1": ("f1", "mean"),
            "test_fpr": ("test_fpr", "mean"),
            "hold_fpr": ("hold_fpr", "mean"),
            "mean_delay": ("mean_delay", "mean"),
        }
        overall_real = s_r.groupby(["head", "arm"], as_index=False).agg(**agg_spec).to_dict("records")
        per_ds_real = s_r.groupby(["dataset", "head", "arm"], as_index=False).agg(**agg_spec).to_dict("records")
        ghl_rows = s_r[s_r["dataset"] == "GHL"].copy()
        if not ghl_rows.empty:
            ghl_rows["ghl_fault_type"] = np.where(
                ghl_rows["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault"
            )
            ghl_subgroups = (
                ghl_rows.groupby(["ghl_fault_type", "head", "arm"], as_index=False)
                .agg(**agg_spec)
                .to_dict("records")
            )

    overall_repr: list[dict[str, Any]] = []
    if not repr_df.empty:
        s_rp = repr_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        overall_repr = s_rp.groupby("arm", as_index=False).mean(numeric_only=True).to_dict("records")

    return {
        "overall_real": overall_real,
        "overall_repr": overall_repr,
        "per_dataset_real": per_ds_real,
        "ghl_subgroups": ghl_subgroups,
        "contrasts_real": _paired_contrasts(
            real_df,
            ["head"],
            ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay"],
        ),
        "contrasts_repr": _paired_contrasts(
            repr_df, [], ["rankme_ctx", "cal_kurtosis", "w_cam", "w_fwp", "r2_q"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BTSP-CAM and Delta-FWP follow-up ablation.")
    parser.add_argument("--suite", choices=("ghl14", "dev19"), default="ghl14")
    parser.add_argument("--streams", nargs="+", type=str, default=None, help="Explicit ds:ch override.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=str, default=None, help="Output prefix path.")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out if args.out else f"reports/btsp_followup_{args.suite}")
    out_real = Path(f"{out_prefix}_real.csv")
    out_repr = Path(f"{out_prefix}_repr.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        real_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        repr_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_repr.csv"))
        real_df = pd.concat([pd.read_csv(p) for p in real_parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm", "head"], keep="last"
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
    done_real = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}
    done_repr = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in repr_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.streams:
        streams = [tuple(s.split(":", 1)) for s in args.streams]
    else:
        streams = _load_suite_streams(args.suite)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_real or (s_key, sd, a) not in done_repr for sd in args.seeds for a in ARMS):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, post_w = sp["tr_w"], sp["val_mon_w"], sp["post_w"]
        va_w, te_w = sp["va_w"], sp["te_w"]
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
        min_blk_len = int(min(len(sel_w_blk), len(q_w_blk), len(cal_w_blk), len(hold_w_blk)))

        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_real or (s_key, sd, a) not in done_repr for a in ARMS):
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
            base_model = build_btsp_laminar_model(k_ch, "LJEPA_Base", device=device)
            _fast_val_checkpoint_train(base_model, tr_w, val_mon_w, cfg, device, epochs=args.epochs, patience=4)
            base_model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=1024)

            z_blocks = {
                "tr": _extract_z_ctx(base_model, tr_w),
                "sel": _extract_z_ctx(base_model, sel_w_blk),
                "q": _extract_z_ctx(base_model, q_w_blk),
                "cal": _extract_z_ctx(base_model, cal_w_blk),
                "hold": _extract_z_ctx(base_model, hold_w_blk),
                "te": _extract_z_ctx(base_model, te_w),
            }
            rankme_ctx = float(compute_rankme(np.concatenate([z_blocks["cal"], z_blocks["hold"]], axis=0)))

            sel_r, sel_w = base_model.extract_raw_and_whitened_residuals(sel_w_blk, context_len=C, batch_size=2048)
            q_r, q_w = base_model.extract_raw_and_whitened_residuals(q_w_blk, context_len=C, batch_size=2048)
            va_r, va_w_raw = base_model.extract_raw_and_whitened_residuals(va_w, context_len=C, batch_size=2048)
            te_r, te_w_raw = base_model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048)
            del base_model

            va_ew, te_ew = stabilize_whitened_subblocks(va_w_raw, te_w_raw, va_r, te_r, n_cal_w, q_w, q_r)
            sel_ew, _ = stabilize_whitened_subblocks(sel_w, va_w_raw[:2], sel_r, va_r[:2], n_cal_w, q_w, q_r)
            q_ew, _ = stabilize_whitened_subblocks(q_w, va_w_raw[:2], q_r, va_r[:2], n_cal_w, q_w, q_r)
            fast_blocks = {
                "sel": sel_ew, "q": q_ew, "cal": va_ew[:n_cal_w], "hold": va_ew[n_cal_w:], "te": te_ew
            }

            win_blocks = {"sel": sel_w_blk, "q": q_w_blk, "cal": cal_w_blk, "hold": hold_w_blk, "te": te_w}
            cam = BTSPContentAddressableMemory(context_len=C, seed=sd).fit(
                z_blocks["tr"], tr_w, z_blocks["sel"], sel_w_blk, z_blocks["q"], q_w_blk, tr_step=16
            )
            cam_d: dict[str, np.ndarray] = {}
            cam_pi: dict[str, np.ndarray] = {}
            for blk in ("sel", "q", "cal", "hold", "te"):
                cam_d[blk], cam_pi[blk] = cam.score_block(z_blocks[blk], win_blocks[blk], step=1)

            use_cam_pi = cam.w_cam_gate_ > 0.0
            fwp_solo = BTSPDeltaFWPMemory(context_len=C).fit(
                tr_w, sel_w_blk, q_w_blk, tr_step=16, min_blk_len=min_blk_len
            )
            fwp_synergy = BTSPDeltaFWPMemory(context_len=C).fit(
                tr_w, sel_w_blk, q_w_blk, tr_step=16,
                ext_gate_sel=cam_pi["sel"] if use_cam_pi else None,
                ext_gate_q=cam_pi["q"] if use_cam_pi else None,
                min_blk_len=min_blk_len,
            )

            fwp_solo_rel: dict[str, np.ndarray] = {}
            fwp_solo_s: dict[str, np.ndarray] = {}
            fwp_syn_rel: dict[str, np.ndarray] = {}
            fwp_syn_s: dict[str, np.ndarray] = {}
            for blk in ("sel", "q", "cal", "hold", "te"):
                ew1, s1, _ = fwp_solo.transform_block(win_blocks[blk], step=1, ext_gate=None)
                fwp_solo_rel[blk] = ew1
                fwp_solo_s[blk] = s1

                ew2, s2, _ = fwp_synergy.transform_block(
                    win_blocks[blk], step=1, ext_gate=cam_pi[blk] if use_cam_pi else None
                )
                fwp_syn_rel[blk] = ew2
                fwp_syn_s[blk] = s2

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            arm_specs = [
                ("LJEPA_Base", None, None, None, 0.0, 0.0, 0.0, 0.0, 0),
                ("BTSP_CAM", None, None, cam_d, 0.0, cam.w_cam_gate_, 0.0, 0.0, cam.n_proto_),
                ("BTSP_DeltaFWP", fwp_solo_rel, fwp_solo_s, None, 1.0 if fwp_solo.w_fwp_ > 0 else 0.0, 0.0, fwp_solo.w_fwp_, fwp_solo.r2_q_, 0),
                ("BTSP_CAM_DeltaFWP", fwp_syn_rel, fwp_syn_s, cam_d, 1.0 if fwp_synergy.w_fwp_ > 0 else 0.0, cam.w_cam_gate_, fwp_synergy.w_fwp_, fwp_synergy.r2_q_, cam.n_proto_),
            ]
            for arm, s_rel, s_sc, c_d, s_w, w_c, w_f, r2_val, n_prot in arm_specs:
                need_r = (s_key, sd, arm) not in done_real
                need_p = (s_key, sd, arm) not in done_repr
                if not (need_r or need_p):
                    continue
                kurt_arm, cam_cg, fwp_cg = _evaluate_arm_heads(
                    arm, fast_blocks, s_rel, s_sc, c_d, s_w, meta, len_va, len_test,
                    y_tl, segs_real, pos_real, nom_real, real_rows if need_r else [],
                )
                if need_p:
                    repr_rows.append(
                        {
                            **meta,
                            "arm": arm,
                            "rankme_ctx": rankme_ctx,
                            "cal_kurtosis": kurt_arm,
                            "w_cam": float(w_c * cam_cg),
                            "w_fwp": float(w_f * fwp_cg),
                            "r2_q": float(r2_val),
                            "n_cam_protos": int(n_prot),
                        }
                    )
                done_real.add((s_key, sd, arm))
                done_repr.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(f"[FOLLOWUP S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        summary = _build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows))
        atomic_write_json(summary, out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
