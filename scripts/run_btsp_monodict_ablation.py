#!/usr/bin/env python3
"""Benchmark Option 1 (ANOVA-Gated StaticDual), Option 2 (MonoDict), and Synergy.

Evaluates four arms on one frozen LJEPA_Base per (stream, seed) under identical
5-block strict causality, resolvent whitening, and p99.5 trailing calibration:
  1. LJEPA_Base        : Standard 3-horizon local L-JEPA baseline.
  2. BTSP_StaticDual   : ANOVA-gated static dual-lag level Ridge (Option 1).
  3. BTSP_MonoDict     : Bounded-cone monosemantic sparse dictionary (Option 2).
  4. BTSP_MonoDict_Dual: Unified (N, 3, K) slow tensor stacking both mechanisms.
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
from scripts.run_btsp_followup_ablation import _nominal_cal_gate, _score_trailing_head
from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    W,
    _fast_val_checkpoint_train,
    load_stream,
)
from scripts.tnnls_revision.common_eval import (
    atomic_write_csv,
    atomic_write_json,
    compute_rankme,
)
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_segs,
    _split_nominal_5block_post,
)
from src.config import CSMConfig
from src.models.btsp_laminar_jepa import build_btsp_laminar_model
from src.scoring import BTSPMonoDictMemory, BTSPStaticDualMemory
from src.scoring.laminar_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import DualTimescaleRelTransPanel

ARMS = ("LJEPA_Base", "BTSP_StaticDual", "BTSP_MonoDict", "BTSP_MonoDict_Dual")
CONTRAST_PAIRS = (
    ("BTSP_StaticDual", "LJEPA_Base"),
    ("BTSP_MonoDict", "LJEPA_Base"),
    ("BTSP_MonoDict_Dual", "LJEPA_Base"),
    ("BTSP_MonoDict_Dual", "BTSP_StaticDual"),
    ("BTSP_MonoDict_Dual", "BTSP_MonoDict"),
)


def _evaluate_arm(
    arm: str,
    fast_blocks: dict[str, np.ndarray],
    slow_components: list[tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]],
    meta: dict[str, Any],
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    real_rows: list[dict[str, Any]],
) -> float:
    """Evaluate RelTrans and ZCA_Softmax resetting causal state per block."""
    sel_f, q_f = fast_blocks["sel"], fast_blocks["q"]

    active_rel_parts: list[dict[str, np.ndarray]] = []
    active_zca_norms: list[dict[str, np.ndarray]] = []
    for base_w, ew_map, sc_map in slow_components:
        if base_w <= 0.0:
            continue
        cal_g = _nominal_cal_gate(sc_map)
        eff_w = float(base_w * cal_g)
        if eff_w <= 0.0:
            continue
        active_rel_parts.append(
            {blk: (cal_g * ew_map[blk]).astype(np.float32) for blk in ("sel", "q", "cal", "hold", "te")}
        )
        ref = np.concatenate([sc_map["sel"], sc_map["q"]], axis=0)
        sc99 = max(float(np.percentile(ref, 99.0)), 1e-4)
        active_zca_norms.append(
            {blk: (cal_g * sc_map[blk] / sc99).astype(np.float32) for blk in ("cal", "hold", "te")}
        )

    if active_rel_parts:
        slow_blks = {
            blk: np.concatenate([p[blk] for p in active_rel_parts], axis=1)
            for blk in ("sel", "q", "cal", "hold", "te")
        }
        panel_rel = DualTimescaleRelTransPanel().fit(
            sel_f, q_f, slow_blks["sel"], slow_blks["q"], slow_weight=1.0
        )
        rel_scores = {
            blk: panel_rel.score_windows(fast_blocks[blk], slow_blks[blk]).astype(np.float32)
            for blk in ("cal", "hold", "te")
        }
    else:
        panel_rel = DualTimescaleRelTransPanel().fit(sel_f, q_f, None, None, slow_weight=0.0)
        rel_scores = {
            blk: panel_rel.score_windows(fast_blocks[blk]).astype(np.float32)
            for blk in ("cal", "hold", "te")
        }

    zca_ref = np.concatenate(
        [saliency_rms_np(sel_f.reshape(len(sel_f), -1)), saliency_rms_np(q_f.reshape(len(q_f), -1))],
        axis=0,
    )
    zca_scale = max(float(np.percentile(zca_ref, 99.0)), 1e-4)
    zca_scores = {
        blk: (saliency_rms_np(fast_blocks[blk].reshape(len(fast_blocks[blk]), -1)) / zca_scale).astype(
            np.float32
        )
        for blk in ("cal", "hold", "te")
    }
    for s_norm_map in active_zca_norms:
        for blk in ("cal", "hold", "te"):
            zca_scores[blk] = np.maximum(zca_scores[blk], s_norm_map[blk]).astype(np.float32)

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
    return zca_kurt


def _paired_contrasts(df: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> list[dict[str, Any]]:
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
            repr_df, [], ["rankme_ctx", "cal_kurtosis", "icc_med", "w_dict", "w_dual", "r2_q"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ANOVA-Gated StaticDual & MonoDict.")
    parser.add_argument("--suite", choices=("ghl14", "dev19", "archive118"), default="ghl14")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS), help="Subset of arms to evaluate.")
    parser.add_argument("--streams", nargs="+", type=str, default=None, help="Explicit ds:ch override.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=str, default=None, help="Output prefix path.")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out if args.out else f"reports/btsp_monodict_{args.suite}")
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

    active_arms = tuple(dict.fromkeys(args.arms))
    need_mono = any(a in active_arms for a in ("BTSP_MonoDict", "BTSP_MonoDict_Dual"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = [tuple(s.split(":", 1)) for s in args.streams] if args.streams else _load_suite_streams(args.suite)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_real or (s_key, sd, a) not in done_repr for sd in args.seeds for a in active_arms):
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

        win_blocks = {"sel": sel_w_blk, "q": q_w_blk, "cal": cal_w_blk, "hold": hold_w_blk, "te": te_w}
        static_dual = BTSPStaticDualMemory(context_len=C).fit(
            tr_w, sel_w_blk, q_w_blk, tr_step=16, min_blk_len=min_blk_len
        )
        dual_ew, dual_s = {}, {}
        for blk, bw in win_blocks.items():
            dual_ew[blk], dual_s[blk] = static_dual.transform_block(bw, step=1)
        dual_cal_g = _nominal_cal_gate(dual_s) if static_dual.w_dual_ > 0.0 else 1.0

        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_real or (s_key, sd, a) not in done_repr for a in active_arms):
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
            fast_blocks = {"sel": sel_ew, "q": q_ew, "cal": va_ew[:n_cal_w], "hold": va_ew[n_cal_w:], "te": te_ew}

            if need_mono:
                mono_dict = BTSPMonoDictMemory(context_len=C, seed=sd).fit(tr_w, sel_w_blk, q_w_blk)
                dict_ew, dict_s = {}, {}
                for blk, bw in win_blocks.items():
                    dict_ew[blk], dict_s[blk] = mono_dict.transform_block(bw)
                dict_cal_g = _nominal_cal_gate(dict_s) if mono_dict.w_dict_ > 0.0 else 1.0
            else:
                mono_dict, dict_ew, dict_s, dict_cal_g = None, {}, {}, 0.0
            icc_med = float(np.median(static_dual.icc_c_)) if static_dual.icc_c_ is not None else 0.0

            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            arm_specs: list[tuple[str, list[tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]], float, float, float]] = []
            if "LJEPA_Base" in active_arms:
                arm_specs.append(("LJEPA_Base", [], 0.0, 0.0, 0.0))
            if "BTSP_StaticDual" in active_arms:
                arm_specs.append(("BTSP_StaticDual", [(static_dual.w_dual_, dual_ew, dual_s)], 0.0, static_dual.w_dual_ * dual_cal_g, static_dual.r2_q_))
            if "BTSP_MonoDict" in active_arms and mono_dict is not None:
                arm_specs.append(("BTSP_MonoDict", [(mono_dict.w_dict_, dict_ew, dict_s)], mono_dict.w_dict_ * dict_cal_g, 0.0, 0.0))
            if "BTSP_MonoDict_Dual" in active_arms and mono_dict is not None:
                arm_specs.append(("BTSP_MonoDict_Dual", [(mono_dict.w_dict_, dict_ew, dict_s), (static_dual.w_dual_, dual_ew, dual_s)], mono_dict.w_dict_ * dict_cal_g, static_dual.w_dual_ * dual_cal_g, static_dual.r2_q_))
            for arm, slow_comps, w_d_eff, w_u_eff, r2_val in arm_specs:
                need_r = (s_key, sd, arm) not in done_real
                need_p = (s_key, sd, arm) not in done_repr
                if not (need_r or need_p):
                    continue
                kurt_arm = _evaluate_arm(
                    arm, fast_blocks, slow_comps, meta, len_va, len_test,
                    y_tl, segs_real, pos_real, nom_real, real_rows if need_r else [],
                )
                if need_p:
                    repr_rows.append(
                        {
                            **meta,
                            "arm": arm,
                            "rankme_ctx": rankme_ctx,
                            "cal_kurtosis": kurt_arm,
                            "icc_med": icc_med,
                            "w_dict": float(w_d_eff),
                            "w_dual": float(w_u_eff),
                            "r2_q": float(r2_val),
                        }
                    )
                done_real.add((s_key, sd, arm))
                done_repr.add((s_key, sd, arm))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(f"[MONODICT S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
