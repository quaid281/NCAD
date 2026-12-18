#!/usr/bin/env python3
"""Benchmark Dual-Timescale Cross-Window BTSP JEPA (`BTSP_CrossWin_Dual`) ablation.

Evaluates three arms under strict 5-block causality, resolvent whitening, and p99.5 trailing:
  1. `LJEPA_Base`                 : Standard 3-horizon local L-JEPA + standard `RelTrans`.
  2. `BTSP_CrossWin_Dual_Linear`  : Retrained dual spherical backbone + closed-form ridge level head + `DualTimescaleRelTransPanel`.
  3. `BTSP_CrossWin_Dual`         : Retrained end-to-end neural `DualCrossWindowBTSPJEPAModel` + `DualTimescaleRelTransPanel`.
"""

from __future__ import annotations

import argparse
import itertools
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

from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    W,
    _fast_val_checkpoint_train,
    load_stream,
)
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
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
from src.models.btsp_crosswin_jepa import compute_adaptive_crosswin_lags
from src.models.btsp_dual_crosswin import (
    DualCrossWindowBTSPJEPAModel,
    build_dual_crosswin_btsp_model,
    compute_level_lags_and_eligibility,
    extract_linear_crosswin_level_residuals,
    train_dual_crosswin_jepa,
)
from src.models.btsp_laminar_jepa import build_btsp_laminar_model
from src.models.laminar_jepa import LaminarJEPAModel
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import DualTimescaleRelTransPanel, RelationalTransitionDialPanel

ARMS = ("LJEPA_Base", "BTSP_CrossWin_Dual_Linear", "BTSP_CrossWin_Dual")
HEADS = ("RelTrans", "ZCA_Softmax")
CONTRAST_PAIRS = (
    ("BTSP_CrossWin_Dual", "LJEPA_Base"),
    ("BTSP_CrossWin_Dual_Linear", "LJEPA_Base"),
    ("BTSP_CrossWin_Dual", "BTSP_CrossWin_Dual_Linear"),
)


def _load_suite_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "ghl14":
        lines = (ROOT / "reports" / "streams_14_ghl.txt").read_text(encoding="utf-8").splitlines()
        return [tuple(ln.strip().split(":")) for ln in lines if ln.strip()]  # type: ignore[misc]
    if suite == "dev19":
        lines = (ROOT / "reports" / "streams_19_nonghl.txt").read_text(encoding="utf-8").splitlines()
        return [tuple(ln.strip().split(":")) for ln in lines if ln.strip()]  # type: ignore[misc]
    if suite == "archive118":
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        all_t2 = [tuple(ln.strip().split(":")) for ln in lines if ln.strip()]
        return [(ds, ch) for ds, ch in all_t2 if (ds.lower(), ch) not in DEVELOPMENT_STREAMS]
    raise ValueError(f"Unknown suite: {suite}")


@torch.no_grad()
def _extract_z_ctx(model: LaminarJEPAModel, windows: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size, :C])).float().to(dev)
            chunks.append(model.context_encoder(b).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _stabilize_five_blocks(
    sel_raw: np.ndarray,
    sel_white: np.ndarray,
    q_raw: np.ndarray,
    q_white: np.ndarray,
    va_raw: np.ndarray,
    va_white: np.ndarray,
    te_raw: np.ndarray,
    te_white: np.ndarray,
    n_cal_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, va_white[:2], q_raw, va_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, va_white[:2], sel_raw, va_raw[:2], n_cal_w, q_white, q_raw)
    return sel_ew, q_ew, va_ew, te_ew


def _score_and_record(
    arm: str,
    s_key: str,
    ds: str,
    k_ch: int,
    sd: int,
    level_lags: tuple[int, int] | None,
    r2_q: float,
    w_lvl: float,
    sel_fast: np.ndarray,
    q_fast: np.ndarray,
    va_fast: np.ndarray,
    te_fast: np.ndarray,
    sel_slow: np.ndarray | None,
    q_slow: np.ndarray | None,
    va_slow: np.ndarray | None,
    te_slow: np.ndarray | None,
    n_cal_w: int,
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    rankme_ctx: float,
    val_rms: float,
    real_rows: list[dict[str, Any]],
    repr_rows: list[dict[str, Any]],
    need_repr: bool,
    need_real: bool,
) -> None:
    use_dual_panel = arm != "LJEPA_Base"
    if use_dual_panel:
        panel: DualTimescaleRelTransPanel | RelationalTransitionDialPanel = DualTimescaleRelTransPanel().fit(
            sel_fast, q_fast, sel_slow, q_slow, slow_weight=w_lvl
        )
    else:
        panel = RelationalTransitionDialPanel().fit(sel_fast, q_fast)

    cal_info: dict[str, tuple[float, float]] = {}
    te_scores: dict[str, np.ndarray] = {}
    cal_kurt = float("nan")

    # Precompute ZCA_Softmax scaling strictly on (X_sel, X_q) for dual arms
    if use_dual_panel:
        ref_z_f = np.concatenate(
            [saliency_rms_np(sel_fast.reshape(len(sel_fast), -1)), saliency_rms_np(q_fast.reshape(len(q_fast), -1))]
        )
        scale_zf = max(float(np.percentile(ref_z_f, 99.0)), 1e-4)
        if sel_slow is not None and q_slow is not None and w_lvl > 0.0:
            ref_z_s = np.concatenate(
                [saliency_rms_np(sel_slow.reshape(len(sel_slow), -1)), saliency_rms_np(q_slow.reshape(len(q_slow), -1))]
            )
            valid_s = np.concatenate(
                [np.any(np.abs(sel_slow) > 0, axis=(1, 2)), np.any(np.abs(q_slow) > 0, axis=(1, 2))]
            )
            scale_zs = max(float(np.percentile(ref_z_s[valid_s] if np.any(valid_s) else ref_z_s, 99.0)), 1e-4)
        else:
            scale_zs = 1.0
    else:
        scale_zf, scale_zs = 1.0, 1.0

    for head in HEADS:
        if head == "RelTrans":
            if isinstance(panel, DualTimescaleRelTransPanel):
                cal_s_w = panel.score_windows(va_fast[:n_cal_w], va_slow[:n_cal_w] if va_slow is not None else None)
                hld_s_w = panel.score_windows(va_fast[n_cal_w:], va_slow[n_cal_w:] if va_slow is not None else None)
                va_s_w = np.concatenate([cal_s_w, hld_s_w], axis=0).astype(np.float32)
                te_s_w = panel.score_windows(te_fast, te_slow).astype(np.float32)
            else:
                va_s_w = np.concatenate(
                    [panel.score_windows(va_fast[:n_cal_w]), panel.score_windows(va_fast[n_cal_w:])], axis=0
                ).astype(np.float32)
                te_s_w = panel.score_windows(te_fast).astype(np.float32)
        else:
            va_sf = saliency_rms_np(va_fast.reshape(len(va_fast), -1)).astype(np.float32) / scale_zf
            te_sf = saliency_rms_np(te_fast.reshape(len(te_fast), -1)).astype(np.float32) / scale_zf
            if use_dual_panel and va_slow is not None and te_slow is not None and w_lvl > 0.0:
                va_ss = saliency_rms_np(va_slow.reshape(len(va_slow), -1)).astype(np.float32) / scale_zs
                te_ss = saliency_rms_np(te_slow.reshape(len(te_slow), -1)).astype(np.float32) / scale_zs
                va_s_w = np.maximum(va_sf, w_lvl * va_ss).astype(np.float32)
                te_s_w = np.maximum(te_sf, w_lvl * te_ss).astype(np.float32)
            else:
                va_s_w, te_s_w = va_sf, te_sf

        vp, vm = aggregate_vector_stream(va_s_w[:, None], len_va, C, S, "trailing")
        v_s = vp[vm, 0]
        half = len(v_s) // 2
        cal_s, hold_s = v_s[:half], v_s[half + S :]
        th = _rate_threshold(cal_s, 0.005)
        hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
        if head == "ZCA_Softmax":
            cal_kurt = float(compute_excess_kurtosis(cal_s))
        cal_info[head] = (th, hold_fpr)
        te_scores[head] = te_s_w

    if need_repr:
        repr_rows.append(
            {
                "stream": s_key,
                "dataset": ds,
                "k_channels": k_ch,
                "seed": sd,
                "arm": arm,
                "rankme_ctx": float(rankme_ctx),
                "cal_kurtosis": cal_kurt,
                "val_rms": float(val_rms),
                "r2_q": float(r2_q),
                "w_lvl": float(w_lvl),
                "lvl_lag_0": int(level_lags[0]) if level_lags is not None else 0,
                "lvl_lag_1": int(level_lags[1]) if level_lags is not None else 0,
            }
        )

    if need_real:
        for head in HEADS:
            tp, tm = aggregate_vector_stream(te_scores[head][:, None], len_test, C, S, "trailing")
            t_s = tp[tm, 0]
            th, hold_fpr = cal_info[head]
            pred = (t_s > th).astype(np.int8)
            pauc = exact_pauc_er(t_s, y_tl, segs_real, max_fprs=(0.05, 0.01))
            tp_cnt = int(np.sum((pred > 0) & pos_real))
            fp_cnt = int(np.sum((pred > 0) & nom_real))
            fn_cnt = int(np.sum((pred == 0) & pos_real))
            f1 = float(2 * tp_cnt / (2 * tp_cnt + fp_cnt + fn_cnt)) if (2 * tp_cnt + fp_cnt + fn_cnt) > 0 else 0.0
            er, dl = _fast_event_stats(segs_real, pred)
            real_rows.append(
                {
                    "stream": s_key,
                    "dataset": ds,
                    "k_channels": k_ch,
                    "seed": sd,
                    "arm": arm,
                    "head": head,
                    "exact_pauc_05": float(pauc["exact_pauc_05"]),
                    "exact_pauc_01": float(pauc["exact_pauc_01"]),
                    "event_recall": float(er),
                    "f1": f1,
                    "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
                    "hold_fpr": float(hold_fpr),
                    "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                }
            )


def _clustered_inference(ds_diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    g = len(ds_diffs)
    if g < 3:
        return float("nan"), float("nan"), float("nan")
    obs = abs(float(np.mean(ds_diffs)))
    sign_grid = np.array(list(itertools.product((-1.0, 1.0), repeat=g)), dtype=np.float64)
    perm_means = np.abs((sign_grid * ds_diffs[None, :]).mean(axis=1))
    p_c = float(np.mean(perm_means >= obs - 1e-12))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    boot_means = ds_diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return p_c, float(ci_lo), float(ci_hi)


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
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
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
    overall_real: list[dict[str, Any]] = []
    per_ds_real: list[dict[str, Any]] = []
    ghl_subgroups: list[dict[str, Any]] = []
    if not real_df.empty:
        s_r = real_df.groupby(["head", "arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        overall_real = (
            s_r.groupby(["head", "arm"], as_index=False)
            .agg(
                n_streams=("stream", "count"),
                exact_pauc_05=("exact_pauc_05", "mean"),
                exact_pauc_01=("exact_pauc_01", "mean"),
                event_recall=("event_recall", "mean"),
                f1=("f1", "mean"),
                test_fpr=("test_fpr", "mean"),
                hold_fpr=("hold_fpr", "mean"),
                mean_delay=("mean_delay", "mean"),
            )
            .to_dict("records")
        )
        per_ds_real = (
            s_r.groupby(["dataset", "head", "arm"], as_index=False)
            .agg(
                n_streams=("stream", "count"),
                exact_pauc_05=("exact_pauc_05", "mean"),
                exact_pauc_01=("exact_pauc_01", "mean"),
                event_recall=("event_recall", "mean"),
                f1=("f1", "mean"),
                test_fpr=("test_fpr", "mean"),
                hold_fpr=("hold_fpr", "mean"),
            )
            .to_dict("records")
        )
        ghl_rows = s_r[s_r["dataset"] == "GHL"].copy()
        if not ghl_rows.empty:
            ghl_rows["ghl_fault_type"] = np.where(
                ghl_rows["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault"
            )
            ghl_subgroups = (
                ghl_rows.groupby(["ghl_fault_type", "head", "arm"], as_index=False)
                .agg(
                    n_streams=("stream", "count"),
                    exact_pauc_05=("exact_pauc_05", "mean"),
                    exact_pauc_01=("exact_pauc_01", "mean"),
                    event_recall=("event_recall", "mean"),
                    f1=("f1", "mean"),
                    test_fpr=("test_fpr", "mean"),
                    hold_fpr=("hold_fpr", "mean"),
                )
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
        "contrasts_repr": _paired_contrasts(repr_df, [], ["rankme_ctx", "cal_kurtosis", "val_rms", "r2_q", "w_lvl"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DualCrossWindow BTSP JEPA ablation.")
    parser.add_argument("--suite", choices=("ghl14", "dev19", "archive118"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--max-streams", type=int, default=None)
    parser.add_argument("--out-prefix", type=str, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    prefix_str = args.out_prefix if args.out_prefix else f"reports/btsp_dual_crosswin_{args.suite}"
    out_prefix = ROOT / prefix_str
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
        print(f"[{args.suite.upper()}] Merged {len(real_parts)} shards -> real={len(real_df)}, repr={len(repr_df)}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_id}_real.csv")
        out_repr = Path(f"{out_prefix}_shard{args.shard_id}_repr.csv")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    repr_rows: list[dict[str, Any]] = pd.read_csv(out_repr).to_dict("records") if out_repr.exists() else []
    done_real = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}
    done_repr = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in repr_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _load_suite_streams(args.suite)
    if args.max_streams is not None:
        streams = streams[: args.max_streams]
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_id]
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
        sel_step = max(1, min(8, sel_end // 32))
        sel_w_contig = post_w[:sel_end]
        sel_indices = np.arange(0, sel_end, sel_step)
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        cal_w_blk, hold_w_blk = va_w[:n_cal_w], va_w[n_cal_w:]

        k_ch = int(train.shape[1])
        cw_lags = compute_adaptive_crosswin_lags(len(tr_w))
        min_blk = min(len(sel_w_blk), len(q_w_blk), n_cal_w, len(hold_w_blk))
        level_lags = compute_level_lags_and_eligibility(len(tr_w), min_blk, context_len=C, tr_step=16)

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real = y_tl > 0.5
        nom_real = ~pos_real

        for sd in args.seeds:
            if (s_key, sd, "LJEPA_Base") not in done_real or (s_key, sd, "LJEPA_Base") not in done_repr:
                torch.manual_seed(sd)
                np.random.seed(sd)
                cfg_l = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
                base_model = build_btsp_laminar_model(k_ch, "LJEPA_Base", device=device)
                _fast_val_checkpoint_train(base_model, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
                base_model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=1024)
                rankme_base = float(compute_rankme(_extract_z_ctx(base_model, va_w, batch_size=2048)))

                sel_r, sel_wht = base_model.extract_raw_and_whitened_residuals(sel_w_blk, context_len=C, batch_size=2048)
                q_r, q_wht = base_model.extract_raw_and_whitened_residuals(q_w_blk, context_len=C, batch_size=2048)
                va_r, va_wht = base_model.extract_raw_and_whitened_residuals(va_w, context_len=C, batch_size=2048)
                te_r, te_wht = base_model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048)
                sel_ew, q_ew, va_ew, te_ew = _stabilize_five_blocks(sel_r, sel_wht, q_r, q_wht, va_r, va_wht, te_r, te_wht, n_cal_w)
                _score_and_record(
                    "LJEPA_Base", s_key, ds, k_ch, sd, level_lags, 0.0, 0.0,
                    sel_ew, q_ew, va_ew, te_ew, None, None, None, None,
                    n_cal_w, len_va, len_test, y_tl, segs_real, pos_real, nom_real,
                    rankme_base, float(np.sqrt(np.mean(va_r ** 2))), real_rows, repr_rows,
                    (s_key, sd, "LJEPA_Base") not in done_repr, (s_key, sd, "LJEPA_Base") not in done_real,
                )
                done_real.add((s_key, sd, "LJEPA_Base"))
                done_repr.add((s_key, sd, "LJEPA_Base"))
                del base_model

            need_lin = (s_key, sd, "BTSP_CrossWin_Dual_Linear") not in done_real or (s_key, sd, "BTSP_CrossWin_Dual_Linear") not in done_repr
            need_nn = (s_key, sd, "BTSP_CrossWin_Dual") not in done_real or (s_key, sd, "BTSP_CrossWin_Dual") not in done_repr
            if need_lin or need_nn:
                torch.manual_seed(sd)
                np.random.seed(sd)
                cw_model: DualCrossWindowBTSPJEPAModel = build_dual_crosswin_btsp_model(
                    k_ch, lags=cw_lags, level_lags=level_lags, device=device
                )
                train_dual_crosswin_jepa(
                    cw_model, tr_w, sel_w_contig, sel_indices, device, epochs=12, patience=4, tr_step=16, sel_step=1, context_len=C
                )
                cw_model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=1024, window_step=16)
                rankme_cw = float(compute_rankme(_extract_z_ctx(cw_model, va_w, batch_size=2048)))

                sel_r, sel_wht = cw_model.extract_raw_and_whitened_residuals(sel_w_blk, context_len=C, batch_size=2048, window_step=1)
                q_r, q_wht = cw_model.extract_raw_and_whitened_residuals(q_w_blk, context_len=C, batch_size=2048, window_step=1)
                cal_r, cal_wht = cw_model.extract_raw_and_whitened_residuals(cal_w_blk, context_len=C, batch_size=2048, window_step=1)
                hld_r, hld_wht = cw_model.extract_raw_and_whitened_residuals(hold_w_blk, context_len=C, batch_size=2048, window_step=1)
                te_r, te_wht = cw_model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048, window_step=1)
                va_r = np.concatenate([cal_r, hld_r], axis=0)
                va_wht = np.concatenate([cal_wht, hld_wht], axis=0)
                sel_sp, q_sp, va_sp, te_sp = _stabilize_five_blocks(sel_r, sel_wht, q_r, q_wht, va_r, va_wht, te_r, te_wht, n_cal_w)
                sel_fast, q_fast, va_fast, te_fast = sel_sp[:, :3], q_sp[:, :3], va_sp[:, :3], te_sp[:, :3]
                val_rms_sp = float(np.sqrt(np.mean(va_r ** 2)))
                blocks = {"sel": (sel_w_blk, 1), "q": (q_w_blk, 1), "cal": (cal_w_blk, 1), "hold": (hold_w_blk, 1), "te": (te_w, 1)}

                def _eval_dual_variant(arm_name: str, res_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None, r2_v: float, w_v: float) -> None:
                    if res_dict is not None and w_v > 0.0:
                        va_lr = np.concatenate([res_dict["cal"][0], res_dict["hold"][0]], axis=0)
                        va_lw = np.concatenate([res_dict["cal"][1], res_dict["hold"][1]], axis=0)
                        sel_s, q_s, va_s, te_s = _stabilize_five_blocks(
                            res_dict["sel"][0], res_dict["sel"][1], res_dict["q"][0], res_dict["q"][1],
                            va_lr, va_lw, res_dict["te"][0], res_dict["te"][1], n_cal_w,
                        )
                    else:
                        sel_s, q_s, va_s, te_s = None, None, None, None
                    _score_and_record(
                        arm_name, s_key, ds, k_ch, sd, level_lags, r2_v, w_v,
                        sel_fast, q_fast, va_fast, te_fast, sel_s, q_s, va_s, te_s,
                        n_cal_w, len_va, len_test, y_tl, segs_real, pos_real, nom_real,
                        rankme_cw, val_rms_sp, real_rows, repr_rows,
                        (s_key, sd, arm_name) not in done_repr, (s_key, sd, arm_name) not in done_real,
                    )
                    done_real.add((s_key, sd, arm_name))
                    done_repr.add((s_key, sd, arm_name))

                if need_lin:
                    if level_lags is not None:
                        lin_res, r2_lin, w_lin = extract_linear_crosswin_level_residuals(
                            tr_w, sel_w_blk, q_w_blk, blocks, level_lags=level_lags, context_len=C, tr_step=16
                        )
                    else:
                        lin_res, r2_lin, w_lin = None, 0.0, 0.0
                    _eval_dual_variant("BTSP_CrossWin_Dual_Linear", lin_res, r2_lin, w_lin)

                if need_nn:
                    if level_lags is not None:
                        nn_res, r2_nn, w_nn = cw_model.extract_dual_level_residuals(
                            tr_w, sel_w_blk, q_w_blk, blocks, context_len=C, batch_size=2048, tr_step=16
                        )
                    else:
                        nn_res, r2_nn, w_nn = None, 0.0, 0.0
                    _eval_dual_variant("BTSP_CrossWin_Dual", nn_res, r2_nn, w_nn)

                del cw_model

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(f"[{args.suite.upper()} S{args.shard_id} {idx:3d}/{len(streams)}] {s_key} lvl_lags={level_lags} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        summary = _build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows))
        atomic_write_json(summary, out_json)
        print(f"[{args.suite.upper()}] Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
