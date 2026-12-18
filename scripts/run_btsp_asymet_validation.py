#!/usr/bin/env python3
"""Large-Scale Validation of BTSP_AsymET vs. LJEPA_Base on GHL-14 & Archive-118.

Compares `BTSP_AsymET` against `LJEPA_Base` across 3 seeds `{42, 123, 456}` under the
canonical 5-block disjoint protocol, identical two-term JEPA loss, ZCA resolvent whitening,
and matched empirical p99.5 cutoffs under both `RelTrans` and `ZCA_Softmax` heads.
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
import torch.nn.functional as F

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
from src.models.btsp_laminar_jepa import BTSPLaminarEncoder, build_btsp_laminar_model
from src.models.laminar_jepa import LaminarJEPAModel
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

ARMS = ("LJEPA_Base", "BTSP_AsymET")
HEADS = ("RelTrans", "ZCA_Softmax")


def _load_suite_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "ghl14":
        lines = (ROOT / "reports" / "streams_14_ghl.txt").read_text(encoding="utf-8").splitlines()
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


def _calibrate_heads(
    panel_rel: RelationalTransitionDialPanel, va_ew: np.ndarray, n_cal_w: int, len_va: int
) -> tuple[dict[str, tuple[float, float]], float]:
    out: dict[str, tuple[float, float]] = {}
    cal_kurt = float("nan")
    for head in HEADS:
        if head == "RelTrans":
            va_s_w = np.concatenate(
                [panel_rel.score_windows(va_ew[:n_cal_w]), panel_rel.score_windows(va_ew[n_cal_w:])], axis=0
            ).astype(np.float32)
        else:
            va_s_w = saliency_rms_np(va_ew.reshape(len(va_ew), -1)).astype(np.float32)
        vp, vm = aggregate_vector_stream(va_s_w[:, None], len_va, C, S, "trailing")
        v_s = vp[vm, 0]
        half = len(v_s) // 2
        cal_s = v_s[:half]
        hold_s = v_s[half + S :]
        th = _rate_threshold(cal_s, 0.005)
        hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
        if head == "ZCA_Softmax":
            cal_kurt = float(compute_excess_kurtosis(cal_s))
        out[head] = (th, hold_fpr)
    return out, cal_kurt


def _learned_taus(model: LaminarJEPAModel) -> tuple[float, float, float]:
    enc = model.context_encoder
    if isinstance(enc, BTSPLaminarEncoder) and enc.et_log_tau is not None:
        with torch.no_grad():
            taus = (2.0 + F.softplus(enc.et_log_tau)).detach().cpu().numpy()
        return float(taus[0]), float(taus[1]), float(taus[2])
    return float("nan"), float("nan"), float("nan")


def _clustered_inference(ds_diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Exact two-sided dataset sign-flip p_c and 95% dataset-clustered bootstrap CI."""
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


def _paired_contrasts(
    df: pd.DataFrame, group_cols: list[str], metrics: list[str]
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(group_cols + ["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    grp_iter = [("", s_avg)] if not group_cols else list(s_avg.groupby(group_cols))
    for grp_key, g in grp_iter:
        base = g[g["arm"] == "LJEPA_Base"].set_index("stream")
        cand = g[g["arm"] == "BTSP_AsymET"].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        grp_meta = (
            {c: v for c, v in zip(group_cols, grp_key if isinstance(grp_key, tuple) else (grp_key,))}
            if group_cols
            else {}
        )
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
                    "metric": col,
                    "n_streams": int(len(a)),
                    "n_datasets": int(len(ds_means)),
                    "btsp_mean": float(np.mean(a)),
                    "base_mean": float(np.mean(b)),
                    "diff_mean": float(np.mean(diff)),
                    "ds_diff_mean": float(np.mean(ds_means)),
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
    ds_wins: list[dict[str, Any]] = []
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
                test_fpr_med=("test_fpr", "median"),
                hold_fpr=("hold_fpr", "mean"),
                hold_fpr_med=("hold_fpr", "median"),
                mean_delay=("mean_delay", "mean"),
            )
            .to_dict("records")
        )
        per_ds = (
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
        )
        per_ds_real = per_ds.to_dict("records")

        for head, hg in per_ds.groupby("head"):
            b = hg[hg["arm"] == "LJEPA_Base"].set_index("dataset")
            c = hg[hg["arm"] == "BTSP_AsymET"].set_index("dataset")
            common = b.index.intersection(c.index)
            for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1"):
                wins = int(np.sum(c.loc[common, col].to_numpy() > b.loc[common, col].to_numpy()))
                ds_wins.append({"head": head, "metric": col, "btsp_wins": wins, "n_datasets": int(len(common))})

    overall_repr: list[dict[str, Any]] = []
    if not repr_df.empty:
        s_rp = repr_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        overall_repr = s_rp.groupby("arm", as_index=False).mean(numeric_only=True).to_dict("records")

    return {
        "overall_real": overall_real,
        "overall_repr": overall_repr,
        "per_dataset_real": per_ds_real,
        "dataset_wins": ds_wins,
        "contrasts_real": _paired_contrasts(
            real_df,
            ["head"],
            ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay"],
        ),
        "contrasts_repr": _paired_contrasts(
            repr_df, [], ["rankme_ctx", "cal_kurtosis", "val_rms"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BTSP_AsymET vs LJEPA_Base on GHL14 or Archive118.")
    parser.add_argument("--suite", choices=("ghl14", "archive118"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--max-streams", type=int, default=None)
    parser.add_argument("--out-prefix", type=str, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    prefix_str = args.out_prefix if args.out_prefix else f"reports/btsp_asymet_{args.suite}"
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
        need_any = any(
            (s_key, sd, arm) not in done_real or (s_key, sd, arm) not in done_repr
            for sd in args.seeds
            for arm in ARMS
        )
        if not need_any:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        k_ch = int(train.shape[1])

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real = y_tl > 0.5
        nom_real = ~pos_real

        for sd in args.seeds:
            for arm in ARMS:
                if (s_key, sd, arm) in done_real and (s_key, sd, arm) in done_repr:
                    continue

                torch.manual_seed(sd)
                np.random.seed(sd)
                cfg_l = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
                model = build_btsp_laminar_model(k_ch, arm, device=device)
                _fast_val_checkpoint_train(model, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
                model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=1024)

                post_raw, post_white = model.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=2048)
                sel_end = int(sp["n_sel_w"])
                sel_raw, sel_white = post_raw[max(0, sel_end - 2048) : sel_end], post_white[max(0, sel_end - 2048) : sel_end]
                q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
                va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]

                va_ew, _ = stabilize_whitened_subblocks(va_white, va_white[:2], va_raw, va_raw[:2], n_cal_w, q_white, q_raw)
                q_ew, _ = stabilize_whitened_subblocks(q_white, va_white[:2], q_raw, va_raw[:2], n_cal_w, q_white, q_raw)
                sel_ew, _ = stabilize_whitened_subblocks(sel_white, va_white[:2], sel_raw, va_raw[:2], n_cal_w, q_white, q_raw)

                panel_rel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
                cal_info, cal_kurt = _calibrate_heads(panel_rel, va_ew, n_cal_w, len_va)

                if (s_key, sd, arm) not in done_repr:
                    z_ctx_va = _extract_z_ctx(model, va_w, batch_size=2048)
                    t0_et, t1_et, t2_et = _learned_taus(model)
                    repr_rows.append(
                        {
                            "stream": s_key,
                            "dataset": ds,
                            "k_channels": k_ch,
                            "seed": sd,
                            "arm": arm,
                            "rankme_ctx": float(compute_rankme(z_ctx_va)),
                            "cal_kurtosis": cal_kurt,
                            "val_rms": float(np.sqrt(np.mean(va_raw ** 2))),
                            "tau_0": t0_et,
                            "tau_1": t1_et,
                            "tau_2": t2_et,
                        }
                    )
                    done_repr.add((s_key, sd, arm))

                if (s_key, sd, arm) not in done_real:
                    te_raw, te_white = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048)
                    _, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
                    for head in HEADS:
                        ws = (
                            panel_rel.score_windows(te_ew).astype(np.float32)
                            if head == "RelTrans"
                            else saliency_rms_np(te_ew.reshape(len(te_ew), -1)).astype(np.float32)
                        )
                        tp, tm = aggregate_vector_stream(ws[:, None], len_test, C, S, "trailing")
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
                    done_real.add((s_key, sd, arm))

                del model
        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(f"[{args.suite.upper()} S{args.shard_id} {idx:3d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        summary = _build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows))
        atomic_write_json(summary, out_json)
        print(f"[{args.suite.upper()}] Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
