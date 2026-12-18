#!/usr/bin/env python3
"""Controlled Retraining BTSP Architectural Ablation on 19 Dev Streams x 3 Seeds.

Compares 4 architectures trained from identical seeds on the exact same two-term JEPA loss,
5-block disjoint split, checkpoint selection, and ZCA resolvent whitening:
  1. LJEPA_Base         : Canonical LaminarEncoder + LaminarJEPAModel
  2. BTSP_Dendritic     : Two-compartment dendritic multiplicative coincidence gate
  3. BTSP_AsymET        : Asymmetric multi-timescale causal eligibility-trace bank
  4. BTSP_Arch_Combined : Dendritic coincidence gate + causal ET bank

Evaluates each trained arm under both `RelTrans` and `ZCA_Softmax` at matched p99.5 on:
  - Real 19-stream telemetry (pA@5, pA@1, ER, Pt-F1, tFPR, hFPR, delay)
  - Representation diagnostics (n_params, RankMe(z_ctx), cal_kurtosis, val_mse, val_rms)
  - Targeted synthetic probes (SingleSensor_L64_A3, ShortBurst_L8_A2.5, SlowRamp_L400_A2.5)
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

from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    W,
    _fast_val_checkpoint_train,
    _standardize_arrays,
    load_stream,
)
from scripts.tnnls_revision.common_eval import (
    _rate_threshold,
    atomic_write_csv,
    atomic_write_json,
    compute_rankme,
    load_streams_19,
    longest_nominal_run,
)
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.r8_revision.run_controlled_drift_and_absorption import _active_subset
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)
from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.models.btsp_laminar_jepa import BTSP_ARCH_VARIANTS, build_btsp_laminar_model
from src.models.laminar_jepa import LaminarJEPAModel
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

HEADS = ("RelTrans", "ZCA_Softmax")
PROBES = ("SingleSensor_L64_A3", "ShortBurst_L8_A2.5", "SlowRamp_L400_A2.5")


@torch.no_grad()
def _extract_z_ctx(model: LaminarJEPAModel, windows: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size, :C])).float().to(dev)
            chunks.append(model.context_encoder(b).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _score_head_windows(head: str, panel_rel: RelationalTransitionDialPanel, ew: np.ndarray) -> np.ndarray:
    if head == "ZCA_Softmax":
        return saliency_rms_np(ew.reshape(len(ew), -1)).astype(np.float32)
    if head == "RelTrans":
        return panel_rel.score_windows(ew).astype(np.float32)
    raise ValueError(f"Unknown scoring head: {head}")


def _calibrate_heads(
    panel_rel: RelationalTransitionDialPanel, va_ew: np.ndarray, n_cal_w: int, len_va: int
) -> tuple[dict[str, tuple[float, float]], float]:
    out: dict[str, tuple[float, float]] = {}
    cal_kurtosis = float("nan")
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
            cal_kurtosis = float(compute_excess_kurtosis(cal_s))
        out[head] = (th, hold_fpr)
    return out, cal_kurtosis


def _apply_probe(
    seg_std: np.ndarray, probe: str, t_probe: int, rng: np.random.Generator
) -> tuple[np.ndarray, int, int]:
    out = seg_std.copy()
    act, ch_sub = _active_subset(seg_std, max(W, t_probe), rng)
    if probe == "SingleSensor_L64_A3":
        ch1 = rng.choice(act, size=1, replace=False)
        f0, f1 = t_probe, min(len(out), t_probe + 64)
        out[f0:f1, ch1] += 3.0
    elif probe == "ShortBurst_L8_A2.5":
        f0, f1 = t_probe, min(len(out), t_probe + 8)
        signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(len(ch_sub))], dtype=np.float32)
        out[f0:f1, ch_sub] += 2.5 * signs[None, :]
    elif probe == "SlowRamp_L400_A2.5":
        f0, f1 = t_probe, min(len(out), t_probe + 400)
        ramp = np.linspace(0.0, 2.5, f1 - f0, dtype=np.float32)[:, None]
        signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(len(ch_sub))], dtype=np.float32)[None, :]
        out[f0:f1, ch_sub] += ramp * signs
    else:
        raise ValueError(f"Unknown probe: {probe}")
    return out, f0, f1


def _paired_wilcoxon_vs_base(
    df: pd.DataFrame, group_cols: list[str], metrics: list[str]
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(group_cols + ["arm", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    grp_iter = [("", s_avg)] if not group_cols else list(s_avg.groupby(group_cols))
    for grp_key, g in grp_iter:
        base = g[g["arm"] == "LJEPA_Base"].set_index("stream")
        if base.empty:
            continue
        grp_meta = (
            {c: v for c, v in zip(group_cols, grp_key if isinstance(grp_key, tuple) else (grp_key,))}
            if group_cols
            else {}
        )
        for arm in BTSP_ARCH_VARIANTS:
            if arm == "LJEPA_Base":
                continue
            cand = g[g["arm"] == arm].set_index("stream")
            common = base.index.intersection(cand.index)
            if len(common) < 2:
                continue
            for col in metrics:
                a = cand.loc[common, col].to_numpy(dtype=np.float64)
                b = base.loc[common, col].to_numpy(dtype=np.float64)
                valid = np.isfinite(a) & np.isfinite(b)
                a, b = a[valid], b[valid]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                rows.append(
                    {
                        **grp_meta,
                        "arm": arm,
                        "metric": col,
                        "n_streams": int(len(a)),
                        "arm_mean": float(np.mean(a)),
                        "base_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)),
                        "p_wilcoxon": pval,
                    }
                )
    return rows


def _build_summary(real_df: pd.DataFrame, repr_df: pd.DataFrame, probe_df: pd.DataFrame) -> dict[str, Any]:
    real_sum = []
    if not real_df.empty:
        s_r = real_df.groupby(["head", "arm", "stream"], as_index=False).mean(numeric_only=True)
        real_sum = (
            s_r.groupby(["head", "arm"], as_index=False)
            .agg(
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

    repr_sum = []
    if not repr_df.empty:
        s_rp = repr_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True)
        repr_sum = s_rp.groupby("arm", as_index=False).mean(numeric_only=True).to_dict("records")

    probe_sum = []
    if not probe_df.empty:
        s_p = probe_df.groupby(["probe", "head", "arm", "stream"], as_index=False).mean(numeric_only=True)
        probe_sum = s_p.groupby(["probe", "head", "arm"], as_index=False).mean(numeric_only=True).to_dict("records")

    return {
        "real_means": real_sum,
        "repr_means": repr_sum,
        "probe_means": probe_sum,
        "wilcoxon_real": _paired_wilcoxon_vs_base(
            real_df, ["head"], ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
        ),
        "wilcoxon_repr": _paired_wilcoxon_vs_base(
            repr_df, [], ["rankme_ctx", "cal_kurtosis", "val_mse", "val_rms"]
        ),
        "wilcoxon_probes": _paired_wilcoxon_vs_base(
            probe_df, ["probe", "head"], ["fault_er", "full_recall", "exact_pauc_05", "fault_delay"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Retraining BTSP architectural ablation on 19 dev streams.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--max-streams", type=int, default=None)
    parser.add_argument("--out-prefix", type=str, default="reports/btsp_arch_ablation")
    args = parser.parse_args()

    out_prefix = ROOT / args.out_prefix
    out_real = Path(f"{out_prefix}_real.csv")
    out_repr = Path(f"{out_prefix}_repr.csv")
    out_probes = Path(f"{out_prefix}_probes.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    repr_rows: list[dict[str, Any]] = pd.read_csv(out_repr).to_dict("records") if out_repr.exists() else []
    probe_rows: list[dict[str, Any]] = pd.read_csv(out_probes).to_dict("records") if out_probes.exists() else []

    done_real = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}
    done_repr = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in repr_rows}
    done_probes = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in probe_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = load_streams_19()
    if args.max_streams is not None:
        streams = streams[: args.max_streams]
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        need_any = any(
            (s_key, sd, arm) not in done_real
            or (s_key, sd, arm) not in done_repr
            or (s_key, sd, arm) not in done_probes
            for sd in args.seeds
            for arm in BTSP_ARCH_VARIANTS
        )
        if not need_any:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        k_ch = int(train.shape[1])

        n_tot = len(train)
        n_fit = n_tot - int(n_tot * 0.35) - max(416, int(n_tot * 0.22))
        s0, n_run = longest_nominal_run(y)
        raw_seg = test[s0 : s0 + min(n_run, 4200)] if n_run >= 2200 else train[-min(len(train), 3600) :]
        _, seg_all = _standardize_arrays(train[:n_fit], raw_seg)
        has_probe_seg = len(seg_all) >= 1200
        t_probe = W + 128

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real = y_tl > 0.5
        nom_real = ~pos_real

        for sd in args.seeds:
            for arm in BTSP_ARCH_VARIANTS:
                if (
                    (s_key, sd, arm) in done_real
                    and (s_key, sd, arm) in done_repr
                    and (not has_probe_seg or (s_key, sd, arm) in done_probes)
                ):
                    continue

                torch.manual_seed(sd)
                np.random.seed(sd)
                cfg_l = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
                model = build_btsp_laminar_model(k_ch, arm, device=device)
                _fast_val_checkpoint_train(model, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
                model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)

                post_raw, post_white = model.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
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
                    z_ctx_va = _extract_z_ctx(model, va_w, batch_size=1024)
                    val_mse = float(np.mean(va_raw ** 2))
                    repr_rows.append(
                        {
                            "stream": s_key,
                            "dataset": ds,
                            "k_channels": k_ch,
                            "seed": sd,
                            "arm": arm,
                            "n_params": int(sum(p.numel() for p in model.parameters())),
                            "rankme_ctx": float(compute_rankme(z_ctx_va)),
                            "cal_kurtosis": cal_kurt,
                            "val_mse": val_mse,
                            "val_rms": float(np.sqrt(val_mse)),
                        }
                    )
                    done_repr.add((s_key, sd, arm))

                if (s_key, sd, arm) not in done_real:
                    te_raw, te_white = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
                    _, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
                    for head in HEADS:
                        ws = _score_head_windows(head, panel_rel, te_ew)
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

                if has_probe_seg and (s_key, sd, arm) not in done_probes:
                    for p_idx, probe in enumerate(PROBES):
                        rng_p = np.random.default_rng([sd, idx, p_idx, 555])
                        seg_p, f0, f1 = _apply_probe(seg_all, probe, t_probe, rng_p)
                        if f1 <= f0:
                            continue
                        seg_w = DataLoader.create_windows(seg_p, W, step=1, copy=False)
                        sr, sw = model.extract_raw_and_whitened_residuals(seg_w, context_len=C, batch_size=1024)
                        _, se_ew = stabilize_whitened_subblocks(va_white, sw, va_raw, sr, n_cal_w, q_white, q_raw)

                        y_p = np.zeros(len(seg_p), dtype=np.int64)
                        y_p[f0:f1] = 1
                        y_p_tl = y_p[W - 1 :]
                        segs_p = _fast_segs(y_p_tl)
                        pos_p = y_p_tl > 0.5
                        for head in HEADS:
                            ws = _score_head_windows(head, panel_rel, se_ew)
                            tp, tm = aggregate_vector_stream(ws[:, None], len(seg_p), C, S, "trailing")
                            t_s = tp[tm, 0]
                            th, _ = cal_info[head]
                            pred_p = (t_s > th).astype(np.int8)
                            er_p, dl_p = _fast_event_stats(segs_p, pred_p)
                            pauc_p = exact_pauc_er(t_s, y_p_tl, segs_p, max_fprs=(0.05,))
                            probe_rows.append(
                                {
                                    "stream": s_key,
                                    "dataset": ds,
                                    "k_channels": k_ch,
                                    "seed": sd,
                                    "arm": arm,
                                    "head": head,
                                    "probe": probe,
                                    "fault_er": float(er_p),
                                    "fault_delay": float(dl_p) if np.isfinite(dl_p) else float("nan"),
                                    "full_recall": float(np.mean(pred_p[pos_p])) if np.any(pos_p) else float("nan"),
                                    "exact_pauc_05": float(pauc_p["exact_pauc_05"]),
                                }
                            )
                    done_probes.add((s_key, sd, arm))

                del model
        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        atomic_write_csv(pd.DataFrame(probe_rows), out_probes)
        print(f"[BTSP-ARCH {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary = _build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows), pd.DataFrame(probe_rows))
    atomic_write_json(summary, out_json)
    print(f"[BTSP-ARCH] Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
