#!/usr/bin/env python3
"""Zero-Retraining Stage-4 BTSP Ablation Benchmark on 19 Dev Streams x 3 Seeds.

Compares 6 identical-checkpoint L-JEPA Stage-4 rules at matched empirical p99.5:
  1. RelTrans        : Baseline RelationalTransitionDialPanel
  2. ZCA_Softmax     : Static scalar softmax saliency over whitened residuals
  3. Unclamped_EWMA  : Unclamped 128-dial EWMA + peer subtraction
  4. BTSP_OLM_Peer   : OLM localization brake + bidirectional BTSP peer plasticity
  5. BTSP_Anchor     : OLM localization brake + sparse residual-anchor memory
  6. BTSP_Combined   : OLM brake + bidirectional peer plasticity + anchor memory

Evaluates three suites per (stream, seed):
  - Suite A: Controlled chronological drift (Clean, Mean, Cov, Var, Abrupt_Step,
             Recurring_Duty_Cycle) + post-drift fault burst
  - Suite B: Sustained fault absorption grid (L in {64, 256, 600} x A in {1, 2, 3})
  - Suite C: Real 19-stream telemetry (exact pA@5, pA@1, ER, Pt-F1, tFPR, hFPR)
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
    load_streams_19,
    longest_nominal_run,
)
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.r8_revision.run_controlled_drift_and_absorption import (
    ABSORB_AMPS,
    ABSORB_DURATIONS,
    _active_subset,
    _apply_drift,
    _inject_fault,
    _recovery_steps,
)
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)
from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.engine.trainer import build_ts_jepa_model
from src.models.laminar_jepa import LaminarJEPAModel
from src.scoring.btsp_dial_panel import BTSPDialPanel
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

DRIFT_MODES = (
    "Clean_Nominal",
    "Mean_Drift",
    "Covariance_Drift",
    "Variance_Drift",
    "Abrupt_Regime_Step",
    "Recurring_Duty_Cycle",
)

DETECTORS = (
    "RelTrans",
    "ZCA_Softmax",
    "Unclamped_EWMA",
    "BTSP_OLM_Peer",
    "BTSP_Anchor",
    "BTSP_Combined",
)


def _apply_extended_drift(
    seg_std: np.ndarray, mode: str, t_shift: int, rng: np.random.Generator
) -> np.ndarray:
    """Apply canonical R8 drifts plus alternating Recurring_Duty_Cycle (+1.5*sigma, T=500)."""
    if mode != "Recurring_Duty_Cycle":
        return _apply_drift(seg_std, mode, t_shift, rng)
    out = seg_std.copy()
    _, ch_sub = _active_subset(seg_std, t_shift, rng)
    period = 500
    for s0 in range(t_shift, len(out), 2 * period):
        out[s0 : min(s0 + period, len(out)), ch_sub] += 1.5
    return out


def _build_fitted_detectors(sel_ew: np.ndarray, q_ew: np.ndarray) -> dict[str, Any]:
    """Instantiate and fit all 6 same-checkpoint Stage-4 detectors on `(X_sel, X_q)`."""
    rel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    unclamped = RelationalTransitionDialPanel(beta=0.985).fit(sel_ew, q_ew)
    assert unclamped.tau_drift_ is not None
    unclamped.tau_drift_ = np.full_like(unclamped.tau_drift_, 1e9)

    return {
        "RelTrans": rel,
        "ZCA_Softmax": None,
        "Unclamped_EWMA": unclamped,
        "BTSP_OLM_Peer": BTSPDialPanel(
            use_olm_brake=True, use_peer_plasticity=True, use_anchor_memory=False
        ).fit(sel_ew, q_ew),
        "BTSP_Anchor": BTSPDialPanel(
            use_olm_brake=True, use_peer_plasticity=False, use_anchor_memory=True
        ).fit(sel_ew, q_ew),
        "BTSP_Combined": BTSPDialPanel(
            use_olm_brake=True, use_peer_plasticity=True, use_anchor_memory=True
        ).fit(sel_ew, q_ew),
    }


def _score_windows_det(det_obj: Any, ew: np.ndarray) -> np.ndarray:
    if det_obj is None:
        return saliency_rms_np(ew.reshape(len(ew), -1)).astype(np.float32)
    return det_obj.score_windows(ew).astype(np.float32)


def _calibrate_detectors(
    detectors: dict[str, Any], va_ew: np.ndarray, n_cal_w: int, len_va: int
) -> dict[str, tuple[float, float]]:
    """Calibrate matched p99.5 cutoffs on `X_cal` and compute `hold_fpr` on `X_hold`."""
    out: dict[str, tuple[float, float]] = {}
    for name in DETECTORS:
        det_obj = detectors[name]
        s_cal_w = _score_windows_det(det_obj, va_ew[:n_cal_w])
        s_hld_w = _score_windows_det(det_obj, va_ew[n_cal_w:])
        va_scores = np.concatenate([s_cal_w, s_hld_w], axis=0)
        vp, vm = aggregate_vector_stream(va_scores[:, None], len_va, C, S, "trailing")
        v_s = vp[vm, 0]
        half = len(v_s) // 2
        cal_s = v_s[:half]
        hold_s = v_s[half + S :]
        th = _rate_threshold(cal_s, 0.005)
        hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
        out[name] = (th, hold_fpr)
    return out


def _score_segment(
    m_lite: LaminarJEPAModel,
    seg_p: np.ndarray,
    va_raw: np.ndarray,
    va_white: np.ndarray,
    q_raw: np.ndarray,
    q_white: np.ndarray,
    n_cal_w: int,
    detectors: dict[str, Any],
    cal_info: dict[str, tuple[float, float]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract residuals once and score a segment across all 6 detectors."""
    seg_w = DataLoader.create_windows(seg_p, W, step=1, copy=False)
    sr, sw = m_lite.extract_raw_and_whitened_residuals(seg_w, context_len=C, batch_size=1024)
    _, se_ew = stabilize_whitened_subblocks(va_white, sw, va_raw, sr, n_cal_w, q_white, q_raw)
    return _score_ew_detectors(se_ew, len(seg_p), detectors, cal_info)


def _score_ew_detectors(
    se_ew: np.ndarray,
    len_stream: int,
    detectors: dict[str, Any],
    cal_info: dict[str, tuple[float, float]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in DETECTORS:
        ws = _score_windows_det(detectors[name], se_ew)
        tp, tm = aggregate_vector_stream(ws[:, None], len_stream, C, S, "trailing")
        t_s = tp[tm, 0]
        th, _ = cal_info[name]
        out[name] = (t_s, (t_s > th).astype(np.int8))
    return out


def _paired_wilcoxon_vs_reltrans(
    df: pd.DataFrame, group_cols: list[str], metrics: list[str]
) -> list[dict[str, Any]]:
    """Stream-averaged paired Wilcoxon tests of each detector against RelTrans."""
    if df.empty:
        return []
    s_avg = df.groupby(group_cols + ["detector", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    grp_iter = [("", s_avg)] if not group_cols else list(s_avg.groupby(group_cols))
    for grp_key, g in grp_iter:
        base = g[g["detector"] == "RelTrans"].set_index("stream")
        if base.empty:
            continue
        grp_meta = (
            {c: v for c, v in zip(group_cols, grp_key if isinstance(grp_key, tuple) else (grp_key,))}
            if group_cols
            else {}
        )
        for det in DETECTORS:
            if det == "RelTrans":
                continue
            cand = g[g["detector"] == det].set_index("stream")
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
                if np.all(np.abs(diff) < 1e-12):
                    pval = 1.0
                else:
                    pval = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                rows.append(
                    {
                        **grp_meta,
                        "detector": det,
                        "metric": col,
                        "n_streams": int(len(a)),
                        "det_mean": float(np.mean(a)),
                        "reltrans_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)),
                        "p_wilcoxon": pval,
                    }
                )
    return rows


def _build_summary(
    drift_df: pd.DataFrame, absorb_df: pd.DataFrame, real_df: pd.DataFrame
) -> dict[str, Any]:
    """Aggregate stream-averaged summaries and paired Wilcoxon contrasts."""
    drift_summary = []
    if not drift_df.empty:
        s_d = drift_df.groupby(["mode", "detector", "stream"], as_index=False).mean(numeric_only=True)
        agg_d = s_d.groupby(["mode", "detector"], as_index=False).agg(
            post_fpr=("post_fpr", "mean"),
            post_fpr_med=("post_fpr", "median"),
            transient_fpr=("transient_fpr", "mean"),
            steady_fpr=("steady_fpr", "mean"),
            recovery_steps=("recovery_steps", "mean"),
            recovery_steps_med=("recovery_steps", "median"),
            fault_er=("fault_er", "mean"),
            fault_delay=("fault_delay", "mean"),
        )
        drift_summary = agg_d.to_dict("records")

    absorb_summary = []
    if not absorb_df.empty:
        s_a = absorb_df.groupby(["duration", "amplitude", "detector", "stream"], as_index=False).mean(
            numeric_only=True
        )
        absorb_summary = (
            s_a.groupby(["duration", "amplitude", "detector"], as_index=False)
            .mean(numeric_only=True)
            .to_dict("records")
        )

    real_summary = []
    if not real_df.empty:
        s_r = real_df.groupby(["detector", "stream"], as_index=False).mean(numeric_only=True)
        agg_r = s_r.groupby("detector", as_index=False).agg(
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
        real_summary = agg_r.to_dict("records")

    return {
        "drift_means": drift_summary,
        "absorption_means": absorb_summary,
        "real_telemetry_means": real_summary,
        "wilcoxon_real": _paired_wilcoxon_vs_reltrans(
            real_df, [], ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
        ),
        "wilcoxon_drift": _paired_wilcoxon_vs_reltrans(
            drift_df, ["mode"], ["post_fpr", "steady_fpr", "recovery_steps", "fault_er"]
        ),
        "wilcoxon_absorb_l600": _paired_wilcoxon_vs_reltrans(
            absorb_df[absorb_df["duration"] == 600] if not absorb_df.empty else absorb_df,
            ["amplitude"],
            ["late_half_recall", "full_recall", "absorption_drop"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-4 BTSP ablation benchmark on 19 dev streams.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--max-streams", type=int, default=None)
    parser.add_argument("--out-prefix", type=str, default="reports/btsp_ablation")
    args = parser.parse_args()

    out_prefix = ROOT / args.out_prefix
    out_drift = Path(f"{out_prefix}_drift.csv")
    out_absorb = Path(f"{out_prefix}_absorb.csv")
    out_real = Path(f"{out_prefix}_real.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    drift_rows: list[dict[str, Any]] = pd.read_csv(out_drift).to_dict("records") if out_drift.exists() else []
    absorb_rows: list[dict[str, Any]] = pd.read_csv(out_absorb).to_dict("records") if out_absorb.exists() else []
    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []

    done_drift = {(str(r["stream"]), int(r["seed"])) for r in drift_rows}
    done_absorb = {(str(r["stream"]), int(r["seed"])) for r in absorb_rows}
    done_real = {(str(r["stream"]), int(r["seed"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = load_streams_19()
    if args.max_streams is not None:
        streams = streams[: args.max_streams]
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        need = [
            sd
            for sd in args.seeds
            if (s_key, sd) not in done_drift or (s_key, sd) not in done_absorb or (s_key, sd) not in done_real
        ]
        if not need:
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
        has_synth_seg = len(seg_all) >= 2000
        t_shift = W + 128
        t_fault_drift = min(t_shift + 800, len(seg_all) - 256)
        t_fault_abs = W + 128

        for sd in need:
            torch.manual_seed(sd)
            np.random.seed(sd)
            cfg_l = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
            m_lite = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
            assert isinstance(m_lite, LaminarJEPAModel)
            _fast_val_checkpoint_train(m_lite, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
            m_lite.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
            post_raw, post_white = m_lite.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)

            sel_end = int(sp["n_sel_w"])
            sel_raw, sel_white = post_raw[max(0, sel_end - 2048) : sel_end], post_white[max(0, sel_end - 2048) : sel_end]
            q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
            va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
            va_ew, _ = stabilize_whitened_subblocks(va_white, va_white[:2], va_raw, va_raw[:2], n_cal_w, q_white, q_raw)
            q_ew, _ = stabilize_whitened_subblocks(q_white, va_white[:2], q_raw, va_raw[:2], n_cal_w, q_white, q_raw)
            sel_ew, _ = stabilize_whitened_subblocks(sel_white, va_white[:2], sel_raw, va_raw[:2], n_cal_w, q_white, q_raw)

            detectors = _build_fitted_detectors(sel_ew, q_ew)
            cal_info = _calibrate_detectors(detectors, va_ew, n_cal_w, len_va)

            if has_synth_seg and (s_key, sd) not in done_drift:
                valid_base = np.arange(W - 1, len(seg_all))
                for m_idx, mode in enumerate(DRIFT_MODES):
                    rng_d = np.random.default_rng([sd, idx, m_idx])
                    seg_d = _apply_extended_drift(seg_all, mode, t_shift, rng_d)
                    res_clean = _score_segment(
                        m_lite, seg_d, va_raw, va_white, q_raw, q_white, n_cal_w, detectors, cal_info
                    )

                    rng_f = np.random.default_rng([sd, idx, m_idx, 999])
                    seg_df, f0, f1 = _inject_fault(seg_d, t_fault_drift, dur=128, amp=2.5, rng=rng_f)
                    res_fault = _score_segment(
                        m_lite, seg_df, va_raw, va_white, q_raw, q_white, n_cal_w, detectors, cal_info
                    )

                    post_m = valid_base >= t_shift
                    trans_m = (valid_base >= t_shift) & (valid_base < t_shift + W)
                    steady_m = valid_base >= (t_shift + W)
                    f_mask = (valid_base >= f0) & (valid_base < f1)
                    f_rel_s = int(np.flatnonzero(f_mask)[0])
                    f_rel_e = int(np.flatnonzero(f_mask)[-1]) + 1

                    for det in DETECTORS:
                        _, pred_d = res_clean[det]
                        _, pred_df = res_fault[det]
                        er_f, dl_f = _fast_event_stats([(f_rel_s, f_rel_e)], pred_df)
                        drift_rows.append(
                            {
                                "stream": s_key,
                                "dataset": ds,
                                "k_channels": k_ch,
                                "seed": sd,
                                "mode": mode,
                                "detector": det,
                                "post_fpr": float(pred_d[post_m].mean()),
                                "transient_fpr": float(pred_d[trans_m].mean()),
                                "steady_fpr": float(pred_d[steady_m].mean()),
                                "recovery_steps": _recovery_steps(pred_d[post_m]),
                                "fault_er": float(er_f),
                                "fault_delay": float(dl_f) if np.isfinite(dl_f) else float("nan"),
                            }
                        )
                done_drift.add((s_key, sd))

            if has_synth_seg and (s_key, sd) not in done_absorb:
                valid_base = np.arange(W - 1, len(seg_all))
                for l_idx, dur in enumerate(ABSORB_DURATIONS):
                    if t_fault_abs + dur + 64 >= len(seg_all):
                        continue
                    for a_idx, amp in enumerate(ABSORB_AMPS):
                        rng_a = np.random.default_rng([sd, idx, l_idx, a_idx, 777])
                        seg_a, f0, f1 = _inject_fault(seg_all, t_fault_abs, dur=dur, amp=amp, rng=rng_a)
                        res_a = _score_segment(
                            m_lite, seg_a, va_raw, va_white, q_raw, q_white, n_cal_w, detectors, cal_info
                        )
                        f_idx = np.flatnonzero((valid_base >= f0) & (valid_base < f1))
                        half = len(f_idx) // 2
                        early_idx, late_idx = f_idx[:half], f_idx[half:]
                        for det in DETECTORS:
                            _, pred_a = res_a[det]
                            er_a, _ = _fast_event_stats([(int(f_idx[0]), int(f_idx[-1]) + 1)], pred_a)
                            rec_early = float(pred_a[early_idx].mean())
                            rec_late = float(pred_a[late_idx].mean())
                            absorb_rows.append(
                                {
                                    "stream": s_key,
                                    "dataset": ds,
                                    "seed": sd,
                                    "duration": int(dur),
                                    "amplitude": float(amp),
                                    "detector": det,
                                    "fault_er": float(er_a),
                                    "full_recall": float(pred_a[f_idx].mean()),
                                    "early_half_recall": rec_early,
                                    "late_half_recall": rec_late,
                                    "absorption_drop": rec_early - rec_late,
                                }
                            )
                done_absorb.add((s_key, sd))

            if (s_key, sd) not in done_real:
                te_raw, te_white = m_lite.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
                _, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
                res_real = _score_ew_detectors(te_ew, len_test, detectors, cal_info)
                y_tl = y[W - 1 :] if len(y) > W - 1 else y
                segs = _fast_segs(y_tl)
                pos = y_tl > 0.5
                nom = ~pos
                for det in DETECTORS:
                    t_s, pred = res_real[det]
                    if len(t_s) != len(y_tl):
                        raise RuntimeError(f"Timeline length mismatch on {s_key}: {len(t_s)} vs {len(y_tl)}")
                    pauc = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
                    tp_cnt = int(np.sum((pred > 0) & pos))
                    fp_cnt = int(np.sum((pred > 0) & nom))
                    fn_cnt = int(np.sum((pred == 0) & pos))
                    f1 = float(2 * tp_cnt / (2 * tp_cnt + fp_cnt + fn_cnt)) if (2 * tp_cnt + fp_cnt + fn_cnt) > 0 else 0.0
                    er, dl = _fast_event_stats(segs, pred)
                    _, hold_fpr = cal_info[det]
                    real_rows.append(
                        {
                            "stream": s_key,
                            "dataset": ds,
                            "k_channels": k_ch,
                            "seed": sd,
                            "detector": det,
                            "exact_pauc_05": float(pauc["exact_pauc_05"]),
                            "exact_pauc_01": float(pauc["exact_pauc_01"]),
                            "event_recall": float(er),
                            "f1": f1,
                            "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                            "hold_fpr": float(hold_fpr),
                            "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                        }
                    )
                done_real.add((s_key, sd))

            del m_lite
        atomic_write_csv(pd.DataFrame(drift_rows), out_drift)
        atomic_write_csv(pd.DataFrame(absorb_rows), out_absorb)
        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        print(f"[BTSP-ABL {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary = _build_summary(pd.DataFrame(drift_rows), pd.DataFrame(absorb_rows), pd.DataFrame(real_rows))
    atomic_write_json(summary, out_json)
    print(f"[BTSP-ABL] Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
