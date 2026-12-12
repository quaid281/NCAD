#!/usr/bin/env python3
"""R8 Controlled Chronological Drift & Sustained Fault-Absorption Benchmark (19 Dev Streams x 3 Seeds).

Part B1 (Controlled Drift Regimes + Post-Drift Fault Detection):
  Compares 6 same-checkpoint detectors at matched p99.5 across 5 regimes:
    - Clean_Nominal       : Unperturbed nominal segment
    - Mean_Drift          : Linear +1.5*sigma mean ramp over 1,500 steps (25% active channels)
    - Covariance_Drift    : 45-deg orthogonal Givens rotation + sign-flip on correlated pairs
    - Variance_Drift      : Linear amplitude scaling 1.0x -> 2.0x over 1,500 steps (25% active channels)
    - Abrupt_Regime_Step  : Sudden +1.5*sigma operating step (25% active channels)
  Runs both (a) fault-free drift to measure FPR (overall, transient, steady) and recovery time,
  and (b) drift + injected correlation-breaking fault burst (L=128, +2.5*sigma) at t_shift + 800
  to measure post-drift fault ER and detection delay.

Part B2 (Sustained Fault Absorption Grid):
  Injects sustained faults (duration L in {64, 256, 600} x amplitude A in {1.0, 2.0, 3.0} sigma)
  and measures onset ER, full-span recall, early-half recall, late-half recall, and absorption drop.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import load_streams_19
from scripts.reviewer_analyses.ramp_severity_sweep import longest_nominal_run
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series
from scripts.run_laminar_paired_benchmarks import (
    C, S, W, _fast_val_checkpoint_train, _standardize_arrays, load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.r8_revision.mspc_and_calib import fit_eval_mspc_controls
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_dials, _fast_event_stats, _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.engine.trainer import build_ts_jepa_model
from src.models.laminar_lite import LaminarJEPALiteModel
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

DRIFT_MODES = (
    "Clean_Nominal",
    "Mean_Drift",
    "Covariance_Drift",
    "Variance_Drift",
    "Abrupt_Regime_Step",
)
ABSORB_DURATIONS = (64, 256, 600)
ABSORB_AMPS = (1.0, 2.0, 3.0)
DETECTORS = (
    "Lite_ZCA_Softmax",
    "Lite_Binary_Quorum",
    "Lite_128Dial_RelTrans",
    "Lite_128Dial_Unclamped_EWMA",
    "MSPC_MEWMA_lam0015",
    "MSPC_CUSUM_k05_Max",
)


def _active_subset(seg_std: np.ndarray, t_ref: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    act = np.flatnonzero(np.std(seg_std[:t_ref], axis=0) > 1e-4)
    if len(act) == 0:
        act = np.arange(seg_std.shape[1])
    n_sub = max(1, int(np.ceil(0.25 * len(act))))
    return act, rng.choice(act, size=n_sub, replace=False)


def _apply_drift(seg_std: np.ndarray, mode: str, t_shift: int, rng: np.random.Generator) -> np.ndarray:
    """Apply controlled chronological drift starting at `t_shift` on standardized `[T, K]` data."""
    out = seg_std.copy()
    t_len = len(out)
    if mode == "Clean_Nominal":
        return out
    act, ch_sub = _active_subset(seg_std, t_shift, rng)
    if mode == "Mean_Drift":
        span = min(1500, t_len - t_shift)
        ramp = np.linspace(0.0, 1.5, span, dtype=np.float32)[:, None]
        out[t_shift : t_shift + span, ch_sub] += ramp
        if t_shift + span < t_len:
            out[t_shift + span :, ch_sub] += 1.5
    elif mode == "Covariance_Drift":
        if len(act) >= 2:
            pairs = act[: min(4, 2 * (len(act) // 2))]
            theta = np.deg2rad(45.0)
            rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
            for p in range(0, len(pairs), 2):
                c0, c1 = pairs[p], pairs[p + 1]
                pair_post = out[t_shift:, [c0, c1]].copy()
                pair_post[:, 1] = -pair_post[:, 1]
                out[t_shift:, [c0, c1]] = pair_post @ rot.T
        else:
            out[t_shift:, ch_sub] *= -1.0
    elif mode == "Variance_Drift":
        mu = out[:t_shift, ch_sub].mean(axis=0, keepdims=True)
        span = min(1500, t_len - t_shift)
        scale = np.linspace(1.0, 2.0, span, dtype=np.float32)[:, None]
        out[t_shift : t_shift + span, ch_sub] = mu + scale * (out[t_shift : t_shift + span, ch_sub] - mu)
        if t_shift + span < t_len:
            out[t_shift + span :, ch_sub] = mu + 2.0 * (out[t_shift + span :, ch_sub] - mu)
    elif mode == "Abrupt_Regime_Step":
        out[t_shift:, ch_sub] += 1.5
    else:
        raise ValueError(f"Unknown drift mode: {mode}")
    return out


def _inject_fault(
    seg_std: np.ndarray, t_fault: int, dur: int, amp: float, rng: np.random.Generator
) -> tuple[np.ndarray, int, int]:
    """Inject localized alternating-sign fault burst `[t_fault, t_end)` on 25% active channels."""
    out = seg_std.copy()
    _, ch_sub = _active_subset(seg_std, max(W, t_fault), rng)
    t_end = min(len(out), t_fault + dur)
    signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(len(ch_sub))], dtype=np.float32)
    out[t_fault:t_end, ch_sub] += float(amp) * signs[None, :]
    return out, t_fault, t_end


def _recovery_steps(pred_post: np.ndarray, win: int = 64, target_fpr: float = 0.02) -> float:
    """Steps after `t_shift` until rolling `win`-step alarm rate drops <= `target_fpr`."""
    if len(pred_post) < win:
        return 0.0 if float(pred_post.mean()) <= target_fpr else float(len(pred_post))
    csum = np.concatenate([[0.0], np.cumsum(pred_post, dtype=np.float64)])
    roll = (csum[win:] - csum[:-win]) / float(win)
    ok = np.flatnonzero(roll <= target_fpr)
    return float(ok[0]) if len(ok) > 0 else float(len(pred_post))


def _score_all_detectors(
    m_lite: LaminarJEPALiteModel,
    seg_p: np.ndarray,
    va_raw: np.ndarray,
    va_white: np.ndarray,
    va_ew: np.ndarray,
    q_raw: np.ndarray,
    q_white: np.ndarray,
    q_ew: np.ndarray,
    sel_ew: np.ndarray,
    panel_rel: RelationalTransitionDialPanel,
    n_cal_w: int,
    len_va: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Score one perturbed segment across all 6 frozen-checkpoint detectors."""
    seg_w = DataLoader.create_windows(seg_p, W, step=1, copy=False)
    sr, sw = m_lite.extract_raw_and_whitened_residuals(seg_w, context_len=C, batch_size=1024)
    _, se_ew = stabilize_whitened_subblocks(va_white, sw, va_raw, sr, n_cal_w, q_white, q_raw)

    # Trailing stream scores for 5 continuous rules + binary quorum
    y_dummy = np.zeros(len(seg_p), dtype=np.int64)
    res_q = _eval_dials(va_ew, se_ew, n_cal_w, len_va, len(seg_p), y_dummy, True, False, S)["trailing"]
    th_q = _rate_threshold(res_q["cal"], 0.005)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Lite_Binary_Quorum": (res_q["test"], (res_q["test"] > th_q).astype(np.int8)),
    }

    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Lite_ZCA_Softmax": (
            saliency_rms_np(va_ew.reshape(len(va_ew), -1)),
            saliency_rms_np(se_ew.reshape(len(se_ew), -1)),
        ),
        "Lite_128Dial_RelTrans": (
            np.concatenate([panel_rel.score_windows(va_ew[:n_cal_w]), panel_rel.score_windows(va_ew[n_cal_w:])]),
            panel_rel.score_windows(se_ew),
        ),
    }
    mspc = fit_eval_mspc_controls(sel_ew, q_ew, va_ew, se_ew, n_cal_w)
    for k in ("Lite_128Dial_Unclamped_EWMA", "MSPC_MEWMA_lam0015", "MSPC_CUSUM_k05_Max"):
        pairs[k] = mspc[k]

    for mname, ws_pair in pairs.items():
        v_s, t_s, _ = _series(ws_pair, len_va, len(seg_p), "trailing")
        c_s = v_s[: len(v_s) // 2]
        th = _rate_threshold(c_s, 0.005)
        out[mname] = (t_s, (t_s > th).astype(np.int8))
    return out


def main() -> None:
    rep = ROOT / "reports"
    out_drift = rep / "r8_controlled_drift.csv"
    out_absorb = rep / "r8_fault_absorption.csv"
    out_json = rep / "r8_drift_absorption_summary.json"

    drift_rows: list[dict[str, Any]] = pd.read_csv(out_drift).to_dict("records") if out_drift.exists() else []
    absorb_rows: list[dict[str, Any]] = pd.read_csv(out_absorb).to_dict("records") if out_absorb.exists() else []
    done_drift = {(str(r["stream"]), int(r["seed"])) for r in drift_rows}
    done_absorb = {(str(r["stream"]), int(r["seed"])) for r in absorb_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = load_streams_19()
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        need = [sd for sd in SEEDS_3 if (s_key, sd) not in done_drift or (s_key, sd) not in done_absorb]
        if not need:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"]
        len_va = sp["len_va"]
        n_cal_w = len(va_w) // 2
        k_ch = int(train.shape[1])

        # Longest clean segment (prefer test nominal run, fallback to train tail if short)
        n_tot = len(train)
        n_fit = n_tot - int(n_tot * 0.35) - max(416, int(n_tot * 0.22))
        s0, n_run = longest_nominal_run(y)
        raw_seg = test[s0 : s0 + min(n_run, 4200)] if n_run >= 2200 else train[-min(len(train), 3600) :]
        _, seg_all = _standardize_arrays(train[:n_fit], raw_seg)
        if len(seg_all) < 2000:
            print(f"[R8-DRIFT] Skipping {s_key} (clean segment {len(seg_all)} < 2000)", flush=True)
            continue
        t_shift = W + 128
        t_fault_drift = min(t_shift + 800, len(seg_all) - 256)
        t_fault_abs = W + 128

        for sd in need:
            torch.manual_seed(sd)
            np.random.seed(sd)
            cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
            m_lite = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
            assert isinstance(m_lite, LaminarJEPALiteModel)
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
            panel_rel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)

            valid_base = np.arange(W - 1, len(seg_all))

            # Part B1: Controlled drift + post-drift fault injection
            if (s_key, sd) not in done_drift:
                for m_idx, mode in enumerate(DRIFT_MODES):
                    rng_d = np.random.default_rng([sd, idx, m_idx])
                    seg_d = _apply_drift(seg_all, mode, t_shift, rng_d)
                    res_clean = _score_all_detectors(
                        m_lite, seg_d, va_raw, va_white, va_ew, q_raw, q_white, q_ew, sel_ew, panel_rel, n_cal_w, len_va
                    )

                    rng_f = np.random.default_rng([sd, idx, m_idx, 999])
                    seg_df, f0, f1 = _inject_fault(seg_d, t_fault_drift, dur=128, amp=2.5, rng=rng_f)
                    res_fault = _score_all_detectors(
                        m_lite, seg_df, va_raw, va_white, va_ew, q_raw, q_white, q_ew, sel_ew, panel_rel, n_cal_w, len_va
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

            # Part B2: Sustained fault absorption grid (duration x amplitude)
            if (s_key, sd) not in done_absorb:
                for l_idx, dur in enumerate(ABSORB_DURATIONS):
                    if t_fault_abs + dur + 64 >= len(seg_all):
                        continue
                    for a_idx, amp in enumerate(ABSORB_AMPS):
                        rng_a = np.random.default_rng([sd, idx, l_idx, a_idx, 777])
                        seg_a, f0, f1 = _inject_fault(seg_all, t_fault_abs, dur=dur, amp=amp, rng=rng_a)
                        res_a = _score_all_detectors(
                            m_lite, seg_a, va_raw, va_white, va_ew, q_raw, q_white, q_ew, sel_ew, panel_rel, n_cal_w, len_va
                        )
                        f_mask = (valid_base >= f0) & (valid_base < f1)
                        f_idx = np.flatnonzero(f_mask)
                        half = len(f_idx) // 2
                        early_idx, late_idx = f_idx[:half], f_idx[half:]
                        for det in DETECTORS:
                            _, pred_a = res_a[det]
                            er_a, _ = _fast_event_stats([(int(f_idx[0]), int(f_idx[-1]) + 1)], pred_a)
                            rec_full = float(pred_a[f_idx].mean())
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
                                    "full_recall": rec_full,
                                    "early_half_recall": rec_early,
                                    "late_half_recall": rec_late,
                                    "absorption_drop": rec_early - rec_late,
                                }
                            )
                done_absorb.add((s_key, sd))

            del m_lite
        atomic_write_csv(pd.DataFrame(drift_rows), out_drift)
        atomic_write_csv(pd.DataFrame(absorb_rows), out_absorb)
        print(f"[R8-DRIFT {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_d = pd.DataFrame(drift_rows)
    df_a = pd.DataFrame(absorb_rows)
    d_sum = (
        df_d.groupby(["mode", "detector", "stream"], as_index=False)
        .mean(numeric_only=True)
        .groupby(["mode", "detector"], as_index=False)
        .mean(numeric_only=True)
        .to_dict("records")
    )
    a_sum = (
        df_a.groupby(["duration", "amplitude", "detector", "stream"], as_index=False)
        .mean(numeric_only=True)
        .groupby(["duration", "amplitude", "detector"], as_index=False)
        .mean(numeric_only=True)
        .to_dict("records")
    )
    atomic_write_json({"drift_means": d_sum, "absorption_means": a_sum}, out_json)
    print(f"[R8-DRIFT] Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
