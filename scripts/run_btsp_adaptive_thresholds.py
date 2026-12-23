#!/usr/bin/env python3
"""BTSP Experiment #8: Fixed vs. Strictly Causal Adaptive Thresholds on Pooled-35.

Evaluates 5 models across Pooled-35 (act11 + rem24, 35 streams x 3 seeds):
  1. ``Frozen_NeuralBTSP``  (CA_NeuralBTSP_V2 with plasticity disabled)
  2. ``Lite_RelTrans``      (LaminarJEPAModel Lite + RelationalTransitionDialPanel)
  3. ``OnlineLOO_NLMS``     (classical online LOO NLMS)
  4. ``NeuralBTSP_V1``      (global TwoPopNeuralBTSPModel)
  5. ``CA_NeuralBTSP_V2``   (cell-autonomous NeuralBTSP V2)

Each model is evaluated under 3 threshold rules on the identical causal score series:
  - ``Fixed_p995``       : static X_cal 99.5th percentile
  - ``Adaptive_Gated``   : strictly causal ``StreamingQuantileCalibrator`` (q=0.005,
                           window_size=2000, step=16, gated=True, max_consecutive_gated=200,
                           fallback_threshold=1e-6)
  - ``Adaptive_Ungated`` : strictly causal ``StreamingQuantileCalibrator`` (q=0.005,
                           window_size=2000, step=16, gated=False, fallback_threshold=1e-6)

Avoids both StreamingQuantileCalibrator traps:
  1. Uses ``cal.current_threshold_`` (previous step) to threshold ``s_t`` BEFORE calling
     ``cal.update(s_t)`` (zero same-step lookahead).
  2. Sets ``fallback_threshold=1e-6`` (removing the hard 1.0 minimum floor).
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

import src.models  # noqa: F401
from src.config import CSMConfig
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.laminar_jepa import LaminarJEPAModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import OnlineLOO_NLMS
from src.scoring.laminar_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel
from src.scoring.streaming_calibrator import StreamingQuantileCalibrator
from src.engine.trainer import build_ts_jepa_model

from scripts.run_laminar_paired_benchmarks import C, S, W, _fast_val_checkpoint_train, load_stream
from scripts.run_tnnls_r2_ca_isolation import _latency_budget_rates, _point_f1
from scripts.run_tnnls_reviewer_controls import _dataset_clustered_bootstrap
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

MODELS: tuple[str, ...] = (
    "Frozen_NeuralBTSP",
    "Lite_RelTrans",
    "OnlineLOO_NLMS",
    "NeuralBTSP_V1",
    "CA_NeuralBTSP_V2",
)
RULES: tuple[str, ...] = ("Fixed_p995", "Adaptive_Gated", "Adaptive_Ungated")


def causal_streaming_thresholds(
    cal_scores: np.ndarray,
    stream_scores: np.ndarray,
    *,
    q: float = 0.005,
    window_size: int = 2000,
    step: int = 16,
    gated: bool = True,
    max_consecutive_gated: int | None = 200,
    fallback_threshold: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run ``StreamingQuantileCalibrator`` strictly causally: score ``s_t`` against ``theta_{t-1}``."""
    cal = StreamingQuantileCalibrator(
        q=q,
        window_size=window_size,
        method="trailing_window",
        step=step,
        min_periods=30,
        gated=gated,
        gate_multiplier=1.0,
        max_consecutive_gated=max_consecutive_gated,
        fallback_threshold=fallback_threshold,
    ).fit(cal_scores)
    arr = np.asarray(stream_scores, dtype=np.float64).ravel()
    thr = np.empty(len(arr), dtype=np.float64)
    for i in range(len(arr)):
        thr[i] = cal.current_threshold_  # strictly pre-observation threshold theta_{t-1}
        cal.update(float(arr[i]))
    return thr, cal.get_diagnostics()


def evaluate_all_rules(
    model_name: str,
    cal_pt: np.ndarray,
    hold_pt: np.ndarray,
    te_pt: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate Fixed_p995, Adaptive_Gated, and Adaptive_Ungated on identical trailing point scores."""
    cal_c = np.nan_to_num(cal_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    hold_c = np.nan_to_num(hold_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    te_c = np.nan_to_num(te_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    pauc = exact_pauc_er(te_c.astype(np.float32), y_tl, segs, max_fprs=(0.05, 0.01))
    th_fixed = float(_rate_threshold(cal_c, 0.005))

    rows: list[dict[str, Any]] = []
    for rule in RULES:
        if rule == "Fixed_p995":
            thr_h = np.full(len(hold_c), th_fixed, dtype=np.float64)
            thr_t = np.full(len(te_c), th_fixed, dtype=np.float64)
            gated_frac = 0.0
        elif rule == "Adaptive_Gated":
            thr_h, _ = causal_streaming_thresholds(cal_c, hold_c, gated=True)
            thr_t, diag = causal_streaming_thresholds(cal_c, te_c, gated=True)
            gated_frac = float(diag["gated_points"]) / float(max(len(te_c), 1))
        else:
            thr_h, _ = causal_streaming_thresholds(cal_c, hold_c, gated=False)
            thr_t, _ = causal_streaming_thresholds(cal_c, te_c, gated=False)
            gated_frac = 0.0

        pred = (te_c > thr_t).astype(np.int8)
        er, mean_delay = _fast_event_stats(segs, pred)
        lat = _latency_budget_rates(segs, pred)
        n_ev = len(segs)
        n_det = int(sum(1 for gs, ge in segs if np.any(pred[gs:ge] > 0)))
        rows.append(
            {
                **meta,
                "model": model_name,
                "rule": rule,
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er),
                "f1": _point_f1(pred, pos, nom),
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "hold_fpr": float(np.mean(hold_c > thr_h)) if len(hold_c) else float("nan"),
                "mean_delay": float(mean_delay) if np.isfinite(mean_delay) else float("nan"),
                "det_le64": lat["det_le64"],
                "det_le128": lat["det_le128"],
                "n_events": int(n_ev),
                "n_missed": int(n_ev - n_det),
                "mean_thr_test": float(np.mean(thr_t)) if len(thr_t) else float("nan"),
                "gated_frac": gated_frac,
            }
        )
    return rows


def _fit_score_lite_reltrans(
    sp: dict[str, Any], k_ch: int, seed: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Laminar-JEPA-Lite + RelationalTransitionDialPanel identically to r9_factorial."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg_l = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
    m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
    assert isinstance(m_l, LaminarJEPAModel)
    _fast_val_checkpoint_train(m_l, sp["tr_w"], sp["val_mon_w"], cfg_l, device, epochs=12, patience=4)
    m_l.fit_resolvent_whitening(sp["tr_w"], context_len=C, batch_size=512)
    rl_p, wl_p = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
    rl_t, wl_t = m_l.extract_raw_and_whitened_residuals(sp["te_w"], context_len=C, batch_size=1024)
    del m_l

    va_w = sp["va_w"]
    n_cal_w = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - 2048), sel_end)
    q_sl = slice(sp["q_start"], sp["q_end"])
    va_sl = slice(sp["offset_va"], None)

    va_ew, te_ew = stabilize_whitened_subblocks(wl_p[va_sl], wl_t, rl_p[va_sl], rl_t, n_cal_w, wl_p[q_sl], rl_p[q_sl])
    q_ew, _ = stabilize_whitened_subblocks(wl_p[q_sl], wl_p[va_sl][:2], rl_p[q_sl], rl_p[va_sl][:2], n_cal_w, wl_p[q_sl], rl_p[q_sl])
    sel_ew, _ = stabilize_whitened_subblocks(wl_p[sel_sl], wl_p[va_sl][:2], rl_p[sel_sl], rl_p[va_sl][:2], n_cal_w, wl_p[q_sl], rl_p[q_sl])

    panel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    va_s = panel.score_windows(va_ew).astype(np.float32)
    te_s = panel.score_windows(te_ew).astype(np.float32)
    v_pt, t_pt, _ = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
    h = len(v_pt) // 2
    return v_pt[:h], v_pt[h + S :], t_pt


def _build_summary(df: pd.DataFrame) -> dict[str, Any]:
    metrics = ("exact_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr", "det_le64", "n_missed")
    s_avg = df.groupby(["model", "rule", "dataset", "stream"], as_index=False)[list(metrics)].mean()
    summary_rows: list[dict[str, Any]] = []
    for (m, r), g in s_avg.groupby(["model", "rule"]):
        rec: dict[str, Any] = {"model": m, "rule": r, "n_streams": int(len(g))}
        for col in metrics:
            rec[col] = float(g[col].mean())
        rec["test_fpr_p95"] = float(np.percentile(g["test_fpr"], 95.0))
        summary_rows.append(rec)

    contrasts: list[dict[str, Any]] = []
    for m in MODELS:
        for adapt_rule in ("Adaptive_Gated", "Adaptive_Ungated"):
            a = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == adapt_rule)].set_index("stream")
            b = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == "Fixed_p995")].set_index("stream")
            common = a.index.intersection(b.index)
            if len(common) < 2:
                continue
            ds_v = a.loc[common, "dataset"].astype(str).to_numpy()
            for col in ("event_recall", "f1", "test_fpr", "hold_fpr", "det_le64"):
                diff = (a.loc[common, col] - b.loc[common, col]).to_numpy(dtype=np.float64)
                p_w = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi, _, _, _ = _dataset_clustered_bootstrap(diff, ds_v, n_boot=2000, seed=42)
                contrasts.append(
                    {
                        "comparison": f"{m}: {adapt_rule} - Fixed_p995",
                        "metric": col,
                        "n_streams": int(len(common)),
                        "cand_mean": float(a.loc[common, col].mean()),
                        "base_mean": float(b.loc[common, col].mean()),
                        "diff_mean": float(np.mean(diff)),
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "p_wilcoxon": p_w,
                    }
                )
    return {"n_streams": int(s_avg["stream"].nunique()), "n_seeds": int(df["seed"].nunique()), "summary": summary_rows, "contrasts": contrasts}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="BTSP Experiment #8: Fixed vs. Adaptive Streaming Quantile Thresholds.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-prefix", type=str, default="reports/btsp_adaptive_thresholds_pooled35")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_csv = ROOT / f"{args.out_prefix}.csv"
    out_json = ROOT / f"{args.out_prefix}.json"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "Fixed_p995"}

    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if args.limit > 0:
        streams = streams[: args.limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, m) not in done for sd in args.seeds for m in MODELS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        nlms_scores = None
        if any((s_key, sd, "OnlineLOO_NLMS") not in done for sd in args.seeds):
            nlms = OnlineLOO_NLMS(input_dim=k_ch)
            nlms.fit(tr_w, sel_w, q_w)
            nlms_scores = _to_trailing_points(
                nlms.score_block(cal_w)[0], nlms.score_block(hold_w)[0], nlms.score_block(te_w)[0], len_va, len_test
            )

        for sd in args.seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            if nlms_scores is not None and (s_key, sd, "OnlineLOO_NLMS") not in done:
                rows.extend(evaluate_all_rules("OnlineLOO_NLMS", *nlms_scores, y_tl, segs, pos, nom, meta))
                done.add((s_key, sd, "OnlineLOO_NLMS"))

            if (s_key, sd, "Lite_RelTrans") not in done:
                cal_lt, hold_lt, te_lt = _fit_score_lite_reltrans(sp, k_ch, sd, device)
                rows.extend(evaluate_all_rules("Lite_RelTrans", cal_lt, hold_lt, te_lt, y_tl, segs, pos, nom, meta))
                done.add((s_key, sd, "Lite_RelTrans"))

            need_btsp = [m for m in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2", "Frozen_NeuralBTSP") if (s_key, sd, m) not in done]
            if need_btsp:
                torch.manual_seed(sd)
                np.random.seed(sd)
                m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
                p2_v1 = 45 if "NeuralBTSP_V1" in need_btsp else 1
                m_v1.fit_two_phase(tr_w, sel_w, q_w, device, p1_epochs=30, p2_epochs=p2_v1, seed=sd)
                if "NeuralBTSP_V1" in need_btsp:
                    pts = _to_trailing_points(
                        m_v1.score_block(cal_w, True)[0], m_v1.score_block(hold_w, True)[0], m_v1.score_block(te_w, True)[0], len_va, len_test
                    )
                    rows.extend(evaluate_all_rules("NeuralBTSP_V1", *pts, y_tl, segs, pos, nom, meta))
                    done.add((s_key, sd, "NeuralBTSP_V1"))
                if any(m in need_btsp for m in ("CA_NeuralBTSP_V2", "Frozen_NeuralBTSP")):
                    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
                    m_v2.fit_two_phase(tr_w, sel_w, q_w, device, seed=sd, phase1_source=m_v1)
                    for mname, pl in (("CA_NeuralBTSP_V2", True), ("Frozen_NeuralBTSP", False)):
                        if mname not in need_btsp:
                            continue
                        pts = _to_trailing_points(
                            m_v2.score_block(cal_w, pl)[0], m_v2.score_block(hold_w, pl)[0], m_v2.score_block(te_w, pl)[0], len_va, len_test
                        )
                        rows.extend(evaluate_all_rules(mname, *pts, y_tl, segs, pos, nom, meta))
                        done.add((s_key, sd, mname))
                    del m_v2
                del m_v1

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[ADAPT-THR {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ({time.perf_counter() - t0:.1f}s)", flush=True)

    atomic_write_json(_build_summary(pd.DataFrame(rows)), out_json)
    print(f"[ADAPT-THR] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
