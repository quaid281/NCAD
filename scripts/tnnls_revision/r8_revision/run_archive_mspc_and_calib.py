#!/usr/bin/env python3
"""R8 Archive Audit: Parameter-Matched MSPC Controls, Calibration Reliability, W=320 Gap, and Magnitude Coupling.

Evaluates on ONE identical Laminar-JEPA-Lite checkpoint per (stream, seed) across all
118 untouched archive streams x 3 seeds {42, 123, 456}:
  1. `r8_archive_mspc_shard{i}.csv`: Anchor rules (`Lite_ZCA_Softmax`, `Lite_128Dial_RelTrans`)
     plus unclamped EWMA (`Lite_128Dial_Unclamped_EWMA`), Hotelling T^2, MEWMA (lam=0.015, 0.20,
     and 128-dial lam=0.015), and CUSUM (k=0.5 Max/Softmax, k=1.0 Max).
  2. `r8_archive_calib_shard{i}.csv`: Calibration reliability (`p99`, `p99.5`, `p99.9`, `p99.5_mbb90`,
     Sokal tau_int, N_eff, MBB 95% CI relative half-width) + whitened magnitude correlation stats.
  3. `r8_archive_cal_sweep_shard{i}.csv`: Calibration length sweep (`N_cal in {250, 500, 1000, 2000, 4000}`)
     quantifying threshold CI half-width and underestimation probability vs. sample size.
  4. `r8_archive_gap320_shard{i}.csv`: Widened `W=320` zero-sample-overlap gap verification on
     `Lite_128Dial_RelTrans` and `Lite_ZCA_Softmax`.
"""

from __future__ import annotations

import argparse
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

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _series
from scripts.run_laminar_paired_benchmarks import (
    C, S, W, _build_schedule, _fast_val_checkpoint_train, load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules, saliency_rms_np
from scripts.tnnls_revision.r8_revision.mspc_and_calib import (
    calibration_length_sweep,
    calibration_reliability_metrics,
    fit_eval_mspc_controls,
    whitened_magnitude_correlation_stats,
)
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_dials, _fast_segs, _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.config import CSMConfig
from src.engine.trainer import build_ts_jepa_model
from src.models.laminar_lite import LaminarJEPALiteModel
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def _run_one_stream_seed(
    ds: str,
    ch: str,
    seed: int,
    sp: dict[str, Any],
    y: np.ndarray,
    k_ch: int,
    t_nom: int,
    device: torch.device,
    mspc_rows: list[dict[str, Any]],
    calib_rows: list[dict[str, Any]],
    sweep_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
) -> None:
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
    m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
    assert isinstance(m_l, LaminarJEPALiteModel)
    _fast_val_checkpoint_train(m_l, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
    m_l.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
    post_raw, post_white = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
    te_raw, te_white = m_l.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
    del m_l

    sel_end = int(sp["n_sel_w"])
    sel_start = max(0, sel_end - 2048)
    sel_raw, sel_white = post_raw[sel_start:sel_end], post_white[sel_start:sel_end]
    q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
    va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, te_white[:2], q_raw, te_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, te_white[:2], sel_raw, te_raw[:2], n_cal_w, q_white, q_raw)

    res_lite = _eval_dials(va_ew, te_ew, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
    y_tl = res_lite["y_tl"]
    segs = _fast_segs(y_tl)
    meta = {"dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": seed, "n_cal": float(n_cal_w)}

    # 1. Anchor rules + MSPC controls
    panel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    rel_va = np.concatenate([panel.score_windows(va_ew[:n_cal_w]), panel.score_windows(va_ew[n_cal_w:])])
    rel_te = panel.score_windows(te_ew)
    soft_va = saliency_rms_np(va_ew.reshape(len(va_ew), -1))
    soft_te = saliency_rms_np(te_ew.reshape(len(te_ew), -1))

    score_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Lite_ZCA_Softmax": (soft_va, soft_te),
        "Lite_128Dial_RelTrans": (rel_va, rel_te),
    }
    score_pairs.update(fit_eval_mspc_controls(sel_ew, q_ew, va_ew, te_ew, n_cal_w))

    series_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mname, ws_pair in score_pairs.items():
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        c_, h_ = v_s[:h_s], v_s[h_s + S :]
        series_cache[mname] = (c_, h_, t_s)
        eval_curve_and_rules(meta, mname, c_, h_, t_s, y_tl, segs, seed, mspc_rows, include_spot=True)

    # 2. Calibration quantile reliability + whitened magnitude correlation stats
    corr_stats = whitened_magnitude_correlation_stats(np.concatenate([sel_ew, q_ew], axis=0))
    for mname in ("Lite_128Dial_RelTrans", "Lite_ZCA_Softmax"):
        c_, h_, t_ = series_cache[mname]
        rows_rel = calibration_reliability_metrics({**meta, **corr_stats}, mname, c_, h_, t_, y_tl, segs, seed, n_boot=200)
        calib_rows.extend(rows_rel)
        if len(va_ew) >= 1200:
            full_nom = np.concatenate([c_, h_])
            sweep_rows.extend(calibration_length_sweep(meta, mname, full_nom, seed))

    # 3. Widened W=320 zero-sample-overlap gap verification
    n_cal_320 = (len(va_raw) - W) // 2
    q_end_320 = sp["offset_va"] - W
    if n_cal_320 >= 100 and (len(va_raw) - n_cal_320 - W) >= 100 and (q_end_320 - (sp["n_sel_w"] + W)) >= 160:
        q_s320 = max(sp["n_sel_w"] + W, q_end_320 - 2048)
        sel_end_320 = max(0, min(sel_end, q_s320 - W))
        if sel_end_320 >= 96:
            qr_3, qw_3 = post_raw[q_s320:q_end_320], post_white[q_s320:q_end_320]
            sr_3, sw_3 = post_raw[max(0, sel_end_320 - 2048) : sel_end_320], post_white[max(0, sel_end_320 - 2048) : sel_end_320]
            va_ew_3, te_ew_3 = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_320, qw_3, qr_3)
            q_ew_3, _ = stabilize_whitened_subblocks(qw_3, te_white[:2], qr_3, te_raw[:2], n_cal_320, qw_3, qr_3)
            sel_ew_3, _ = stabilize_whitened_subblocks(sw_3, te_white[:2], sr_3, te_raw[:2], n_cal_320, qw_3, qr_3)

            p3 = RelationalTransitionDialPanel().fit(sel_ew_3, q_ew_3)
            r3_va = np.concatenate([p3.score_windows(va_ew_3[:n_cal_320]), p3.score_windows(va_ew_3[n_cal_320:])])
            r3_te = p3.score_windows(te_ew_3)
            s3_va = saliency_rms_np(va_ew_3.reshape(len(va_ew_3), -1))
            s3_te = saliency_rms_np(te_ew_3.reshape(len(te_ew_3), -1))

            for mname, (v_p, t_p) in (
                ("Lite_128Dial_RelTrans", (r3_va, r3_te)),
                ("Lite_ZCA_Softmax", (s3_va, s3_te)),
            ):
                v_3, t_3, _ = _series((v_p, t_p), len_va, len_test, "trailing")
                c3, h3 = v_3[:n_cal_320], v_3[n_cal_320 + W :]
                eval_curve_and_rules({**meta, "gap": 320}, mname, c3, h3, t_3, y_tl, segs, seed, gap_rows, include_spot=False)
                c64, h64, t64 = series_cache[mname]
                eval_curve_and_rules({**meta, "gap": 64}, mname, c64, h64, t64, y_tl, segs, seed, gap_rows, include_spot=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    args = ap.parse_args()

    rep = ROOT / "reports"
    suf = f"shard{args.shard_id}.csv" if args.num_shards > 1 else "smoke.csv"
    out_mspc = rep / f"r8_archive_mspc_{suf}"
    out_calib = rep / f"r8_archive_calib_{suf}"
    out_sweep = rep / f"r8_archive_cal_sweep_{suf}"
    out_gap = rep / f"r8_archive_gap320_{suf}"

    mspc_rows: list[dict[str, Any]] = pd.read_csv(out_mspc).to_dict("records") if out_mspc.exists() else []
    calib_rows: list[dict[str, Any]] = pd.read_csv(out_calib).to_dict("records") if out_calib.exists() else []
    sweep_rows: list[dict[str, Any]] = pd.read_csv(out_sweep).to_dict("records") if out_sweep.exists() else []
    gap_rows: list[dict[str, Any]] = pd.read_csv(out_gap).to_dict("records") if out_gap.exists() else []

    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]))
        for r in mspc_rows
        if r["model"] == "MSPC_Hotelling_T2" and r["rule"] == "cal0.005"
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        ch_s = str(ch)
        need = [sd for sd in SEEDS_3 if (ds, ch_s, sd) not in done]
        if not need:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        for sd in need:
            _run_one_stream_seed(ds, ch_s, sd, sp, y, k_ch, t_nom, device, mspc_rows, calib_rows, sweep_rows, gap_rows)
            done.add((ds, ch_s, sd))
        atomic_write_csv(pd.DataFrame(mspc_rows), out_mspc)
        atomic_write_csv(pd.DataFrame(calib_rows), out_calib)
        if sweep_rows:
            atomic_write_csv(pd.DataFrame(sweep_rows), out_sweep)
        if gap_rows:
            atomic_write_csv(pd.DataFrame(gap_rows), out_gap)
        print(f"[R8-ARCH S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch_s} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
