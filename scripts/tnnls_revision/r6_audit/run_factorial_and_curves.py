#!/usr/bin/env python3
"""R6 Single-Checkpoint Full Factorial + ER-vs-FPR Curves + Block-Permutation Audit.

Evaluates 9 clean aggregation cells on ONE identical Laminar-JEPA-Lite checkpoint
per (stream, seed) plus SpeculativeJEPA bank-ablation (NoBank vs. Bank) across all
118 untouched archive streams x 3 seeds {42, 123, 456}.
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _series, lite_bank_scores
from scripts.run_laminar_paired_benchmarks import (
    C, S, _build_schedule, _fast_val_checkpoint_train, _score_1d_windows, load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import (
    block_perm_hold_fpr, drop_top2_and_std_scores, eval_curve_and_rules, mh_envelope_np, saliency_rms_np,
)
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_dials, _fast_segs, _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3, _extract_sp_raw_3h
from src.config import CSMConfig
from src.engine.trainer import build_encoder, build_ts_jepa_model
from src.models.jepa.alien_jepas import SpeculativeJEPAModel
from src.models.laminar_lite import LaminarJEPALiteModel
from src.scoring.circuit_breaker_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.laminar_lite_panel import build_position_drift_dials


def _run_one(
    ds: str, ch: str, seed: int, sp: dict[str, Any], y: np.ndarray, k_ch: int, t_nom: int,
    device: torch.device, rows: list[dict[str, Any]], perm_rows: list[dict[str, Any]],
) -> None:
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    # 1. Laminar-JEPA-Lite single checkpoint -> 9 factorial aggregation cells
    torch.manual_seed(seed); np.random.seed(seed)
    cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
    m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
    assert isinstance(m_l, LaminarJEPALiteModel)
    _fast_val_checkpoint_train(m_l, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
    m_l.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
    post_raw, post_white = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
    te_raw, te_white = m_l.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
    del m_l

    q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
    va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)

    res_lite = _eval_dials(va_ew, te_ew, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
    y_tl = res_lite["y_tl"]
    segs = _fast_segs(y_tl)
    win_norm = np.sqrt(np.mean(va_ew ** 2, axis=(1, 2)))
    ks_norm = float(stats.ks_2samp(win_norm[:n_cal_w], win_norm[n_cal_w + S :]).statistic) if len(win_norm) > n_cal_w + S + 10 else float("nan")
    meta = {
        "dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": seed,
        "n_cal": float(n_cal_w), "ks_norm": ks_norm, "lite_hold_fpr": float(res_lite["hold_fpr"]),
    }

    (va_drop2, te_drop2), (va_std, te_std) = drop_top2_and_std_scores(va_raw[:n_cal_w], va_raw, te_raw)
    lite_pairs: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = [
        ("Lite_Raw_L2", (np.sqrt(np.mean(va_raw ** 2, axis=(1, 2))), np.sqrt(np.mean(te_raw ** 2, axis=(1, 2))))),
        ("Lite_Raw_Softmax", (saliency_rms_np(va_raw.reshape(len(va_raw), -1)), saliency_rms_np(te_raw.reshape(len(te_raw), -1)))),
        ("Lite_Raw_DropTop2_L2", (va_drop2, te_drop2)),
        ("Lite_Raw_Std_L2", (va_std, te_std)),
        ("Lite_ZCA_Mahal_L2", (np.sqrt(np.mean(va_ew ** 2, axis=(1, 2))), np.sqrt(np.mean(te_ew ** 2, axis=(1, 2))))),
        ("Lite_ZCA_Softmax", (saliency_rms_np(va_ew.reshape(len(va_ew), -1)), saliency_rms_np(te_ew.reshape(len(te_ew), -1)))),
        ("Lite_ZCA_SoftmaxEnv", (mh_envelope_np(va_ew), mh_envelope_np(te_ew))),
    ]
    for bname, b_va, b_te in lite_bank_scores(va_ew, te_ew):
        if bname == "Fisher":
            lite_pairs.append(("Lite_ZCA_Fisher", (b_va, b_te)))

    # Evaluate Lite Quorum (deployed 1.12x + cal0.005 + curves) + real-gap block-perm
    eval_curve_and_rules(
        meta, "Lite_ZCA_Quorum", res_lite["cal"], res_lite["hold"], res_lite["test"],
        y_tl, segs, seed, rows, deployed_th=float(res_lite["th"]),
    )
    va_d = build_position_drift_dials(va_ew)
    b_va_q = (va_d > (np.percentile(va_d[:n_cal_w], 98.5, axis=0, keepdims=True) + 1e-4)).astype(np.float32)
    vp_q, vm_q = aggregate_vector_stream(b_va_q.sum(axis=1, keepdims=True), len_va, C, S, "trailing")
    v_quorum_full = vp_q[vm_q, 0]
    c_f, p_f, tau_q = block_perm_hold_fpr(v_quorum_full, n_cal_w, 0.995, 1.12, 3.5, seed, linear_quantile=True)
    perm_rows.append({**meta, "model": "Lite_ZCA_Quorum_dep", "chron_hfpr": c_f, "perm_hfpr": p_f, "tau_int": tau_q})
    c_fq, p_fq, tau_qq = block_perm_hold_fpr(v_quorum_full, n_cal_w, 0.995, 1.0, -1e9, seed, linear_quantile=False)
    perm_rows.append({**meta, "model": "Lite_ZCA_Quorum_p995", "chron_hfpr": c_fq, "perm_hfpr": p_fq, "tau_int": tau_qq})

    for mname, ws_pair in lite_pairs:
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        eval_curve_and_rules(meta, mname, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, seed, rows, include_spot=True)
        if mname in ("Lite_ZCA_SoftmaxEnv", "Lite_ZCA_Softmax", "Lite_ZCA_Mahal_L2", "Lite_Raw_L2"):
            cf, pf, ti = block_perm_hold_fpr(v_s, h_s, 0.995, 1.0, -1e9, seed)
            perm_rows.append({**meta, "model": f"{mname}_p995", "chron_hfpr": cf, "perm_hfpr": pf, "tau_int": ti})

    # 2. SpeculativeJEPAModel (MH-1D): isolate NoBank (ZCA+SoftmaxEnv) vs. Bank (+coreset/null gain)
    torch.manual_seed(seed); np.random.seed(seed)
    cfg_sp = CSMConfig(model_type="ts_jepa", context_size=C, suspect_size=S, latent_dim=32)
    m_sp = SpeculativeJEPAModel(
        context_encoder=build_encoder(cfg_sp, k_ch, device), latent_dim=32,
        predictor_hidden_dim=64, ema_decay=0.996, dropout=cfg_sp.dropout,
    ).to(device)
    _fast_val_checkpoint_train(m_sp, tr_w, val_mon_w, cfg_sp, device, epochs=12, patience=4)
    m_sp.fit_alien_bank(tr_w, context_len=C, batch_size=512)
    sp_pairs = [
        ("MH1D_Env_NoBank", (_score_1d_windows(m_sp, va_w, device, use_bank=False), _score_1d_windows(m_sp, te_w, device, use_bank=False))),
        ("MH1D_Env_Bank", (_score_1d_windows(m_sp, va_w, device, use_bank=True), _score_1d_windows(m_sp, te_w, device, use_bank=True))),
    ]
    sp_va_raw = _extract_sp_raw_3h(m_sp, va_w, batch_size=1024)
    sp_te_raw = _extract_sp_raw_3h(m_sp, te_w, batch_size=1024)
    sp_pairs.append(("MH1D_Raw_L2", (np.sqrt(np.mean(sp_va_raw ** 2, axis=(1, 2))), np.sqrt(np.mean(sp_te_raw ** 2, axis=(1, 2))))))
    del m_sp

    for mname, ws_pair in sp_pairs:
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        eval_curve_and_rules(meta, mname, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, seed, rows, include_spot=True)
        if mname in ("MH1D_Env_NoBank", "MH1D_Env_Bank"):
            cf, pf, ti = block_perm_hold_fpr(v_s, h_s, 0.995, 1.0, -1e9, seed)
            perm_rows.append({**meta, "model": f"{mname}_p995", "chron_hfpr": cf, "perm_hfpr": pf, "tau_int": ti})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    args = ap.parse_args()

    rep = ROOT / "reports"
    out_csv = rep / (f"r6_factorial_shard{args.shard_id}.csv" if args.num_shards > 1 else "r6_factorial_smoke.csv")
    perm_csv = rep / (f"r6_blockperm_shard{args.shard_id}.csv" if args.num_shards > 1 else "r6_blockperm_smoke.csv")

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    perm_rows: list[dict[str, Any]] = pd.read_csv(perm_csv).to_dict("records") if perm_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"])) for r in rows if r["model"] == "MH1D_Raw_L2" and r["rule"] == "cal0.005"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        need = [sd for sd in SEEDS_3 if (ds, str(ch), sd) not in done]
        if not need:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        for sd in need:
            _run_one(ds, str(ch), sd, sp, y, int(train.shape[1]), int(len(train)), device, rows, perm_rows)
            done.add((ds, str(ch), sd))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        atomic_write_csv(pd.DataFrame(perm_rows), perm_csv)
        print(f"[R6-FAC S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
