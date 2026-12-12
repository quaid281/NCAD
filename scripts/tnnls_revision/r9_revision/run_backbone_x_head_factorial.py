#!/usr/bin/env python3
"""R9 Backbone x Scoring-Head Factorial + Exact/Early pAUC + Tail-Exceedance Autocorrelation.

Evaluates 4 backbones on identical disjoint 5-block splits across 118 archive streams x 3 seeds:
  1. `PCA_LinPred_3H`: deterministic multi-horizon 32D PCA linear forecaster with LayerNorm.
  2. `TCN_Obs_3H`: observation-space TCN forecaster sharing `LaminarLiteEncoder`.
  3. `1H_JEPA`: single-horizon `LaminarJEPALiteModel(..., num_horizons=1)`.
  4. `Lite`: primary 3-horizon `LaminarJEPALiteModel(..., num_horizons=3)`.

Pairs each backbone with both `ZCA_Softmax` and `Rel.-Trans.` (plus `TCNObs3H_RawMSE`,
`Lite_Binary_Voting`, `Lite_SSM`, `Lite_SSM_Peer`), recording exact-sweep pAUC, randomized
tie checks, circular-shift excess-ER pAUC, early/duration-stratified ER, and tail exceedance ACF.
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
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series
from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    _build_schedule,
    _fast_val_checkpoint_train,
    load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID, saliency_rms_np
from scripts.tnnls_revision.r9_revision.backbones_r9 import run_pca_linpred_3h, train_eval_tcn_obs_3h
from scripts.tnnls_revision.r9_revision.metrics_r9 import (
    early_and_stratified_er,
    exact_pauc_er,
    pauc_excess_er,
    tail_exceedance_diagnostics,
)
from scripts.tnnls_revision.run_r4_audit_experiments import _eval_dials, _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3, _eval_rule_with_chance
from src.config import CSMConfig
from src.engine.trainer import build_ts_jepa_model
from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel, SelectiveSSMRelDialPanel

_TRAPZ = getattr(np, "trapezoid", np.trapz)


def _score_model_full(
    meta: dict[str, Any],
    model_name: str,
    c_: np.ndarray,
    h_: np.ndarray,
    t_: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    seed: int,
    rows: list[dict[str, Any]],
    *,
    th_override: float | None = None,
    do_tie_rand: bool = False,
) -> None:
    """Compute operational p99.5, grid pAUC, exact-sweep pAUC, excess-ER pAUC, and early/duration ER."""
    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))
    pauc_05, pauc_01 = float("nan"), float("nan")
    if has_both and segs:
        nom = t_[y_tl == 0]
        seg_peaks = np.array([float(np.max(t_[a:b])) for a, b in segs], dtype=np.float64)
        xs = [0.0]
        ys = [0.0]
        for f in FPR_GRID:
            th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
            xs.append(float(f))
            ys.append(float(np.mean(seg_peaks > th_f)))
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        pauc_05 = float(_TRAPZ(y_arr[: int(np.searchsorted(x_arr, 0.05)) + 1], x_arr[: int(np.searchsorted(x_arr, 0.05)) + 1]) / 0.05)
        pauc_01 = float(_TRAPZ(y_arr[: int(np.searchsorted(x_arr, 0.01)) + 1], x_arr[: int(np.searchsorted(x_arr, 0.01)) + 1]) / 0.01)

    th_op = _rate_threshold(c_, 0.005) if th_override is None else float(th_override)
    base = _eval_rule_with_chance(c_, h_, t_, y_tl, th_op, segs, True, seed)
    ex = exact_pauc_er(t_, y_tl, segs, randomized_ties=False)
    ex_r = exact_pauc_er(t_, y_tl, segs, randomized_ties=True, seed=seed) if do_tie_rand else {
        "exact_pauc_05_rand": float("nan"),
        "exact_pauc_01_rand": float("nan"),
    }
    exc_p = pauc_excess_er(t_, y_tl, segs, n_shifts=200, seed=seed)
    early_p = early_and_stratified_er(t_, y_tl, segs, th_op)
    rows.append({
        **meta,
        "model": model_name,
        "rule": "cal0.005" if th_override is None else "deployed",
        "pauc_er_05": pauc_05,
        "pauc_er_01": pauc_01,
        **base,
        **ex,
        **ex_r,
        **exc_p,
        **early_p,
    })


def _extract_sel_q_va_te(
    sp: dict[str, Any],
    post_raw: np.ndarray,
    post_white: np.ndarray,
    te_raw: np.ndarray,
    te_white: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stabilize `(sel, q, va, te)` multi-horizon residuals strictly on `(X_sel, X_q)`."""
    n_cal_w = len(sp["va_w"]) // 2
    sel_end = int(sp["n_sel_w"])
    sel_start = max(0, sel_end - 2048)
    sel_raw, sel_white = post_raw[sel_start:sel_end], post_white[sel_start:sel_end]
    q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
    va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, te_white[:2], q_raw, te_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, te_white[:2], sel_raw, te_raw[:2], n_cal_w, q_white, q_raw)
    return sel_ew, q_ew, va_ew, te_ew


def _score_two_heads(
    sel_ew: np.ndarray,
    q_ew: np.ndarray,
    va_ew: np.ndarray,
    te_ew: np.ndarray,
    n_cal_w: int,
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    meta: dict[str, Any],
    prefix: str,
    seed: int,
    rows: list[dict[str, Any]],
    *,
    do_tie_rand: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `ZCA_Softmax` and `RelTrans` from identical `(sel, q, va, te)` stabilized residuals."""
    s_va = saliency_rms_np(va_ew.reshape(len(va_ew), -1))
    s_te = saliency_rms_np(te_ew.reshape(len(te_ew), -1))
    v_s, t_s, _ = _series((s_va, s_te), len_va, len_test, "trailing")
    h_s = len(v_s) // 2
    cal_soft = v_s[:h_s]
    _score_model_full(
        meta, f"{prefix}_ZCA_Softmax", cal_soft, v_s[h_s + S :], t_s, y_tl, segs, seed, rows, do_tie_rand=do_tie_rand
    )

    panel = RelationalTransitionDialPanel(include_mean_drift=(va_ew.shape[1] > 1)).fit(sel_ew, q_ew)
    p_va = np.concatenate([panel.score_windows(va_ew[:n_cal_w]), panel.score_windows(va_ew[n_cal_w:])])
    p_te = panel.score_windows(te_ew)
    v_r, t_r, _ = _series((p_va, p_te), len_va, len_test, "trailing")
    h_r = len(v_r) // 2
    cal_rel = v_r[:h_r]
    _score_model_full(
        meta, f"{prefix}_RelTrans", cal_rel, v_r[h_r + S :], t_r, y_tl, segs, seed, rows, do_tie_rand=do_tie_rand
    )
    return cal_soft, cal_rel


def _run_stream(
    ds: str,
    ch: str,
    sp: dict[str, Any],
    y: np.ndarray,
    k_ch: int,
    t_nom: int,
    need_seeds: list[int],
    device: torch.device,
    rows: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
) -> None:
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    # Reference timeline mask + segments
    _, _, tm_ref = _series((np.zeros(len(va_w), np.float32), np.zeros(len(te_w), np.float32)), len_va, len_test, "trailing")
    y_tl = y[tm_ref]
    segs = _fast_segs(y_tl)

    # 1. Deterministic PCA-LinPred-3H (fit once per stream, evaluated per requested seed)
    p_raw_post, p_white_post, p_raw_te, p_white_te = run_pca_linpred_3h(tr_w, sp["post_w"], te_w, device)
    sel_p, q_p, va_p, te_p = _extract_sel_q_va_te(sp, p_raw_post, p_white_post, p_raw_te, p_white_te)

    for seed in need_seeds:
        meta = {"dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": seed, "n_cal": float(n_cal_w)}
        _score_two_heads(sel_p, q_p, va_p, te_p, n_cal_w, len_va, len_test, y_tl, segs, meta, "PCA3H", seed, rows)

        # 2. TCN-Obs-3H
        tcn_out = train_eval_tcn_obs_3h(tr_w, val_mon_w, sp["post_w"], te_w, k_ch, seed, device)
        mse_va = tcn_out["mse_post"][sp["offset_va"] :]
        v_m, t_m, _ = _series((mse_va, tcn_out["mse_te"]), len_va, len_test, "trailing")
        h_m = len(v_m) // 2
        _score_model_full(meta, "TCNObs3H_RawMSE", v_m[:h_m], v_m[h_m + S :], t_m, y_tl, segs, seed, rows)
        sel_t, q_t, va_t, te_t = _extract_sel_q_va_te(
            sp, tcn_out["raw_post"], tcn_out["white_post"], tcn_out["raw_te"], tcn_out["white_te"]
        )
        _score_two_heads(sel_t, q_t, va_t, te_t, n_cal_w, len_va, len_test, y_tl, segs, meta, "TCNObs3H", seed, rows)

        # 3. 1H-JEPA (M=1)
        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg_1h = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
        enc_1h = LaminarLiteEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4)
        m_1h = LaminarJEPALiteModel(enc_1h, latent_dim=32, predictor_hidden_dim=64, num_horizons=1).to(device)
        _fast_val_checkpoint_train(m_1h, tr_w, val_mon_w, cfg_1h, device, epochs=12, patience=4)
        m_1h.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
        r1_p, w1_p = m_1h.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
        r1_t, w1_t = m_1h.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
        del m_1h
        sel_1, q_1, va_1, te_1 = _extract_sel_q_va_te(sp, r1_p, w1_p, r1_t, w1_t)
        _score_two_heads(sel_1, q_1, va_1, te_1, n_cal_w, len_va, len_test, y_tl, segs, meta, "1H", seed, rows)

        # 4. Laminar-JEPA-Lite (M=3) + Binary Voting + SSM + Tail ACF
        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
        m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
        assert isinstance(m_l, LaminarJEPALiteModel)
        _fast_val_checkpoint_train(m_l, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
        m_l.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
        rl_p, wl_p = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
        rl_t, wl_t = m_l.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
        del m_l
        sel_l, q_l, va_l, te_l = _extract_sel_q_va_te(sp, rl_p, wl_p, rl_t, wl_t)

        cal_soft, cal_rel = _score_two_heads(
            sel_l, q_l, va_l, te_l, n_cal_w, len_va, len_test, y_tl, segs, meta, "Lite", seed, rows, do_tie_rand=True
        )
        tail_rows.append({**meta, "model": "Lite_ZCA_Softmax", **tail_exceedance_diagnostics(cal_soft)})
        tail_rows.append({**meta, "model": "Lite_RelTrans", **tail_exceedance_diagnostics(cal_rel)})

        res_vote = _eval_dials(va_l, te_l, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
        _score_model_full(
            meta,
            "Lite_Binary_Voting",
            res_vote["cal"],
            res_vote["hold"],
            res_vote["test"],
            y_tl,
            segs,
            seed,
            rows,
            th_override=float(res_vote["th"]),
            do_tie_rand=True,
        )
        _score_model_full(
            meta,
            "Lite_Binary_Voting_p995",
            res_vote["cal"],
            res_vote["hold"],
            res_vote["test"],
            y_tl,
            segs,
            seed,
            rows,
            do_tie_rand=True,
        )

        for pname, panel in (
            ("Lite_SSM", SelectiveSSMRelDialPanel(peer_weight=0.0)),
            ("Lite_SSM_Peer", SelectiveSSMRelDialPanel(peer_weight=0.5)),
        ):
            panel.fit(sel_l, q_l)
            p_va = np.concatenate([panel.score_windows(va_l[:n_cal_w]), panel.score_windows(va_l[n_cal_w:])])
            p_te = panel.score_windows(te_l)
            v_p, t_p, _ = _series((p_va, p_te), len_va, len_test, "trailing")
            h_p = len(v_p) // 2
            _score_model_full(meta, pname, v_p[:h_p], v_p[h_p + S :], t_p, y_tl, segs, seed, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--prefix", type=str, default="r9_factorial")
    args = ap.parse_args()

    rep = ROOT / "reports"
    suf = f"shard{args.shard_id}.csv" if args.num_shards > 1 else "smoke.csv"
    out_csv = rep / f"{args.prefix}_{suf}"
    tail_csv = rep / f"{args.prefix}_tail_{suf}"

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    tail_rows: list[dict[str, Any]] = pd.read_csv(tail_csv).to_dict("records") if tail_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"])) for r in rows if r["model"] == "Lite_SSM_Peer"}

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
        _run_stream(ds, str(ch), sp, y, int(train.shape[1]), int(len(train)), need, device, rows, tail_rows)
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        atomic_write_csv(pd.DataFrame(tail_rows), tail_csv)
        print(f"[R9-FAC S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
