#!/usr/bin/env python3
"""Strictly Frozen Untouched Cross-Domain Evaluation of Fiber-Cauchy-Fisher.

Single-shot confirmatory evaluation ([INV-FROZEN-DEV-ONLY], zero retraining,
zero tuning) of the exact frozen Dev-19 Fiber-Cauchy-Fisher scoring rule
imported directly from ``scripts/alien_cmd/ablate_scoring_dev19.py`` on two
independent untouched cross-domain suites (G >= 2):
  1. Untouched HAI 22.04 (ICS testbed, K=86, 4 test files, 58 pooled attacks)
  2. Untouched CICIDS (Prospective-131 network flows, 6 streams, K=72)

Per (stream, seed) across 3 seeds {42, 123, 456}, executes ONE shared
CellAutonomousNeuralBTSPModel fit+rollout and ONE shared OnlineLOO_NLMS
fit+rollout, scoring all 6 matched arms on identical residuals:
  - CA-Resolvent, CA-CauchyNLL, Fiber-Cauchy-Fisher
  - NLMS-Resolvent, NLMS-CauchyNLL, NLMS-Fiber-Cauchy-Fisher

Outputs:
  - reports/alien_cmd_fcf_untouched_hai_cicids.csv
  - reports/alien_cmd_fcf_untouched_hai_cicids.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.* to preserve package initialization order.
import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import OnlineLOO_NLMS, _to_asinh

from scripts.alien_cmd.ablate_scoring_dev19 import (
    _warmup_numba,
    arm_name_for,
    fit_all_scoring_heads,
    partition_fiber_base,
    score_all_heads,
    verify_strict_causality,
)
from scripts.run_alien_btsp_dev19_pilot import _holm_bonferroni, _sync_cuda, _wilcoxon_with_ci
from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _evaluate_arm_on_tests,
    build_hai_5block_split,
)
from scripts.run_laminar_paired_benchmarks import W, _standardize_arrays, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

MANIFEST_PATH = ROOT / "reports" / "dataset_manifest_282.csv"
OUT_CSV = ROOT / "reports" / "alien_cmd_fcf_untouched_hai_cicids.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_fcf_untouched_hai_cicids.json"

REF_HAI_CAUCHY_CSV = ROOT / "reports" / "alien_cauchynll_untouched_hai.csv"
REF_HAI_BIN_CSV = ROOT / "reports" / "ablation_binary_compress_hai.csv"
REF_CICIDS_BIN_CSV = ROOT / "reports" / "ablation_binary_compress_cicids.csv"

SEEDS: tuple[int, ...] = (42, 123, 456)
TARGET_HEADS: tuple[str, ...] = ("Resolvent", "CauchyNLL", "Fiber-Cauchy-Fisher")
PREDICTORS: tuple[str, ...] = ("CA-NeuralBTSP", "Online LOO NLMS")
ARM_ORDER: tuple[str, ...] = tuple(arm_name_for(p, h) for p in PREDICTORS for h in TARGET_HEADS)

CORE_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "point_f1",
    "test_fpr", "hold_fpr", "max_w", "fit_s", "score_s", "ms_per_step", "nonfinite_rate",
)
WILCOXON_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")
PARITY_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")
CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ("Fiber-Cauchy-Fisher", "CA-Resolvent"),
    ("Fiber-Cauchy-Fisher", "CA-CauchyNLL"),
    ("Fiber-Cauchy-Fisher", "NLMS-Fiber-Cauchy-Fisher"),
    ("CA-CauchyNLL", "CA-Resolvent"),
    ("NLMS-Fiber-Cauchy-Fisher", "NLMS-Resolvent"),
    ("NLMS-Fiber-Cauchy-Fisher", "NLMS-CauchyNLL"),
)


def _partition_mode(n_f: int, n_b: int) -> str:
    if n_f > 0 and n_b > 0:
        return "product"
    return "all_cont" if n_b == 0 else "all_bin"


def _fit_phase1_master(
    k_ch: int, sd: int, tr_w: np.ndarray, sel_w: np.ndarray, p1_dev: torch.device
) -> tuple[TwoPopNeuralBTSPModel, float, float]:
    """Fit canonical Phase-1 backbone on p1_dev with host-CPU snapshot hygiene."""
    torch.manual_seed(sd)
    np.random.seed(sd)
    _sync_cuda(p1_dev)
    t0 = time.perf_counter()
    p1_tmp = TwoPopNeuralBTSPModel(input_dim=k_ch)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_tmp, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
    _sync_cuda(p1_dev)
    p1_sec = time.perf_counter() - t0
    p1_state_cpu = {k: v.detach().cpu().clone() for k, v in p1_state.items()}
    del p1_tmp

    p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
    p1_master.load_state_dict({k: v.to(p1_dev) for k, v in p1_state_cpu.items()})
    p1_master.x_mu_, p1_master.x_sd_ = x_mu.copy(), x_sd.copy()
    p1_master.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
    for p in p1_master.parameters():
        p.requires_grad_(False)
    p1_master.eval()
    return p1_master, float(p1_val_mse), float(p1_sec)


def _score_eval_blocks_streaming(
    eval_blks: dict[str, np.ndarray],
    rollout_blk_fn: Any,
    state: dict[str, Any],
    base_fit_s: float,
    head_fit_s: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream-rollout each eval block once and score all 3 frozen target heads."""
    blk_scores: dict[str, dict[str, np.ndarray]] = {h: {} for h in TARGET_HEADS}
    blk_times: dict[str, dict[str, float]] = {h: {} for h in TARGET_HEADS}
    rollout_s: dict[str, float] = {}
    max_w = 0.0

    for bk, bw in eval_blks.items():
        if len(bw) == 0:
            rollout_s[bk] = 0.0
            for h in TARGET_HEADS:
                blk_scores[h][bk] = np.zeros(0, dtype=np.float32)
                blk_times[h][bk] = 0.0
            continue
        x_blk = bw[:, -1, :].astype(np.float32, copy=False)
        res_blk, mw, dt_roll = rollout_blk_fn(x_blk)
        rollout_s[bk] = float(dt_roll)
        max_w = max(max_w, float(mw))
        sc_all, tm_all = score_all_heads(x_blk, np.asarray(res_blk, dtype=np.float64), state)
        for h in TARGET_HEADS:
            blk_scores[h][bk] = sc_all[h]
            blk_times[h][bk] = float(tm_all[h])
        del res_blk, sc_all
        gc.collect()

    out: dict[str, Any] = {
        "scores": blk_scores, "head_times": blk_times, "rollout_s": rollout_s,
        "fit_s": {h: base_fit_s + float(head_fit_s[h]) for h in TARGET_HEADS},
        "max_w": float(max_w),
        "n_fiber_f": int(len(state["c1"]["f_idx"])),
        "n_base_b": int(len(state["c1"]["b_idx"])),
    }
    if extra:
        out.update(extra)
    return out


def _stream_score_nlms(
    k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], x_tr_seq: np.ndarray,
) -> dict[str, Any]:
    """Fit OnlineLOO_NLMS once and stream-score all 3 target heads via frozen Dev-19 helpers."""
    tf = time.perf_counter()
    mdl = OnlineLOO_NLMS(input_dim=k_ch)
    mdl.fit(tr_w, sel_w, q_w)
    base_fit_s = time.perf_counter() - tf

    def _roll(x_blk: np.ndarray) -> tuple[np.ndarray, float, float]:
        tb = time.perf_counter()
        res, mw = mdl._run_residuals(_to_asinh(x_blk, mdl.x_mu_, mdl.x_sd_), mdl.selected_hp_)
        return res, float(mw), time.perf_counter() - tb

    x_sel_seq = sel_w[:, -1, :].astype(np.float32, copy=False)
    x_q_seq = q_w[:, -1, :].astype(np.float32, copy=False)
    res_sel, _, _ = _roll(x_sel_seq)
    res_q, _, _ = _roll(x_q_seq)
    state, head_fit_s = fit_all_scoring_heads(
        x_tr_seq, x_sel_seq, x_q_seq, np.asarray(res_sel, dtype=np.float64), np.asarray(res_q, dtype=np.float64)
    )
    del res_sel, res_q
    bundle = _score_eval_blocks_streaming(eval_blks, _roll, state, base_fit_s, head_fit_s)
    del mdl, state
    gc.collect()
    return bundle


def _stream_score_ca(
    k_ch: int, sd: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], x_tr_seq: np.ndarray,
    p1_dev: torch.device, p2_dev: torch.device,
) -> dict[str, Any]:
    """Fit CellAutonomousNeuralBTSPModel once and stream-score all 3 target heads."""
    p1_master, p1_val_mse, p1_sec = _fit_phase1_master(k_ch, sd, tr_w, sel_w, p1_dev)
    torch.manual_seed(sd)
    np.random.seed(sd)
    _sync_cuda(p2_dev)
    t2 = time.perf_counter()
    mdl = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
    mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    _sync_cuda(p2_dev)
    base_fit_s = p1_sec + (time.perf_counter() - t2)
    mdl.to(p1_dev).eval()

    def _roll(x_blk: np.ndarray) -> tuple[np.ndarray, float, float]:
        with torch.inference_mode():
            _sync_cuda(p1_dev)
            tb = time.perf_counter()
            ye, yb, ph = mdl.backbone._encode_ca3_batched(x_blk)
            res, _, _, mw, _ = mdl._rollout_np(ye, yb, ph, enable_plasticity=True)
            _sync_cuda(p1_dev)
            dt = time.perf_counter() - tb
            del ye, yb, ph
            return res, float(mw), dt

    x_sel_seq = sel_w[:, -1, :].astype(np.float32, copy=False)
    x_q_seq = q_w[:, -1, :].astype(np.float32, copy=False)
    res_sel, _, _ = _roll(x_sel_seq)
    res_q, _, _ = _roll(x_q_seq)
    state, head_fit_s = fit_all_scoring_heads(
        x_tr_seq, x_sel_seq, x_q_seq, np.asarray(res_sel, dtype=np.float64), np.asarray(res_q, dtype=np.float64)
    )
    del res_sel, res_q
    bundle = _score_eval_blocks_streaming(
        eval_blks, _roll, state, base_fit_s, head_fit_s, extra={"p1_val_mse": float(p1_val_mse)}
    )
    del mdl, p1_master, state
    gc.collect()
    return bundle


def _record_hai_bundle(
    predictor: str,
    sd: int,
    bundle: dict[str, Any],
    split: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate one HAI 22.04 predictor bundle across test1..4 and pooled_58 (exact parity)."""
    out_rows: list[dict[str, Any]] = []
    n_f, n_b = int(bundle["n_fiber_f"]), int(bundle["n_base_b"])
    p_mode = _partition_mode(n_f, n_b)
    k_ch = int(split["k_channels"])
    test_len_map = {td["name"]: int(len(td["te_w"])) for td in split["tests"]}
    pooled_steps = int(sum(test_len_map.values()))

    for head in TARGET_HEADS:
        arm = arm_name_for(predictor, head)
        sc = bundle["scores"][head]
        tm = bundle["head_times"][head]
        rs = bundle["rollout_s"]
        te_scs = {td["name"]: sc[td["name"]] for td in split["tests"]}
        hai_rows = _evaluate_arm_on_tests(
            arm, sd, sc["cal"], sc["hold"], te_scs, split,
            {"max_abs_w": float(bundle["max_w"])}, gain_floor=0.0,
        )
        cal_hold_s = rs["cal"] + tm["cal"] + rs["hold"] + tm["hold"]
        for hr in hai_rows:
            tfile = str(hr["test_file"])
            is_pool = hr["scope"] == "pooled_58"
            n_te = pooled_steps if is_pool else test_len_map[tfile]
            te_s = float(sum(rs[tn] + tm[tn] for tn in test_len_map)) if is_pool else float(rs[tfile] + tm[tfile])
            out_rows.append({
                "suite": "HAI_22_04", "scope": str(hr["scope"]), "dataset": "HAI_22_04",
                "stream": str(hr["stream"]), "test_file": tfile, "k_channels": k_ch,
                "n_fiber_f": n_f, "n_base_b": n_b, "partition_mode": p_mode, "n_test_steps": n_te,
                "seed": int(sd), "predictor": predictor, "head": head, "arm": arm,
                "n_events": int(hr["n_events"]), "n_detected": int(hr["n_detected"]), "n_missed": int(hr["n_missed"]),
                "pauc5": float(hr["exact_pauc_05"]), "pauc1": float(hr["exact_pauc_01"]),
                "early64": float(hr["early64_pauc_05"]), "early64_er_op": float(hr["early64_er_op"]),
                "event_rec": float(hr["event_recall"]), "point_f1": float(hr["f1"]),
                "test_fpr": float(hr["test_fpr"]), "hold_fpr": float(hr["hold_fpr"]),
                "max_w": float(bundle["max_w"]), "fit_s": float(bundle["fit_s"][head]),
                "score_s": float(cal_hold_s + te_s), "te_score_s": te_s,
                "ms_per_step": 1000.0 * te_s / float(max(n_te, 1)), "nonfinite_rate": float(hr["nonfinite_rate"]),
            })
    return out_rows


def _eval_cicids_bundle(
    predictor: str,
    sd: int,
    bundle: dict[str, Any],
    ds: str,
    ch: str,
    s_key: str,
    k_ch: int,
    len_va: int,
    len_test: int,
    n_te_steps: int,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate one CICIDS predictor bundle with exact parity to run_binary_channel_ablation.py."""
    out_rows: list[dict[str, Any]] = []
    n_f, n_b = int(bundle["n_fiber_f"]), int(bundle["n_base_b"])
    p_mode = _partition_mode(n_f, n_b)

    for head in TARGET_HEADS:
        arm = arm_name_for(predictor, head)
        sc = bundle["scores"][head]
        tm = bundle["head_times"][head]
        rs = bundle["rollout_s"]
        cal_pt, hold_pt, te_pt = _to_trailing_points(sc["cal"], sc["hold"], sc["te"], len_va, len_test)
        all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
        nonfinite = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) else 0.0
        if nonfinite > 0.0:
            cal_s = np.nan_to_num(cal_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
            hold_s = np.nan_to_num(hold_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
            te_s = np.nan_to_num(te_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        else:
            cal_s, hold_s, te_s = cal_pt, hold_pt, te_pt

        th = float(_rate_threshold(cal_s, 0.005))
        pred = (te_s > th).astype(np.int8)
        pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
        strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
        er, _ = _fast_event_stats(segs, pred)
        n_det = int(sum(1 for gs, ge in segs if np.any(pred[gs:ge] > 0)))
        tp = int(np.sum((pred > 0) & pos))
        fp = int(np.sum((pred > 0) & nom))
        fn = int(np.sum((pred == 0) & pos))
        denom = 2 * tp + fp + fn
        sc_tot = float(sum(rs[bk] + tm[bk] for bk in ("cal", "hold", "te")))
        te_tot = float(rs["te"] + tm["te"])

        out_rows.append({
            "suite": "CICIDS", "scope": "per_stream", "dataset": ds, "stream": s_key, "test_file": ch,
            "k_channels": k_ch, "n_fiber_f": n_f, "n_base_b": n_b, "partition_mode": p_mode,
            "n_test_steps": n_te_steps, "seed": int(sd), "predictor": predictor, "head": head, "arm": arm,
            "n_events": int(len(segs)), "n_detected": n_det, "n_missed": int(len(segs) - n_det),
            "pauc5": float(pauc["exact_pauc_05"]), "pauc1": float(pauc["exact_pauc_01"]),
            "early64": float(strat["early64_pauc_05"]), "early64_er_op": float(strat["early64_er_op"]),
            "event_rec": float(er), "point_f1": float(2 * tp / denom) if denom > 0 else 0.0,
            "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
            "hold_fpr": float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
            "max_w": float(bundle["max_w"]), "fit_s": float(bundle["fit_s"][head]),
            "score_s": sc_tot, "te_score_s": te_tot,
            "ms_per_step": 1000.0 * te_tot / float(max(n_te_steps, 1)), "nonfinite_rate": nonfinite,
        })
    return out_rows


def run_hai_suite(
    seeds: tuple[int, ...],
    p1_dev: torch.device,
    p2_dev: torch.device,
    rows: list[dict[str, Any]],
    out_csv: Path,
) -> list[dict[str, Any]]:
    """Run frozen Fiber-Cauchy-Fisher + baselines on untouched HAI 22.04."""
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(HAI_DATA_DIR, cfg)
    k_ch = int(split["k_channels"])
    tr_w, sel_w, q_w = split["tr_w"], split["sel_w"], split["q_w"]
    eval_blks = {
        "cal": split["cal_w"],
        "hold": split["hold_w"],
        **{td["name"]: td["te_w"] for td in split["tests"]},
    }
    x_tr_seq = tr_w[:, -1, :].astype(np.float32, copy=False)
    f_idx, b_idx = partition_fiber_base(x_tr_seq)
    part_log = [{
        "suite": "HAI_22_04", "stream": "HAI_22_04:all_4_test_files", "dataset": "HAI_22_04",
        "k_channels": k_ch, "n_const_train_channels": int(split["n_const_train_channels"]),
        "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)),
        "mode": _partition_mode(len(f_idx), len(b_idx)),
    }]
    print(
        f"[HAI 22.04] K={k_ch} (|F|={len(f_idx)}, |B|={len(b_idx)}, const={split['n_const_train_channels']}), "
        f"attacks={split['total_test_attacks']}",
        flush=True,
    )

    nlms_bundle = _stream_score_nlms(k_ch, tr_w, sel_w, q_w, eval_blks, x_tr_seq)
    nlms_tmpl = _record_hai_bundle("Online LOO NLMS", seeds[0], nlms_bundle, split)
    for sd in seeds:
        rows.extend({**r, "seed": int(sd)} for r in nlms_tmpl)
    del nlms_bundle
    atomic_write_csv(pd.DataFrame(rows), out_csv)
    print(f"[HAI 22.04] Online LOO NLMS done ({time.perf_counter() - t0:.1f}s)", flush=True)

    for sd in seeds:
        ts = time.perf_counter()
        ca_bundle = _stream_score_ca(k_ch, sd, tr_w, sel_w, q_w, eval_blks, x_tr_seq, p1_dev, p2_dev)
        rows.extend(_record_hai_bundle("CA-NeuralBTSP", sd, ca_bundle, split))
        del ca_bundle
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        df_cur = pd.DataFrame(rows)
        p58 = df_cur[(df_cur["suite"] == "HAI_22_04") & (df_cur["scope"] == "pooled_58") & (df_cur["seed"] == sd)]
        by_arm = p58.set_index("arm")["pauc5"].to_dict()
        print(
            f"[HAI 22.04] seed={sd} CA done ({time.perf_counter() - ts:.1f}s) | pooled_58 pAUC5: "
            f"Res={by_arm['CA-Resolvent']:.4f} Chy={by_arm['CA-CauchyNLL']:.4f} "
            f"FCF={by_arm['Fiber-Cauchy-Fisher']:.4f}",
            flush=True,
        )

    del split, tr_w, sel_w, q_w, eval_blks
    gc.collect()
    return part_log


def run_cicids_suite(
    seeds: tuple[int, ...],
    p1_dev: torch.device,
    p2_dev: torch.device,
    rows: list[dict[str, Any]],
    out_csv: Path,
) -> list[dict[str, Any]]:
    """Run frozen Fiber-Cauchy-Fisher + baselines on all 6 untouched CICIDS streams."""
    t0 = time.perf_counter()
    man = pd.read_csv(MANIFEST_PATH)
    sub = man[(man["cohort"] == "Prospective-131") & (man["dataset"] == "cicids")].sort_values("stream").reset_index(drop=True)
    recs = sub[["dataset", "channel", "stream"]].to_dict(orient="records")
    if len(recs) != 6:
        raise RuntimeError(f"Expected 6 CICIDS streams in Prospective-131, found {len(recs)}.")

    part_log: list[dict[str, Any]] = []
    for idx, rec in enumerate(recs, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}

        n_tot = len(train)
        n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
        x_tr_seq = _standardize_arrays(train[:n_fit])[0]
        f_idx, b_idx = partition_fiber_base(x_tr_seq)
        k_ch, n_te_steps = int(train.shape[1]), int(len(te_w))
        part_log.append({
            "suite": "CICIDS", "stream": s_key, "dataset": ds, "k_channels": k_ch,
            "n_const_train_channels": int(np.sum(np.std(train[:n_fit], axis=0) < 1e-6)),
            "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)),
            "mode": _partition_mode(len(f_idx), len(b_idx)),
        })

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        nlms_bundle = _stream_score_nlms(k_ch, tr_w, sel_w, q_w, eval_blks, x_tr_seq)
        nlms_tmpl = _eval_cicids_bundle(
            "Online LOO NLMS", seeds[0], nlms_bundle, ds, ch, s_key, k_ch, len_va, len_test, n_te_steps, y_tl, segs, pos, nom
        )
        for sd in seeds:
            rows.extend({**r, "seed": int(sd)} for r in nlms_tmpl)
        del nlms_bundle

        for sd in seeds:
            ca_bundle = _stream_score_ca(k_ch, sd, tr_w, sel_w, q_w, eval_blks, x_tr_seq, p1_dev, p2_dev)
            rows.extend(_eval_cicids_bundle(
                "CA-NeuralBTSP", sd, ca_bundle, ds, ch, s_key, k_ch, len_va, len_test, n_te_steps, y_tl, segs, pos, nom
            ))
            del ca_bundle

        df_cur = pd.DataFrame(rows)
        atomic_write_csv(df_cur, out_csv)
        s_ca = df_cur[(df_cur["stream"] == s_key) & (df_cur["predictor"] == "CA-NeuralBTSP")].groupby("arm")["pauc5"].mean()
        print(
            f"[CICIDS {idx}/{len(recs)}] {s_key:10s} K={k_ch} (|F|={len(f_idx)},|B|={len(b_idx)}) | "
            f"Res={s_ca['CA-Resolvent']:.4f} Chy={s_ca['CA-CauchyNLL']:.4f} "
            f"FCF={s_ca['Fiber-Cauchy-Fisher']:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del train, test, y, sp, tr_w, post_w, va_w, te_w, sel_w, q_w, eval_blks, x_tr_seq
        gc.collect()
    return part_log


def _verify_parity_against_reports(df: pd.DataFrame) -> dict[str, Any]:
    """Verify exact numerical parity of CA/NLMS Resolvent and CauchyNLL vs canonical reports."""
    checks: dict[str, Any] = {}
    hai_col_map = {
        "pauc5": "exact_pauc_05", "pauc1": "exact_pauc_01", "early64": "early64_pauc_05",
        "event_rec": "event_recall", "point_f1": "f1", "test_fpr": "test_fpr", "hold_fpr": "hold_fpr",
    }
    arm_pairs = (
        ("CA-Resolvent", "CA-NeuralBTSP", "Resolvent_L2"),
        ("CA-CauchyNLL", "CA-NeuralBTSP", "CoordDamp_CauchyNLL"),
        ("NLMS-Resolvent", "Online LOO NLMS", "Resolvent_L2"),
        ("NLMS-CauchyNLL", "Online LOO NLMS", "CoordDamp_CauchyNLL"),
    )

    hai_df = df[df["suite"] == "HAI_22_04"]
    for ref_label, ref_path, filter_raw in (
        ("hai_vs_alien_cauchynll_untouched_hai", REF_HAI_CAUCHY_CSV, False),
        ("hai_vs_ablation_binary_compress_hai_raw", REF_HAI_BIN_CSV, True),
    ):
        if not ref_path.exists():
            continue
        ref = pd.read_csv(ref_path)
        if filter_raw:
            ref = ref[ref["arm"] == "Raw"]
        sub_checks: dict[str, Any] = {}
        for our_arm, pred, head in arm_pairs:
            r_sub = ref[(ref["predictor"] == pred) & (ref["head"] == head)].copy()
            r_ren = r_sub.rename(columns={v: k for k, v in hai_col_map.items()})
            m = hai_df[hai_df["arm"] == our_arm][["stream", "scope", "seed", *PARITY_METRICS]].merge(
                r_ren[["stream", "scope", "seed", *PARITY_METRICS]], on=["stream", "scope", "seed"], suffixes=("_o", "_r")
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in PARITY_METRICS} if len(m) else {}
            sub_checks[our_arm] = {
                "n_matched": int(len(m)),
                "max_diff": float(max(diffs.values())) if diffs else float("nan"),
                "per_metric": diffs,
            }
        checks[ref_label] = sub_checks

    if REF_CICIDS_BIN_CSV.exists():
        cic_df = df[df["suite"] == "CICIDS"]
        ref_c = pd.read_csv(REF_CICIDS_BIN_CSV)
        ref_c = ref_c[ref_c["arm"] == "Raw"]
        sub_checks = {}
        for our_arm, pred, head in arm_pairs:
            r_sub = ref_c[(ref_c["predictor"] == pred) & (ref_c["head"] == head)]
            m = cic_df[cic_df["arm"] == our_arm][["stream", "seed", *PARITY_METRICS]].merge(
                r_sub[["stream", "seed", *PARITY_METRICS]], on=["stream", "seed"], suffixes=("_o", "_r")
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in PARITY_METRICS} if len(m) else {}
            sub_checks[our_arm] = {
                "n_matched": int(len(m)),
                "max_diff": float(max(diffs.values())) if diffs else float("nan"),
                "per_metric": diffs,
            }
        checks["cicids_vs_ablation_binary_compress_cicids_raw"] = sub_checks
    return checks


def _agg_arm_metrics(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    tbl = s_avg.groupby("arm", as_index=False).agg(
        n_units=("stream", "count"),
        **{m: (m, "mean") for m in CORE_METRICS},
        fpr_p95=("test_fpr", lambda s: float(np.quantile(s.to_numpy(dtype=np.float64), 0.95))),
        hold_fpr_p95=("hold_fpr", lambda s: float(np.quantile(s.to_numpy(dtype=np.float64), 0.95))),
        max_test_fpr=("test_fpr", "max"),
        max_hold_fpr=("hold_fpr", "max"),
    )
    tbl["arm"] = pd.Categorical(tbl["arm"], categories=list(ARM_ORDER), ordered=True)
    tbl = tbl.sort_values("arm")
    tbl["arm"] = tbl["arm"].astype(str)
    return tbl.to_dict(orient="records")


def _paired_contrasts(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute paired two-sided Wilcoxon, 95% bootstrap CI, W/T/L, and Holm-Bonferroni."""
    rows: list[dict[str, Any]] = []
    for metric in WILCOXON_METRICS:
        block: list[dict[str, Any]] = []
        for cand, base in CONTRAST_PAIRS:
            cs = s_avg[s_avg["arm"] == cand].set_index("stream")
            bs = s_avg[s_avg["arm"] == base].set_index("stream")
            common = cs.index.intersection(bs.index)
            va = cs.loc[common, metric].to_numpy(dtype=np.float64)
            vb = bs.loc[common, metric].to_numpy(dtype=np.float64)
            diff = va - vb
            res = _wilcoxon_with_ci(va, vb)
            block.append({
                "cand_arm": cand, "base_arm": base, "metric": metric,
                **res,
                "wins": int(np.sum(diff > 1e-12)),
                "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                "losses": int(np.sum(diff < -1e-12)),
            })
        for row, ph in zip(block, _holm_bonferroni([r["p_raw"] for r in block])):
            row["p_holm"] = ph
        rows.extend(block)
    return rows


def _fpr_regression_audit(s_avg_all: pd.DataFrame) -> dict[str, Any]:
    """Check every HAI file, HAI pooled_58, and CICIDS stream for metro-style FPR regressions."""
    records: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    for suite, scope, stream in (
        s_avg_all[["suite", "scope", "stream"]].drop_duplicates().sort_values(["suite", "scope", "stream"]).itertuples(index=False)
    ):
        sub = s_avg_all[(s_avg_all["stream"] == stream) & (s_avg_all["scope"] == scope)].set_index("arm")
        for pred, fcf_a, res_a, chy_a in (
            ("CA-NeuralBTSP", "Fiber-Cauchy-Fisher", "CA-Resolvent", "CA-CauchyNLL"),
            ("Online LOO NLMS", "NLMS-Fiber-Cauchy-Fisher", "NLMS-Resolvent", "NLMS-CauchyNLL"),
        ):
            t_fcf, h_fcf = float(sub.loc[fcf_a, "test_fpr"]), float(sub.loc[fcf_a, "hold_fpr"])
            t_res, h_res = float(sub.loc[res_a, "test_fpr"]), float(sub.loc[res_a, "hold_fpr"])
            t_chy, h_chy = float(sub.loc[chy_a, "test_fpr"]), float(sub.loc[chy_a, "hold_fpr"])
            rec = {
                "suite": suite, "scope": scope, "stream": stream, "predictor": pred, "arm": fcf_a,
                "test_fpr": t_fcf, "hold_fpr": h_fcf,
                "d_test_fpr_vs_res": t_fcf - t_res, "d_test_fpr_vs_cauchy": t_fcf - t_chy,
                "d_hold_fpr_vs_res": h_fcf - h_res, "d_hold_fpr_vs_cauchy": h_fcf - h_chy,
                "pauc5": float(sub.loc[fcf_a, "pauc5"]),
                "d_pauc5_vs_res": float(sub.loc[fcf_a, "pauc5"] - sub.loc[res_a, "pauc5"]),
                "d_pauc5_vs_cauchy": float(sub.loc[fcf_a, "pauc5"] - sub.loc[chy_a, "pauc5"]),
            }
            is_flag = (
                h_fcf > 0.015 or t_fcf > 0.015
                or rec["d_hold_fpr_vs_res"] > 0.005 or rec["d_hold_fpr_vs_cauchy"] > 0.005
                or rec["d_test_fpr_vs_res"] > 0.005 or rec["d_test_fpr_vs_cauchy"] > 0.005
            )
            rec["flagged_regression"] = bool(is_flag)
            records.append(rec)
            if is_flag:
                flagged.append(rec)
    return {
        "thresholds": {"abs_fpr_gt": 0.015, "delta_fpr_gt": 0.005},
        "n_flagged": int(len(flagged)),
        "flagged_entries": flagged,
        "per_stream_fpr_check": records,
    }


def build_summary_json(
    df: pd.DataFrame,
    causality_report: dict[str, Any],
    part_log: list[dict[str, Any]],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble full HAI 22.04 + CICIDS confirmatory JSON report."""
    s_avg_all = df.groupby(
        ["suite", "scope", "dataset", "stream", "test_file", "arm", "predictor", "head"], as_index=False
    ).mean(numeric_only=True)

    hai_p58_s = s_avg_all[(s_avg_all["suite"] == "HAI_22_04") & (s_avg_all["scope"] == "pooled_58")]
    hai_pf_s = s_avg_all[(s_avg_all["suite"] == "HAI_22_04") & (s_avg_all["scope"] == "per_file")]
    cic_s = s_avg_all[(s_avg_all["suite"] == "CICIDS") & (s_avg_all["scope"] == "per_stream")]
    comb_10_s = pd.concat([hai_pf_s, cic_s], ignore_index=True)

    hai_p58_detailed: list[dict[str, Any]] = []
    for arm in ARM_ORDER:
        sub = df[(df["suite"] == "HAI_22_04") & (df["scope"] == "pooled_58") & (df["arm"] == arm)]
        rec: dict[str, Any] = {"arm": arm, "n_seeds": int(len(sub))}
        for col in ("pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "n_detected", "point_f1", "test_fpr", "hold_fpr", "max_w", "ms_per_step"):
            vals = sub[col].to_numpy(dtype=np.float64)
            rec[f"{col}_mean"] = float(np.mean(vals))
            rec[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        hai_p58_detailed.append(rec)

    domain_macro_df = pd.concat(
        [
            hai_p58_s.assign(stream="DOMAIN:HAI_22_04"),
            cic_s.groupby(["arm", "predictor", "head"], as_index=False).mean(numeric_only=True).assign(
                suite="CICIDS", scope="domain_mean", dataset="cicids", stream="DOMAIN:CICIDS", test_file="mean6"
            ),
        ],
        ignore_index=True,
    )

    n_nan_total = int(df.isna().sum().sum())
    n_nonfinite_metrics = int(np.sum(~np.isfinite(df[list(CORE_METRICS)].to_numpy(dtype=np.float64))))
    return {
        "audit": {
            "elapsed_s": float(elapsed_s),
            "frozen_source": "scripts/alien_cmd/ablate_scoring_dev19.py (fit_all_scoring_heads, score_all_heads)",
            "independent_domains_G": 2,
            "domain_note": "HAI 22.04 has 4 test files from 1 ICS testbed (G=1); CICIDS has 6 Prospective-131 streams (G=1).",
            "n_rows_total": int(len(df)),
            "n_rows_hai_per_file": int(len(df[(df["suite"] == "HAI_22_04") & (df["scope"] == "per_file")])),
            "n_rows_hai_pooled58": int(len(df[(df["suite"] == "HAI_22_04") & (df["scope"] == "pooled_58")])),
            "n_rows_cicids": int(len(df[df["suite"] == "CICIDS"])),
            "seeds": sorted(int(s) for s in df["seed"].unique()),
            "arms": list(ARM_ORDER),
            "rows_per_arm": {a: int(len(df[df["arm"] == a])) for a in ARM_ORDER},
            "n_nan_cells_total": n_nan_total,
            "n_nonfinite_core_metric_cells": n_nonfinite_metrics,
            "strict_causality": causality_report,
            "parity_checks": _verify_parity_against_reports(df),
            "channel_partitions": part_log,
        },
        "hai_pooled_58": _agg_arm_metrics(hai_p58_s),
        "hai_pooled_58_seed_stats": hai_p58_detailed,
        "hai_per_file_mean4": _agg_arm_metrics(hai_pf_s),
        "hai_per_file_breakdown": hai_pf_s.sort_values(["stream", "arm"]).to_dict(orient="records"),
        "cicids_stream_mean": _agg_arm_metrics(cic_s),
        "cicids_per_stream_breakdown": cic_s.sort_values(["stream", "arm"]).to_dict(orient="records"),
        "combined_10_recordings_note_hai_G1": _agg_arm_metrics(comb_10_s),
        "domain_macro_G2": _agg_arm_metrics(domain_macro_df),
        "wilcoxon_cicids_n6": _paired_contrasts(cic_s),
        "wilcoxon_hai_per_file_n4_G1_caveat": _paired_contrasts(hai_pf_s),
        "wilcoxon_combined_n10_G1_caveat": _paired_contrasts(comb_10_s),
        "fpr_regression_check": _fpr_regression_audit(s_avg_all),
    }


def _print_compact_summary(summary: dict[str, Any]) -> None:
    sections = (
        ("HAI 22.04 Pooled-58 (3 seeds, G=1)", "hai_pooled_58"),
        ("HAI 22.04 Per-File Mean (n=4 files, G=1)", "hai_per_file_mean4"),
        ("CICIDS Prospective-131 (n=6 streams, 3 seeds)", "cicids_stream_mean"),
        ("Cross-Domain Macro (G=2: HAI pooled_58 + CICIDS mean6)", "domain_macro_G2"),
    )
    for title, key in sections:
        print(f"\n=== {title} ===", flush=True)
        print("Arm                        |  pAUC5  pAUC1    E64     ER     F1  tFPR%  hFPR%   p95%", flush=True)
        for r in summary[key]:
            print(
                f"{r['arm']:26s} | {r['pauc5']:.4f} {r['pauc1']:.4f} {r['early64']:.4f} "
                f"{r['event_rec']:.4f} {r['point_f1']:.4f} {100*r['test_fpr']:6.2f} "
                f"{100*r['hold_fpr']:6.2f} {100*r['fpr_p95']:6.2f}",
                flush=True,
            )
    print("\n=== PARITY CHECKS ===", flush=True)
    for k, v in summary["audit"]["parity_checks"].items():
        brief = ", ".join(f"{a}: n={d['n_matched']} max_diff={d['max_diff']:.2e}" for a, d in v.items())
        print(f"  {k}: {brief}", flush=True)
    print(f"\n[FPR REGRESSION CHECK] n_flagged={summary['fpr_regression_check']['n_flagged']}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Frozen Fiber-Cauchy-Fisher Confirmatory Evaluation on HAI 22.04 & CICIDS.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--causality-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    causality = verify_strict_causality()
    print(f"[CAUSALITY] passed={causality['passed']} max_prefix_diff={causality['max_prefix_diff']:.1e}", flush=True)
    if not causality["passed"]:
        raise RuntimeError("Frozen Dev-19 scoring heads failed strict causality check.")
    if args.causality_only:
        return

    t0 = time.perf_counter()
    seeds = tuple(int(s) for s in args.seeds)
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    _warmup_numba(p2_dev)

    rows: list[dict[str, Any]] = []
    part_log: list[dict[str, Any]] = []
    part_log.extend(run_hai_suite(seeds, p1_dev, p2_dev, rows, args.out_csv))
    part_log.extend(run_cicids_suite(seeds, p1_dev, p2_dev, rows, args.out_csv))

    df = pd.DataFrame(rows)
    atomic_write_csv(df, args.out_csv)
    summary = build_summary_json(df, causality, part_log, time.perf_counter() - t0)
    atomic_write_json(summary, args.out_json)
    _print_compact_summary(summary)


if __name__ == "__main__":
    main()
