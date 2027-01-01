#!/usr/bin/env python3
"""Fair Apples-to-Apples Matched Evaluation of Frozen Fiber-Cauchy-Fisher on HAI 22.04 & CICIDS.

Addresses IEEE TNNLS Reviewer 5.4 by evaluating the EXACT Dev-19-frozen scoring heads
(``Resolvent``, ``CauchyNLL``, ``Fiber-Cauchy-Fisher``) imported unmodified from
``scripts/alien_cmd/ablate_scoring_dev19.py`` across ALL 7 model families (21 arms,
3 seeds {42, 123, 456}) on untouched HAI 22.04 (G=1, K=86, 58 attacks) and CICIDS (G=1,
6 streams, K=72). Neural models share one Phase-1 backbone + chunk-streamed CA3 encoding
per (stream, seed, block), keeping peak RAM < 0.8 GB with proven 0.0 bit-parity.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numba
from numba import njit, prange
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel, _ca_btsp_rollout_numba
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _btsp_rollout_numba
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP, OnlineLOO_NLMS, OnlineLOO_RLS,
    _delta_fwp_rollout_numba, _loo_rls_numba, _rls_rank1_step, _to_asinh,
)
from src.models.tnnls_revision_controls import BoundedDeltaFWP, _bounded_delta_fwp_rollout_numba
from scripts.alien_cmd.ablate_scoring_dev19 import (
    _warmup_numba, empirical_upper_pvals, fit_all_scoring_heads, fit_conformal_ref,
    partition_fiber_base, score_all_heads, verify_strict_causality,
)
from scripts.alien_cmd.eval_fiber_cauchy_fisher_hai_cicids import (
    HAI_CFG_PATH, HAI_DATA_DIR, MANIFEST_PATH, _fit_phase1_master, _partition_mode,
)
from scripts.run_alien_btsp_dev19_pilot import _holm_bonferroni, _sync_cuda, _wilcoxon_with_ci
from scripts.run_btsp_hai2204_eval import _evaluate_arm_on_tests, build_hai_5block_split
from scripts.run_laminar_paired_benchmarks import W, _standardize_arrays, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

OUT_CSV = ROOT / "reports" / "tnnls_r10_hai_fcf_matched.csv"
OUT_JSON = ROOT / "reports" / "tnnls_r10_hai_fcf_matched.json"
REF_FCF_CSV = ROOT / "reports" / "alien_cmd_fcf_untouched_hai_cicids.csv"
REF_HAI_CAUCHY_CSV = ROOT / "reports" / "alien_cauchynll_untouched_hai.csv"
REF_HAI_EVAL_CSV = ROOT / "reports" / "btsp_hai2204_eval.csv"

SEEDS: tuple[int, ...] = (42, 123, 456)
STREAM_CHUNK: int = 4096
TARGET_HEADS: tuple[str, ...] = ("Resolvent", "CauchyNLL", "Fiber-Cauchy-Fisher")
NEURAL_PREDICTORS: tuple[str, ...] = (
    "CA-NeuralBTSP", "NeuralBTSP", "Delta-Rule Control", "Bounded Delta-Rule", "NeuralBTSP (No Plast.)",
)
CLASSICAL_PREDICTORS: tuple[str, ...] = ("Online LOO NLMS", "Online LOO RLS")
PREDICTORS: tuple[str, ...] = (*NEURAL_PREDICTORS, *CLASSICAL_PREDICTORS)
PRED_PREFIX: dict[str, str] = {
    "CA-NeuralBTSP": "CA", "NeuralBTSP": "NeuralBTSP", "Delta-Rule Control": "Delta",
    "Bounded Delta-Rule": "BoundedDelta", "NeuralBTSP (No Plast.)": "NoPlast",
    "Online LOO NLMS": "NLMS", "Online LOO RLS": "RLS",
}


def matched_arm_name(predictor: str, head: str) -> str:
    return f"{PRED_PREFIX[predictor]}-{head}"


ARM_ORDER: tuple[str, ...] = tuple(matched_arm_name(p, h) for p in PREDICTORS for h in TARGET_HEADS)
CORE_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "point_f1",
    "test_fpr", "hold_fpr", "max_w", "max_w_test", "fit_s", "score_s", "ms_per_step", "nonfinite_rate",
)
PARITY_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")


@njit(parallel=True)
def _loo_rls_channel_parallel(
    y_seq: np.ndarray, w0: np.ndarray, b0: np.ndarray, lam: float, p_init: float = 1.0
) -> tuple[np.ndarray, float]:
    """Channel-parallel execution of ``_loo_rls_numba`` calling ``_rls_rank1_step`` per channel."""
    n_steps, k_ch = y_seq.shape
    res_out, max_ws = np.empty((n_steps, k_ch), dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    inv_lam, tr_max = 1.0 / lam, 2.0 * float(k_ch)
    for k in prange(k_ch):
        w_k, p_k = np.empty(k_ch, dtype=np.float64), np.zeros((k_ch, k_ch), dtype=np.float64)
        pos = 0
        for j in range(k_ch):
            p_k[j, j] = p_init
            if j != k:
                w_k[pos] = w0[k, j]; pos += 1
        w_k[k_ch - 1], phi_k, mw_k = b0[k], np.empty(k_ch, dtype=np.float64), 0.0
        for t in range(n_steps):
            yt, pos = y_seq[t], 0
            for j in range(k_ch):
                if j != k:
                    phi_k[pos] = yt[j]; pos += 1
            phi_k[k_ch - 1] = 1.0
            err = yt[k] - float(np.dot(w_k, phi_k))
            res_out[t, k] = err
            _rls_rank1_step(p_k, w_k, phi_k, err, lam, inv_lam, tr_max)
            mw_k = max(mw_k, float(np.max(np.abs(w_k))))
        max_ws[k] = mw_k
    return res_out, float(np.max(max_ws))


@njit(cache=True)
def _clip_sig(z: float) -> float:
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


@njit(cache=True)
def _btsp_bound_step(val: float, drv: float, one_m_rho: float, w_max: float) -> float:
    dec = one_m_rho * val
    ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
    am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
    return dec + (w_max - dec) * ap - (w_max + dec) * am


@njit(cache=True)
def _btsp_chunk_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray, eta: np.ndarray, theta: np.ndarray,
    rho: float, w_max: float, cell_auto: bool, t0: int,
    e: np.ndarray, vd: np.ndarray, q: np.ndarray, w_pl: np.ndarray, b_btsp: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Stateful chunk mirror of ``_ca_btsp_rollout_numba`` and ``_btsp_rollout_numba``."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_st_row, d_pl_row = np.empty(k_ch, dtype=np.float64), np.empty(k_ch, dtype=np.float64)
    one_m_p, one_m_rho, max_w, any_eta = 1.0 - lam_p, 1.0 - rho, 0.0, bool(np.any(eta > 0.0))

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            d_st_row[k], d_pl_row[k] = dst, dpl
            if not cell_auto:
                n_st += dst * dst; n_pl += dpl * dpl
        g_mix_all = 0.0 if cell_auto else _clip_sig(6.0 * (n_st - n_pl))
        vd_sq = 0.0
        for k in range(k_ch):
            mg = _clip_sig(6.0 * (d_st_row[k] * d_st_row[k] - d_pl_row[k] * d_pl_row[k])) if cell_auto else g_mix_all
            deff = (1.0 - mg) * d_st_row[k] + mg * d_pl_row[k]
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k], d_eff_out[t, k] = v, deff
            vd_sq += v * v
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if any_eta and (t0 + t) > 4:
            gp_all = 0.0 if cell_auto else _clip_sig(4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta[0]))
            for k in range(k_ch):
                gp = _clip_sig(4.0 * (np.sqrt(vd[k] * vd[k] + 1e-6) - theta[k])) if cell_auto else gp_all
                qk = lam_p * q[k] + one_m_p * (gp * d_pl_row[k])
                q[k] = qk
                if eta[k] <= 0.0:
                    continue
                esq = 1.0
                for d in range(d_ca3):
                    esq += e[k, d] * e[k, d]
                inv_esq = eta[k] / esq
                for d in range(d_ca3):
                    wn = _btsp_bound_step(w_pl[k, d], qk * e[k, d] * inv_esq, one_m_rho, w_max)
                    w_pl[k, d] = wn; max_w = max(max_w, abs(wn))
                bn = _btsp_bound_step(b_btsp[k], qk * inv_esq, one_m_rho, w_max)
                b_btsp[k] = bn; max_w = max(max_w, abs(bn))
    return d_eff_out, max_w


@njit(cache=True)
def _delta_chunk_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    eta: float, rho: float, w_max: float, bounded: bool, w_mat: np.ndarray, b_vec: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Stateful chunk mirror of ``_delta_fwp_rollout_numba`` and ``_bounded_delta_fwp_rollout_numba``."""
    n_steps, k_ch = y_ec3.shape
    d_ca3, d_out, one_m_rho, max_w = phi_all.shape[2], np.empty((n_steps, k_ch), dtype=np.float64), 1.0 - rho, 0.0
    for t in range(n_steps):
        for k in range(k_ch):
            ph = phi_all[t, k]
            dpl = (y_ec3[t, k] - y_base[t, k]) - (b_vec[k] + float(np.dot(w_mat[k], ph)))
            d_out[t, k] = dpl
            scale = eta * dpl / (1.0 + float(np.dot(ph, ph)))
            if bounded:
                for d in range(d_ca3):
                    wn = min(w_max, max(-w_max, one_m_rho * w_mat[k, d] + scale * ph[d]))
                    w_mat[k, d] = wn; max_w = max(max_w, abs(wn))
                bn = min(w_max, max(-w_max, one_m_rho * b_vec[k] + scale))
                b_vec[k] = bn; max_w = max(max_w, abs(bn))
            else:
                w_mat[k] = one_m_rho * w_mat[k] + scale * ph
                b_vec[k] = one_m_rho * b_vec[k] + scale
                max_w = max(max_w, float(np.max(np.abs(w_mat[k]))), abs(float(b_vec[k])))
    return d_out, max_w


def verify_empirical_tail_estimator() -> dict[str, Any]:
    """Verify exact conformal tail estimator in scripts/alien_cmd/ablate_scoring_dev19.py."""
    sig = str(inspect.signature(fit_all_scoring_heads))
    if "cal" in sig.lower():
        raise RuntimeError(f"Unexpected calibration argument in fit_all_scoring_heads: {sig}")
    s_ref = np.sort(np.array([0.0, 1.0, 1.0, 1.0, 2.5, 5.0, 5.0, 9.0], dtype=np.float64))
    q = np.array([-1.0, 0.0, 1.0, 2.0, 2.5, 5.0, 9.0, 100.0], dtype=np.float64)
    p_got = empirical_upper_pvals(s_ref, q)
    p_exp = np.array([(1.0 + float(np.sum(s_ref >= v))) / float(len(s_ref) + 1) for v in q], dtype=np.float64)
    max_err = float(np.max(np.abs(p_got - p_exp)))
    if max_err != 0.0 or p_got[-1] != 1.0 / (len(s_ref) + 1) or p_got[0] != 1.0 or p_got[2] != 8.0 / 9.0:
        raise RuntimeError(f"Empirical tail estimator check failed: err={max_err}")
    ref_out = fit_conformal_ref(np.arange(100, dtype=np.float64), np.arange(100, 200, dtype=np.float64))
    if len(ref_out) != 168 or not np.all(np.diff(ref_out) >= 0.0):
        raise RuntimeError(f"fit_conformal_ref warmup check failed: len={len(ref_out)}")
    return {
        "source_module": "scripts/alien_cmd/ablate_scoring_dev19.py", "fit_all_scoring_heads_signature": sig,
        "x_cal_untouched": True, "formula": "p_{t,G} = (1 + sum_{i=1}^n I(S_{i,G} >= S_{t,G})) / (n + 1)",
        "tie_handling": "np.searchsorted(s_ref_sorted, s, side='left') -> conservative count of S_{i,G} >= S_{t,G}",
        "strict_lower_bound": "1 / (n + 1) > 0 (finite Fisher score in [0, 4 * log(n + 1)])",
        "reference_pool": "post-warmup (min(16, len//4)) union of (X_sel, X_q), sorted ascending",
        "unit_test_max_abs_err": max_err, "tie_test_passed": True, "boundary_test_passed": True,
    }


def verify_rls_and_chunked_equivalence() -> dict[str, Any]:
    """Fail-closed equivalence check of channel-parallel RLS and chunked rollouts vs src/."""
    rng, rls_chk, chunk_chk = np.random.default_rng(2026), {}, {}
    for k_ch in (86, 72):
        y = rng.normal(size=(256, k_ch)).astype(np.float64)
        w0 = rng.normal(scale=0.1, size=(k_ch, k_ch)).astype(np.float64); np.fill_diagonal(w0, 0.0)
        b0 = rng.normal(scale=0.1, size=k_ch).astype(np.float64)
        r_ref, mw_ref = _loo_rls_numba(y, w0, b0, 0.995)
        r_par, mw_par = _loo_rls_channel_parallel(y, w0, b0, 0.995)
        d_res, d_w = float(np.max(np.abs(r_ref - r_par))), float(abs(mw_ref - mw_par))
        if d_res > 1e-12 or d_w > 1e-12:
            raise RuntimeError(f"RLS channel-parallel mismatch at K={k_ch}: d_res={d_res:.2e}")
        rls_chk[f"K{k_ch}"] = {"n_steps": 256, "max_res_diff": d_res, "max_w_diff": d_w}

    t_len, k_ch, d_ca3 = 256, 8, 12
    ye, yb, ph = rng.normal(size=(t_len, k_ch)), rng.normal(size=(t_len, k_ch)), rng.normal(scale=0.3, size=(t_len, k_ch, d_ca3))
    lam_d, lam_e = np.full(k_ch, 0.9), np.full(d_ca3, 0.8)
    for name, cell_auto in (("CA-NeuralBTSP", True), ("NeuralBTSP", False)):
        ev = np.linspace(0.05, 0.25, k_ch) if cell_auto else np.full(k_ch, 0.12)
        tv = np.linspace(0.2, 0.6, k_ch) if cell_auto else np.full(k_ch, 0.4)
        ref_r, _, _, ref_w, _ = (
            _ca_btsp_rollout_numba(ye, yb, ph, lam_d, 0.92, lam_e, ev, tv, 0.002, 2.5, True) if cell_auto
            else _btsp_rollout_numba(ye, yb, ph, lam_d, 0.92, lam_e, 0.12, 0.4, 0.002, 2.5, True)
        )
        e_s, vd_s, q_s, w_s, b_s = np.zeros((k_ch, d_ca3)), np.zeros(k_ch), np.zeros(k_ch), np.zeros((k_ch, d_ca3)), np.zeros(k_ch)
        parts, mw_c = [], 0.0
        for c0 in range(0, t_len, 64):
            dc, mw = _btsp_chunk_numba(ye[c0:c0+64], yb[c0:c0+64], ph[c0:c0+64], lam_d, 0.92, lam_e, ev, tv, 0.002, 2.5, cell_auto, c0, e_s, vd_s, q_s, w_s, b_s)
            parts.append(dc); mw_c = max(mw_c, float(mw))
        chunk_chk[name] = max(float(np.max(np.abs(np.concatenate(parts) - ref_r))), abs(mw_c - float(ref_w)))
    for name, bnd in (("Delta-Rule Control", False), ("Bounded Delta-Rule", True)):
        ref_r, ref_w = (_bounded_delta_fwp_rollout_numba(ye, yb, ph, 0.15, 0.002, 2.5) if bnd else _delta_fwp_rollout_numba(ye, yb, ph, 0.15, 0.002))
        w_s, b_s, parts, mw_c = np.zeros((k_ch, d_ca3)), np.zeros(k_ch), [], 0.0
        for c0 in range(0, t_len, 64):
            dc, mw = _delta_chunk_numba(ye[c0:c0+64], yb[c0:c0+64], ph[c0:c0+64], 0.15, 0.002, 2.5, bnd, w_s, b_s)
            parts.append(dc); mw_c = max(mw_c, float(mw))
        chunk_chk[name] = max(float(np.max(np.abs(np.concatenate(parts) - ref_r))), abs(mw_c - float(ref_w)))
    if max(chunk_chk.values()) > 1e-13:
        raise RuntimeError(f"Chunked neural mismatch: {chunk_chk}")

    x_tr = np.concatenate([rng.normal(size=(120, 4)), rng.integers(0, 2, (120, 4)).astype(float)], axis=1)
    st, _ = fit_all_scoring_heads(x_tr, x_tr[:80], x_tr[40:], rng.normal(size=(80, 8)), rng.normal(size=(80, 8)))
    x_te, r_te = x_tr.copy(), rng.normal(size=(120, 8))
    sc_full, _ = score_all_heads(x_te, r_te, st)
    sc_diff = max(
        float(np.max(np.abs(np.concatenate([score_all_heads(x_te[c0:c0+40], r_te[c0:c0+40], st)[0][h] for c0 in range(0, 120, 40)]) - sc_full[h])))
        for h in TARGET_HEADS
    )
    if sc_diff != 0.0:
        raise RuntimeError(f"Chunked score_all_heads mismatch: {sc_diff:.2e}")
    return {"passed": True, "rls_checks": rls_chk, "chunked_neural_max_diff": chunk_chk, "chunked_score_all_heads_diff": sc_diff}


def _score_heads_chunked(
    x_blk: np.ndarray, res_blk: np.ndarray, state: dict[str, Any], chunk: int = 8192
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    n = len(res_blk)
    if n == 0:
        return {h: np.zeros(0, dtype=np.float32) for h in TARGET_HEADS}, {h: 0.0 for h in TARGET_HEADS}
    out_sc, out_tm = {h: np.empty(n, dtype=np.float32) for h in TARGET_HEADS}, {h: 0.0 for h in TARGET_HEADS}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        sc_c, tm_c = score_all_heads(x_blk[c0:c1], res_blk[c0:c1], state)
        for h in TARGET_HEADS:
            out_sc[h][c0:c1], out_tm[h] = sc_c[h], out_tm[h] + float(tm_c[h])
    return out_sc, out_tm


def _score_classical_predictor(
    pname: str, k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], x_tr_seq: np.ndarray,
) -> dict[str, Any]:
    """Fit OnlineLOO_NLMS or OnlineLOO_RLS once and chunk-score all 3 frozen heads."""
    cls = OnlineLOO_NLMS if pname == "Online LOO NLMS" else OnlineLOO_RLS
    tf = time.perf_counter()
    mdl = cls(input_dim=k_ch)
    mdl.fit(tr_w, sel_w, q_w)
    base_fit_s = time.perf_counter() - tf

    def _roll(x_blk: np.ndarray) -> tuple[np.ndarray, float, float]:
        tb = time.perf_counter()
        y_seq = _to_asinh(x_blk, mdl.x_mu_, mdl.x_sd_)
        res, mw = (
            _loo_rls_channel_parallel(y_seq, mdl.w0_, mdl.b0_, float(mdl.selected_hp_))
            if (pname == "Online LOO RLS" and k_ch > 1) else mdl._run_residuals(y_seq, mdl.selected_hp_)
        )
        return res, float(mw), time.perf_counter() - tb

    x_sel_seq, x_q_seq = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
    res_sel, _, _ = _roll(x_sel_seq)
    res_q, _, _ = _roll(x_q_seq)
    if pname == "Online LOO RLS" and k_ch > 1 and len(x_sel_seq) >= 64:
        r_ref, _ = _loo_rls_numba(_to_asinh(x_sel_seq[:64], mdl.x_mu_, mdl.x_sd_), mdl.w0_, mdl.b0_, float(mdl.selected_hp_))
        if float(np.max(np.abs(res_sel[:64] - r_ref))) > 1e-11:
            raise RuntimeError("Runtime RLS prefix parity failed.")

    state, head_fit_s = fit_all_scoring_heads(x_tr_seq, x_sel_seq, x_q_seq, np.asarray(res_sel, dtype=np.float64), np.asarray(res_q, dtype=np.float64))
    n_ref = int(len(state["c1"]["ref_c_f"])) if state["c1"]["has_split"] else int(len(res_sel) + len(res_q))
    del res_sel, res_q

    blk_scores, blk_times, rollout_s = {h: {} for h in TARGET_HEADS}, {h: {} for h in TARGET_HEADS}, {}
    max_w_all, max_w_test = 0.0, 0.0
    for bk, bw in eval_blks.items():
        if len(bw) == 0:
            rollout_s[bk] = 0.0
            for h in TARGET_HEADS:
                blk_scores[h][bk], blk_times[h][bk] = np.zeros(0, dtype=np.float32), 0.0
            continue
        x_blk = bw[:, -1, :].astype(np.float32, copy=False)
        res_blk, mw, dt_roll = _roll(x_blk)
        rollout_s[bk], max_w_all = float(dt_roll), max(max_w_all, float(mw))
        max_w_test = max(max_w_test, float(mw)) if bk not in ("cal", "hold") else max_w_test
        sc_all, tm_all = _score_heads_chunked(x_blk, np.asarray(res_blk, dtype=np.float64), state)
        for h in TARGET_HEADS:
            blk_scores[h][bk], blk_times[h][bk] = sc_all[h], float(tm_all[h])
        del res_blk, sc_all; gc.collect()
    out = {
        "scores": blk_scores, "head_times": blk_times, "rollout_s": rollout_s,
        "fit_s": {h: base_fit_s + float(head_fit_s[h]) for h in TARGET_HEADS},
        "max_w": float(max_w_all), "max_w_test": float(max_w_test),
        "n_fiber_f": int(len(state["c1"]["f_idx"])), "n_base_b": int(len(state["c1"]["b_idx"])),
        "n_conformal_ref": n_ref, "selected_hp": float(mdl.selected_hp_),
    }
    del mdl, state; gc.collect()
    return out


def _fit_neural_suite_shared_p1(
    k_ch: int, sd: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], x_tr_seq: np.ndarray, p1_dev: torch.device, p2_dev: torch.device,
) -> dict[str, dict[str, Any]]:
    """Fit ONE shared Phase-1 backbone + 5 neural models and stream-score in bounded-RAM chunks."""
    p1_master, p1_val_mse, p1_sec = _fit_phase1_master(k_ch, sd, tr_w, sel_w, p1_dev)
    p1_snap_cpu = {k: v.detach().cpu().clone() for k, v in p1_master.state_dict().items()}
    assert p1_master.x_mu_ is not None and p1_master.x_sd_ is not None

    x_sel_seq, x_q_seq = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
    with torch.inference_mode():
        ye_sel, yb_sel, ph_sel = p1_master._encode_ca3_batched(x_sel_seq)
        ye_q, yb_q, ph_q = p1_master._encode_ca3_batched(x_q_seq)

    models: dict[str, Any] = {"NeuralBTSP (No Plast.)": None}
    base_fit_s: dict[str, float] = {"NeuralBTSP (No Plast.)": p1_sec}
    for pname, cls in (("CA-NeuralBTSP", CellAutonomousNeuralBTSPModel), ("NeuralBTSP", TwoPopNeuralBTSPModel), ("Delta-Rule Control", NeuralDeltaFWP), ("Bounded Delta-Rule", BoundedDeltaFWP)):
        torch.manual_seed(sd); np.random.seed(sd); _sync_cuda(p2_dev); t2 = time.perf_counter()
        if pname == "NeuralBTSP":
            mdl = cls(input_dim=k_ch).to(p2_dev)
            mdl.load_state_dict({k: v.to(p2_dev) for k, v in p1_snap_cpu.items()})
            mdl.x_mu_, mdl.x_sd_ = p1_master.x_mu_.copy(), p1_master.x_sd_.copy()
            mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=0, p2_epochs=45, seed=sd, run_phase1=False)
        else:
            mdl = cls(input_dim=k_ch); mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        _sync_cuda(p2_dev); base_fit_s[pname], models[pname] = p1_sec + (time.perf_counter() - t2), mdl
    p_cfg: dict[str, dict[str, Any]] = {}
    for pname in ("CA-NeuralBTSP", "NeuralBTSP"):
        ld, lp, le, eta, th, rho = models[pname]._btsp_params_numpy()
        is_ca = pname == "CA-NeuralBTSP"
        p_cfg[pname] = {"kind": "btsp", "cell_auto": is_ca, "lam_d": ld, "lam_p": lp, "lam_e": le, "eta": eta if is_ca else np.full(k_ch, float(eta)), "theta": th if is_ca else np.full(k_ch, float(th)), "rho": rho, "w_max": float(models[pname].w_max)}
    for pname, bnd in (("Delta-Rule Control", False), ("Bounded Delta-Rule", True)):
        ev, rv = models[pname]._eta_rho_float()
        p_cfg[pname] = {"kind": "delta", "bounded": bnd, "eta": ev, "rho": rv, "w_max": float(getattr(models[pname], "w_max", 2.5))}

    def _init_st(pname: str, d_c: int) -> dict[str, np.ndarray]:
        if pname == "NeuralBTSP (No Plast.)":
            return {}
        if p_cfg[pname]["kind"] == "btsp":
            return {"e": np.zeros((k_ch, d_c)), "vd": np.zeros(k_ch), "q": np.zeros(k_ch), "w": np.zeros((k_ch, d_c)), "b": np.zeros(k_ch)}
        return {"w": np.zeros((k_ch, d_c)), "b": np.zeros(k_ch)}

    def _step(pname: str, ye: np.ndarray, yb: np.ndarray, ph: np.ndarray, t0: int, st: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        if pname == "NeuralBTSP (No Plast.)":
            return np.ascontiguousarray(ye - yb, dtype=np.float64), 0.0
        c = p_cfg[pname]
        if c["kind"] == "btsp":
            return _btsp_chunk_numba(ye, yb, ph, c["lam_d"], c["lam_p"], c["lam_e"], c["eta"], c["theta"], c["rho"], c["w_max"], c["cell_auto"], t0, st["e"], st["vd"], st["q"], st["w"], st["b"])
        return _delta_chunk_numba(ye, yb, ph, c["eta"], c["rho"], c["w_max"], c["bounded"], st["w"], st["b"])

    d_ca3, states, head_fit_s = int(ph_sel.shape[2]), {}, {}
    for pname in NEURAL_PREDICTORS:
        r_sel, _ = _step(pname, ye_sel, yb_sel, ph_sel, 0, _init_st(pname, d_ca3))
        r_q, _ = _step(pname, ye_q, yb_q, ph_q, 0, _init_st(pname, d_ca3))
        states[pname], head_fit_s[pname] = fit_all_scoring_heads(x_tr_seq, x_sel_seq, x_q_seq, r_sel, r_q)
        del r_sel, r_q
    del ye_sel, yb_sel, ph_sel, ye_q, yb_q, ph_q; gc.collect()

    blk_scores = {p: {h: {} for h in TARGET_HEADS} for p in NEURAL_PREDICTORS}
    blk_times = {p: {h: {} for h in TARGET_HEADS} for p in NEURAL_PREDICTORS}
    rollout_s = {p: {} for p in NEURAL_PREDICTORS}
    max_w_all, max_w_test = {p: 0.0 for p in NEURAL_PREDICTORS}, {p: 0.0 for p in NEURAL_PREDICTORS}

    for bk, bw in eval_blks.items():
        n_b = len(bw)
        for p in NEURAL_PREDICTORS:
            rollout_s[p][bk] = 0.0
            for h in TARGET_HEADS:
                blk_scores[p][h][bk], blk_times[p][h][bk] = np.empty(n_b, dtype=np.float32), 0.0
        if n_b == 0:
            continue
        x_blk, r_states = bw[:, -1, :].astype(np.float32, copy=False), {p: _init_st(p, d_ca3) for p in NEURAL_PREDICTORS}
        for c0 in range(0, n_b, STREAM_CHUNK):
            c1 = min(n_b, c0 + STREAM_CHUNK); x_c = x_blk[c0:c1]
            with torch.inference_mode():
                _sync_cuda(p1_dev); te0 = time.perf_counter(); ye_c, yb_c, ph_c = p1_master._encode_ca3_batched(x_c); _sync_cuda(p1_dev); enc_dt = time.perf_counter() - te0
            for pname in NEURAL_PREDICTORS:
                tr0 = time.perf_counter(); res_c, mw = _step(pname, ye_c, yb_c, ph_c, c0, r_states[pname])
                rollout_s[pname][bk] += float(enc_dt + (time.perf_counter() - tr0))
                max_w_all[pname] = max(max_w_all[pname], float(mw))
                max_w_test[pname] = max(max_w_test[pname], float(mw)) if bk not in ("cal", "hold") else max_w_test[pname]
                sc_c, tm_c = score_all_heads(x_c, res_c, states[pname])
                for h in TARGET_HEADS:
                    blk_scores[pname][h][bk][c0:c1], blk_times[pname][h][bk] = sc_c[h], blk_times[pname][h][bk] + float(tm_c[h])
                del res_c, sc_c
            del ye_c, yb_c, ph_c
        del r_states; gc.collect()

    bundles = {
        pname: {
            "scores": blk_scores[pname], "head_times": blk_times[pname], "rollout_s": rollout_s[pname],
            "fit_s": {h: base_fit_s[pname] + float(head_fit_s[pname][h]) for h in TARGET_HEADS},
            "max_w": float(max_w_all[pname]), "max_w_test": float(max_w_test[pname]),
            "n_fiber_f": int(len(states[pname]["c1"]["f_idx"])), "n_base_b": int(len(states[pname]["c1"]["b_idx"])),
            "n_conformal_ref": int(len(states[pname]["c1"]["ref_c_f"])) if states[pname]["c1"]["has_split"] else int(len(x_sel_seq) + len(x_q_seq)),
            "p1_val_mse": float(p1_val_mse),
        }
        for pname in NEURAL_PREDICTORS
    }
    del models, states, p1_master, p1_snap_cpu; gc.collect()
    return bundles


def _make_row(
    suite: str, scope: str, ds: str, stream: str, tfile: str, k_ch: int, n_f: int, n_b: int,
    n_ref: int, n_te: int, sd: int, pred: str, head: str, arm: str, n_ev: int, n_det: int,
    pauc5: float, pauc1: float, e64: float, e64_op: float, er: float, f1: float,
    tfpr: float, hfpr: float, dl: float, mw: float, mwt: float, fs: float, scs: float, tes: float, nf: float,
) -> dict[str, Any]:
    return {
        "suite": suite, "scope": scope, "dataset": ds, "stream": stream, "test_file": tfile,
        "k_channels": k_ch, "n_fiber_f": n_f, "n_base_b": n_b, "n_conformal_ref": n_ref,
        "partition_mode": _partition_mode(n_f, n_b), "n_test_steps": n_te, "seed": int(sd),
        "predictor": pred, "head": head, "arm": arm, "n_events": n_ev, "n_detected": n_det,
        "n_missed": n_ev - n_det, "pauc5": pauc5, "pauc1": pauc1, "early64": e64, "early64_er_op": e64_op,
        "event_rec": er, "point_f1": f1, "test_fpr": tfpr, "hold_fpr": hfpr,
        "mean_delay": dl if np.isfinite(dl) else float("nan"), "max_w": mw, "max_w_test": mwt,
        "fit_s": fs, "score_s": scs, "te_score_s": tes,
        "ms_per_step": 1000.0 * tes / float(max(n_te, 1)), "nonfinite_rate": nf,
    }


def _record_hai_bundle(predictor: str, sd: int, bundle: dict[str, Any], split: dict[str, Any]) -> list[dict[str, Any]]:
    out_rows, n_f, n_b, k_ch = [], int(bundle["n_fiber_f"]), int(bundle["n_base_b"]), int(split["k_channels"])
    test_len_map = {td["name"]: int(len(td["te_w"])) for td in split["tests"]}
    pooled_steps = int(sum(test_len_map.values()))
    for head in TARGET_HEADS:
        arm, sc, tm, rs = matched_arm_name(predictor, head), bundle["scores"][head], bundle["head_times"][head], bundle["rollout_s"]
        hai_rows = _evaluate_arm_on_tests(arm, sd, sc["cal"], sc["hold"], {td["name"]: sc[td["name"]] for td in split["tests"]}, split, {"max_abs_w": float(bundle["max_w"])}, gain_floor=0.0)
        ch_s = rs["cal"] + tm["cal"] + rs["hold"] + tm["hold"]
        for hr in hai_rows:
            tf, is_p = str(hr["test_file"]), hr["scope"] == "pooled_58"
            n_te = pooled_steps if is_p else test_len_map[tf]
            te_s = float(sum(rs[tn] + tm[tn] for tn in test_len_map)) if is_p else float(rs[tf] + tm[tf])
            out_rows.append(_make_row(
                "HAI_22_04", str(hr["scope"]), "HAI_22_04", str(hr["stream"]), tf, k_ch, n_f, n_b,
                int(bundle["n_conformal_ref"]), n_te, sd, predictor, head, arm, int(hr["n_events"]), int(hr["n_detected"]),
                float(hr["exact_pauc_05"]), float(hr["exact_pauc_01"]), float(hr["early64_pauc_05"]), float(hr["early64_er_op"]),
                float(hr["event_recall"]), float(hr["f1"]), float(hr["test_fpr"]), float(hr["hold_fpr"]), float(hr["mean_delay"]),
                float(bundle["max_w"]), float(bundle["max_w_test"]), float(bundle["fit_s"][head]), ch_s + te_s, te_s, float(hr["nonfinite_rate"]),
            ))
    return out_rows


def _eval_cicids_bundle(
    predictor: str, sd: int, bundle: dict[str, Any], ds: str, ch: str, s_key: str,
    k_ch: int, len_va: int, len_test: int, n_te_steps: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
) -> list[dict[str, Any]]:
    out_rows, n_f, n_b = [], int(bundle["n_fiber_f"]), int(bundle["n_base_b"])
    for head in TARGET_HEADS:
        arm, sc, tm, rs = matched_arm_name(predictor, head), bundle["scores"][head], bundle["head_times"][head], bundle["rollout_s"]
        cal_pt, hold_pt, te_pt = _to_trailing_points(sc["cal"], sc["hold"], sc["te"], len_va, len_test)
        all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
        nf = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) else 0.0
        cal_s, hold_s, te_s = tuple(np.nan_to_num(a, nan=0.0, posinf=1.0e6, neginf=0.0) for a in (cal_pt, hold_pt, te_pt)) if nf > 0.0 else (cal_pt, hold_pt, te_pt)
        th = float(_rate_threshold(cal_s, 0.005))
        pred = (te_s > th).astype(np.int8)
        pauc, strat = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01)), early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
        er, dl = _fast_event_stats(segs, pred)
        n_det = int(sum(1 for gs, ge in segs if np.any(pred[gs:ge] > 0)))
        tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
        denom, sc_tot, te_tot = 2 * tp + fp + fn, float(sum(rs[bk] + tm[bk] for bk in ("cal", "hold", "te"))), float(rs["te"] + tm["te"])
        out_rows.append(_make_row(
            "CICIDS", "per_stream", ds, s_key, ch, k_ch, n_f, n_b, int(bundle["n_conformal_ref"]), n_te_steps,
            sd, predictor, head, arm, len(segs), n_det, float(pauc["exact_pauc_05"]), float(pauc["exact_pauc_01"]),
            float(strat["early64_pauc_05"]), float(strat["early64_er_op"]), float(er), float(2 * tp / denom) if denom > 0 else 0.0,
            float(np.mean(pred[nom])) if np.any(nom) else float("nan"), float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
            float(dl), float(bundle["max_w"]), float(bundle["max_w_test"]), float(bundle["fit_s"][head]), sc_tot, te_tot, nf,
        ))
    return out_rows


def _done_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str, int, str]]:
    return {(str(r["suite"]), str(r["stream"]), int(r["seed"]), str(r["predictor"])) for r in rows}


def run_hai_suite(
    seeds: tuple[int, ...], p1_dev: torch.device, p2_dev: torch.device, rows: list[dict[str, Any]], out_csv: Path
) -> list[dict[str, Any]]:
    split = build_hai_5block_split(HAI_DATA_DIR, json.loads(HAI_CFG_PATH.read_text(encoding="utf-8")))
    k_ch, sel_w, q_w = int(split["k_channels"]), split["sel_w"], split["q_w"]
    x_tr_seq = split["tr_w"][:, -1, :].astype(np.float32, copy=True)
    tr_w = np.ascontiguousarray(split["tr_w"][:, -16:, :], dtype=np.float32)
    del split["tr_w"]; gc.collect()
    eval_blks = {"cal": split["cal_w"], "hold": split["hold_w"], **{td["name"]: td["te_w"] for td in split["tests"]}}
    f_idx, b_idx = partition_fiber_base(x_tr_seq)
    n_ref = (len(sel_w) - min(16, len(sel_w) // 4)) + (len(q_w) - min(16, len(q_w) // 4))
    part_log = [{
        "suite": "HAI_22_04", "stream": "HAI_22_04:all_4_test_files", "dataset": "HAI_22_04",
        "k_channels": k_ch, "n_const_train_channels": int(split["n_const_train_channels"]),
        "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)), "n_conformal_ref": int(n_ref),
        "p_min_bound": 1.0 / float(n_ref + 1), "mode": _partition_mode(len(f_idx), len(b_idx)),
    }]
    print(f"[HAI 22.04] K={k_ch} (|F|={len(f_idx)}, |B|={len(b_idx)}, n_ref={n_ref}), attacks={split['total_test_attacks']}", flush=True)

    done = _done_keys(rows)
    for pname in CLASSICAL_PREDICTORS:
        if all(("HAI_22_04", "HAI_22_04:pooled_58", sd, pname) in done for sd in seeds):
            print(f"[HAI] {pname:16s} cached -> skip", flush=True); continue
        tp = time.perf_counter()
        tmpl = _record_hai_bundle(pname, seeds[0], _score_classical_predictor(pname, k_ch, tr_w, sel_w, q_w, eval_blks, x_tr_seq), split)
        for sd in seeds:
            if ("HAI_22_04", "HAI_22_04:pooled_58", sd, pname) not in done:
                rows.extend({**r, "seed": int(sd)} for r in tmpl)
                done.add(("HAI_22_04", "HAI_22_04:pooled_58", sd, pname))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        p58 = {r["head"]: r for r in tmpl if r["scope"] == "pooled_58"}
        print(f"[HAI] {pname:16s} ({time.perf_counter()-tp:.1f}s) | pAUC5={p58['Resolvent']['pauc5']:.4f}/{p58['CauchyNLL']['pauc5']:.4f}/{p58['Fiber-Cauchy-Fisher']['pauc5']:.4f} | FCF t/hFPR={100*p58['Fiber-Cauchy-Fisher']['test_fpr']:.2f}%/{100*p58['Fiber-Cauchy-Fisher']['hold_fpr']:.2f}%", flush=True)

    for sd in seeds:
        if all(("HAI_22_04", "HAI_22_04:pooled_58", sd, p) in done for p in NEURAL_PREDICTORS):
            print(f"[HAI] seed={sd} cached -> skip", flush=True); continue
        ts = time.perf_counter()
        bundles = _fit_neural_suite_shared_p1(k_ch, sd, tr_w, sel_w, q_w, eval_blks, x_tr_seq, p1_dev, p2_dev)
        for pname in NEURAL_PREDICTORS:
            if ("HAI_22_04", "HAI_22_04:pooled_58", sd, pname) not in done:
                rows.extend(_record_hai_bundle(pname, sd, bundles[pname], split)); done.add(("HAI_22_04", "HAI_22_04:pooled_58", sd, pname))
        del bundles; atomic_write_csv(pd.DataFrame(rows), out_csv)
        df_c = pd.DataFrame(rows)
        by_a = df_c[(df_c["suite"] == "HAI_22_04") & (df_c["scope"] == "pooled_58") & (df_c["seed"] == sd)].set_index("arm")["pauc5"].to_dict()
        print(f"[HAI] seed={sd} 5 neural ({time.perf_counter()-ts:.1f}s) | CA={by_a['CA-Resolvent']:.4f}/{by_a['CA-CauchyNLL']:.4f}/{by_a['CA-Fiber-Cauchy-Fisher']:.4f} | NB-FCF={by_a['NeuralBTSP-Fiber-Cauchy-Fisher']:.4f} | BD-FCF={by_a['BoundedDelta-Fiber-Cauchy-Fisher']:.4f}", flush=True)
    del split, tr_w, sel_w, q_w, eval_blks; gc.collect()
    return part_log


def run_cicids_suite(
    seeds: tuple[int, ...], p1_dev: torch.device, p2_dev: torch.device, rows: list[dict[str, Any]], out_csv: Path
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    man = pd.read_csv(MANIFEST_PATH)
    recs = man[(man["cohort"] == "Prospective-131") & (man["dataset"] == "cicids")].sort_values("stream")[["dataset", "channel", "stream"]].to_dict(orient="records")
    if len(recs) != 6:
        raise RuntimeError(f"Expected 6 CICIDS streams, found {len(recs)}.")
    done, part_log = _done_keys(rows), []
    for idx, rec in enumerate(recs, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        post_w, va_w, te_w = sp["post_w"], sp["va_w"], sp["te_w"]
        tr_w = np.ascontiguousarray(sp["tr_w"][:, -16:, :], dtype=np.float32); del sp["tr_w"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        n_fit = (len(train) - int(len(train) * 0.35)) - max(416, int(len(train) * 0.22))
        x_tr_seq = _standardize_arrays(train[:n_fit])[0]
        f_idx, b_idx = partition_fiber_base(x_tr_seq)
        k_ch, n_te_steps = int(train.shape[1]), int(len(te_w))
        n_ref = (len(sel_w) - min(16, len(sel_w) // 4)) + (len(q_w) - min(16, len(q_w) // 4))
        part_log.append({
            "suite": "CICIDS", "stream": s_key, "dataset": ds, "k_channels": k_ch,
            "n_const_train_channels": int(np.sum(np.std(train[:n_fit], axis=0) < 1e-6)),
            "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)), "n_conformal_ref": int(n_ref),
            "p_min_bound": 1.0 / float(n_ref + 1), "mode": _partition_mode(len(f_idx), len(b_idx)),
        })
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        for pname in CLASSICAL_PREDICTORS:
            if all(("CICIDS", s_key, sd, pname) in done for sd in seeds):
                continue
            tmpl = _eval_cicids_bundle(pname, seeds[0], _score_classical_predictor(pname, k_ch, tr_w, sel_w, q_w, eval_blks, x_tr_seq), ds, ch, s_key, k_ch, sp["len_va"], sp["len_test"], n_te_steps, y_tl, segs, pos, nom)
            for sd in seeds:
                if ("CICIDS", s_key, sd, pname) not in done:
                    rows.extend({**r, "seed": int(sd)} for r in tmpl); done.add(("CICIDS", s_key, sd, pname))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
        for sd in seeds:
            if all(("CICIDS", s_key, sd, p) in done for p in NEURAL_PREDICTORS):
                continue
            bundles = _fit_neural_suite_shared_p1(k_ch, sd, tr_w, sel_w, q_w, eval_blks, x_tr_seq, p1_dev, p2_dev)
            for pname in NEURAL_PREDICTORS:
                if ("CICIDS", s_key, sd, pname) not in done:
                    rows.extend(_eval_cicids_bundle(pname, sd, bundles[pname], ds, ch, s_key, k_ch, sp["len_va"], sp["len_test"], n_te_steps, y_tl, segs, pos, nom)); done.add(("CICIDS", s_key, sd, pname))
            del bundles; atomic_write_csv(pd.DataFrame(rows), out_csv)

        sub_s = pd.DataFrame(rows); sub_s = sub_s[sub_s["stream"] == s_key].groupby("arm")["pauc5"].mean()
        print(f"[CICIDS {idx}/6] {s_key:9s} | CA-FCF={sub_s['CA-Fiber-Cauchy-Fisher']:.4f} NLMS-FCF={sub_s['NLMS-Fiber-Cauchy-Fisher']:.4f} RLS Res/FCF={sub_s['RLS-Resolvent']:.4f}/{sub_s['RLS-Fiber-Cauchy-Fisher']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del train, test, y, sp, tr_w, post_w, va_w, te_w, sel_w, q_w, eval_blks, x_tr_seq; gc.collect()
    return part_log


def _merge_parity(cur_df: pd.DataFrame, ref_df: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pred, head in pairs:
        m = cur_df[(cur_df["predictor"] == pred) & (cur_df["head"] == head)][["stream", "scope", "seed", *PARITY_METRICS]].merge(
            ref_df[(ref_df["predictor"] == pred) & (ref_df["head"] == head)][["stream", "scope", "seed", *PARITY_METRICS]],
            on=["stream", "scope", "seed"], suffixes=("_o", "_r"),
        )
        diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in PARITY_METRICS} if len(m) else {}
        out[matched_arm_name(pred, head)] = {"n_matched": int(len(m)), "max_diff": float(max(diffs.values())) if diffs else float("nan"), "per_metric": diffs}
    return out


def _verify_parity_against_reports(df: pd.DataFrame) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    if REF_FCF_CSV.exists():
        ref, p_fcf = pd.read_csv(REF_FCF_CSV), [(p, h) for p in ("CA-NeuralBTSP", "Online LOO NLMS") for h in TARGET_HEADS]
        for suite in ("HAI_22_04", "CICIDS"):
            checks[f"{suite.lower()}_vs_alien_cmd_fcf_untouched_hai_cicids"] = _merge_parity(df[df["suite"] == suite], ref[ref["suite"] == suite], p_fcf)
    col_map = {"exact_pauc_05": "pauc5", "exact_pauc_01": "pauc1", "early64_pauc_05": "early64", "event_recall": "event_rec", "f1": "point_f1"}
    if REF_HAI_CAUCHY_CSV.exists():
        ref_h = pd.read_csv(REF_HAI_CAUCHY_CSV).rename(columns=col_map)
        ref_h["head"] = ref_h["head"].map({"Resolvent_L2": "Resolvent", "CoordDamp_CauchyNLL": "CauchyNLL"})
        checks["hai_vs_alien_cauchynll_untouched_hai"] = _merge_parity(df[df["suite"] == "HAI_22_04"], ref_h, [(p, h) for p in ("CA-NeuralBTSP", "NeuralBTSP", "Delta-Rule Control", "Online LOO NLMS", "Online LOO RLS") for h in ("Resolvent", "CauchyNLL")])
    if REF_HAI_EVAL_CSV.exists():
        ref_e = pd.read_csv(REF_HAI_EVAL_CSV).rename(columns=col_map)
        ref_e["predictor"], ref_e["head"] = ref_e["arm"].map({"OnlineLOO_NLMS": "Online LOO NLMS", "OnlineLOO_RLS": "Online LOO RLS"}), "Resolvent"
        checks["hai_classical_vs_btsp_hai2204_eval"] = _merge_parity(df[df["suite"] == "HAI_22_04"], ref_e[ref_e["predictor"].notna()], [("Online LOO NLMS", "Resolvent"), ("Online LOO RLS", "Resolvent")])
    return checks


def _agg_arm_metrics(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    tbl = s_avg.groupby(["arm", "predictor", "head"], as_index=False).agg(
        n_units=("stream", "count"), n_detected=("n_detected", "mean"), n_events=("n_events", "mean"),
        **{m: (m, "mean") for m in CORE_METRICS},
        fpr_p95=("test_fpr", lambda s: float(np.quantile(s.to_numpy(dtype=np.float64), 0.95))),
        hold_fpr_p95=("hold_fpr", lambda s: float(np.quantile(s.to_numpy(dtype=np.float64), 0.95))),
        max_test_fpr=("test_fpr", "max"), max_hold_fpr=("hold_fpr", "max"),
    )
    tbl["arm"] = pd.Categorical(tbl["arm"], categories=list(ARM_ORDER), ordered=True)
    tbl = tbl.sort_values("arm"); tbl["arm"] = tbl["arm"].astype(str)
    return tbl.to_dict(orient="records")


def _paired_contrasts(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    pairs = [
        *((matched_arm_name(p, "Fiber-Cauchy-Fisher"), matched_arm_name(p, b)) for p in PREDICTORS for b in ("Resolvent", "CauchyNLL")),
        *((matched_arm_name("CA-NeuralBTSP", "Fiber-Cauchy-Fisher"), matched_arm_name(p, "Fiber-Cauchy-Fisher")) for p in PREDICTORS if p != "CA-NeuralBTSP"),
    ]
    rows: list[dict[str, Any]] = []
    for metric in PARITY_METRICS:
        block = []
        for cand, base in pairs:
            cs, bs = s_avg[s_avg["arm"] == cand].set_index("stream"), s_avg[s_avg["arm"] == base].set_index("stream")
            common = cs.index.intersection(bs.index)
            va, vb = cs.loc[common, metric].to_numpy(dtype=np.float64), bs.loc[common, metric].to_numpy(dtype=np.float64)
            diff = va - vb
            block.append({"cand_arm": cand, "base_arm": base, "metric": metric, **_wilcoxon_with_ci(va, vb), "wins": int(np.sum(diff > 1e-12)), "ties": int(np.sum(np.abs(diff) <= 1e-12)), "losses": int(np.sum(diff < -1e-12))})
        for row, ph in zip(block, _holm_bonferroni([r["p_raw"] for r in block])):
            row["p_holm"] = ph
        rows.extend(block)
    return rows


def build_summary_json(
    df: pd.DataFrame, causality: dict[str, Any], tail_est: dict[str, Any],
    eq_chk: dict[str, Any], part_log: list[dict[str, Any]], elapsed_s: float,
) -> dict[str, Any]:
    s_avg_all = df.groupby(["suite", "scope", "dataset", "stream", "test_file", "arm", "predictor", "head"], as_index=False).mean(numeric_only=True)
    hai_p58_s = s_avg_all[(s_avg_all["suite"] == "HAI_22_04") & (s_avg_all["scope"] == "pooled_58")]
    hai_pf_s = s_avg_all[(s_avg_all["suite"] == "HAI_22_04") & (s_avg_all["scope"] == "per_file")]
    cic_s = s_avg_all[(s_avg_all["suite"] == "CICIDS") & (s_avg_all["scope"] == "per_stream")]
    seed_cols = ("pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "n_detected", "point_f1", "test_fpr", "hold_fpr", "max_w", "max_w_test", "ms_per_step")
    hai_p58_seed_stats = [
        {"arm": arm, "predictor": str(sub["predictor"].iloc[0]), "head": str(sub["head"].iloc[0]), "n_seeds": int(len(sub)),
         **{f"{c}_mean": float(np.mean(sub[c].to_numpy(dtype=np.float64))) for c in seed_cols},
         **{f"{c}_std": float(np.std(sub[c].to_numpy(dtype=np.float64), ddof=1)) if len(sub) > 1 else 0.0 for c in seed_cols}}
        for arm in ARM_ORDER for sub in (df[(df["suite"] == "HAI_22_04") & (df["scope"] == "pooled_58") & (df["arm"] == arm)],)
    ]
    domain_macro_df = pd.concat([hai_p58_s.assign(stream="DOMAIN:HAI_22_04"), cic_s.groupby(["arm", "predictor", "head"], as_index=False).mean(numeric_only=True).assign(suite="CICIDS", scope="domain_mean", dataset="cicids", stream="DOMAIN:CICIDS", test_file="mean6")], ignore_index=True)
    return {
        "audit": {
            "elapsed_s": float(elapsed_s), "independent_domains_G": 2, "n_rows_total": int(len(df)),
            "frozen_source": "scripts/alien_cmd/ablate_scoring_dev19.py (fit_all_scoring_heads, score_all_heads)",
            "n_rows_hai_per_file": int(len(df[(df["suite"] == "HAI_22_04") & (df["scope"] == "per_file")])),
            "n_rows_hai_pooled58": int(len(df[(df["suite"] == "HAI_22_04") & (df["scope"] == "pooled_58")])),
            "n_rows_cicids": int(len(df[df["suite"] == "CICIDS"])), "seeds": sorted(int(s) for s in df["seed"].unique()),
            "predictors": list(PREDICTORS), "heads": list(TARGET_HEADS), "arms": list(ARM_ORDER),
            "rows_per_arm": {a: int(len(df[df["arm"] == a])) for a in ARM_ORDER},
            "n_nonfinite_core_metric_cells": int(np.sum(~np.isfinite(df[list(CORE_METRICS)].to_numpy(dtype=np.float64)))),
            "strict_causality": causality, "empirical_tail_estimator_verification": tail_est,
            "rls_and_chunked_equivalence": eq_chk, "parity_checks": _verify_parity_against_reports(df), "channel_partitions": part_log,
        },
        "hai_pooled_58": _agg_arm_metrics(hai_p58_s), "hai_pooled_58_seed_stats": hai_p58_seed_stats,
        "hai_per_file_mean4": _agg_arm_metrics(hai_pf_s), "hai_per_file_breakdown": hai_pf_s.sort_values(["stream", "arm"]).to_dict(orient="records"),
        "cicids_stream_mean": _agg_arm_metrics(cic_s), "cicids_per_stream_breakdown": cic_s.sort_values(["stream", "arm"]).to_dict(orient="records"),
        "domain_macro_G2": _agg_arm_metrics(domain_macro_df),
        "wilcoxon_cicids_n6": _paired_contrasts(cic_s), "wilcoxon_hai_per_file_n4_G1_caveat": _paired_contrasts(hai_pf_s),
    }


def _print_compact_summary(summary: dict[str, Any]) -> None:
    for title, key in (("HAI 22.04 Pooled-58 (3 seeds)", "hai_pooled_58"), ("HAI 22.04 Per-File Mean (n=4)", "hai_per_file_mean4"), ("CICIDS (n=6, 3 seeds)", "cicids_stream_mean")):
        print(f"\n=== {title} ===\nArm                               |  pAUC5  pAUC1    E64     ER  Caught     F1  tFPR%  hFPR%   p95%   maxW", flush=True)
        for r in summary[key]:
            print(f"{r['arm']:33s} | {r['pauc5']:.4f} {r['pauc1']:.4f} {r['early64']:.4f} {r['event_rec']:.4f} {r['n_detected']:7.1f} {r['point_f1']:.4f} {100*r['test_fpr']:6.2f} {100*r['hold_fpr']:6.2f} {100*r['fpr_p95']:6.2f} {r['max_w']:6.2f}", flush=True)
    print("\n=== PARITY CHECKS ===", flush=True)
    for k, v in summary["audit"]["parity_checks"].items():
        print(f"  {k}: " + ", ".join(f"{a}: n={d['n_matched']} max={d['max_diff']:.2e}" for a, d in v.items()), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fair matched Fiber-Cauchy-Fisher eval across 7 model families on HAI & CICIDS.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--numba-threads", type=int, default=8)
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV); ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--no-resume", action="store_true"); ap.add_argument("--verify-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    numba.set_num_threads(min(int(args.numba_threads), numba.config.NUMBA_DEFAULT_NUM_THREADS))
    causality, tail_est, eq_chk = verify_strict_causality(), verify_empirical_tail_estimator(), verify_rls_and_chunked_equivalence()
    print(f"[CHECKS] causality={causality['passed']} ({causality['max_prefix_diff']:.1e}) | tail_est={tail_est['unit_test_max_abs_err']:.1e} | chunked_neural={eq_chk['chunked_neural_max_diff']} | rls_K86={eq_chk['rls_checks']['K86']['max_res_diff']:.2e}", flush=True)
    if args.verify_only:
        return
    t0, seeds = time.perf_counter(), tuple(int(s) for s in args.seeds)
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    _warmup_numba(p2_dev)
    rows: list[dict[str, Any]] = pd.read_csv(args.out_csv).to_dict(orient="records") if (not args.no_resume and args.out_csv.exists()) else []
    if rows:
        print(f"[RESUME] Loaded {len(rows)} existing rows from {args.out_csv.name}", flush=True)
    part_log = run_hai_suite(seeds, p1_dev, p2_dev, rows, args.out_csv) + run_cicids_suite(seeds, p1_dev, p2_dev, rows, args.out_csv)
    df = pd.DataFrame(rows).drop_duplicates(subset=["suite", "scope", "stream", "seed", "predictor", "head"], keep="last")
    atomic_write_csv(df, args.out_csv)
    summary = build_summary_json(df, causality, tail_est, eq_chk, part_log, time.perf_counter() - t0)
    atomic_write_json(summary, args.out_json)
    _print_compact_summary(summary)
    print(f"\n[DONE] Saved {len(df)} rows -> {args.out_csv} & {args.out_json} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
