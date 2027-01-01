#!/usr/bin/env python3
"""Strict Dev-19 Zero-Retraining Scoring-Head Falsification Ablation.

Tests Concept 1 (Product-Space Fiber Bundle + Conformal Tail Pooling) and
Concept 2 (Marginal Damped Tail-Surprisal Log-Sum-Exp) under [INV-FROZEN-DEV-ONLY]
on identical frozen CA-NeuralBTSP residuals and matched Online LOO NLMS residuals
across all 19 Dev-19 streams x 3 seeds {42, 123, 456}.

Outputs:
  - reports/alien_cmd_scoring_dev19.csv
  - reports/alien_cmd_scoring_dev19.json
"""

from __future__ import annotations

import argparse
import gc
import os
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
from src.models.neural_btsp import _build_whitener_from_residuals
from src.models.online_adaptive_baselines import OnlineLOO_NLMS, _to_asinh

from scripts.run_alien_btsp_dev19_pilot import (
    DEFAULT_P1_CACHE,
    SEEDS,
    _get_or_fit_phase1,
    _holm_bonferroni,
    _load_dev19_streams,
    _sync_cuda,
    _wilcoxon_with_ci,
)
from scripts.run_laminar_paired_benchmarks import W, _standardize_arrays, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

OUT_CSV = ROOT / "reports" / "alien_cmd_scoring_dev19.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_scoring_dev19.json"
PILOT_CSV = ROOT / "reports" / "alien_btsp_dev19_pilot.csv"
STUDENT_T_CSV = ROOT / "reports" / "alien_student_t_ablation_dev19.csv"
DEFAULT_RESID_CACHE = Path.home() / ".cache" / "ncad_cs_alien_dev19_ca_resid"

SPACECRAFT_DATASETS: frozenset[str] = frozenset(("SMAP", "MSL"))
LSE_BETAS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
LAPLACE_ALPHA: float = 1.0
MIN_WARM: int = 16

HEAD_SPECS: tuple[tuple[str, str], ...] = (
    ("Resolvent", "baseline"), ("CauchyNLL", "baseline"),
    ("Fiber-Res-Tippett", "concept1"), ("Fiber-Res-Fisher", "concept1"),
    ("Fiber-Cauchy-Tippett", "concept1"), ("Fiber-Cauchy-Fisher", "concept1"),
    ("Fiber-Bern-Tippett", "concept1"), ("Fiber-Bern-Fisher", "concept1"),
    ("Marginal-LSE-b1", "concept2"), ("Marginal-LSE-b2", "concept2"),
    ("Marginal-LSE-b4", "concept2"), ("Marginal-LSE-b8", "concept2"), ("Marginal-LSE-Gauss-b4", "concept2"),
)
HEAD_NAMES: tuple[str, ...] = tuple(h for h, _ in HEAD_SPECS)
HEAD_CONCEPT: dict[str, str] = dict(HEAD_SPECS)

SUMMARY_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "point_f1",
    "test_fpr", "hold_fpr", "max_w", "fit_s", "score_s", "ms_per_step",
)
WILCOXON_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")


def arm_name_for(predictor: str, head: str) -> str:
    """Canonical unique arm name for (predictor, scoring head)."""
    if predictor == "CA-NeuralBTSP":
        return f"CA-{head}" if head in ("Resolvent", "CauchyNLL") else head
    if predictor == "Online LOO NLMS":
        return f"NLMS-{head}"
    raise ValueError(f"Unsupported predictor: {predictor}")


def partition_fiber_base(x_tr: np.ndarray, round_decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Partition channels strictly on X_tr into continuous fiber F vs. discrete/atomic base B."""
    x = np.asarray(x_tr, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty X_tr, got shape {x.shape}.")
    is_base = np.zeros(x.shape[1], dtype=bool)
    for k in range(x.shape[1]):
        fin = x[:, k][np.isfinite(x[:, k])]
        n_uniq = len(np.unique(np.round(fin, round_decimals))) if len(fin) else 1
        is_base[k] = n_uniq <= 2
    return np.flatnonzero(~is_base).astype(np.int64), np.flatnonzero(is_base).astype(np.int64)


def fit_conformal_ref(s_sel: np.ndarray, s_q: np.ndarray, min_warm: int = MIN_WARM) -> np.ndarray:
    """Build sorted nominal reference scores strictly from post-warmup (X_sel, X_q)."""
    parts = [
        np.asarray(b[min(min_warm, max(0, len(b) // 4)) :], dtype=np.float64)
        for b in (s_sel, s_q) if len(b) > 0
    ]
    if not parts:
        raise ValueError("Cannot fit conformal reference on empty (X_sel, X_q).")
    return np.sort(np.concatenate(parts, axis=0))


def empirical_upper_pvals(s_ref_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Pointwise strictly causal upper-tail p-values (1 + #{s_ref >= s}) / (N_ref + 1) in (0, 1]."""
    n_ref = int(len(s_ref_sorted))
    if n_ref <= 0:
        raise ValueError("Conformal reference must be non-empty.")
    ge = n_ref - np.searchsorted(s_ref_sorted, np.asarray(s, dtype=np.float64), side="left")
    return (1.0 + ge) / float(n_ref + 1)


def fit_coord_damped_stats(res_sel: np.ndarray, res_q: np.ndarray, min_warm: int = MIN_WARM) -> dict[str, Any]:
    """Fit diagonal variance-damped filter f(var) = sqrt(var) / (var + delta) strictly on (X_sel, X_q)."""
    parts = [
        np.asarray(b[min(min_warm, max(0, len(b) // 4)) :], dtype=np.float64)
        for b in (res_sel, res_q) if len(b) > 0
    ]
    cat = np.concatenate(parts, axis=0)
    mu = cat.mean(axis=0)
    centered = cat - mu[None, :]
    var_ch = np.mean(centered * centered, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
    delta = float(max(0.02, 0.05 * med_v))
    gain = np.sqrt(var_ch) / (var_ch + delta)
    return {"mu": mu, "var_ch": var_ch, "delta": delta, "gain": gain, "w_coord": gain * gain}


def score_cauchy_nll(res: np.ndarray, st: dict[str, Any]) -> np.ndarray:
    """Canonical coordinate Cauchy NLL: sum_k log(1 + u_{t,k}^2)."""
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    c = np.asarray(res, dtype=np.float64) - st["mu"][None, :]
    return np.sum(np.log1p((c * c) * st["w_coord"][None, :]), axis=1).astype(np.float32)


def score_marginal_lse(res: np.ndarray, st: dict[str, Any], beta: float, gauss: bool = False) -> np.ndarray:
    """Concept 2: Marginal damped tail-surprisal pooled across K via overflow-safe Log-Sum-Exp."""
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    u = (np.asarray(res, dtype=np.float64) - st["mu"][None, :]) * st["gain"][None, :]
    z = np.abs(u) if gauss else np.log1p(u * u)
    m = np.max(z, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.mean(np.exp(beta * (z - m)), axis=1)) / float(beta)
    return lse.astype(np.float32)


def _discretize_base_states(x_b: np.ndarray, vals: np.ndarray, n_vals: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """Map [T, |B|] readings to discrete state ids (0..n_vals-1 for seen values, else unseen)."""
    x64 = np.asarray(x_b, dtype=np.float64)
    states = np.broadcast_to(n_vals[None, :], x64.shape).copy()
    has_two = n_vals == 2
    states[np.isfinite(x64) & (np.abs(x64 - vals[None, :, 0]) <= tol[None, :])] = 0
    if np.any(has_two):
        states[np.isfinite(x64) & has_two[None, :] & (np.abs(x64 - vals[None, :, 1]) <= tol[None, :])] = 1
    return states.astype(np.int64)


def fit_markov_base_model(x_tr_b: np.ndarray, alpha: float = LAPLACE_ALPHA, round_decimals: int = 6) -> dict[str, Any]:
    """Fit strictly causal Laplace-smoothed 1-step Markov/Bernoulli model on X_tr[:, B]."""
    x64 = np.asarray(x_tr_b, dtype=np.float64)
    t_tr, k_b = x64.shape
    vals = np.zeros((k_b, 2), dtype=np.float64)
    n_vals = np.ones(k_b, dtype=np.int64)
    tol = np.full(k_b, 1e-3, dtype=np.float64)
    for j in range(k_b):
        fin = x64[:, j][np.isfinite(x64[:, j])]
        uniq = np.unique(np.round(fin, round_decimals)) if len(fin) else np.array([0.0])
        if len(uniq) >= 2:
            vals[j, 0], vals[j, 1], n_vals[j] = float(uniq[0]), float(uniq[-1]), 2
            tol[j] = max(1e-3, 1e-3 * abs(vals[j, 1] - vals[j, 0]))
        else:
            vals[j, 0], n_vals[j] = float(uniq[0]), 1

    st = _discretize_base_states(x64, vals, n_vals, tol)
    nll_init = np.zeros((k_b, 3), dtype=np.float64)
    nll_trans = np.zeros((k_b, 3, 3), dtype=np.float64)
    for j in range(k_b):
        ns = int(n_vals[j]) + 1  # seen support + 1 out-of-support state
        c_init = np.bincount(st[:, j], minlength=ns).astype(np.float64)
        nll_init[j, :ns] = -np.log((c_init + alpha) / float(max(t_tr, 1) + alpha * ns))
        trans = np.zeros((ns, ns), dtype=np.float64)
        if t_tr >= 2:
            np.add.at(trans, (st[:-1, j], st[1:, j]), 1.0)
        nll_trans[j, :ns, :ns] = -np.log((trans + alpha) / (trans.sum(axis=1, keepdims=True) + alpha * float(ns)))
    return {"vals": vals, "n_vals": n_vals, "tol": tol, "nll_init": nll_init, "nll_trans": nll_trans, "alpha": float(alpha)}


def score_markov_base(x_blk_b: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Strictly causal 1-step Markov/Bernoulli surprisal sum_k -log P(b_{t,k} | b_{t-1,k})."""
    if len(x_blk_b) == 0:
        return np.zeros(0, dtype=np.float32)
    st = _discretize_base_states(x_blk_b, model["vals"], model["n_vals"], model["tol"])
    t_len, k_b = st.shape
    ch = np.arange(k_b, dtype=np.int64)
    out = np.empty(t_len, dtype=np.float64)
    out[0] = float(np.sum(model["nll_init"][ch, st[0]]))
    if t_len > 1:
        out[1:] = np.sum(model["nll_trans"][ch[None, :], st[:-1], st[1:]], axis=1)
    return out.astype(np.float32)


def fit_all_scoring_heads(
    x_tr_seq: np.ndarray, x_sel_seq: np.ndarray, x_q_seq: np.ndarray, res_sel: np.ndarray, res_q: np.ndarray
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fit all 13 scoring heads strictly on X_tr (partition/Markov) and (X_sel, X_q)."""
    t_p = time.perf_counter()
    f_idx, b_idx = partition_fiber_base(x_tr_seq)
    has_split = (len(f_idx) > 0) and (len(b_idx) > 0)
    dt_p = time.perf_counter() - t_p
    head_fit_s: dict[str, float] = {}

    t0 = time.perf_counter()
    wh_all = _build_whitener_from_residuals([res_sel, res_q], gain_floor=0.0)
    head_fit_s["Resolvent"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    st_all = fit_coord_damped_stats(res_sel, res_q)
    dt_st = time.perf_counter() - t0
    for h in ("CauchyNLL", "Marginal-LSE-b1", "Marginal-LSE-b2", "Marginal-LSE-b4", "Marginal-LSE-b8", "Marginal-LSE-Gauss-b4"):
        head_fit_s[h] = dt_st

    c1: dict[str, Any] = {"has_split": has_split, "f_idx": f_idx, "b_idx": b_idx}
    if has_split:
        t0 = time.perf_counter()
        wh_f = _build_whitener_from_residuals([res_sel[:, f_idx], res_q[:, f_idx]], gain_floor=0.0)
        wh_b = _build_whitener_from_residuals([res_sel[:, b_idx], res_q[:, b_idx]], gain_floor=0.0)
        ref_rf = fit_conformal_ref(_whiten_norm(res_sel[:, f_idx], wh_f), _whiten_norm(res_q[:, f_idx], wh_f))
        ref_rb = fit_conformal_ref(_whiten_norm(res_sel[:, b_idx], wh_b), _whiten_norm(res_q[:, b_idx], wh_b))
        head_fit_s["Fiber-Res-Tippett"] = head_fit_s["Fiber-Res-Fisher"] = dt_p + (time.perf_counter() - t0)
        c1.update({"wh_f": wh_f, "wh_b": wh_b, "ref_res_f": ref_rf, "ref_res_b": ref_rb})

        t0 = time.perf_counter()
        st_f = fit_coord_damped_stats(res_sel[:, f_idx], res_q[:, f_idx])
        st_b = fit_coord_damped_stats(res_sel[:, b_idx], res_q[:, b_idx])
        ref_cf = fit_conformal_ref(score_cauchy_nll(res_sel[:, f_idx], st_f), score_cauchy_nll(res_q[:, f_idx], st_f))
        ref_cb = fit_conformal_ref(score_cauchy_nll(res_sel[:, b_idx], st_b), score_cauchy_nll(res_q[:, b_idx], st_b))
        head_fit_s["Fiber-Cauchy-Tippett"] = head_fit_s["Fiber-Cauchy-Fisher"] = dt_p + (time.perf_counter() - t0)
        c1.update({"st_f": st_f, "st_b": st_b, "ref_c_f": ref_cf, "ref_c_b": ref_cb})

        t0 = time.perf_counter()
        mkv_b = fit_markov_base_model(x_tr_seq[:, b_idx], alpha=LAPLACE_ALPHA)
        ref_mb = fit_conformal_ref(score_markov_base(x_sel_seq[:, b_idx], mkv_b), score_markov_base(x_q_seq[:, b_idx], mkv_b))
        head_fit_s["Fiber-Bern-Tippett"] = head_fit_s["Fiber-Bern-Fisher"] = dt_p + (time.perf_counter() - t0)
        c1.update({"mkv_b": mkv_b, "ref_m_b": ref_mb})
    else:
        head_fit_s["Fiber-Res-Tippett"] = head_fit_s["Fiber-Res-Fisher"] = dt_p + head_fit_s["Resolvent"]
        head_fit_s["Fiber-Cauchy-Tippett"] = head_fit_s["Fiber-Cauchy-Fisher"] = dt_p + head_fit_s["CauchyNLL"]
        if len(f_idx) == 0:
            t0 = time.perf_counter()
            c1["mkv_b"] = fit_markov_base_model(x_tr_seq[:, b_idx], alpha=LAPLACE_ALPHA)
            head_fit_s["Fiber-Bern-Tippett"] = head_fit_s["Fiber-Bern-Fisher"] = dt_p + (time.perf_counter() - t0)
        else:
            head_fit_s["Fiber-Bern-Tippett"] = head_fit_s["Fiber-Bern-Fisher"] = dt_p + head_fit_s["CauchyNLL"]

    return {"wh_all": wh_all, "st_all": st_all, "c1": c1}, head_fit_s


def score_all_heads(
    x_blk_seq: np.ndarray, res_blk: np.ndarray, state: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Score one block strictly causally across all 13 heads."""
    if len(res_blk) == 0:
        z = np.zeros(0, dtype=np.float32)
        return {h: z.copy() for h in HEAD_NAMES}, {h: 0.0 for h in HEAD_NAMES}

    scores, times = {}, {}
    wh_all, st_all, c1 = state["wh_all"], state["st_all"], state["c1"]
    f_idx, b_idx, has_split = c1["f_idx"], c1["b_idx"], bool(c1["has_split"])

    t0 = time.perf_counter()
    scores["Resolvent"] = _whiten_norm(res_blk, wh_all)
    times["Resolvent"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores["CauchyNLL"] = score_cauchy_nll(res_blk, st_all)
    times["CauchyNLL"] = time.perf_counter() - t0

    if has_split:
        t0 = time.perf_counter()
        pf = empirical_upper_pvals(c1["ref_res_f"], _whiten_norm(res_blk[:, f_idx], c1["wh_f"]))
        pb = empirical_upper_pvals(c1["ref_res_b"], _whiten_norm(res_blk[:, b_idx], c1["wh_b"]))
        dt_sub = time.perf_counter() - t0
        t1 = time.perf_counter()
        scores["Fiber-Res-Tippett"] = (-np.log(np.minimum(pf, pb))).astype(np.float32)
        times["Fiber-Res-Tippett"] = dt_sub + (time.perf_counter() - t1)
        t1 = time.perf_counter()
        scores["Fiber-Res-Fisher"] = (-2.0 * (np.log(pf) + np.log(pb))).astype(np.float32)
        times["Fiber-Res-Fisher"] = dt_sub + (time.perf_counter() - t1)

        t0 = time.perf_counter()
        pf_c = empirical_upper_pvals(c1["ref_c_f"], score_cauchy_nll(res_blk[:, f_idx], c1["st_f"]))
        dt_cf = time.perf_counter() - t0
        t0 = time.perf_counter()
        pb_c = empirical_upper_pvals(c1["ref_c_b"], score_cauchy_nll(res_blk[:, b_idx], c1["st_b"]))
        dt_cb = time.perf_counter() - t0
        t1 = time.perf_counter()
        scores["Fiber-Cauchy-Tippett"] = (-np.log(np.minimum(pf_c, pb_c))).astype(np.float32)
        times["Fiber-Cauchy-Tippett"] = dt_cf + dt_cb + (time.perf_counter() - t1)
        t1 = time.perf_counter()
        scores["Fiber-Cauchy-Fisher"] = (-2.0 * (np.log(pf_c) + np.log(pb_c))).astype(np.float32)
        times["Fiber-Cauchy-Fisher"] = dt_cf + dt_cb + (time.perf_counter() - t1)

        t0 = time.perf_counter()
        pb_m = empirical_upper_pvals(c1["ref_m_b"], score_markov_base(x_blk_seq[:, b_idx], c1["mkv_b"]))
        dt_mb = time.perf_counter() - t0
        t1 = time.perf_counter()
        scores["Fiber-Bern-Tippett"] = (-np.log(np.minimum(pf_c, pb_m))).astype(np.float32)
        times["Fiber-Bern-Tippett"] = dt_cf + dt_mb + (time.perf_counter() - t1)
        t1 = time.perf_counter()
        scores["Fiber-Bern-Fisher"] = (-2.0 * (np.log(pf_c) + np.log(pb_m))).astype(np.float32)
        times["Fiber-Bern-Fisher"] = dt_cf + dt_mb + (time.perf_counter() - t1)
    else:
        scores["Fiber-Res-Tippett"], times["Fiber-Res-Tippett"] = scores["Resolvent"].copy(), times["Resolvent"]
        scores["Fiber-Res-Fisher"], times["Fiber-Res-Fisher"] = scores["Resolvent"].copy(), times["Resolvent"]
        scores["Fiber-Cauchy-Tippett"], times["Fiber-Cauchy-Tippett"] = scores["CauchyNLL"].copy(), times["CauchyNLL"]
        scores["Fiber-Cauchy-Fisher"], times["Fiber-Cauchy-Fisher"] = scores["CauchyNLL"].copy(), times["CauchyNLL"]
        if len(f_idx) == 0:
            t0 = time.perf_counter()
            s_mb = score_markov_base(x_blk_seq[:, b_idx], c1["mkv_b"])
            dt_mb = time.perf_counter() - t0
            scores["Fiber-Bern-Tippett"], times["Fiber-Bern-Tippett"] = s_mb, dt_mb
            scores["Fiber-Bern-Fisher"], times["Fiber-Bern-Fisher"] = s_mb.copy(), dt_mb
        else:
            scores["Fiber-Bern-Tippett"], times["Fiber-Bern-Tippett"] = scores["CauchyNLL"].copy(), times["CauchyNLL"]
            scores["Fiber-Bern-Fisher"], times["Fiber-Bern-Fisher"] = scores["CauchyNLL"].copy(), times["CauchyNLL"]

    for beta in LSE_BETAS:
        hname = f"Marginal-LSE-b{int(beta)}"
        t0 = time.perf_counter()
        scores[hname] = score_marginal_lse(res_blk, st_all, beta=beta, gauss=False)
        times[hname] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores["Marginal-LSE-Gauss-b4"] = score_marginal_lse(res_blk, st_all, beta=4.0, gauss=True)
    times["Marginal-LSE-Gauss-b4"] = time.perf_counter() - t0
    return scores, times


def verify_strict_causality() -> dict[str, Any]:
    """Fail-closed causality check: +100 perturbation at t > t0 yields exact 0.0 diff on s[:t0+1]."""
    rng = np.random.default_rng(12345)
    t_tr, t_ref, t_te, t0 = 200, 120, 100, 50
    report: dict[str, Any] = {}
    max_global_diff = 0.0

    for name, (n_c, n_b) in (("mixed_4cont_4bin", (4, 4)), ("all_continuous_6", (6, 0)), ("all_binary_6", (0, 6))):
        k_tot = n_c + n_b
        def _gen(n: int) -> np.ndarray:
            cols = ([rng.normal(0.0, 1.0, (n, n_c))] if n_c else []) + ([rng.integers(0, 2, (n, n_b)).astype(np.float64)] if n_b else [])
            return np.concatenate(cols, axis=1)

        x_tr, x_sel, x_q, x_te = _gen(t_tr), _gen(t_ref), _gen(t_ref), _gen(t_te)
        r_sel, r_q, r_te = rng.normal(0.0, 0.4, (t_ref, k_tot)), rng.normal(0.0, 0.4, (t_ref, k_tot)), rng.normal(0.0, 0.4, (t_te, k_tot))
        f_idx, b_idx = partition_fiber_base(x_tr)
        if len(f_idx) != n_c or len(b_idx) != n_b:
            raise RuntimeError(f"Partition mismatch in {name}: got |F|={len(f_idx)}, |B|={len(b_idx)}.")

        state, _ = fit_all_scoring_heads(x_tr, x_sel, x_q, r_sel, r_q)
        sc_orig, _ = score_all_heads(x_te, r_te, state)
        x_pert, r_pert = x_te.copy(), r_te.copy()
        x_pert[t0 + 1 :] += 100.0
        r_pert[t0 + 1 :] += 100.0
        sc_pert, _ = score_all_heads(x_pert, r_pert, state)

        head_max = 0.0
        for h in HEAD_NAMES:
            diff = float(np.max(np.abs(sc_orig[h][: t0 + 1] - sc_pert[h][: t0 + 1])))
            head_max = max(head_max, diff)
            max_global_diff = max(max_global_diff, diff)
            if diff != 0.0:
                raise RuntimeError(f"Causality violation in {name}/{h}: max|diff|={diff}")
        if state["c1"]["has_split"]:
            pf = empirical_upper_pvals(state["c1"]["ref_res_f"], _whiten_norm(r_pert[:, f_idx], state["c1"]["wh_f"]))
            pb = empirical_upper_pvals(state["c1"]["ref_res_b"], _whiten_norm(r_pert[:, b_idx], state["c1"]["wh_b"]))
            if not (np.all((pf > 0.0) & (pf <= 1.0)) and np.all((pb > 0.0) & (pb <= 1.0))):
                raise RuntimeError(f"Conformal p-value out of (0, 1] in {name}.")
        report[name] = {"max_diff": head_max, "all_zero": True}

    return {"passed": max_global_diff == 0.0, "max_prefix_diff": max_global_diff, "scenarios": report}


def _atomic_npz_save(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _extract_or_load_ca_residuals(
    s_key: str, k_ch: int, sd: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], p1_dev: torch.device, p2_dev: torch.device,
    p1_cache_dir: Path, resid_cache_dir: Path,
) -> dict[str, Any]:
    """Return exact float64 CA-NeuralBTSP residuals across (sel, q, cal, hold, te)."""
    cpath = resid_cache_dir / f"ca__{s_key.replace(':', '__').replace('/', '_')}__seed{sd}.npz"
    if cpath.exists():
        with np.load(cpath) as z:
            return {
                "res": {bk: np.asarray(z[f"res_{bk}"], dtype=np.float64) for bk in ("sel", "q", "cal", "hold", "te")},
                "rollout_s": {bk: float(z[f"time_{bk}"]) for bk in ("cal", "hold", "te")},
                "fit_s": float(z["fit_s"]), "max_w": float(z["max_w"]),
            }

    p1_master, _, _, _, _, p1_sec = _get_or_fit_phase1(s_key, k_ch, sd, tr_w, sel_w, p1_dev, p1_cache_dir)
    torch.manual_seed(sd)
    np.random.seed(sd)
    _sync_cuda(p2_dev)
    t2 = time.perf_counter()
    mdl = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
    mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    _sync_cuda(p2_dev)
    fit_s = p1_sec + (time.perf_counter() - t2)

    mdl.to(p1_dev).eval()
    res_map, rollout_s, max_w_eval = {}, {}, 0.0
    with torch.inference_mode():
        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", eval_blks["cal"]), ("hold", eval_blks["hold"]), ("te", eval_blks["te"])):
            if len(bw) == 0:
                res_map[bk] = np.zeros((0, k_ch), dtype=np.float64)
                if bk in ("cal", "hold", "te"):
                    rollout_s[bk] = 0.0
                continue
            _sync_cuda(p1_dev)
            tb = time.perf_counter()
            ye, yb, ph = mdl.backbone._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
            d_eff, _, _, mw, _ = mdl._rollout_np(ye, yb, ph, enable_plasticity=True)
            _sync_cuda(p1_dev)
            dt = time.perf_counter() - tb
            res_map[bk] = np.asarray(d_eff, dtype=np.float64)
            if bk in ("cal", "hold", "te"):
                rollout_s[bk], max_w_eval = dt, max(max_w_eval, float(mw))

    _atomic_npz_save(cpath, {
        "fit_s": np.float64(fit_s), "max_w": np.float64(max_w_eval),
        **{f"res_{bk}": res_map[bk] for bk in ("sel", "q", "cal", "hold", "te")},
        **{f"time_{bk}": np.float64(rollout_s[bk]) for bk in ("cal", "hold", "te")},
    })
    del mdl, p1_master
    gc.collect()
    return {"res": res_map, "rollout_s": rollout_s, "fit_s": fit_s, "max_w": max_w_eval}


def _extract_nlms_residuals(
    k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray, eval_blks: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Fit deterministic Online LOO NLMS and return float64 residuals across all 5 blocks."""
    tf = time.perf_counter()
    mdl = OnlineLOO_NLMS(input_dim=k_ch)
    mdl.fit(tr_w, sel_w, q_w)
    fit_s = time.perf_counter() - tf

    res_map, rollout_s, max_w_eval = {}, {}, 0.0
    for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", eval_blks["cal"]), ("hold", eval_blks["hold"]), ("te", eval_blks["te"])):
        if len(bw) == 0:
            res_map[bk] = np.zeros((0, k_ch), dtype=np.float64)
            if bk in ("cal", "hold", "te"):
                rollout_s[bk] = 0.0
            continue
        tb = time.perf_counter()
        y_seq = _to_asinh(bw[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_)
        r_blk, mw = mdl._run_residuals(y_seq, mdl.selected_hp_)
        dt = time.perf_counter() - tb
        res_map[bk] = np.asarray(r_blk, dtype=np.float64)
        if bk in ("cal", "hold", "te"):
            rollout_s[bk], max_w_eval = dt, max(max_w_eval, float(mw))
    del mdl
    return {"res": res_map, "rollout_s": rollout_s, "fit_s": fit_s, "max_w": max_w_eval}


def _evaluate_head_metrics(
    raw_cal: np.ndarray, raw_hold: np.ndarray, raw_te: np.ndarray, len_va: int, len_test: int,
    n_te_steps: int, y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
    max_w: float, fit_s: float, score_s: float, te_score_s: float,
) -> dict[str, float]:
    """Compute canonical strictly causal Dev-19 metrics via _rate_threshold(cal_pt, 0.005)."""
    cal_pt, hold_pt, te_pt = _to_trailing_points(raw_cal, raw_hold, raw_te, len_va, len_test)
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
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "pauc5": float(pauc["exact_pauc_05"]), "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]), "early64_er_op": float(strat["early64_er_op"]),
        "event_rec": float(er), "point_f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
        "max_w": float(max_w), "fit_s": float(fit_s), "score_s": float(score_s), "te_score_s": float(te_score_s),
        "ms_per_step": 1000.0 * float(te_score_s) / float(max(n_te_steps, 1)), "nonfinite_rate": nonfinite,
    }


def _score_and_record_predictor(
    predictor: str, bundle: dict[str, Any], x_tr_seq: np.ndarray, x_sel_seq: np.ndarray, x_q_seq: np.ndarray,
    x_eval: dict[str, np.ndarray], len_va: int, len_test: int, n_te_steps: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, base_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fit and evaluate all 11 heads on one predictor's shared residual bundle."""
    res_map, rollout_s = bundle["res"], bundle["rollout_s"]
    state, head_fit_s = fit_all_scoring_heads(x_tr_seq, x_sel_seq, x_q_seq, res_map["sel"], res_map["q"])
    blk_scores, blk_times = {}, {}
    for bk in ("cal", "hold", "te"):
        blk_scores[bk], blk_times[bk] = score_all_heads(x_eval[bk], res_map[bk], state)

    n_f, n_b = int(len(state["c1"]["f_idx"])), int(len(state["c1"]["b_idx"]))
    out_rows: list[dict[str, Any]] = []
    for head in HEAD_NAMES:
        sc_tot = sum(rollout_s[bk] + blk_times[bk][head] for bk in ("cal", "hold", "te"))
        te_tot = rollout_s["te"] + blk_times["te"][head]
        metrics = _evaluate_head_metrics(
            blk_scores["cal"][head], blk_scores["hold"][head], blk_scores["te"][head],
            len_va, len_test, n_te_steps, y_tl, segs, pos, nom,
            bundle["max_w"], bundle["fit_s"] + head_fit_s[head], sc_tot, te_tot,
        )
        out_rows.append({
            **base_meta, "predictor": predictor, "head": head, "concept": HEAD_CONCEPT[head],
            "arm": arm_name_for(predictor, head), "n_fiber_f": n_f, "n_base_b": n_b, **metrics,
        })
    return out_rows


def _warmup_numba(p2_dev: torch.device) -> None:
    """Warm up Numba JIT kernels on tiny synthetic data before timing."""
    s = np.random.default_rng(0).normal(0.0, 1.0, size=(120, 4)).astype(np.float32)
    w = np.stack([s[i : i + 16] for i in range(100)], axis=0)
    tr_w, sel_w, q_w = w[:40], w[40:70], w[70:]
    nlms = OnlineLOO_NLMS(input_dim=4)
    nlms.fit(tr_w, sel_w, q_w)
    nlms.score_block(q_w)
    ca = CellAutonomousNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12)
    ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=1, p2_epochs=1, seed=0)
    ca.score_block(q_w, enable_plasticity=True)
    del nlms, ca


def run_dev19_scoring_ablation(
    seeds: tuple[int, ...], out_csv: Path, p1_cache_dir: Path, resid_cache_dir: Path
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run all 11 heads on CA-NeuralBTSP and Online LOO NLMS across Dev-19 x seeds."""
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    _warmup_numba(p2_dev)

    streams = _load_dev19_streams()
    rows, partition_log = [], []
    t0 = time.perf_counter()

    for idx, rec in enumerate(streams, start=1):
        cohort, ds, ch, s_key = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}

        n_tot = len(train)
        n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
        x_tr_seq = _standardize_arrays(train[:n_fit])[0]
        x_sel_seq, x_q_seq = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
        x_eval = {bk: bw[:, -1, :].astype(np.float32, copy=False) for bk, bw in eval_blks.items()}

        f_idx, b_idx = partition_fiber_base(x_tr_seq)
        k_ch, n_te_steps = int(train.shape[1]), int(len(te_w))
        mode = "product" if (len(f_idx) > 0 and len(b_idx) > 0) else ("all_cont" if len(b_idx) == 0 else "all_bin")
        partition_log.append({
            "stream": s_key, "dataset": ds, "k_channels": k_ch,
            "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)), "mode": mode,
        })

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        nlms_bundle = _extract_nlms_residuals(k_ch, tr_w, sel_w, q_w, eval_blks)
        nlms_tmpl = _score_and_record_predictor(
            "Online LOO NLMS", nlms_bundle, x_tr_seq, x_sel_seq, x_q_seq, x_eval,
            len_va, len_test, n_te_steps, y_tl, segs, pos, nom,
            {"cohort": cohort, "dataset": ds, "channel": ch, "stream": s_key, "k_channels": k_ch, "n_test_steps": n_te_steps, "seed": seeds[0]},
        )
        for sd in seeds:
            rows.extend({**r, "seed": sd} for r in nlms_tmpl)

        for sd in seeds:
            ca_bundle = _extract_or_load_ca_residuals(
                s_key, k_ch, sd, tr_w, sel_w, q_w, eval_blks, p1_dev, p2_dev, p1_cache_dir, resid_cache_dir
            )
            base_meta = {
                "cohort": cohort, "dataset": ds, "channel": ch, "stream": s_key,
                "k_channels": k_ch, "n_test_steps": n_te_steps, "seed": sd,
            }
            rows.extend(_score_and_record_predictor(
                "CA-NeuralBTSP", ca_bundle, x_tr_seq, x_sel_seq, x_q_seq, x_eval,
                len_va, len_test, n_te_steps, y_tl, segs, pos, nom, base_meta,
            ))

        df_cur = pd.DataFrame(rows)
        atomic_write_csv(df_cur, out_csv)
        s_ca = df_cur[(df_cur["stream"] == s_key) & (df_cur["predictor"] == "CA-NeuralBTSP")].groupby("arm")["pauc5"].mean()
        print(
            f"[SCORING {idx:2d}/{len(streams)}] {s_key:21s} K={k_ch:2d} (F={len(f_idx):2d},B={len(b_idx):2d}) | "
            f"Res={s_ca['CA-Resolvent']:.3f} Chy={s_ca['CA-CauchyNLL']:.3f} "
            f"FResT={s_ca['Fiber-Res-Tippett']:.3f} FChyT={s_ca['Fiber-Cauchy-Tippett']:.3f} "
            f"LSE4={s_ca['Marginal-LSE-b4']:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True,
        )

    df_final = pd.DataFrame(rows)
    atomic_write_csv(df_final, out_csv)
    return df_final, partition_log


def _agg_slice(s_avg: pd.DataFrame, arm_order: list[str]) -> list[dict[str, Any]]:
    tbl = s_avg.groupby("arm", as_index=False).agg(
        n_streams=("stream", "count"),
        **{m: (m, "mean") for m in SUMMARY_METRICS},
        fpr_p95=("test_fpr", lambda s: float(np.quantile(s.to_numpy(dtype=np.float64), 0.95))),
    )
    tbl["arm"] = pd.Categorical(tbl["arm"], categories=arm_order, ordered=True)
    tbl = tbl.sort_values("arm")
    tbl["arm"] = tbl["arm"].astype(str)
    return tbl.to_dict(orient="records")


def _verify_baseline_parity(df: pd.DataFrame) -> dict[str, Any]:
    """Verify exact parity of CA/NLMS Resolvent and CauchyNLL against canonical Dev-19 reports."""
    checks: dict[str, Any] = {}
    cols = ["pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr"]
    if PILOT_CSV.exists():
        pilot = pd.read_csv(PILOT_CSV)
        for our_a, ref_a in (("CA-Resolvent", "CA-NeuralBTSP"), ("NLMS-Resolvent", "Online LOO NLMS")):
            m = df[df["arm"] == our_a][["stream", "seed", *cols]].merge(
                pilot[pilot["arm"] == ref_a][["stream", "seed", *cols]], on=["stream", "seed"], suffixes=("_o", "_r")
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in cols}
            checks[f"{our_a}_vs_{ref_a}"] = {"n_matched": int(len(m)), "max_diff": max(diffs.values()), "per_metric": diffs}
    if STUDENT_T_CSV.exists():
        st_df = pd.read_csv(STUDENT_T_CSV)
        st_c = st_df[(st_df["head"] == "CoordDamp_StT_Fixed") & (np.isclose(st_df["nu"], 1.0))]
        for our_a, pred in (("CA-CauchyNLL", "CA-NeuralBTSP"), ("NLMS-CauchyNLL", "Online LOO NLMS")):
            m = df[df["arm"] == our_a][["stream", "seed", *cols]].merge(
                st_c[st_c["predictor"] == pred][["stream", "seed", *cols]], on=["stream", "seed"], suffixes=("_o", "_r")
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in cols}
            checks[f"{our_a}_vs_student_t_nu1"] = {"n_matched": int(len(m)), "max_diff": max(diffs.values()), "per_metric": diffs}
    return checks


def _build_wilcoxon_block(s_avg: pd.DataFrame, cand_arms: list[str], base_arms: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in WILCOXON_METRICS:
        for base_arm in base_arms:
            base_s = s_avg[s_avg["arm"] == base_arm].set_index("stream")
            block: list[dict[str, Any]] = []
            for cand_arm in cand_arms:
                if cand_arm == base_arm:
                    continue
                cand_s = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
                common = cand_s.index.intersection(base_s.index)
                res = _wilcoxon_with_ci(
                    cand_s.loc[common, metric].to_numpy(dtype=np.float64),
                    base_s.loc[common, metric].to_numpy(dtype=np.float64),
                )
                block.append({"cand_arm": cand_arm, "base_arm": base_arm, "metric": metric, **res})
            for row, ph in zip(block, _holm_bonferroni([r["p_raw"] for r in block])):
                row["p_holm"] = ph
            rows.extend(block)
    return rows


def build_summary_json(
    df: pd.DataFrame, causality_report: dict[str, Any], partition_log: list[dict[str, Any]]
) -> dict[str, Any]:
    """Assemble full Dev-19 summary JSON across overall, SMAP+MSL, and non-spacecraft slices."""
    ca_arms = [arm_name_for("CA-NeuralBTSP", h) for h in HEAD_NAMES]
    nlms_arms = [arm_name_for("Online LOO NLMS", h) for h in HEAD_NAMES]
    arm_order = ca_arms + nlms_arms
    s_avg = df.groupby(["arm", "predictor", "head", "concept", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    slices = {
        "overall_dev19": s_avg,
        "spacecraft_smap_msl": s_avg[s_avg["dataset"].isin(SPACECRAFT_DATASETS)],
        "non_spacecraft": s_avg[~s_avg["dataset"].isin(SPACECRAFT_DATASETS)],
    }

    ca_vs_nlms: dict[str, list[dict[str, Any]]] = {}
    for sl_name, sl_df in slices.items():
        sl_rows = []
        for head in HEAD_NAMES:
            ca_a, nl_a = arm_name_for("CA-NeuralBTSP", head), arm_name_for("Online LOO NLMS", head)
            cs, ns = sl_df[sl_df["arm"] == ca_a].set_index("stream"), sl_df[sl_df["arm"] == nl_a].set_index("stream")
            common = cs.index.intersection(ns.index)
            for metric in ("pauc5", "pauc1", "early64", "event_rec", "test_fpr"):
                res = _wilcoxon_with_ci(cs.loc[common, metric].to_numpy(float), ns.loc[common, metric].to_numpy(float))
                sl_rows.append({"head": head, "ca_arm": ca_a, "nlms_arm": nl_a, "metric": metric, **res})
        ca_vs_nlms[sl_name] = sl_rows

    return {
        "audit": {
            "cohorts_present": sorted(df["cohort"].unique().tolist()),
            "n_rows": int(len(df)), "n_streams": int(df["stream"].nunique()),
            "n_datasets": int(df["dataset"].nunique()), "datasets": sorted(df["dataset"].unique().tolist()),
            "seeds": sorted(int(s) for s in df["seed"].unique()), "n_arms": int(df["arm"].nunique()),
            "rows_per_arm_min": int(df.groupby("arm").size().min()),
            "rows_per_arm_max": int(df.groupby("arm").size().max()),
            "n_nonfinite_metric_cells": int(np.sum(~np.isfinite(df[list(SUMMARY_METRICS)].to_numpy(float)))),
            "strict_causality": causality_report,
            "parity_checks": _verify_baseline_parity(df),
            "channel_partitions": partition_log,
        },
        "overall_dev19": _agg_slice(slices["overall_dev19"], arm_order),
        "spacecraft_smap_msl": _agg_slice(slices["spacecraft_smap_msl"], arm_order),
        "non_spacecraft": _agg_slice(slices["non_spacecraft"], arm_order),
        "wilcoxon_ca_vs_baselines": {
            k: _build_wilcoxon_block(v, [a for a in ca_arms if a not in ("CA-Resolvent", "CA-CauchyNLL")], ["CA-Resolvent", "CA-CauchyNLL"])
            for k, v in slices.items()
        },
        "wilcoxon_nlms_vs_baselines": {
            k: _build_wilcoxon_block(v, [a for a in nlms_arms if a not in ("NLMS-Resolvent", "NLMS-CauchyNLL")], ["NLMS-Resolvent", "NLMS-CauchyNLL"])
            for k, v in slices.items()
        },
        "wilcoxon_ca_vs_nlms_matched": ca_vs_nlms,
    }


def _print_compact_tables(summary: dict[str, Any]) -> None:
    for title, key in (("All Dev-19 (n=19)", "overall_dev19"), ("SMAP+MSL (n=10)", "spacecraft_smap_msl"), ("Non-Spacecraft (n=9)", "non_spacecraft")):
        print(f"\n=== {title} ===", flush=True)
        print("Arm                          |  pAUC5  pAUC1    E64     ER     F1  tFPR%  hFPR%   p95%", flush=True)
        for r in summary[key]:
            print(
                f"{r['arm']:28s} | {r['pauc5']:.4f} {r['pauc1']:.4f} {r['early64']:.4f} "
                f"{r['event_rec']:.4f} {r['point_f1']:.4f} {100*r['test_fpr']:6.2f} "
                f"{100*r['hold_fpr']:6.2f} {100*r['fpr_p95']:6.2f}", flush=True,
            )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dev-19 Scoring-Head Ablation (Concept 1 & Concept 2).")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--p1-cache-dir", type=Path, default=DEFAULT_P1_CACHE)
    ap.add_argument("--resid-cache-dir", type=Path, default=DEFAULT_RESID_CACHE)
    ap.add_argument("--causality-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    causality = verify_strict_causality()
    print(f"[CAUSALITY] passed={causality['passed']} max_prefix_diff={causality['max_prefix_diff']:.1e}", flush=True)
    if args.causality_only:
        return
    seeds = tuple(int(s) for s in args.seeds)
    df, part_log = run_dev19_scoring_ablation(seeds, args.out_csv, args.p1_cache_dir, args.resid_cache_dir)
    summary = build_summary_json(df, causality, part_log)
    atomic_write_json(summary, args.out_json)
    _print_compact_tables(summary)
    print("\n[PARITY]", summary["audit"]["parity_checks"], flush=True)


if __name__ == "__main__":
    main()
