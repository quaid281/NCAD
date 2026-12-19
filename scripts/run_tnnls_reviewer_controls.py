#!/usr/bin/env python3
"""Canonical IEEE TNNLS Reviewer Controls & Unified Ablations Benchmark.

Runs all 15 arms on Pooled-35 (act11 + rem24, 35 streams, 3 seeds {42, 123, 456})
sharing ONE canonical frozen Phase-1 checkpoint per (stream, seed) across all 10
shared-backbone neural arms so Tables III and IV agree 100% bit-for-bit, plus
new controls on GHL-14 (seed 42). Supports multi-process sharding and merging.
"""

from __future__ import annotations

import argparse
import itertools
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

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports
import src.models  # noqa: F401
from src.models import (
    AblationNeuralBTSPModel,
    BoundedDeltaFWP,
    BoundedRefNLMS,
    CellAutonomousNeuralBTSPModel,
    LinearLOONeuralBTSPModel,
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    OnlineLOO_RLS,
    OnlinePAST_PCA,
    SinglePopPlasticBTSP,
    TwoPopNeuralBTSPModel,
)
from src.models.neural_btsp_ablations import (
    _p1_parameters,
    fit_phase1_backbone,
    run_phase2_and_whiteners,
)

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS, _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

ALL_ARMS: tuple[str, ...] = (
    "NeuralBTSP", "CA_NeuralBTSP", "NoPlast", "NoCompetition", "TrueSinglePop",
    "NoPlateauGate", "UnboundedLMS", "FixedBiophys", "LinearLOO", "BoundedDeltaFWP",
    "NeuralDeltaFWP", "OnlineLOO_NLMS", "BoundedRefNLMS", "OnlineLOO_RLS", "OnlinePAST_PCA",
)
CLASSICAL_ARMS: tuple[str, ...] = ("OnlineLOO_NLMS", "BoundedRefNLMS", "OnlineLOO_RLS", "OnlinePAST_PCA")
GHL_DEFAULT_ARMS: tuple[str, ...] = (
    "NeuralBTSP", "CA_NeuralBTSP", "BoundedRefNLMS", "BoundedDeltaFWP",
    "TrueSinglePop", "NeuralDeltaFWP", "OnlineLOO_NLMS",
)
TABLE3_ABLATION_ARMS: frozenset[str] = frozenset((
    "NeuralBTSP", "CA_NeuralBTSP", "NoPlast", "NoCompetition", "TrueSinglePop",
    "NoPlateauGate", "UnboundedLMS", "FixedBiophys", "LinearLOO",
))
TABLE4_CONTROL_ARMS: frozenset[str] = frozenset((
    "NeuralBTSP", "CA_NeuralBTSP", "BoundedDeltaFWP", "NeuralDeltaFWP",
    "OnlineLOO_NLMS", "BoundedRefNLMS", "OnlineLOO_RLS", "OnlinePAST_PCA", "TrueSinglePop",
))
SUMMARY_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr",
    "mean_delay", "early64_pauc_05", "early64_er_op", "early128_pauc_05",
    "dur_short_pauc_05", "dur_med_pauc_05", "dur_long_pauc_05", "max_abs_w",
    "score_sec", "te_score_sec", "n_params", "nonfinite_rate", "pct_eta_zero",
    "learned_eta", "mean_plat_gate", "fit_sec",
)
CONTRAST_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr",
    "hold_fpr", "mean_delay", "early64_pauc_05", "max_abs_w",
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _classical_param_count(arm: str, model: Any, k_ch: int) -> int:
    if arm == "BoundedRefNLMS":
        return int(model.param_count())
    if arm in ("OnlineLOO_NLMS", "OnlineLOO_RLS"):
        return 4 if k_ch == 1 else int(k_ch * k_ch + 1)
    if arm == "OnlinePAST_PCA":
        if k_ch == 1:
            return 3
        r_dim = int(model.w0_t_.shape[0])
        return int(k_ch + r_dim * (k_ch + 1) + 1)
    raise ValueError(f"Unknown classical arm: {arm}")


def _neural_param_count(model: Any) -> int:
    if hasattr(model, "param_count"):
        return int(model.param_count())
    if hasattr(model, "phase1_param_count"):
        return int(model.phase1_param_count())
    return int(sum(p.numel() for p in model.parameters()))


def _score_model_blocks(
    model: Any, eval_blks: dict[str, np.ndarray], len_va: int, len_test: int,
    device: torch.device, extra_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], float, float]:
    """Score (cal, hold, te) causally with CUDA-synchronized timing."""
    kw = extra_kwargs or {}
    if isinstance(model, torch.nn.Module):
        model.to(device)
    _sync_cuda(device)
    t_all = time.perf_counter()
    raw: dict[str, np.ndarray] = {}
    te_info: dict[str, float] = {"max_abs_w": 0.0, "mean_plat_gate": float("nan")}
    max_w_all, te_score_sec = 0.0, 0.0
    for blk in ("cal", "hold", "te"):
        _sync_cuda(device)
        tb = time.perf_counter()
        sd, info = model.score_block(eval_blks[blk], **kw)
        _sync_cuda(device)
        if blk == "te":
            te_score_sec = time.perf_counter() - tb
            te_info = dict(info)
        raw[blk] = sd
        mw = float(info.get("max_abs_w", 0.0))
        max_w_all = max(max_w_all, mw) if np.isfinite(mw) else float("inf")
    te_info["max_abs_w"] = max_w_all
    cal_pt, hold_pt, te_pt = _to_trailing_points(raw["cal"], raw["hold"], raw["te"], len_va, len_test)
    _sync_cuda(device)
    return cal_pt, hold_pt, te_pt, te_info, time.perf_counter() - t_all, te_score_sec


def _eval_arm_row(
    arm: str, cal_pt: np.ndarray, hold_pt: np.ndarray, te_pt: np.ndarray,
    meta: dict[str, Any], y_tl: np.ndarray, segs_real: list[tuple[int, int]],
    pos_real: np.ndarray, nom_real: np.ndarray, diag: dict[str, float],
) -> dict[str, Any]:
    """Evaluate strictly causal X_cal p99.5 metrics and early/duration-stratified pAUC."""
    all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
    nonfinite_rate = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) > 0 else 0.0
    if nonfinite_rate > 0.0:
        cal_s = np.nan_to_num(cal_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        hold_s = np.nan_to_num(hold_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        te_s = np.nan_to_num(te_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
    else:
        cal_s, hold_s, te_s = cal_pt, hold_pt, te_pt

    th = float(_rate_threshold(cal_s, 0.005))
    hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
    pred = (te_s > th).astype(np.int8)
    pauc = exact_pauc_er(te_s, y_tl, segs_real, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs_real, th_op=th, early_windows=(64, 128))

    tp = int(np.sum((pred > 0) & pos_real))
    fp = int(np.sum((pred > 0) & nom_real))
    fn = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)

    l_eta = diag.get("learned_eta", float("nan"))
    eta_zero = 100.0 if (np.isfinite(l_eta) and float(l_eta) <= 1e-12) else 0.0
    return {
        **meta, "arm": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er), "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr, "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        **{k: float(v) for k, v in strat.items()}, **diag,
        "pct_eta_zero": eta_zero, "nonfinite_rate": nonfinite_rate,
    }


def _warmup_numba_kernels(p2_device: torch.device) -> None:
    """Warm up Numba JIT kernels on tiny synthetic buffers before timing streams."""
    rng = np.random.default_rng(0)
    s = rng.normal(0.0, 1.0, size=(120, 4)).astype(np.float32)
    w = np.stack([s[i : i + 16] for i in range(0, 100)], axis=0)
    tr_w, sel_w, q_w = w[:40], w[40:70], w[70:]
    for cls in (OnlineLOO_NLMS, BoundedRefNLMS, OnlineLOO_RLS, OnlinePAST_PCA):
        m = cls(input_dim=4)
        m.fit(tr_w, sel_w, q_w)
        m.score_block(q_w)
    p1 = TwoPopNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12)
    p1.fit_two_phase(tr_w, sel_w, q_w, p2_device, p1_epochs=1, p2_epochs=1, seed=0)
    p1.score_block(q_w)
    for m_cls in (CellAutonomousNeuralBTSPModel, NeuralDeltaFWP, BoundedDeltaFWP, SinglePopPlasticBTSP):
        m = m_cls(input_dim=4, d_node=8, d_ca3=12)
        m.fit_two_phase(tr_w, sel_w, q_w, p2_device, p1_epochs=1, p2_epochs=1, seed=0, phase1_source=p1)
        m.score_block(q_w)
    for v in ("PlasticOnly", "NoPlateauGate", "UnboundedLMS"):
        ma = AblationNeuralBTSPModel(input_dim=4, variant=v, d_node=8, d_ca3=12)
        ma.load_state_dict(p1.state_dict())
        ma.x_mu_, ma.x_sd_ = p1.x_mu_.copy(), p1.x_sd_.copy()  # type: ignore[union-attr]
        run_phase2_and_whiteners(ma, sel_w, q_w, p2_device, p2_epochs=1)
        ma.score_block(q_w)


def _fit_and_score_classical(
    arms: list[str], k_ch: int, tr_w: np.ndarray, sel_w_blk: np.ndarray, q_w_blk: np.ndarray,
    eval_blks: dict[str, np.ndarray], len_va: int, len_test: int, score_device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    """Fit and score requested deterministic classical baselines once per stream."""
    cls_map: dict[str, Any] = {
        "OnlineLOO_NLMS": OnlineLOO_NLMS, "BoundedRefNLMS": BoundedRefNLMS,
        "OnlineLOO_RLS": OnlineLOO_RLS, "OnlinePAST_PCA": OnlinePAST_PCA,
    }
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = {}
    for arm in CLASSICAL_ARMS:
        if arm not in arms:
            continue
        tf = time.perf_counter()
        mdl = cls_map[arm](input_dim=k_ch)
        tel = mdl.fit(tr_w, sel_w_blk, q_w_blk)
        fit_sec = time.perf_counter() - tf
        cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(mdl, eval_blks, len_va, len_test, score_device)
        out[arm] = (
            cp, hp, tp,
            {**tel, **inf, "learned_eta": float("nan"), "mean_plat_gate": float("nan"),
             "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
             "n_params": float(_classical_param_count(arm, mdl, k_ch))},
        )
    return out


def _run_neural_arms_for_seed(
    arms_needed: set[str], k_ch: int, sd: int, tr_w: np.ndarray, sel_w_blk: np.ndarray,
    q_w_blk: np.ndarray, eval_blks: dict[str, np.ndarray], len_va: int, len_test: int,
    p1_device: torch.device, p2_device: torch.device, score_device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    """Fit and score all requested neural arms from ONE canonical Phase-1 checkpoint."""
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = {}
    shared_arms = arms_needed - {"LinearLOO"} - set(CLASSICAL_ARMS)

    if shared_arms:
        torch.manual_seed(sd)
        np.random.seed(sd)
        _sync_cuda(p1_device)
        t_p1 = time.perf_counter()
        p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch)
        p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(
            p1_master, tr_w, sel_w_blk, p1_device, p1_epochs=30, seed=sd
        )
        _sync_cuda(p1_device)
        p1_sec = time.perf_counter() - t_p1
        p1_master.telemetry_ = {"p1_val_mse": p1_val_mse}

        abl_map = (
            ("NeuralBTSP", "Full", False), ("NoPlast", "NoPlasticity", True),
            ("NoCompetition", "PlasticOnly", False), ("NoPlateauGate", "NoPlateauGate", False),
            ("UnboundedLMS", "UnboundedLMS", False), ("FixedBiophys", "FixedBiophys", True),
        )
        for arm_name, variant, skip_p2 in abl_map:
            if arm_name not in shared_arms:
                continue
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(p2_device)
            t2 = time.perf_counter()
            m = AblationNeuralBTSPModel(input_dim=k_ch, variant=variant)
            m.load_state_dict({k: v.to(p2_device) for k, v in p1_state.items()})
            m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in _p1_parameters(m):
                p.requires_grad_(False)
            tel = run_phase2_and_whiteners(
                m, sel_w_blk, q_w_blk, p2_device, p2_epochs=45, p1_val_mse=p1_val_mse, skip_phase2=skip_p2
            )
            _sync_cuda(p2_device)
            fit_sec = p1_sec + (time.perf_counter() - t2)
            cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m, eval_blks, len_va, len_test, score_device)
            results[arm_name] = (
                cp, hp, tp,
                {**tel, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
                 "n_params": float(_neural_param_count(m))},
            )
            del m

        cls_neural = (
            ("CA_NeuralBTSP", CellAutonomousNeuralBTSPModel), ("TrueSinglePop", SinglePopPlasticBTSP),
            ("BoundedDeltaFWP", BoundedDeltaFWP), ("NeuralDeltaFWP", NeuralDeltaFWP),
        )
        for arm_name, m_cls in cls_neural:
            if arm_name not in shared_arms:
                continue
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(p2_device)
            t2 = time.perf_counter()
            m = m_cls(input_dim=k_ch)
            tel = m.fit_two_phase(
                tr_w, sel_w_blk, q_w_blk, p2_device, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master
            )
            _sync_cuda(p2_device)
            fit_sec = p1_sec + (time.perf_counter() - t2)
            cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m, eval_blks, len_va, len_test, score_device)
            results[arm_name] = (
                cp, hp, tp,
                {**tel, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
                 "n_params": float(_neural_param_count(m))},
            )
            del m
        del p1_master

    if "LinearLOO" in arms_needed:
        torch.manual_seed(sd)
        np.random.seed(sd)
        _sync_cuda(p1_device)
        tf = time.perf_counter()
        lin_m = LinearLOONeuralBTSPModel(input_dim=k_ch)
        p1_lin, x_mu_l, x_sd_l, p1_val_l = fit_phase1_backbone(
            lin_m, tr_w, sel_w_blk, p1_device, p1_epochs=30, seed=sd
        )
        lin_m.load_state_dict({k: v.to(p2_device) for k, v in p1_lin.items()})
        lin_m.x_mu_, lin_m.x_sd_ = x_mu_l.copy(), x_sd_l.copy()
        tel_l = run_phase2_and_whiteners(lin_m, sel_w_blk, q_w_blk, p2_device, p2_epochs=45, p1_val_mse=p1_val_l)
        _sync_cuda(p2_device)
        fit_sec = time.perf_counter() - tf
        cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(lin_m, eval_blks, len_va, len_test, score_device)
        results["LinearLOO"] = (
            cp, hp, tp,
            {**tel_l, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
             "n_params": float(_neural_param_count(lin_m))},
        )
        del lin_m

    return results


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(np.asarray(pvals, dtype=np.float64), kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, float(pvals[int(idx)]) * float(m - rank))
        adj[int(idx)] = min(1.0, running_max)
    return [float(x) for x in adj]


def _dataset_clustered_bootstrap(
    diffs: np.ndarray, datasets: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float, float, float]:
    """Stream-weighted and dataset-macro clustered 95% CIs (2,000 resamples) + sign-flip p."""
    uniq_ds = sorted(set(str(d) for d in datasets))
    g = len(uniq_ds)
    if g < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    groups = [diffs[datasets == d] for d in uniq_ds]
    ds_means = np.array([float(np.mean(gr)) for gr in groups], dtype=np.float64)
    ds_sums = np.array([float(np.sum(gr)) for gr in groups], dtype=np.float64)
    ds_cnts = np.array([float(len(gr)) for gr in groups], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    s_lo, s_hi = np.percentile(ds_sums[idx].sum(axis=1) / np.maximum(ds_cnts[idx].sum(axis=1), 1.0), [2.5, 97.5])
    m_lo, m_hi = np.percentile(ds_means[idx].mean(axis=1), [2.5, 97.5])

    obs = abs(float(np.mean(ds_means)))
    if g <= 14:
        sign_grid = np.array(list(itertools.product((-1.0, 1.0), repeat=g)), dtype=np.float64)
        p_perm = float(np.mean(np.abs((sign_grid * ds_means[None, :]).mean(axis=1)) >= obs - 1e-12))
    else:
        signs = rng.choice((-1.0, 1.0), size=(n_boot, g))
        p_perm = float(np.mean(np.abs((signs * ds_means[None, :]).mean(axis=1)) >= obs - 1e-12))
    return float(s_lo), float(s_hi), float(m_lo), float(m_hi), p_perm


def _paired_contrasts_for_cand(
    s_avg: pd.DataFrame, cand_arm: str, arms: list[str], n_boot: int = 2000
) -> list[dict[str, Any]]:
    """Compute Wilcoxon (raw + Holm-Bonferroni) and dataset-clustered 95% CIs vs all other arms."""
    if cand_arm not in arms:
        return []
    cand = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
    rows: list[dict[str, Any]] = []
    other_arms = [a for a in arms if a != cand_arm]

    for col in CONTRAST_METRICS:
        if col not in cand.columns:
            continue
        metric_rows: list[dict[str, Any]] = []
        for base_arm in other_arms:
            base = s_avg[s_avg["arm"] == base_arm].set_index("stream")
            common = base.index.intersection(cand.index)
            if len(common) < 2 or col not in base.columns:
                continue
            a = cand.loc[common, col].to_numpy(dtype=np.float64)
            b = base.loc[common, col].to_numpy(dtype=np.float64)
            ds_col = cand.loc[common, "dataset"].astype(str).to_numpy()
            valid = np.isfinite(a) & np.isfinite(b)
            a, b, ds_v = a[valid], b[valid], ds_col[valid]
            if len(a) < 2:
                continue
            diff = a - b
            p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            s_lo, s_hi, m_lo, m_hi, p_perm = _dataset_clustered_bootstrap(diff, ds_v, n_boot=n_boot, seed=42)
            ds_a = pd.Series(a).groupby(ds_v).mean()
            ds_b = pd.Series(b).groupby(ds_v).mean()
            metric_rows.append({
                "cand_arm": cand_arm, "base_arm": base_arm, "comparison": f"{cand_arm} vs {base_arm}",
                "metric": col, "n_streams": int(len(a)), "n_datasets": int(len(ds_a)),
                "cand_stream_mean": float(np.mean(a)), "base_stream_mean": float(np.mean(b)),
                "diff_stream_mean": float(np.mean(diff)), "cand_macro_mean": float(ds_a.mean()),
                "base_macro_mean": float(ds_b.mean()), "diff_macro_mean": float((ds_a - ds_b).mean()),
                "p_wilcoxon_raw": p_raw, "ci95_cluster_stream_lo": s_lo, "ci95_cluster_stream_hi": s_hi,
                "ci95_cluster_macro_lo": m_lo, "ci95_cluster_macro_hi": m_hi, "p_clustered_perm": p_perm,
            })
        for r, pa in zip(metric_rows, _holm_bonferroni([r["p_wilcoxon_raw"] for r in metric_rows])):
            r["p_wilcoxon_holm"] = pa
        for fam_key, fam_set in (("p_wilcoxon_holm_tab3", TABLE3_ABLATION_ARMS), ("p_wilcoxon_holm_tab4", TABLE4_CONTROL_ARMS)):
            idx_f = [i for i, r in enumerate(metric_rows) if r["base_arm"] in fam_set]
            for r in metric_rows:
                r[fam_key] = float("nan")
            for i, pa in zip(idx_f, _holm_bonferroni([metric_rows[i]["p_wilcoxon_raw"] for i in idx_f])):
                metric_rows[i][fam_key] = pa
        rows.extend(metric_rows)
    return rows


def _build_summary(pooled_df: pd.DataFrame, ghl_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Build complete Pooled-35 + GHL-14 reviewer controls summary JSON."""
    out: dict[str, Any] = {
        "n_rows_pooled35": int(len(pooled_df)), "overall_stream_mean": [], "overall_benchmark_macro": [],
        "per_dataset_real": [], "contrasts_vs_neural_btsp": [], "contrasts_vs_ca_neural_btsp": [],
        "ghl14_controls": {},
    }
    if not pooled_df.empty:
        s_r = pooled_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        present = [m for m in SUMMARY_METRICS if m in s_r.columns]
        arm_order = [a for a in ALL_ARMS if a in set(s_r["arm"].unique())]
        agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in present}}
        overall = s_r.groupby(["arm"], as_index=False).agg(**agg)
        overall["arm"] = pd.Categorical(overall["arm"], categories=arm_order, ordered=True)
        overall = overall.sort_values("arm")
        overall["arm"] = overall["arm"].astype(str)

        per_ds = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg)
        macro = per_ds.groupby(["arm"], as_index=False).agg(**{"n_datasets": ("dataset", "count"), **{m: (m, "mean") for m in present}})
        macro["arm"] = pd.Categorical(macro["arm"], categories=arm_order, ordered=True)
        macro = macro.sort_values("arm")
        macro["arm"] = macro["arm"].astype(str)

        out["datasets_pooled35"] = sorted(s_r["dataset"].unique().tolist())
        out["dataset_stream_counts"] = (
            s_r[s_r["arm"] == arm_order[0]].groupby("dataset")["stream"].count().to_dict() if arm_order else {}
        )
        out["overall_stream_mean"] = overall.to_dict(orient="records")
        out["overall_benchmark_macro"] = macro.to_dict(orient="records")
        out["per_dataset_real"] = per_ds.to_dict(orient="records")
        out["contrasts_vs_neural_btsp"] = _paired_contrasts_for_cand(s_r, "NeuralBTSP", arm_order, n_boot=2000)
        out["contrasts_vs_ca_neural_btsp"] = _paired_contrasts_for_cand(s_r, "CA_NeuralBTSP", arm_order, n_boot=2000)

    if ghl_df is not None and not ghl_df.empty:
        sg = ghl_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        present_g = [m for m in SUMMARY_METRICS if m in sg.columns]
        agg_g = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in present_g}}
        ov_g = sg.groupby(["arm"], as_index=False).agg(**agg_g).to_dict(orient="records")
        sg_sub = sg.copy()
        sg_sub["ghl_fault_type"] = np.where(sg_sub["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault")
        sub_g = sg_sub.groupby(["ghl_fault_type", "arm"], as_index=False).agg(**agg_g).to_dict(orient="records")
        out["ghl14_controls"] = {"n_rows": int(len(ghl_df)), "overall": ov_g, "subgroups": sub_g}
    return out


def _shard_path(base_csv: Path, shard_idx: int, num_shards: int) -> Path:
    if num_shards <= 1:
        return base_csv
    return base_csv.with_name(f"{base_csv.stem}_shard{shard_idx}{base_csv.suffix}")


def _merge_shard_csvs(base_csv: Path) -> pd.DataFrame:
    parts = sorted(base_csv.parent.glob(f"{base_csv.stem}_shard*{base_csv.suffix}"))
    if not parts:
        return pd.read_csv(base_csv) if base_csv.exists() else pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
        subset=["stream", "seed", "arm"], keep="last"
    )
    atomic_write_csv(df, base_csv)
    return df


def _run_suite(
    suite_name: str, streams: list[tuple[str, str, str]], arms: list[str], seeds: list[int],
    out_csv: Path, p1_device: torch.device, p2_device: torch.device, score_device: torch.device,
    shard_idx: int = 0, num_shards: int = 1,
) -> pd.DataFrame:
    """Run all requested arms on ``streams x seeds`` with atomic per-stream checkpointing."""
    target_csv = _shard_path(out_csv, shard_idx, num_shards)
    if num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % num_shards == shard_idx]
    rows: list[dict[str, Any]] = pd.read_csv(target_csv).to_dict(orient="records") if target_csv.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}

    t0 = time.perf_counter()
    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in seeds for a in arms):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)

        cls_needed = [a for a in CLASSICAL_ARMS if a in arms and any((s_key, sd, a) not in done_keys for sd in seeds)]
        cls_cache = (
            _fit_and_score_classical(cls_needed, k_ch, tr_w, sel_w_blk, q_w_blk, eval_blks, len_va, len_test, score_device)
            if cls_needed else {}
        )

        last_v1, last_v2 = float("nan"), float("nan")
        for sd in seeds:
            arms_missing = {a for a in arms if (s_key, sd, a) not in done_keys}
            if not arms_missing:
                continue
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            neural_res = _run_neural_arms_for_seed(
                arms_missing, k_ch, sd, tr_w, sel_w_blk, q_w_blk, eval_blks, len_va, len_test,
                p1_device, p2_device, score_device,
            )
            combined = {**{a: cls_cache[a] for a in cls_cache if a in arms_missing}, **neural_res}
            for arm in arms:
                if arm not in combined:
                    continue
                cp, hp, tp, diag = combined[arm]
                row = _eval_arm_row(arm, cp, hp, tp, meta, y_tl, segs_real, pos_real, nom_real, diag)
                rows.append(row)
                done_keys.add((s_key, sd, arm))
                if arm == "NeuralBTSP":
                    last_v1 = row["exact_pauc_05"]
                elif arm == "CA_NeuralBTSP":
                    last_v2 = row["exact_pauc_05"]

        atomic_write_csv(pd.DataFrame(rows), target_csv)
        print(
            f"[{suite_name} S{shard_idx} {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) "
            f"V1={last_v1:.3f} CA={last_v2:.3f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical IEEE TNNLS reviewer controls benchmark.")
    parser.add_argument("--suite", choices=("pooled35", "ghl14", "both"), default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    parser.add_argument("--ghl-arms", nargs="+", choices=ALL_ARMS, default=list(GHL_DEFAULT_ARMS))
    parser.add_argument("--out-csv", type=str, default="reports/tnnls_rev_pooled35_canonical_real.csv")
    parser.add_argument("--ghl-csv", type=str, default="reports/tnnls_rev_ghl14_controls_real.csv")
    parser.add_argument("--out-json", type=str, default="reports/tnnls_rev_pooled35_summary.json")
    parser.add_argument("--p2-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_csv, ghl_csv, out_json = ROOT / args.out_csv, ROOT / args.ghl_csv, ROOT / args.out_json
    if args.merge_shards or args.summary_only:
        pooled_df = _merge_shard_csvs(out_csv) if args.merge_shards else (pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame())
        ghl_df = _merge_shard_csvs(ghl_csv) if args.merge_shards else (pd.read_csv(ghl_csv) if ghl_csv.exists() else pd.DataFrame())
        atomic_write_json(_build_summary(pooled_df, ghl_df), out_json)
        print(f"Saved summary -> {out_json} (pooled={len(pooled_df)}, ghl={len(ghl_df)})", flush=True)
        return

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    has_cuda = torch.cuda.is_available()
    p1_dev = torch.device("cuda" if has_cuda else "cpu")
    p2_dev = torch.device("cuda" if (args.p2_device == "cuda" and has_cuda) else "cpu")
    score_dev = p1_dev
    print(f"Canonical controls [S{args.shard_idx}/{args.num_shards}] p1={p1_dev} p2={p2_dev} score={score_dev}", flush=True)
    _warmup_numba_kernels(p2_dev)

    pooled_df = pd.DataFrame()
    if args.suite in ("pooled35", "both"):
        p_streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
        if args.limit > 0:
            p_streams = p_streams[: args.limit]
        pooled_df = _run_suite(
            "Pooled35", p_streams, list(args.arms), list(args.seeds), out_csv,
            p1_dev, p2_dev, score_dev, shard_idx=args.shard_idx, num_shards=args.num_shards,
        )

    ghl_df = pd.DataFrame()
    if args.suite in ("ghl14", "both"):
        g_streams = [("ghl14", ds, ch) for ds, ch in _resolve_unified_streams("ghl14", None)]
        if args.limit > 0:
            g_streams = g_streams[: args.limit]
        ghl_df = _run_suite(
            "GHL14", g_streams, list(args.ghl_arms), [42], ghl_csv,
            p1_dev, p2_dev, score_dev, shard_idx=args.shard_idx, num_shards=args.num_shards,
        )

    if args.num_shards <= 1:
        if pooled_df.empty and out_csv.exists():
            pooled_df = pd.read_csv(out_csv)
        if ghl_df.empty and ghl_csv.exists():
            ghl_df = pd.read_csv(ghl_csv)
        atomic_write_json(_build_summary(pooled_df, ghl_df), out_json)
        print(f"Saved canonical summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
