"""Shared R6 scoring, ER-vs-FPR curve, partial-AUC, and block-permutation primitives."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold
from scripts.run_laminar_paired_benchmarks import S
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.tnnls_revision.common_eval import effective_sample_size
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _eval_rule_with_chance

FPR_GRID = (0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)
_TRAPZ = getattr(np, "trapezoid", np.trapz)


def saliency_rms_np(e: np.ndarray, tau: float = 0.5, alpha: float = 0.5, eps: float = 1e-6) -> np.ndarray:
    """Exact NumPy equivalent of CoordinateSaliencyGate(tau, alpha) on `[N, D]` residuals."""
    e64 = e.astype(np.float64, copy=False)
    e2 = e64 ** 2
    d_dim = e64.shape[-1]
    l2 = np.sqrt(np.maximum(np.sum(e2, axis=-1), eps))
    if alpha <= 0.0:
        return l2.astype(np.float32)
    coord_rms = (l2 / math.sqrt(float(max(d_dim, 1))))[..., None] + eps
    mag_norm = np.abs(e64) / coord_rms
    z = mag_norm / max(float(tau), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    w = np.exp(z)
    w = w / np.sum(w, axis=-1, keepdims=True)
    d_sal = np.sqrt(np.maximum(d_dim * np.sum(w * e2, axis=-1), eps))
    return ((1.0 - alpha) * l2 + alpha * d_sal).astype(np.float32)


def mh_envelope_np(e3: np.ndarray, tau: float = 0.5, alpha: float = 0.5) -> np.ndarray:
    """Exact NumPy equivalent of _score_multihorizon_envelope on `[N, H, D]` residuals."""
    n, h, d = e3.shape
    s_joint = saliency_rms_np(e3.reshape(n, h * d), tau=tau, alpha=alpha)
    d_h = saliency_rms_np(e3.reshape(n * h, d), tau=tau, alpha=alpha).reshape(n, h)
    s_env = np.sqrt(0.5 * (s_joint.astype(np.float64) ** 2 + np.max(d_h.astype(np.float64) ** 2, axis=-1)))
    return s_env.astype(np.float32)


def drop_top2_and_std_scores(
    cal_raw: np.ndarray, va_raw: np.ndarray, te_raw: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Compute Drop-Top2 L2 and per-coordinate z-standardized L2 fitted strictly on `cal_raw`."""
    # cal_raw: [N_cal, H, D]
    c_flat = cal_raw.reshape(len(cal_raw), -1).astype(np.float64)
    v_flat = va_raw.reshape(len(va_raw), -1).astype(np.float64)
    t_flat = te_raw.reshape(len(te_raw), -1).astype(np.float64)
    # Collapse to D=32 coordinate variance averaged across horizons (matches hijacker audit)
    var_d = np.var(cal_raw.astype(np.float64), axis=(0, 1))
    top2 = set(np.argsort(var_d)[-2:].tolist())
    keep_d = [j for j in range(cal_raw.shape[2]) if j not in top2]
    va_drop = np.sqrt(np.mean(va_raw[:, :, keep_d].astype(np.float64) ** 2, axis=(1, 2))).astype(np.float32)
    te_drop = np.sqrt(np.mean(te_raw[:, :, keep_d].astype(np.float64) ** 2, axis=(1, 2))).astype(np.float32)

    mu = np.mean(c_flat, axis=0, keepdims=True)
    sd = np.maximum(np.std(c_flat, axis=0, keepdims=True), 1e-3)
    va_std = np.sqrt(np.mean(((v_flat - mu) / sd) ** 2, axis=1)).astype(np.float32)
    te_std = np.sqrt(np.mean(((t_flat - mu) / sd) ** 2, axis=1)).astype(np.float32)
    return (va_drop, te_drop), (va_std, te_std)


def block_perm_hold_fpr(
    v_full: np.ndarray,
    half: int,
    quantile: float = 0.995,
    safety: float = 1.0,
    floor: float = -1e9,
    seed: int = 42,
    linear_quantile: bool = False,
) -> tuple[float, float, float]:
    """Chronological vs. moving-block-permuted held-out FPR on a 1D score stream."""
    c_chron, h_chron = v_full[:half], v_full[half + S :]
    if len(c_chron) < 16 or len(h_chron) < 16:
        return float("nan"), float("nan"), float("nan")
    q_fn = (lambda a: float(np.percentile(a, quantile * 100.0))) if linear_quantile else (lambda a: float(np.quantile(a, quantile, method="higher")))
    th_c = max(safety * q_fn(c_chron), floor)
    chron_fpr = float(np.mean(h_chron > th_c))

    tau_int, _ = effective_sample_size(c_chron)
    b_len = max(16, min(int(math.ceil(2.0 * tau_int)), max(16, len(v_full) // 6)))
    blocks = [v_full[i : i + b_len] for i in range(0, len(v_full), b_len)]
    rng = np.random.default_rng(seed)
    n = len(v_full)
    fprs: list[float] = []
    for _ in range(25):
        shuf = np.concatenate([blocks[p] for p in rng.permutation(len(blocks))])[:n]
        cp, hp = shuf[:half], shuf[half + S :]
        if len(cp) == 0 or len(hp) == 0:
            continue
        th_p = max(safety * q_fn(cp), floor)
        fprs.append(float(np.mean(hp > th_p)))
    return chron_fpr, float(np.mean(fprs)) if fprs else float("nan"), float(tau_int)


def eval_curve_and_rules(
    meta: dict[str, Any],
    model_name: str,
    c_: np.ndarray,
    h_: np.ndarray,
    t_: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    seed: int,
    rows: list[dict[str, Any]],
    deployed_th: float | None = None,
    include_spot: bool = True,
) -> None:
    """Append SPOT/deployed, cal0.005 (p99.5), and low-FPR curve + partial-AUC rows."""
    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))
    curve_ers: dict[str, float] = {}
    pauc_05, pauc_01 = float("nan"), float("nan")

    if has_both and segs:
        nom = t_[y_tl == 0]
        seg_peaks = np.array([float(np.max(t_[a:b])) for a, b in segs], dtype=np.float64)
        ys = [0.0]
        for f in FPR_GRID:
            th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
            er_f = float(np.mean(seg_peaks > th_f))
            curve_ers[f"er_f{int(round(f * 10000)):04d}"] = er_f
            ys.append(er_f)
            if f in (0.01, 0.05):
                rows.append({
                    **meta, "model": model_name, "rule": f"posthoc_f{int(round(f * 100)):02d}",
                    **_eval_rule_with_chance(c_, h_, t_, y_tl, th_f, segs, False, seed),
                })
        nom_xs = np.array([0.0, *FPR_GRID], dtype=np.float64)
        nom_ys = np.array(ys, dtype=np.float64)
        idx_05 = int(np.searchsorted(nom_xs, 0.05)) + 1
        idx_01 = int(np.searchsorted(nom_xs, 0.01)) + 1
        pauc_05 = float(_TRAPZ(nom_ys[:idx_05], nom_xs[:idx_05]) / 0.05)
        pauc_01 = float(_TRAPZ(nom_ys[:idx_01], nom_xs[:idx_01]) / 0.01)

    extra = {**curve_ers, "pauc_er_05": pauc_05, "pauc_er_01": pauc_01}

    if deployed_th is not None:
        rows.append({
            **meta, "model": model_name, "rule": "deployed",
            **_eval_rule_with_chance(c_, h_, t_, y_tl, float(deployed_th), segs, True, seed),
            **extra,
        })
    elif include_spot:
        th_spot = float(thresholds(c_)[0]["SPOT"])
        rows.append({
            **meta, "model": model_name, "rule": "SPOT",
            **_eval_rule_with_chance(c_, h_, t_, y_tl, th_spot, segs, True, seed),
            **extra,
        })

    rows.append({
        **meta, "model": model_name, "rule": "cal0.005",
        **_eval_rule_with_chance(c_, h_, t_, y_tl, _rate_threshold(c_, 0.005), segs, deployed_th is None and not include_spot, seed),
        **extra,
    })
