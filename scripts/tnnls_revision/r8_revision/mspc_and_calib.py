"""MSPC controls, calibration reliability, radial-shock correlation, and unclamped EWMA helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal import lfilter
from sklearn.covariance import LedoitWolf

from scripts.reviewer_analyses.calibration_quantile_reliability import tau_sokal
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _eval_rule_with_chance
from src.scoring.laminar_lite_panel import build_position_drift_dials
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    scale_normalized_saliency_rms,
)


def _fit_chol_cov(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and Cholesky factor of Ledoit-Wolf shrunk covariance on `(N, D)` array."""
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=0)
    cov = LedoitWolf(assume_centered=False).fit(x64).covariance_
    tr = float(np.trace(cov)) / max(len(cov), 1)
    reg = max(1e-6 * tr, 1e-8)
    cov = cov + reg * np.eye(len(cov), dtype=np.float64)
    return mu, np.linalg.cholesky(cov)


def _quad_chol(xc: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Compute quadratic form `x_c^T Sigma^{-1} x_c` given lower Cholesky factor of `Sigma`."""
    z = solve_triangular(chol, xc.T, lower=True, check_finite=False)
    return np.sum(z ** 2, axis=0)


def _ewma_blocks(blocks: tuple[np.ndarray, ...], mu: np.ndarray, lam: float) -> tuple[np.ndarray, ...]:
    """Causal EWMA `Z_t = lam (X_t - mu) + (1 - lam) Z_{t-1}` reset at each block boundary."""
    b_f = float(lam)
    a_f = 1.0 - b_f
    outs = []
    for blk in blocks:
        if len(blk) == 0:
            outs.append(np.empty_like(blk, dtype=np.float64))
            continue
        xc = np.asarray(blk, dtype=np.float64) - mu[None, :]
        z = lfilter([b_f], [1.0, -a_f], xc, axis=0)
        outs.append(z)
    return tuple(outs)


def _cusum_blocks(blocks: tuple[np.ndarray, ...], mu: np.ndarray, sd: np.ndarray, k_ref: float) -> tuple[np.ndarray, ...]:
    """Causal two-sided tabular CUSUM per coordinate reset at each block boundary."""
    outs = []
    for blk in blocks:
        n_t, d_dim = blk.shape
        if n_t == 0:
            outs.append(np.empty((0, d_dim), dtype=np.float64))
            continue
        xz = (np.asarray(blk, dtype=np.float64) - mu[None, :]) / sd[None, :]
        sp = np.zeros(d_dim, dtype=np.float64)
        sm = np.zeros(d_dim, dtype=np.float64)
        c_out = np.empty((n_t, d_dim), dtype=np.float64)
        for t in range(n_t):
            x_t = xz[t]
            sp = np.maximum(0.0, sp + x_t - k_ref)
            sm = np.maximum(0.0, sm - x_t - k_ref)
            c_out[t] = np.maximum(sp, sm)
        outs.append(c_out)
    return tuple(outs)


def fit_eval_mspc_controls(
    sel_ew: np.ndarray,
    q_ew: np.ndarray,
    va_ew: np.ndarray,
    te_ew: np.ndarray,
    n_cal_w: int,
    unclamped_beta: float = 0.985,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit MSPC controls strictly on `(X_sel, X_q)` and score `[va_ew, te_ew]` causally.

    Contiguous blocks (`va[:n_cal_w]`, `va[n_cal_w:]`, `te`) reset recursive states at
    block boundaries so zero information crosses between calibration, holdout, and test.
    """
    ref_ew = np.concatenate([sel_ew, q_ew], axis=0)
    ref_96 = ref_ew.reshape(len(ref_ew), -1).astype(np.float64)
    va_cal_96 = va_ew[:n_cal_w].reshape(n_cal_w, -1).astype(np.float64)
    va_hld_96 = va_ew[n_cal_w:].reshape(len(va_ew) - n_cal_w, -1).astype(np.float64)
    te_96 = te_ew.reshape(len(te_ew), -1).astype(np.float64)
    blocks_96 = (va_cal_96, va_hld_96, te_96)

    mu96, chol96 = _fit_chol_cov(ref_96)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Hotelling T^2 on 96D whitened residuals
    va_t2 = np.concatenate([_quad_chol(va_cal_96 - mu96, chol96), _quad_chol(va_hld_96 - mu96, chol96)]).astype(np.float32)
    te_t2 = _quad_chol(te_96 - mu96, chol96).astype(np.float32)
    out["MSPC_Hotelling_T2"] = (va_t2, te_t2)

    # 2. MEWMA on 96D whitened residuals (lam=0.015 matching beta=0.985, and standard lam=0.20)
    for lbl, lam in (("MSPC_MEWMA_lam0015", 0.015), ("MSPC_MEWMA_lam020", 0.20)):
        z_c, z_h, z_t = _ewma_blocks(blocks_96, mu96, lam)
        chol_z = chol96 * math.sqrt(lam / (2.0 - lam))
        va_m = np.concatenate([_quad_chol(z_c, chol_z), _quad_chol(z_h, chol_z)]).astype(np.float32)
        te_m = _quad_chol(z_t, chol_z).astype(np.float32)
        out[lbl] = (va_m, te_m)

    # 3. Parameter-matched MEWMA (lam=0.015) directly on the 128 nonnegative monitors
    ref_128 = build_position_drift_dials(ref_ew).astype(np.float64)
    va_cal_128 = build_position_drift_dials(va_ew[:n_cal_w]).astype(np.float64)
    va_hld_128 = build_position_drift_dials(va_ew[n_cal_w:]).astype(np.float64)
    te_128 = build_position_drift_dials(te_ew).astype(np.float64)
    mu128, chol128 = _fit_chol_cov(ref_128)
    lam_d = 0.015
    z_c128, z_h128, z_t128 = _ewma_blocks((va_cal_128, va_hld_128, te_128), mu128, lam_d)
    chol_z128 = chol128 * math.sqrt(lam_d / (2.0 - lam_d))
    out["MSPC_MEWMA_128d_lam0015"] = (
        np.concatenate([_quad_chol(z_c128, chol_z128), _quad_chol(z_h128, chol_z128)]).astype(np.float32),
        _quad_chol(z_t128, chol_z128).astype(np.float32),
    )

    # 4. Tabular CUSUM (k=0.5 Max & Softmax, k=1.0 Max) on standardized 96D whitened residuals
    sd96 = np.maximum(ref_96.std(axis=0), 1e-4)
    c05_c, c05_h, c05_t = _cusum_blocks(blocks_96, mu96, sd96, k_ref=0.5)
    out["MSPC_CUSUM_k05_Max"] = (
        np.concatenate([c05_c.max(axis=1), c05_h.max(axis=1)]).astype(np.float32),
        c05_t.max(axis=1).astype(np.float32),
    )
    out["MSPC_CUSUM_k05_Softmax"] = (
        np.concatenate([scale_normalized_saliency_rms(c05_c), scale_normalized_saliency_rms(c05_h)]).astype(np.float32),
        scale_normalized_saliency_rms(c05_t).astype(np.float32),
    )
    c10_c, c10_h, c10_t = _cusum_blocks(blocks_96, mu96, sd96, k_ref=1.0)
    out["MSPC_CUSUM_k10_Max"] = (
        np.concatenate([c10_c.max(axis=1), c10_h.max(axis=1)]).astype(np.float32),
        c10_t.max(axis=1).astype(np.float32),
    )

    # 5. Unclamped 128-monitor EWMA + peer attention (isolating clamping vs. raw EWMA)
    unclamped = RelationalTransitionDialPanel(beta=unclamped_beta)
    unclamped.fit(sel_ew, q_ew)
    assert unclamped.tau_drift_ is not None
    unclamped.tau_drift_ = np.full_like(unclamped.tau_drift_, 1e9)
    va_u = np.concatenate([unclamped.score_windows(va_ew[:n_cal_w]), unclamped.score_windows(va_ew[n_cal_w:])])
    te_u = unclamped.score_windows(te_ew)
    out["Lite_128Dial_Unclamped_EWMA"] = (va_u.astype(np.float32), te_u.astype(np.float32))
    return out


def whitened_magnitude_correlation_stats(ew_ref: np.ndarray) -> dict[str, float]:
    """Compare off-diagonal signed vs. nonnegative magnitude correlation on ZCA residuals."""
    x = np.asarray(ew_ref, dtype=np.float64).reshape(len(ew_ref), -1)
    if len(x) < 16 or x.shape[1] < 2:
        return {"signed_abs_corr_mean": float("nan"), "mag_corr_mean": float("nan"), "mag_corr_p90": float("nan")}

    def _off_corrs(mat: np.ndarray, take_abs: bool) -> np.ndarray:
        xc = mat - mat.mean(axis=0, keepdims=True)
        sd = np.std(xc, axis=0)
        ok = sd > 1e-8
        if int(ok.sum()) < 2:
            return np.array([], dtype=np.float64)
        xn = xc[:, ok] / sd[None, ok]
        corr = (xn.T @ xn) / float(len(xn))
        tri = np.triu_indices(corr.shape[0], k=1)
        vals = corr[tri]
        return np.abs(vals) if take_abs else vals

    s_vals = _off_corrs(x, take_abs=True)
    m_vals = _off_corrs(np.abs(x), take_abs=False)
    if len(s_vals) == 0 or len(m_vals) == 0:
        return {"signed_abs_corr_mean": float("nan"), "mag_corr_mean": float("nan"), "mag_corr_p90": float("nan")}
    return {
        "signed_abs_corr_mean": float(np.mean(s_vals)),
        "signed_abs_corr_med": float(np.median(s_vals)),
        "mag_corr_mean": float(np.mean(m_vals)),
        "mag_corr_med": float(np.median(m_vals)),
        "mag_corr_p90": float(np.percentile(m_vals, 90.0)),
        "mag_pos_frac": float(np.mean(m_vals > 0.0)),
    }


def mbb_quantile_distribution(
    cal_scores: np.ndarray,
    quantile: float = 0.995,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, float, float, int]:
    """Moving-block bootstrap distribution of empirical quantile threshold."""
    arr = np.asarray(cal_scores, dtype=np.float64)
    n = len(arr)
    if n < 16 or float(np.std(arr)) < 1e-12:
        return np.full(n_boot, float(np.max(arr)) if n else 0.0), 1.0, float(max(n, 1)), 1
    tau = float(max(1.0, tau_sokal(arr)))
    n_eff = float(n / tau)
    b_len = int(np.clip(math.ceil(2.0 * tau), 8, max(8, n // 4)))
    b_len = min(b_len, n)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / b_len))
    starts = rng.integers(0, max(1, n - b_len + 1), size=(n_boot, n_blocks))
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * b_len)[:, :n]
    boot_q = np.quantile(arr[idx], quantile, axis=1, method="higher")
    return boot_q, tau, n_eff, b_len


def calibration_reliability_metrics(
    meta: dict[str, Any],
    model_name: str,
    c_: np.ndarray,
    h_: np.ndarray,
    t_: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    seed: int,
    n_boot: int = 200,
) -> list[dict[str, Any]]:
    """Evaluate p99, p99.5, p99.9, and MBB-90% conservative p99.5 plus MBB CI half-width."""
    th_995 = _rate_threshold(c_, 0.005)
    boot_q, tau_int, n_eff, b_len = mbb_quantile_distribution(c_, quantile=0.995, n_boot=n_boot, seed=seed)
    ci_lo, ci_hi = float(np.percentile(boot_q, 2.5)), float(np.percentile(boot_q, 97.5))
    hw95 = float((ci_hi - ci_lo) / (2.0 * max(th_995, 1e-8)))
    boot_cv = float(np.std(boot_q) / max(float(np.mean(boot_q)), 1e-8))
    th_mbb90 = float(np.percentile(boot_q, 90.0))

    rules = [
        ("q990", _rate_threshold(c_, 0.010)),
        ("q995", th_995),
        ("q999", _rate_threshold(c_, 0.001)),
        ("q995_mbb90", th_mbb90),
    ]
    rows: list[dict[str, Any]] = []
    for rname, th in rules:
        m = _eval_rule_with_chance(c_, h_, t_, y_tl, th, segs, False, seed)
        rows.append(
            {
                **meta,
                "model": model_name,
                "cal_rule": rname,
                "threshold": float(th),
                "tau_int": float(tau_int),
                "n_eff": float(n_eff),
                "mbb_block_len": int(b_len),
                "hw95_rel": hw95,
                "boot_cv": boot_cv,
                **m,
            }
        )
    return rows


def calibration_length_sweep(
    meta: dict[str, Any],
    model_name: str,
    full_nom: np.ndarray,
    seed: int,
    lengths: tuple[int, ...] = (250, 500, 1000, 2000, 4000),
    n_trials: int = 30,
    n_boot: int = 100,
) -> list[dict[str, Any]]:
    """Quantify threshold CI half-width and underestimation probability vs. calibration length.

    Evaluates both (a) stationary block-resampled realizations (isolating finite-sample
    estimation variance from chronological drift) and (b) chronological prefix-vs-suffix.
    """
    arr = np.asarray(full_nom, dtype=np.float64)
    n_tot = len(arr)
    if n_tot < 800:
        return []
    th_ref = float(np.quantile(arr, 0.995, method="higher"))
    tau, _ = float(max(1.0, tau_sokal(arr))), 0.0
    b_len = int(np.clip(math.ceil(2.0 * tau), 16, max(16, n_tot // 8)))
    blocks = [arr[i : i + b_len] for i in range(0, n_tot, b_len)]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for n_cal in lengths:
        if n_cal > n_tot // 2:
            continue
        # Chronological split: first n_cal vs remaining suffix
        c_chron = arr[:n_cal]
        h_chron = arr[n_cal + 64 :]
        th_chron = _rate_threshold(c_chron, 0.005)
        chron_hold_fpr = float(np.mean(h_chron > th_chron)) if len(h_chron) else float("nan")
        _, tau_c, n_eff_c, _ = mbb_quantile_distribution(c_chron, 0.995, n_boot=n_boot, seed=seed)

        # Stationary block-permuted trials isolating finite-sample variance
        under_cnt, severe_under_cnt, hws, cvs, stat_fprs = 0, 0, [], [], []
        for t_idx in range(n_trials):
            perm = rng.permutation(len(blocks))
            shuf = np.concatenate([blocks[p] for p in perm])[:n_tot]
            c_s = shuf[:n_cal]
            h_s = shuf[n_cal + 64 :]
            th_s = _rate_threshold(c_s, 0.005)
            bq, _, _, _ = mbb_quantile_distribution(c_s, 0.995, n_boot=n_boot, seed=seed + t_idx)
            ci_lo, ci_hi = float(np.percentile(bq, 2.5)), float(np.percentile(bq, 97.5))
            hws.append((ci_hi - ci_lo) / (2.0 * max(th_s, 1e-8)))
            cvs.append(float(np.std(bq) / max(float(np.mean(bq)), 1e-8)))
            if th_s < th_ref:
                under_cnt += 1
            if th_s < 0.90 * th_ref:
                severe_under_cnt += 1
            if len(h_s):
                stat_fprs.append(float(np.mean(h_s > th_s)))

        rows.append(
            {
                **meta,
                "model": model_name,
                "n_cal_sweep": int(n_cal),
                "n_eff_chron": float(n_eff_c),
                "tau_int_chron": float(tau_c),
                "th_ref_full": th_ref,
                "th_chron": th_chron,
                "chron_underestimated": float(th_chron < th_ref),
                "chron_hold_fpr": chron_hold_fpr,
                "stat_hw95_med": float(np.median(hws)),
                "stat_boot_cv_med": float(np.median(cvs)),
                "stat_underest_prob": float(under_cnt / n_trials),
                "stat_severe_underest_prob": float(severe_under_cnt / n_trials),
                "stat_hold_fpr_mean": float(np.mean(stat_fprs)) if stat_fprs else float("nan"),
            }
        )
    return rows
