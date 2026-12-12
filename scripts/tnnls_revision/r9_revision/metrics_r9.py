"""R9 exact-sweep pAUC, tie-breaking, excess-ER pAUC, early/stratified ER, and tail-exceedance metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scripts.tnnls_revision.common_eval import effective_sample_size
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _circular_shift_null

_TRAPZ = getattr(np, "trapezoid", np.trapz)


def _trapz_up_to(xs: np.ndarray, ys: np.ndarray, limit: float) -> float:
    """Integrate piecewise-linear curve `(xs, ys)` over `[0, limit]` divided by `limit`."""
    if len(xs) < 2 or limit <= 0.0:
        return float("nan")
    area = 0.0
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if x0 >= limit:
            break
        if x1 <= x0:
            continue
        if x1 <= limit:
            area += 0.5 * (y0 + y1) * (x1 - x0)
        else:
            frac = (limit - x0) / (x1 - x0)
            y_lim = y0 + frac * (y1 - y0)
            area += 0.5 * (y0 + y_lim) * (limit - x0)
            break
    return float(area / limit)


def exact_pauc_er(
    test_scores: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    max_fprs: tuple[float, ...] = (0.05, 0.01),
    randomized_ties: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    """Compute exact full-threshold-sweep `pAUC_ER@a` with optional tie-breaking jitter."""
    out: dict[str, float] = {}
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1):
        for a in max_fprs:
            out[f"exact_pauc_{int(round(a * 100)):02d}{'_rand' if randomized_ties else ''}"] = float("nan")
        return out

    scores = np.asarray(test_scores, dtype=np.float64)
    if randomized_ties:
        rng = np.random.default_rng(seed)
        scale = float(np.std(scores))
        eps = 1e-10 * (scale if scale > 1e-9 else 1.0)
        scores = scores + rng.uniform(0.0, eps, size=scores.shape)

    nom = scores[y_tl == 0]
    seg_peaks = np.array([float(np.max(scores[a:b])) for a, b in segs], dtype=np.float64)

    nom_sorted = np.sort(nom)
    peaks_sorted = np.sort(seg_peaks)
    u_desc = np.unique(np.concatenate([nom_sorted, peaks_sorted]))[::-1]

    n_nom = float(len(nom_sorted))
    n_seg = float(len(peaks_sorted))
    fp_cnt = len(nom_sorted) - np.searchsorted(nom_sorted, u_desc, side="right")
    hit_cnt = len(peaks_sorted) - np.searchsorted(peaks_sorted, u_desc, side="right")

    fprs = np.concatenate(([0.0], fp_cnt / n_nom, [1.0]))
    ers = np.concatenate(([0.0], hit_cnt / n_seg, [1.0]))

    suf = "_rand" if randomized_ties else ""
    for a in max_fprs:
        out[f"exact_pauc_{int(round(a * 100)):02d}{suf}"] = _trapz_up_to(fprs, ers, float(a))
    return out


def pauc_excess_er(
    test_scores: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    max_fprs: tuple[float, ...] = (0.05, 0.01),
    n_shifts: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Integrate circular-shift excess event recall `(ER - ER_perm)` across `[0, a]`."""
    out: dict[str, float] = {}
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1):
        for a in max_fprs:
            out[f"pauc_exc_{int(round(a * 100)):02d}"] = float("nan")
        return out

    scores = np.asarray(test_scores, dtype=np.float64)
    nom = scores[y_tl == 0]
    seg_peaks = np.array([float(np.max(scores[a:b])) for a, b in segs], dtype=np.float64)
    xs = [0.0]
    ys_exc = [0.0]
    for f in FPR_GRID:
        if f > max(max_fprs) + 1e-12:
            break
        th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
        er_f = float(np.mean(seg_peaks > th_f))
        er_perm, _ = _circular_shift_null(segs, (scores > th_f).astype(np.int8), n_perm=n_shifts, rng_seed=seed)
        exc = er_f - er_perm if math.isfinite(er_perm) else float("nan")
        xs.append(float(f))
        ys_exc.append(exc)

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys_exc, dtype=np.float64)
    for a in max_fprs:
        idx = int(np.searchsorted(x_arr, a)) + 1
        out[f"pauc_exc_{int(round(a * 100)):02d}"] = float(_TRAPZ(y_arr[:idx], x_arr[:idx]) / a)
    return out


def early_and_stratified_er(
    test_scores: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    th_op: float,
    early_windows: tuple[int, ...] = (64, 128),
) -> dict[str, float]:
    """Compute fixed-early-window ER/pAUC@5% and duration-stratified ER/pAUC@5%."""
    out: dict[str, float] = {}
    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))
    scores = np.asarray(test_scores, dtype=np.float64)
    nom = scores[y_tl == 0] if np.any(y_tl == 0) else np.empty(0, dtype=np.float64)

    def _subset_curve_metrics(sub_segs: list[tuple[int, int]], prefix: str) -> None:
        if not sub_segs or not has_both:
            out[f"{prefix}_er_op"] = float("nan")
            out[f"{prefix}_pauc_05"] = float("nan")
            out[f"{prefix}_pauc_01"] = float("nan")
            return
        peaks = np.array([float(np.max(scores[a:b])) for a, b in sub_segs], dtype=np.float64)
        out[f"{prefix}_er_op"] = float(np.mean(peaks > th_op))
        xs = [0.0]
        ys = [0.0]
        for f in FPR_GRID:
            if f > 0.05 + 1e-12:
                break
            th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
            xs.append(float(f))
            ys.append(float(np.mean(peaks > th_f)))
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        idx_05 = int(np.searchsorted(x_arr, 0.05)) + 1
        idx_01 = int(np.searchsorted(x_arr, 0.01)) + 1
        out[f"{prefix}_pauc_05"] = float(_TRAPZ(y_arr[:idx_05], x_arr[:idx_05]) / 0.05)
        out[f"{prefix}_pauc_01"] = float(_TRAPZ(y_arr[:idx_01], x_arr[:idx_01]) / 0.01)

    for w_e in early_windows:
        segs_e = [(gs, min(ge, gs + int(w_e))) for gs, ge in segs]
        _subset_curve_metrics(segs_e, f"early{int(w_e)}")

    buckets: dict[str, list[tuple[int, int]]] = {
        "dur_short": [(gs, ge) for gs, ge in segs if (ge - gs) <= 100],
        "dur_med": [(gs, ge) for gs, ge in segs if 100 < (ge - gs) <= 500],
        "dur_long": [(gs, ge) for gs, ge in segs if (ge - gs) > 500],
    }
    for bname, sub in buckets.items():
        _subset_curve_metrics(sub, bname)
    return out


def tail_exceedance_diagnostics(
    cal_scores: np.ndarray,
    quantiles: tuple[float, ...] = (0.95, 0.98),
) -> dict[str, float]:
    """Compare score-level Sokal autocorrelation vs. binary tail-exceedance clustering."""
    arr = np.asarray(cal_scores, dtype=np.float64)
    n = max(1, int(arr.size))
    tau_score, n_eff_score = effective_sample_size(arr)
    out: dict[str, float] = {
        "n_cal": float(n),
        "tau_score": float(tau_score),
        "n_eff_score": float(n_eff_score),
    }
    for q in quantiles:
        tag = f"q{int(round(q * 100)):02d}"
        th = float(np.quantile(arr, q, method="higher")) if arr.size > 0 else 0.0
        ind = (arr > th).astype(np.float64)
        n_exc = int(np.sum(ind))
        if n_exc == 0:
            out[f"tau_tail_{tag}"] = float("nan")
            out[f"n_eff_tail_{tag}"] = float("nan")
            out[f"n_exc_{tag}"] = 0.0
            out[f"n_clusters_{tag}"] = 0.0
            out[f"extremal_idx_{tag}"] = float("nan")
            out[f"mean_cluster_{tag}"] = float("nan")
            continue
        tau_tail, n_eff_tail = effective_sample_size(ind)
        starts = int(ind[0] == 1.0) + int(np.sum((ind[1:] == 1.0) & (ind[:-1] == 0.0)))
        ext_idx = float(starts / n_exc)
        out[f"tau_tail_{tag}"] = float(tau_tail)
        out[f"n_eff_tail_{tag}"] = float(n_eff_tail)
        out[f"n_exc_{tag}"] = float(n_exc)
        out[f"n_clusters_{tag}"] = float(starts)
        out[f"extremal_idx_{tag}"] = ext_idx
        out[f"mean_cluster_{tag}"] = float(n_exc / max(starts, 1))
    return out


__all__ = [
    "early_and_stratified_er",
    "exact_pauc_er",
    "pauc_excess_er",
    "tail_exceedance_diagnostics",
]
