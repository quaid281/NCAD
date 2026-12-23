"""Focused unit tests for Galilean Experiments #6 (VUS-PR parity & speed) & #7 (block bootstrap)."""

from __future__ import annotations

import time
import numpy as np

from scripts._quotient_vus_calib import (
    binary_segments_inclusive,
    calibration_length_bootstrap,
    compute_delay_summary,
    compute_vus_metrics,
    merge_buffered_segments,
)


def _reference_range_auc_volume_opt(labels_original: np.ndarray, score: np.ndarray, window_size: int, thre: int = 250) -> tuple[float, float]:
    """Verbatim reference RangeAUC_volume_opt from TheDatumOrg/VUS/vus/utils/metrics.py."""
    y = np.asarray(labels_original, dtype=np.float64)
    sc = np.asarray(score, dtype=np.float64)
    p_tot = np.sum(y)
    seq = binary_segments_inclusive(y)
    l_max = merge_buffered_segments(len(y), seq, window_size)
    score_sorted = -np.sort(-sc)
    n_pred = np.zeros(thre)
    idx_grid = np.linspace(0, len(sc) - 1, thre).astype(int)
    for k, i in enumerate(idx_grid):
        n_pred[k] = np.sum(sc >= score_sorted[i])
    thr = score_sorted[idx_grid]
    region = np.concatenate([np.arange(a, b + 1) for a, b in l_max])
    order = region[np.argsort(-sc[region], kind="stable")]
    kk = np.searchsorted(-sc[order], -thr, side="right")
    b_arr = np.concatenate([[0], np.cumsum(y[order] > 0)])
    auc_3d, ap_3d = np.zeros(window_size + 1), np.zeros(window_size + 1)
    for window in range(window_size + 1):
        lbl = y.copy()
        if window // 2 > 0:
            s_a, e_a = np.array(seq)[:, :1], np.array(seq)[:, 1:]
            d = np.arange(1, window // 2 + 1)
            x1, x2 = (e_a + d).ravel(), (s_a - d).ravel()
            v = np.tile(np.sqrt(1 - d / window), len(seq))
            lbl += np.bincount(x1[x1 < len(y)], v[x1 < len(y)], len(y))
            lbl += np.bincount(x2[x2 >= 0], v[x2 >= 0], len(y))
            lbl = np.minimum(np.ones(len(y)), lbl)
        merged = merge_buffered_segments(len(y), seq, window)
        csum = np.concatenate([[0], np.cumsum(np.where(y[order] > 0, 1.0, lbl[order]))])
        seg_max = np.array([sc[a : b + 1].max() for a, b in merged])
        tf = np.zeros((thre + 2, 2))
        tp = csum[kk]
        p_new = (p_tot + (b_arr[-1] + tp - b_arr[kk])) / 2.0
        existence = (seg_max[:, None] >= thr).sum(0)
        tf[1:-1, 0] = np.minimum(tp / p_new, 1.0) * (existence / len(merged))
        tf[1:-1, 1] = (n_pred - tp) / (len(sc) - p_new)
        prec = tp / n_pred
        tf[-1] = [1.0, 1.0]
        auc_3d[window] = np.dot(tf[1:, 1] - tf[:-1, 1], (tf[1:, 0] + tf[:-1, 0]) / 2.0)
        ap_3d[window] = np.dot(tf[1:-1, 0] - tf[:-2, 0], prec)
    return float(np.mean(auc_3d)), float(np.mean(ap_3d))


def test_vus_pr_and_roc_match_thedatumorg_reference_to_machine_precision() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    y = np.zeros(n, dtype=np.int8)
    y[100:140] = 1
    y[155:175] = 1  # close enough to merge at larger window sizes
    y[1200:1260] = 1
    y[1985:2000] = 1  # boundary at end of series
    sc = rng.normal(0.0, 1.0, size=n)
    sc[105:145] += 2.5
    sc[1190:1240] += 3.0
    sc[500] = sc[501] = 2.0  # exact tie in scores

    ref_roc, ref_pr = _reference_range_auc_volume_opt(y, sc, window_size=32, thre=100)
    got = compute_vus_metrics(y, sc, window_size=32, thre=100)
    assert abs(got["vus_roc"] - ref_roc) < 1e-13
    assert abs(got["vus_pr"] - ref_pr) < 1e-13
    assert 0.0 <= got["vus_pr"] <= 1.0


def test_vus_pr_is_fast_on_520k_stream() -> None:
    rng = np.random.default_rng(7)
    n = 520_000
    y = np.zeros(n, dtype=np.int8)
    for start in (10_000, 120_000, 260_000, 410_000, 500_000):
        y[start : start + 200] = 1
    sc = rng.normal(size=n).astype(np.float32)
    sc[y > 0] += 8.0
    t0 = time.perf_counter()
    got = compute_vus_metrics(y, sc, window_size=64, thre=250)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"520k-step VUS-PR took {dt:.2f}s (expected < 2.0s)"
    assert got["vus_pr"] > 0.4 and got["vus_roc"] > 0.99


def test_delay_summary_explicitly_counts_missed_events() -> None:
    segs = [(10, 30), (100, 150), (200, 240)]  # lengths 20, 50, 40
    pred = np.zeros(300, dtype=np.int8)
    pred[14] = 1   # delay 4 on seg 0
    pred[110] = 1  # delay 10 on seg 1
    # seg 2 is missed completely
    d = compute_delay_summary(segs, pred)
    assert d["n_events"] == 3.0
    assert d["n_detected"] == 2.0
    assert d["n_missed"] == 1.0
    assert np.isclose(d["miss_rate"], 1.0 / 3.0)
    assert np.isclose(d["cond_delay_mean"], 7.0)
    assert np.isclose(d["censored_delay_mean"], (4.0 + 10.0 + 40.0) / 3.0)
    assert np.isclose(d["censored_rel_delay_mean"], (4.0 / 20.0 + 10.0 / 50.0 + 1.0) / 3.0)
    assert np.isclose(d["det_le16"], 2.0 / 3.0)


def test_calibration_bootstrap_separates_serial_dependence_and_shift() -> None:
    rng = np.random.default_rng(123)
    # Strongly autocorrelated AR(1) calibration series (phi=0.95) + shifted test series
    n = 4000
    e = rng.normal(size=n)
    cal = np.empty(n)
    cal[0] = e[0]
    for t in range(1, n):
        cal[t] = 0.95 * cal[t - 1] + np.sqrt(1.0 - 0.95**2) * e[t]
    hold = cal.copy()
    te_shifted = cal + 1.5  # strong distribution shift

    rows = calibration_length_bootstrap(cal, hold, te_shifted, lengths=(250, 1000), block_len=64, n_boot=100, q=0.005, seed=42)
    r250 = next(r for r in rows if r["cal_len_label"] == "250")
    r1000 = next(r for r in rows if r["cal_len_label"] == "1000")
    # Serial dependence increases MBB threshold variance and FPR over IID on the same series
    assert r250["tau_mbb_std"] > r250["tau_iid_std"]
    assert r250["mbb_to_cal_fpr"] > r250["iid_to_cal_fpr"]
    # Longer calibration lowers finite-sample / MBB excess FPR
    assert r1000["mbb_to_cal_fpr"] < r250["mbb_to_cal_fpr"]
    # Distribution shift drives test FPR far above nominal hold FPR
    assert r1000["mbb_to_test_nom_fpr"] > 5.0 * r1000["mbb_to_hold_fpr"]
