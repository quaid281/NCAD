"""Unit tests verifying duplicate-FPR exact pAUC integration, Early-64 truncation, and null baselines."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.run_btsp_r3_null_pauc_and_fig4 import analytical_random_pauc
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er


def test_exact_pauc_preserves_vertical_segment_without_collapsing_envelope() -> None:
    """Verify exact_pauc_er integrates the original path (0,0)->(0.01,0)->(0.01,1)->(0.05,1) = 0.800, not 0.900."""
    # Construct 100 nominal points: 1 point at score 10.0, 99 points at score 1.0.
    # Construct 1 fault event (1 point) at score 5.0.
    # Unique descending thresholds:
    #   tau = +inf -> (FPR=0.00, ER=0.0)
    #   tau = 10.0 -> (FPR=0.00, ER=0.0) [strict >: none exceed 10.0]
    #   tau =  5.0 -> (FPR=0.01, ER=0.0) [1 nominal > 5.0; fault peak 5.0 not > 5.0]
    #   tau =  1.0 -> (FPR=0.01, ER=1.0) [1 nominal > 1.0; fault peak 5.0 > 1.0]
    #   tau = -inf -> (FPR=1.00, ER=1.0) [linearly interpolated to (0.05, 1.0)]
    # Exact path area on [0, 0.05]: 0 on [0, 0.01], vertical jump at 0.01, 1.0 on [0.01, 0.05]
    # => normalized pAUC@5% = 0.04 / 0.05 = 0.800 (NOT 0.900 from collapsed upper envelope).
    nom_scores = np.array([10.0] + [1.0] * 99, dtype=np.float64)
    fault_scores = np.array([5.0], dtype=np.float64)
    scores = np.concatenate([nom_scores, fault_scores])
    y_tl = np.array([0] * 100 + [1], dtype=np.int8)
    segs = [(100, 101)]

    res = exact_pauc_er(scores, y_tl, segs, max_fprs=(0.05, 0.01))
    assert res["exact_pauc_05"] == pytest.approx(0.800, abs=1e-12)
    # At alpha=0.01, entire [0, 0.01] segment sits at ER=0.0 before the vertical jump at 0.01.
    assert res["exact_pauc_01"] == pytest.approx(0.000, abs=1e-12)


def test_exact_pauc_linear_interpolation_at_alpha_cutoff() -> None:
    """Verify exact linear interpolation when consecutive unique FPRs straddle alpha."""
    # 10 nominal points at distinct values 10..1, 1 fault at 9.5 (between top nominal 10 and 9).
    # Descending unique thresholds give: (0,0), (0.0,0) [tau=10], (0.1,0) [tau=9.5], (0.1,1) [tau=9], ...
    # Wait: with fault at 10.5 (strictly above all nominals):
    #   tau=10.5 -> (0,0); tau=10.0 -> (0, 1.0) [fault > 10.0, 0 nom > 10.0]; tau=9.0 -> (0.1, 1.0)
    # Exact path jumps vertically (0,0)->(0,1) at FPR=0 then stays 1.0 on [0, 0.1] => pAUC@5% = 1.0!
    nom = np.arange(10.0, 0.0, -1.0, dtype=np.float64)
    scores = np.concatenate([nom, np.array([10.5])])
    y_tl = np.array([0] * 10 + [1], dtype=np.int8)
    res = exact_pauc_er(scores, y_tl, [(10, 11)], max_fprs=(0.05, 0.01))
    assert res["exact_pauc_05"] == pytest.approx(1.0, abs=1e-12)
    assert res["exact_pauc_01"] == pytest.approx(1.0, abs=1e-12)


def test_early64_truncates_long_events_and_preserves_short_events() -> None:
    """Verify Early-64 evaluates max score on [a_m, min(b_m, a_m + 64)) for long and short events."""
    scores = np.zeros(500, dtype=np.float64)
    y_tl = np.zeros(500, dtype=np.int8)
    # Event 1 (short, len 20): peak inside full interval [50, 70)
    y_tl[50:70] = 1
    scores[65] = 5.0
    # Event 2 (long, len 120): peak ONLY at offset +90 (past 64-step onset window!)
    y_tl[200:320] = 1
    scores[290] = 5.0

    segs = [(50, 70), (200, 320)]
    es = early_and_stratified_er(scores, y_tl, segs, th_op=1.0, early_windows=(64, 128))
    # Event 1 caught within 64 steps; Event 2 missed within 64 steps but caught within 128 steps.
    assert es["early64_er_op"] == pytest.approx(0.5, abs=1e-12)
    assert es["early128_er_op"] == pytest.approx(1.0, abs=1e-12)


def test_analytical_random_pauc_closed_form() -> None:
    """Verify analytical_random_pauc matches 1 - (1 - (1 - alpha)^(L+1)) / (alpha*(L+1))."""
    segs = [(0, 100)]
    res = analytical_random_pauc(segs, early_h=64)
    exp05 = 1.0 - (1.0 - 0.95**101) / (0.05 * 101)
    exp01 = 1.0 - (1.0 - 0.99**101) / (0.01 * 101)
    expe64 = 1.0 - (1.0 - 0.95**65) / (0.05 * 65)
    assert res["ana_rand_05"] == pytest.approx(exp05, abs=1e-12)
    assert res["ana_rand_01"] == pytest.approx(exp01, abs=1e-12)
    assert res["ana_rand_e64"] == pytest.approx(expe64, abs=1e-12)
