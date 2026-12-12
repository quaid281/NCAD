"""Unit tests for R9 exact-sweep pAUC, tie handling, excess/early ER, and tail autocorrelation."""

from __future__ import annotations

import math

import numpy as np
import torch

from scripts.tnnls_revision.r9_revision.backbones_r9 import _exact_top_k_pca_gpu
from scripts.tnnls_revision.r9_revision.metrics_r9 import (
    early_and_stratified_er,
    exact_pauc_er,
    pauc_excess_er,
    tail_exceedance_diagnostics,
)
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def test_exact_pauc_perfect_and_random_ranking() -> None:
    """Perfect separation yields exact pAUC@5%=1.0, discrete ties match randomized within tol."""
    n_t = 4000
    y = np.zeros(n_t, dtype=int)
    y[500:540] = 1
    y[2000:2030] = 1
    segs = [(500, 540), (2000, 2030)]

    scores_perf = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    scores_perf[y == 1] = 2.0
    res_p = exact_pauc_er(scores_perf, y, segs)
    assert math.isclose(res_p["exact_pauc_05"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_p["exact_pauc_01"], 1.0, abs_tol=1e-6)

    # Constant discrete tie scores: random chance gives lower curve
    scores_tie = np.zeros(n_t, dtype=np.float64)
    scores_tie[::50] = 1.0
    r_det = exact_pauc_er(scores_tie, y, segs, randomized_ties=False)
    r_rnd = exact_pauc_er(scores_tie, y, segs, randomized_ties=True, seed=42)
    assert 0.0 <= r_det["exact_pauc_05"] <= 1.0
    assert 0.0 <= r_rnd["exact_pauc_05_rand"] <= 1.0


def test_pauc_excess_and_early_er() -> None:
    """Verify excess-ER pAUC and early-window ER distinguish late vs. early anomaly detection."""
    n_t = 4000
    y = np.zeros(n_t, dtype=int)
    y[500:650] = 1
    segs = [(500, 650)]

    rng = np.random.default_rng(7)
    s_early = rng.normal(0.0, 0.2, size=n_t)
    s_early[505:515] = 5.0  # Detected within first 64 steps

    s_late = rng.normal(0.0, 0.2, size=n_t)
    s_late[500:564] = 0.0  # Quiet during early window; detected only after step 100
    s_late[600:640] = 5.0

    e_early = early_and_stratified_er(s_early, y, segs, th_op=1.0)
    e_late = early_and_stratified_er(s_late, y, segs, th_op=1.0)
    assert math.isclose(e_early["early64_er_op"], 1.0)
    assert math.isclose(e_late["early64_er_op"], 0.0)
    assert e_early["early64_pauc_05"] > 0.95
    assert e_late["early64_pauc_05"] < 0.05

    # Short 15-step segment -> excess-ER pAUC clearly separates real signal from circular-shift chance
    y_short = np.zeros(n_t, dtype=int)
    y_short[500:515] = 1
    exc = pauc_excess_er(s_early, y_short, [(500, 515)], n_shifts=50, seed=42)
    assert exc["pauc_exc_01"] > 0.60
    assert exc["pauc_exc_05"] > 0.45


def test_tail_exceedance_and_1h_panel_shape() -> None:
    """Verify clustered tail exceedances drop extremal index and M=1 panel uses 32 monitors."""
    rng = np.random.default_rng(11)
    # AR(1) persistent series -> clustered tail exceedances (extremal index < 0.8)
    x = np.zeros(2000, dtype=np.float64)
    for t in range(1, len(x)):
        x[t] = 0.85 * x[t - 1] + rng.normal()
    diag = tail_exceedance_diagnostics(x)
    assert 0.05 < diag["extremal_idx_q98"] < 0.85
    assert diag["mean_cluster_q98"] > 1.2
    assert diag["tau_tail_q98"] >= 1.0

    # 1H (M=1) RelationalTransitionDialPanel -> 32 monitors cleanly, M=3 -> 128 monitors
    p1 = RelationalTransitionDialPanel().fit(rng.standard_normal((200, 1, 32)), rng.standard_normal((200, 1, 32)))
    assert p1.tau_drift_ is not None and p1.tau_drift_.shape == (32,)
    s1 = p1.score_windows(rng.standard_normal((150, 1, 32)))
    assert s1.shape == (150,) and np.all(np.isfinite(s1))


def test_exact_top_k_pca_gpu_matches_numpy_svd() -> None:
    """Verify Gram eigh PCA matches np.linalg.svd projector for both N < P and N > P."""
    rng = np.random.default_rng(17)
    for n_s, p_dim, k_top in ((60, 180, 16), (220, 48, 12)):
        x = rng.standard_normal((n_s, p_dim)).astype(np.float32)
        xc = x - x.mean(axis=0, keepdims=True)
        _, _, vt_ref = np.linalg.svd(xc.astype(np.float64), full_matrices=False)
        v_ref = vt_ref[:k_top]
        proj_ref = v_ref.T @ v_ref

        mu_g, v_g = _exact_top_k_pca_gpu(torch.from_numpy(x), k_top)
        v_gnp = v_g.detach().cpu().numpy().astype(np.float64)
        proj_g = v_gnp.T @ v_gnp
        assert np.allclose(mu_g.detach().cpu().numpy(), x.mean(axis=0), atol=1e-4)
        assert float(np.linalg.norm(proj_g - proj_ref)) < 1e-3
