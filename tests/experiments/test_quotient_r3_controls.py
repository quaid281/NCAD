"""Unit tests for Third-Pass TNNLS Reviewer Audit controls and math invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import src.models  # noqa: F401
from src.models.invariant_attractor.quotient_score import vicreg_var_cov_loss
from scripts._quotient_rev_models import PrecisionMemory
from scripts._quotient_vus_calib import compute_vus_metrics
from scripts.run_quotient_r3_core_controls import ANCHOR_GRID, clean_context_mask_320, lift_with_anchor


def test_clean_context_mask_exact_320_window() -> None:
    """Clean context mask is True iff y[t-W+1 : t+1] are all zero."""
    y = np.zeros(500, dtype=np.int64)
    y[350:355] = 1
    tm = np.zeros(500, dtype=bool)
    tm[319:] = True
    cm = clean_context_mask_320(y, tm, context_window=320)
    idx = np.flatnonzero(tm)
    for k, t in enumerate(idx):
        expected = bool(np.all(y[max(0, t - 319) : t + 1] == 0))
        assert bool(cm[k]) == expected
    # Timestamp 354 is anomalous; timestamps 355..669 have fault in trailing 320 window (up to end 499)
    assert bool(cm[349 - 319]) is True
    assert bool(cm[350 - 319]) is False
    assert bool(cm[499 - 319]) is False


def test_generalized_anchor_lift_lipschitz_and_unit_norm() -> None:
    """Generalized inverse-gnomonic lift satisfies ||Phi_a(u)||=1 and ||Phi_a(u)-Phi_a(v)|| <= ||u-v||/a."""
    torch.manual_seed(42)
    u = torch.randn(64, 31)
    v = u + 0.35 * torch.randn(64, 31)
    du = torch.linalg.norm(u - v, dim=-1)
    for a in ANCHOR_GRID:
        zu = lift_with_anchor(u, a)
        zv = lift_with_anchor(v, a)
        assert torch.allclose(torch.linalg.norm(zu, dim=-1), torch.ones(64), atol=1e-5)
        dz = torch.linalg.norm(zu - zv, dim=-1)
        assert torch.all(dz <= (du / a) + 1e-5)


def test_hyperspherical_null_condition_ambient_vs_renormalized() -> None:
    """Ambient null shift is exact; sphere renormalization leaks active coordinates when 2 z^T v + ||v||^2 != 0."""
    torch.manual_seed(7)
    z_tr = F.normalize(torch.randn(128, 8), p=2, dim=-1)
    v_null = torch.zeros(8, dtype=torch.float64)
    v_null[-1] = 1.0
    # Make last coordinate exactly constant in training data -> exact null eigenvector
    z_tr_rd = z_tr.clone()
    z_tr_rd[:, -1] = 0.25
    mem = PrecisionMemory("resolvent", 1e-3).fit_latents(z_tr_rd)
    assert mem.mean_ is not None and mem.omega_sqrt_ is not None

    z_te = F.normalize(torch.randn(32, 8, dtype=torch.float64), p=2, dim=-1)
    z_amb = z_te + 0.25 * v_null.unsqueeze(0)
    z_sph = F.normalize(z_amb, p=2, dim=-1)

    s0 = torch.linalg.norm((z_te - mem.mean_) @ mem.omega_sqrt_, dim=-1)
    s_amb = torch.linalg.norm((z_amb - mem.mean_) @ mem.omega_sqrt_, dim=-1)
    s_sph = torch.linalg.norm((z_sph - mem.mean_) @ mem.omega_sqrt_, dim=-1)
    assert float(torch.max(torch.abs(s_amb - s0))) < 1e-12
    assert float(torch.max(torch.abs(s_sph - s0))) > 1e-4


def test_vicreg_var_cov_loss_term_isolation() -> None:
    """Variance-only and covariance-only weights decompose the default VICReg objective additively."""
    torch.manual_seed(11)
    u = 0.4 * torch.randn(32, 16)
    l_def = vicreg_var_cov_loss(u)
    l_var = vicreg_var_cov_loss(u, var_weight=1.0, cov_weight=0.0)
    l_cov = vicreg_var_cov_loss(u, var_weight=0.0, cov_weight=0.04)
    l_zero = vicreg_var_cov_loss(u, var_weight=0.0, cov_weight=0.0)
    assert math.isclose(float(l_def), float(l_var + l_cov), rel_tol=1e-6, abs_tol=1e-6)
    assert float(l_zero) == 0.0
    assert float(l_var) > 0.0 and float(l_cov) > 0.0


def test_vus_metrics_argument_order_non_degenerate() -> None:
    """Verify compute_vus_metrics(labels, score) produces finite [0, 1] VUS-PR on imbalanced series."""
    rng = np.random.default_rng(42)
    y = np.zeros(1000, dtype=np.int8)
    y[300:340] = 1
    y[700:730] = 1
    sc = rng.normal(0.0, 1.0, size=1000).astype(np.float32)
    sc[y == 1] += 3.0
    res = compute_vus_metrics(y, sc, window_size=32)
    assert 0.2 < res["vus_pr"] < 1.0
    assert 0.5 < res["vus_roc"] <= 1.0
