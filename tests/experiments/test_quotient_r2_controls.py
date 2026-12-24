"""Mathematical and schema unit tests for Second-Pass TNNLS Reviewer Audit controls."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

import src.models  # noqa: F401
from scripts._quotient_rev_models import PrecisionMemory
from scripts.run_quotient_r2_audit_controls import (
    DEFAULT_U,
    RIDGE_4U,
    compute_exact_memory_accounting,
)

ROOT = Path(__file__).resolve().parents[2]


def test_resolvent_exact_covariance_null_invariance_and_zero_cov() -> None:
    """Verify ker(Omega^{1/2}) == ker(Sigma_+) and seminorm invariance s(z + v) == s(z)."""
    rng = np.random.default_rng(42)
    n, d = 256, 8
    # Construct rank-deficient training latents with exact zero variance on axis d-1
    z_tr = rng.normal(0.0, 0.2, size=(n, d)).astype(np.float64)
    z_tr[:, -1] = 0.5  # constant column -> exact null vector e_{d-1}
    z_tr_t = torch.from_numpy(z_tr.astype(np.float32))

    res = PrecisionMemory("resolvent", reg=DEFAULT_U).fit_latents(z_tr_t)
    r4u = PrecisionMemory("ridge", reg=RIDGE_4U).fit_latents(z_tr_t)
    assert res.mean_ is not None and res.omega_sqrt_ is not None
    assert r4u.mean_ is not None and r4u.omega_sqrt_ is not None

    e_null = torch.zeros(d, dtype=torch.float64)
    e_null[-1] = 1.0
    delta = 0.25

    # Exact null-space perturbation in float64
    z_eval = torch.from_numpy(rng.normal(0.0, 0.2, size=(64, d)))
    z_eval[:, -1] = 0.5
    z_shift = z_eval + delta * e_null.unsqueeze(0)

    s_res_0 = torch.linalg.norm((z_eval - res.mean_) @ res.omega_sqrt_, dim=-1)
    s_res_1 = torch.linalg.norm((z_shift - res.mean_) @ res.omega_sqrt_, dim=-1)
    assert float(torch.max(torch.abs(s_res_1 - s_res_0)).item()) < 1e-12

    # Boundedness-matched Ridge (4u) responds strictly along the exact null axis
    s_r4u_mean = torch.linalg.norm((delta * e_null) @ r4u.omega_sqrt_).item()
    expected = delta / math.sqrt(RIDGE_4U)
    assert math.isclose(s_r4u_mean, expected, rel_tol=1e-6)

    # Extreme case: Sigma_+ == 0 identically -> Resolvent yields identically zero scores
    z_const = torch.ones((32, d), dtype=torch.float32) * 0.3
    res_zero = PrecisionMemory("resolvent", reg=DEFAULT_U).fit_latents(z_const)
    assert float(np.max(np.abs(res_zero.score_latents(z_eval.to(torch.float32))))) < 1e-12


def test_boundedness_matched_ridge_matches_resolvent_ceiling_on_unit_sphere() -> None:
    """Verify Ridge(4u) matches Resolvent(u)'s global 1/sqrt(u) ceiling on S^{d-1}."""
    rng = np.random.default_rng(7)
    z_tr = torch.from_numpy(rng.normal(0.0, 1.0, size=(200, 16)).astype(np.float32))
    z_tr = torch.nn.functional.normalize(z_tr, p=2, dim=-1)
    z_ev = torch.from_numpy(rng.normal(0.0, 1.0, size=(500, 16)).astype(np.float32))
    z_ev = torch.nn.functional.normalize(z_ev, p=2, dim=-1)

    res = PrecisionMemory("resolvent", reg=DEFAULT_U).fit_latents(z_tr)
    r4u = PrecisionMemory("ridge", reg=RIDGE_4U).fit_latents(z_tr)
    ceiling = 1.0 / math.sqrt(DEFAULT_U)

    assert float(np.max(res.score_latents(z_ev))) <= ceiling + 1e-5
    assert float(np.max(r4u.score_latents(z_ev))) <= ceiling + 1e-5
    # Verify exact spectral operator norm bounds
    assert float(torch.linalg.matrix_norm(res.omega_sqrt_, ord=2).item()) <= 0.5 / math.sqrt(DEFAULT_U) + 1e-9
    assert float(torch.linalg.matrix_norm(r4u.omega_sqrt_, ord=2).item()) <= 0.5 / math.sqrt(DEFAULT_U) + 1e-9


def test_exact_memory_accounting_k9_includes_auxiliary_buffers() -> None:
    """Verify K=9 exact static byte counts including input scaler, pre-sphere stats, and tau."""
    mem = compute_exact_memory_accounting(k_ch=9, win_len=64)
    assert mem["encoder_params"] == 11039
    assert mem["dsm_mlp_params"] == 8416
    assert mem["combined_dsm_params"] == 19455
    b = mem["components_bytes"]
    assert b["encoder_weights_fp32"] == 11039 * 4
    assert b["dsm_mlp_weights_fp32"] == 8416 * 4
    assert b["input_scaler_fp64"] == 2 * 9 * 8
    assert b["presphere_stats_fp64"] == 32 * 8
    assert b["threshold_tau_fp64"] == 8
    assert b["zca_mean_and_omega_sqrt_fp64"] == (32 + 32 * 32) * 8
    kib = mem["components_kib"]
    assert math.isclose(kib["zca_static_total_kib"], (44156 + 408 + 8448) / 1024.0, rel_tol=1e-9)
    assert math.isclose(kib["dsm_static_total_kib"], (44156 + 33664 + 408) / 1024.0, rel_tol=1e-9)


def test_quotient_hai2204_frozen_config_integrity() -> None:
    """Verify pre-registered HAI 22.04 frozen config has disjoint files and G=1 disclosure."""
    cfg_path = ROOT / "reports" / "quotient_hai2204_frozen_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["frozen_before_quotient_evaluation"] is True
    assert cfg["dataset"]["n_channels"] == 86
    assert cfg["dataset"]["independent_testbeds_G"] == 1
    sp = cfg["split_protocol"]
    all_files = (
        list(sp["X_tr_files"])
        + [sp["X_sel_file"], sp["X_cal_file"], sp["X_hold_file"]]
        + list(sp["X_test_files"])
    )
    assert len(all_files) == len(set(all_files)) == 10
