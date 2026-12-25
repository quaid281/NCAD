"""Fast CPU-only unit tests with real mathematical assertions for invariant_attractor."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
import torch

from src.models._jepa_utils import resolvent_precision
from src.models.invariant_attractor import (
    CausalDilatedDSBlock,
    DenoisingScoreMLP,
    GaugeSubspaceLevel,
    QuotientGaussianControl,
    QuotientMultiscaleEncoder,
    QuotientScoreAttractor,
    QuotientZCA,
    TwoTimescaleInvariantFusion,
    galilean_window_center,
    local_galilean_multilag_residual,
    vicreg_var_cov_loss,
)

CPU = torch.device("cpu")
PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "models" / "invariant_attractor"


def _make_coupled_windows(n_win: int, win_len: int, k_ch: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_tot = n_win + win_len + 16
    t = np.arange(t_tot, dtype=np.float64)
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(max(k_ch, 3), max(k_ch, 3))))
    a_osc = q_mat[:2, :k_ch]
    osc = np.stack([np.cos(2.0 * math.pi * t / 24.0), np.sin(2.0 * math.pi * t / 24.0)], axis=1)
    series = (osc @ a_osc + rng.normal(0.0, 0.15, size=(t_tot, k_ch))).astype(np.float32)
    return np.stack([series[i : i + win_len] for i in range(n_win)], axis=0)


def test_galilean_center_and_end_to_end_shift_invariance_15sigma() -> None:
    torch.manual_seed(42)
    w_np = _make_coupled_windows(n_win=24, win_len=64, k_ch=9, seed=7)
    w64 = torch.from_numpy(w_np.astype(np.float64))
    ch_sd = w64.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
    off64 = (15.0 * ch_sd).view(1, 1, -1)

    c0, m0 = galilean_window_center(w64, win_len=64)
    c1, m1 = galilean_window_center(w64 + off64, win_len=64)
    assert float((c0 - c1).abs().max()) <= 1e-13
    assert float(((m1 - m0) - off64.squeeze(1)).abs().max()) <= 1e-13

    model = QuotientScoreAttractor(input_dim=9, win_len=64, latent_dim=32).to(CPU)
    model.fit_nominal(w_np, seed=42, vicreg_epochs=2, dsm_epochs=8, batch_size=12)
    ctrl = QuotientGaussianControl().fit_latents(model.encode_windows(w_np))

    w_sh_np = (w_np.astype(np.float64) + off64.numpy()).astype(np.float32)
    s0 = model.score_windows(w_np)
    s1 = model.score_windows(w_sh_np)
    g0 = ctrl.score_latents(model.encode_windows(w_np))
    g1 = ctrl.score_latents(model.encode_windows(w_sh_np))
    assert float(np.max(np.abs(s0 - s1) / np.maximum(1.0, np.abs(s0)))) <= 1e-4
    assert float(np.max(np.abs(g0 - g1) / np.maximum(1.0, np.abs(g0)))) <= 1e-4

    l0, sc = local_galilean_multilag_residual(w_np)
    l1, _ = local_galilean_multilag_residual(w_sh_np, scale_rms=sc)
    assert float(np.max(np.abs(l0 - l1))) <= 1e-4

    # Strictly per-window causal independence (zero batch coupling)
    s_single = np.array([model.score_windows(w_np[i : i + 1])[0] for i in range(6)], dtype=np.float32)
    assert float(np.max(np.abs(s0[:6] - s_single))) <= 1e-5


def test_strict_causality_unit_sphere_and_param_budget() -> None:
    torch.manual_seed(42)
    blk = CausalDilatedDSBlock(channels=16, kernel_size=3, dilation=4).eval()
    x = torch.randn(2, 16, 32)
    x_fut = x.clone()
    x_fut[:, :, 20:] += 50.0
    with torch.inference_mode():
        y0, y1 = blk(x), blk(x_fut)
    assert torch.equal(y0[:, :, :20], y1[:, :, :20])

    for k_ch in (1, 2, 9, 55):
        model = QuotientScoreAttractor(input_dim=k_ch, win_len=64, latent_dim=32).to(CPU)
        assert model.encoder_params <= 25_000
        assert model.n_params <= 25_000
        w = _make_coupled_windows(n_win=8, win_len=64, k_ch=k_ch, seed=10 + k_ch)
        if k_ch == 1:
            w.fill(7.5)
        z = model.encode_windows(w)
        assert z.shape == (8, 32)
        assert torch.isfinite(z).all()
        norms = torch.linalg.norm(z, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Radial amplitude surge and flatline both move cleanly off nominal cluster on S^{d-1}
    enc = QuotientMultiscaleEncoder(input_dim=9, latent_dim=32).eval()
    w_nom = _make_coupled_windows(n_win=32, win_len=64, k_ch=9, seed=99)
    with torch.inference_mode():
        xt, _ = galilean_window_center(torch.from_numpy(w_nom))
        enc.fit_lift_scale(enc.encode_raw(xt))
        z_nom = enc(torch.from_numpy(w_nom))
        z_surge = enc(torch.from_numpy(w_nom * 5.0))
        z_flat = enc(torch.zeros_like(torch.from_numpy(w_nom)))
    assert float(z_nom[:, -1].mean()) > float(z_surge[:, -1].mean()) + 0.15
    min_flat_dist = float(torch.cdist(z_flat[:1], z_nom).min())
    assert min_flat_dist > 0.30


def test_dsm_score_field_recovers_non_gaussian_ring_attractor_and_control_math() -> None:
    torch.manual_seed(42)
    angles = torch.linspace(0.0, 2.0 * math.pi, 513)[:-1]
    d = 16
    z_ring = torch.zeros(len(angles), d)
    z_ring[:, 0] = 0.7 * torch.cos(angles)
    z_ring[:, 1] = 0.7 * torch.sin(angles)
    z_ring[:, -1] = math.sqrt(1.0 - 0.7**2)

    snet = DenoisingScoreMLP(latent_dim=d, hidden_dim=64, sigma_min=0.05, sigma_max=0.30).to(CPU)
    opt = torch.optim.AdamW(snet.parameters(), lr=3e-3)
    rng = torch.Generator().manual_seed(42)
    loss_start = float(snet.dsm_loss(z_ring, rng=rng).item())
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        loss = snet.dsm_loss(z_ring, rng=rng)
        loss.backward()
        opt.step()
    loss_end = float(snet.dsm_loss(z_ring, rng=rng).item())
    assert loss_end < 0.75 * loss_start

    snet.eval()
    with torch.inference_mode():
        sig = torch.full((len(z_ring), 1), snet.sigma_min)
        on_score = float(torch.linalg.norm(snet.score(z_ring, sig), dim=-1).mean())
        # Point inside empty center of ring (mean of ring!): non-Gaussian hole!
        z_hole = torch.zeros(16, d)
        z_hole[:, -1] = 1.0
        hole_score = float(
            torch.linalg.norm(snet.score(z_hole, torch.full((16, 1), snet.sigma_min)), dim=-1).mean()
        )
        # Off-plane anomaly on equator
        z_out = torch.zeros(16, d)
        z_out[:, 2] = 1.0
        out_score = float(
            torch.linalg.norm(snet.score(z_out, torch.full((16, 1), snet.sigma_min)), dim=-1).mean()
        )
    assert hole_score > 1.5 * on_score
    assert out_score > 2.0 * on_score

    # Verify QuotientGaussianControl matches exact quadratic form sqrt(d^T Omega d)
    ctrl = QuotientGaussianControl(reg=1e-3).fit_latents(z_ring)
    z64 = z_ring.to(torch.float64)
    mean = z64.mean(dim=0)
    cov = ((z64 - mean).T @ (z64 - mean)) / float(len(z64) - 1)
    omega = resolvent_precision(cov, u=1e-3)
    expected = torch.sqrt(torch.clamp(torch.sum(((z64 - mean) @ omega) * (z64 - mean), dim=-1), min=0.0))
    got = torch.from_numpy(ctrl.score_latents(z_ring)).to(torch.float64)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-4)
    assert float(ctrl.score_latents(mean.unsqueeze(0))[0]) <= 1e-6


def test_gauge_subspace_exact_benign_invariance_and_800step_single_sensor_dc() -> None:
    rng = np.random.default_rng(123)
    k_ch, win_len = 9, 64

    # Construct a clean rank-2 benign drift subspace (plus common mode 1_K -> rank 3 <= 4)
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k_ch, k_ch)))
    one = np.ones(k_ch, dtype=np.float64) / math.sqrt(k_ch)
    v1 = q_mat[:, 0] - np.dot(q_mat[:, 0], one) * one
    v1 /= np.linalg.norm(v1)
    v2 = q_mat[:, 1] - np.dot(q_mat[:, 1], one) * one - np.dot(q_mat[:, 1], v1) * v1
    v2 /= np.linalg.norm(v2)

    # Nominal training stream: strong benign drift along (one, v1, v2) + tiny isotropic noise
    def _gen_series(n_steps: int, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        c_drift = np.cumsum(r.normal(0.0, 0.03, size=(n_steps, 3)), axis=0)
        basis = np.stack([one, v1, v2], axis=0)  # (3, K)
        return (c_drift @ basis + r.normal(0.0, 0.05, size=(n_steps, k_ch))).astype(np.float32)

    s_tr = _gen_series(1200, seed=1)
    s_q = _gen_series(600, seed=2)
    w_tr = np.stack([s_tr[i : i + win_len] for i in range(0, len(s_tr) - win_len, 8)], axis=0)
    w_q = np.stack([s_q[i : i + win_len] for i in range(0, len(s_q) - win_len, 4)], axis=0)

    gsl = GaugeSubspaceLevel(win_len=win_len).fit(w_tr, w_q)
    assert gsl.is_active and 1 <= gsl.rank_ <= k_ch - 1
    assert gsl.drift_basis_ is not None
    gram = gsl.drift_basis_.T @ gsl.drift_basis_
    assert float(np.linalg.norm(gram - np.eye(gsl.rank_), ord="fro")) <= 1e-12

    # 1. Pure common-mode & fitted in-subspace +15 sigma drift -> exact 0.0 residual!
    assert gsl.mu_bar_ is not None
    pure_cm = np.broadcast_to(gsl.mu_bar_ + 15.0 * np.ones(k_ch), (16, win_len, k_ch)).copy()
    sub_dir = gsl.drift_basis_ @ np.linspace(0.5, -0.8, gsl.rank_)
    sub_dir /= max(float(np.linalg.norm(sub_dir)), 1e-12)
    pure_fitted_sub = np.broadcast_to(
        gsl.mu_bar_ + 15.0 * sub_dir * math.sqrt(k_ch), (16, win_len, k_ch)
    ).copy()
    pure_true_sub = np.broadcast_to(
        gsl.mu_bar_ + 15.0 * (0.6 * v1 - 0.8 * v2) * math.sqrt(k_ch), (16, win_len, k_ch)
    ).copy()
    assert float(np.max(gsl.raw_residual(pure_cm, return_f64=True))) <= 1e-12
    assert float(np.max(gsl.raw_residual(pure_fitted_sub, return_f64=True))) <= 1e-12
    # Finite-sample noisy PCA recovers true (v1, v2) to < 1% relative leakage
    assert float(np.max(gsl.raw_residual(pure_true_sub, return_f64=True))) / (15.0 * math.sqrt(k_ch)) < 0.01

    # 2. Additive +15 sigma common-mode shift on noisy windows -> exact 0.0 residual difference!
    r_nom = gsl.raw_residual(w_q, return_f64=True)
    r_cm = gsl.raw_residual(w_q.astype(np.float64) + 15.0, return_f64=True)
    assert float(np.max(np.abs(r_nom - r_cm))) <= 1e-12

    # 3. Single-sensor persistent +5 sigma DC fault for 800 steps -> huge permanent residual ALL 800 steps!
    s_fault = _gen_series(1200, seed=3)
    s_fault[200:1000, 4] += 5.0
    w_fault = np.stack([s_fault[i : i + win_len] for i in range(len(s_fault) - win_len + 1)], axis=0)
    z_fault = gsl.score_windows(w_fault)
    # Windows whose trailing timestamp t lies in [200 + 64, 1000) have index t - 63
    onset_idx = slice(200 - (win_len - 1) + 10, 264 - (win_len - 1))
    plateau_idx = slice(200 + 320 - (win_len - 1), 1000 - (win_len - 1))
    assert float(np.min(z_fault[plateau_idx])) > 20.0
    assert float(np.max(z_fault[onset_idx])) > 10.0

    # 4. K <= 1 short-circuit
    w_1d = w_tr[:, :, :1]
    gsl_1d = GaugeSubspaceLevel(win_len=win_len).fit(w_1d, w_1d)
    assert not gsl_1d.is_active
    assert np.all(gsl_1d.raw_residual(w_1d) == 0.0)
    assert np.all(gsl_1d.score_windows(w_1d) == 0.0)


def test_two_timescale_fusion_and_hygiene_invariants() -> None:
    rng = np.random.default_rng(7)
    q_s1 = rng.normal(2.0, 0.5, size=200)
    q_s2 = rng.normal(10.0, 3.0, size=200)
    q_zero = np.zeros(200, dtype=np.float32)

    # Inactive zero channel (e.g., Gem 2 at K=1) is cleanly ignored
    fus_1d = TwoTimescaleInvariantFusion(mode="max").fit({"g1": q_s1, "g2": q_zero})
    assert fus_1d.active_keys_ == ["g1"]
    te_s1 = np.array([2.0, 5.0, 1.0], dtype=np.float32)
    out_1d = fus_1d.fuse({"g1": te_s1, "g2": np.zeros(3, dtype=np.float32)})
    expected_1d = ((te_s1 - float(np.mean(q_s1))) / float(np.std(q_s1))).astype(np.float32)
    assert np.allclose(out_1d, expected_1d, atol=1e-5)

    # Both max and rms modes detect single-branch spikes cleanly
    for mode in ("max", "rms"):
        fus = TwoTimescaleInvariantFusion(mode=mode).fit({"g1": q_s1, "g2": q_s2})
        s_base = fus.fuse({"g1": np.array([2.0]), "g2": np.array([10.0])})[0]
        s_g1 = fus.fuse({"g1": np.array([8.0]), "g2": np.array([10.0])})[0]
        s_g2 = fus.fuse({"g1": np.array([2.0]), "g2": np.array([40.0])})[0]
        assert s_g1 > s_base + 5.0 and s_g2 > s_base + 5.0

    # VICReg loss finite & positive on collapsed input
    assert float(vicreg_var_cov_loss(torch.zeros(16, 8)).item()) > 0.9

    # Hygiene: <= LOC caps and zero src.scoring imports inside invariant_attractor package
    qs_lines = (PKG_DIR / "quotient_score.py").read_text(encoding="utf-8").splitlines()
    gs_lines = (PKG_DIR / "gauge_subspace.py").read_text(encoding="utf-8").splitlines()
    ab_lines = (
        Path(__file__).resolve().parents[1] / "scripts" / "ablate_invariant_attractor_dev19.py"
    ).read_text(encoding="utf-8").splitlines()
    assert len(qs_lines) <= 350, f"quotient_score.py has {len(qs_lines)} LOC > 350"
    assert len(gs_lines) <= 250, f"gauge_subspace.py has {len(gs_lines)} LOC > 250"
    assert len(ab_lines) <= 400, f"ablate_invariant_attractor_dev19.py has {len(ab_lines)} LOC > 400"

    for pyf in PKG_DIR.glob("*.py"):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        imports = [
            *(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names),
            *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module),
        ]
        assert not any(m == "src.scoring" or m.startswith("src.scoring.") for m in imports), pyf.name


def test_frozen_eval_chunked_score_and_bundle_parity() -> None:
    from scripts.run_invariant_attractor_frozen_eval import FrozenGem1Bundle, chunked_score_latents

    ev_lines = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_invariant_attractor_frozen_eval.py"
    ).read_text(encoding="utf-8").splitlines()
    assert len(ev_lines) <= 300, f"run_invariant_attractor_frozen_eval.py has {len(ev_lines)} LOC > 300"

    rng = np.random.default_rng(19)
    tr64 = rng.normal(0.0, 1.0, size=(32, 64, 4)).astype(np.float32)
    val64 = rng.normal(0.0, 1.0, size=(12, 64, 4)).astype(np.float32)
    bundle = FrozenGem1Bundle(tr64, val64, k_ch=4, seed=42, device=torch.device("cpu"))
    # Verify chunked_score_latents matches score_windows to < 1e-5 across small chunk sizes
    z_cpu = bundle.gem1.encode_windows(val64, batch_size=5)
    s_chunk = chunked_score_latents(bundle.gem1, z_cpu, batch_size=4)
    s_ref = bundle.gem1.score_windows(val64, batch_size=12)
    assert np.allclose(s_chunk, s_ref, atol=1e-5)
    # Verify bundle produces finite scores for all 4 frozen arms on strided view
    w320 = rng.normal(0.0, 1.0, size=(10, 80, 4)).astype(np.float32)
    out = bundle.score_all(w320)
    assert set(out.keys()) == {
        "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian",
        "Gem1_Untrained_DSM", "Gem1_FrozenEnc",
    }
    for arm, arr in out.items():
        assert arr.shape == (10,) and np.all(np.isfinite(arr)), arm


def test_frozen_enc_gaussian_zero_backprop_shift_and_step_recovery() -> None:
    from scripts.run_quotient_memory_complete import FrozenEncGaussianScorer

    cm_lines = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_quotient_memory_complete.py"
    ).read_text(encoding="utf-8").splitlines()
    assert len(cm_lines) <= 450, f"run_quotient_memory_complete.py has {len(cm_lines)} LOC > 450"

    w_tr = _make_coupled_windows(n_win=32, win_len=64, k_ch=6, seed=21)
    torch.manual_seed(42)
    ref_enc = QuotientScoreAttractor(input_dim=6, win_len=64).to(CPU).encoder
    sc = FrozenEncGaussianScorer(w_tr, k_ch=6, seed=42, device=CPU)
    assert sc.n_params == sum(p.numel() for p in ref_enc.parameters())
    for (_, p0), (_, p1) in zip(ref_enc.named_parameters(), sc.encoder.named_parameters()):
        assert torch.equal(p0, p1)

    # Exact +15 sigma additive shift invariance (zero backprop)
    w_sh = (w_tr.astype(np.float64) + 15.0).astype(np.float32)
    s0, s1 = sc.score_windows(w_tr, batch_size=8), sc.score_windows(w_sh, batch_size=8)
    assert float(np.max(np.abs(s0 - s1) / np.maximum(1.0, np.abs(s0)))) <= 1e-4

    # Exact finite-support step recovery after W=64 steps on a continuous stream
    rng = np.random.default_rng(77)
    x_base = rng.normal(0.0, 1.0, size=(240, 6)).astype(np.float32)
    x_step = x_base.copy()
    x_step[100:] += 5.0
    w_base = np.stack([x_base[i : i + 64] for i in range(len(x_base) - 63)], axis=0)
    w_step = np.stack([x_step[i : i + 64] for i in range(len(x_step) - 63)], axis=0)
    sb, ss = sc.score_windows(w_base, batch_size=32), sc.score_windows(w_step, batch_size=32)
    i0 = 100 - 63  # trailing index of timestamp t=100
    assert float(np.max(np.abs(ss[i0 + 64 :] - sb[i0 + 64 :]))) <= 1e-4


def test_reviewer_ablation_geom_prec_classical_and_bimodal_math() -> None:
    from scripts._quotient_rev_models import (
        CLASSICAL_ARMS,
        GEOM_PREC_ARMS,
        CenteredRawPCAScorer,
        GeomPrecBundle,
        Handcrafted7StatScorer,
        RocketRandConvScorer,
        lift_pre_sphere_latents,
    )
    from scripts._quotient_rev_probes import _exact_bimodal_score_norm

    root = Path(__file__).resolve().parents[1]
    assert len((root / "scripts" / "run_quotient_reviewer_ablations.py").read_text(encoding="utf-8").splitlines()) <= 550
    assert len((root / "scripts" / "_quotient_rev_models.py").read_text(encoding="utf-8").splitlines()) <= 400
    assert len((root / "scripts" / "_quotient_rev_probes.py").read_text(encoding="utf-8").splitlines()) <= 550

    w_tr = _make_coupled_windows(n_win=48, win_len=64, k_ch=6, seed=31)
    w_te = _make_coupled_windows(n_win=16, win_len=64, k_ch=6, seed=37)
    w_sh = (w_te.astype(np.float64) + 15.0).astype(np.float32)

    bundle = GeomPrecBundle(w_tr, k_ch=6, seed=42, device=CPU)
    s_te, s_sh = bundle.score_all(w_te), bundle.score_all(w_sh)
    assert tuple(s_te.keys()) == GEOM_PREC_ARMS

    # Exact parity vs QuotientScoreAttractor(dsm=0) + QuotientGaussianControl
    torch.manual_seed(42); np.random.seed(42)
    ref = QuotientScoreAttractor(input_dim=6, win_len=64).to(CPU)
    ref.fit_nominal(w_tr, val_windows=None, seed=42, vicreg_epochs=6, dsm_epochs=0)
    ctrl_ref = QuotientGaussianControl(reg=1e-3).fit_latents(ref.encode_windows(w_tr))
    s_ref = ctrl_ref.score_latents(ref.encode_windows(w_te))
    assert np.allclose(s_te["Geom_QuotientSphere_Resolvent"], s_ref, atol=1e-5, rtol=1e-5)

    # Algebraic inequality: 1/(lam+u) >= lam/(lam+u)^2 => Ridge >= Resolvent pointwise
    assert np.all(s_te["Prec_RidgeMahalanobis"] >= s_te["Geom_QuotientSphere_Resolvent"] - 1e-5)
    # Euclidean exact match to ||z - z_bar||_2
    _, _, z_tr = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(w_tr))
    _, _, z_te = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(w_te))
    euc_exp = torch.linalg.norm(z_te.to(torch.float64) - z_tr.to(torch.float64).mean(0), dim=-1).numpy()
    assert np.allclose(s_te["Prec_Euclidean"], euc_exp, atol=1e-5)

    # Exact +15 sigma shift invariance for all 7 Suite 1 arms and all 3 Suite 2 classical controls
    for arm in GEOM_PREC_ARMS:
        assert np.all(np.isfinite(s_te[arm]))
        assert float(np.max(np.abs(s_te[arm] - s_sh[arm]) / np.maximum(1.0, np.abs(s_te[arm])))) <= 1e-4

    cls_scorers = {
        "Ctrl_CenteredRawPCA_ZCA": CenteredRawPCAScorer(w_tr, CPU),
        "Ctrl_Handcrafted7Stat_ZCA": Handcrafted7StatScorer(w_tr, CPU),
        "Ctrl_ROCKET_RandConv_ZCA": RocketRandConvScorer(w_tr, k_ch=6, seed=42, device=CPU),
    }
    assert tuple(cls_scorers.keys()) == CLASSICAL_ARMS
    for arm, sc in cls_scorers.items():
        c0, c1 = sc.score_windows(w_te), sc.score_windows(w_sh)
        assert c0.shape == (len(w_te),) and np.all(np.isfinite(c0)), arm
        assert float(np.max(np.abs(c0 - c1) / np.maximum(1.0, np.abs(c0)))) <= 1e-4, arm

    # Bimodal stationary point: exact analytical score vanishes at midpoint x=0, large at x=2a
    x_mid = np.zeros((4, 32), dtype=np.float32)
    x_out = np.zeros((4, 32), dtype=np.float32); x_out[:, 0] = 8.0
    assert float(np.max(_exact_bimodal_score_norm(x_mid, a=4.0, s=0.5, sigma=0.05))) <= 1e-12
    assert float(np.min(_exact_bimodal_score_norm(x_out, a=4.0, s=0.5, sigma=0.05))) > 15.0


def test_global_score_ceiling_and_scale_normalized_resolvent() -> None:
    from scripts.run_quotient_rev3_controls import fit_scale_norm_resolvent

    root = Path(__file__).resolve().parents[1]
    rev3_lines = (root / "scripts" / "run_quotient_rev3_controls.py").read_text(encoding="utf-8").splitlines()
    rev3_h_lines = (root / "scripts" / "_quotient_rev3_helpers.py").read_text(encoding="utf-8").splitlines()
    assert len(rev3_lines) <= 650, f"run_quotient_rev3_controls.py has {len(rev3_lines)} LOC > 650"
    assert len(rev3_h_lines) <= 500, f"_quotient_rev3_helpers.py has {len(rev3_h_lines)} LOC > 500"

    # 1. Global resolvent-ZCA score ceiling on S^{d-1}: s_t <= 1 / sqrt(u) universally and sharply
    rng = torch.Generator().manual_seed(42)
    for u in (1e-4, 1e-3, 1e-2, 1e-1):
        ceil_u = 1.0 / math.sqrt(u)
        z_raw = torch.randn((256, 32), generator=rng)
        z_raw[:, -1] += 3.0
        z_tr = torch.nn.functional.normalize(z_raw, p=2, dim=-1)
        z_q = torch.nn.functional.normalize(torch.randn((256, 32), generator=rng), p=2, dim=-1)
        z_bar = z_tr.mean(dim=0)
        z_anti = (-z_bar / torch.linalg.norm(z_bar).clamp_min(1e-12)).unsqueeze(0)
        ctrl = QuotientGaussianControl(reg=u).fit_latents(z_tr)
        s_all = ctrl.score_latents(torch.cat([z_tr, z_q, z_anti], dim=0))
        assert np.all(np.isfinite(s_all)) and float(np.max(s_all)) <= ceil_u + 1e-6

        # Sharpness construction: 1 antipodal point out of N = 4/u gives exact lambda_1 = u -> score = (1 - u/4)/sqrt(u)
        if u >= 1e-3:
            n_tot = int(round(4.0 / u))
            z_sharp = torch.zeros((n_tot, 32), dtype=torch.float32)
            z_sharp[:-1, 0] = 1.0
            z_sharp[-1, 0] = -1.0
            q_anti = torch.zeros((1, 32), dtype=torch.float32)
            q_anti[0, 0] = -1.0
            s_sharp = float(QuotientGaussianControl(reg=u).fit_latents(z_sharp).score_latents(q_anti)[0])
            assert (1.0 - 0.5 * u) * ceil_u <= s_sharp <= ceil_u + 1e-6

    # End-to-end encoder + extreme amplitude surges obey 1/sqrt(1e-3) ceiling
    w_nom = _make_coupled_windows(n_win=32, win_len=64, k_ch=6, seed=55)
    enc = QuotientMultiscaleEncoder(input_dim=6, latent_dim=32).eval()
    with torch.inference_mode():
        xt, _ = galilean_window_center(torch.from_numpy(w_nom), win_len=64)
        enc.fit_lift_scale(enc.encode_raw(xt))
        ctrl_e2e = QuotientGaussianControl(reg=1e-3).fit_latents(enc(torch.from_numpy(w_nom), 64))
        for amp in (0.0, 1.0, 100.0, 1e4):
            s_a = ctrl_e2e.score_latents(enc(torch.from_numpy(w_nom * amp), 64))
            assert np.all(np.isfinite(s_a)) and float(np.max(s_a)) <= (1.0 / math.sqrt(1e-3)) + 1e-5

    # 2. Scale-normalized & trace-normalized resolvent: exact degree-0 scale invariance
    u_tr = torch.randn((192, 31), generator=rng) * torch.linspace(0.2, 2.5, 31)
    u_te = torch.randn((64, 31), generator=rng) * torch.linspace(0.2, 2.5, 31)
    m_sn1, d_sn1 = fit_scale_norm_resolvent(u_tr, mode="scale_norm", u_or_alpha=0.05)
    s_sn1 = m_sn1.score_latents(u_te)
    m_tn1, _ = fit_scale_norm_resolvent(u_tr, mode="trace_norm", u_or_alpha=1e-3)
    s_tn1 = m_tn1.score_latents(u_te)
    for c_scale in (0.03, 7.5, 42.0):
        m_snc, d_snc = fit_scale_norm_resolvent(u_tr * c_scale, mode="scale_norm", u_or_alpha=0.05)
        assert abs(d_snc["reg_u_eff"] / d_sn1["reg_u_eff"] - c_scale**2) <= 1e-5 * (c_scale**2)
        assert np.allclose(m_snc.score_latents(u_te * c_scale), s_sn1, atol=1e-5, rtol=1e-5)
        m_tnc, _ = fit_scale_norm_resolvent(u_tr * c_scale, mode="trace_norm", u_or_alpha=1e-3)
        assert np.allclose(m_tnc.score_latents(u_te * c_scale), s_tn1, atol=1e-5, rtol=1e-5)

    # Exact identity: trace_norm(u=1e-3) == scale_norm(alpha=31e-3) == normalized Sigma/tr(Sigma) with fixed u=1e-3
    m_eq, _ = fit_scale_norm_resolvent(u_tr, mode="scale_norm", u_or_alpha=31.0 * 1e-3)
    assert np.allclose(m_eq.score_latents(u_te), s_tn1, atol=1e-5, rtol=1e-5)
    z_norm_tr = u_tr / math.sqrt(d_sn1["cov_trace"])
    z_norm_te = u_te / math.sqrt(d_sn1["cov_trace"])
    m_man, _ = fit_scale_norm_resolvent(z_norm_tr, mode="fixed", u_or_alpha=1e-3)
    assert np.allclose(m_man.score_latents(z_norm_te), s_tn1, atol=1e-5, rtol=1e-5)

    # Fixed u=1e-3 is NOT scale-invariant on R^31, while constant latents stay finite
    m_f1, _ = fit_scale_norm_resolvent(u_tr, mode="fixed", u_or_alpha=1e-3)
    m_f10, _ = fit_scale_norm_resolvent(u_tr * 10.0, mode="fixed", u_or_alpha=1e-3)
    assert float(np.max(np.abs(m_f10.score_latents(u_te * 10.0) - m_f1.score_latents(u_te)))) > 0.05
    m_z, _ = fit_scale_norm_resolvent(torch.zeros((16, 31)), mode="scale_norm", u_or_alpha=0.05)
    assert np.all(m_z.score_latents(torch.zeros((8, 31))) == 0.0)


def test_quotient_zca_matches_archived_control_without_score_network() -> None:
    """The standalone flagship reproduces the archived control arm for the same seed."""
    w_tr = _make_coupled_windows(n_win=48, win_len=64, k_ch=6, seed=31)
    w_te = _make_coupled_windows(n_win=16, win_len=64, k_ch=6, seed=37)
    torch.manual_seed(42)
    ref = QuotientScoreAttractor(input_dim=6).to(CPU)
    ref.fit_nominal(w_tr, seed=42, vicreg_epochs=6, dsm_epochs=2)
    z_tr = ref.encode_windows(w_tr)
    expected = QuotientGaussianControl().fit_latents(z_tr).score_latents(ref.encode_windows(w_te))

    det = QuotientZCA(input_dim=6)
    with pytest.raises(RuntimeError, match="fitted"):
        det.score_windows(w_te)
    det.fit(w_tr, seed=42)
    np.testing.assert_allclose(det.score_windows(w_te), expected, atol=1e-5, rtol=1e-5)
    assert det.n_params == ref.encoder_params == 32 * 6 + 10_751
    evals = torch.linalg.eigvalsh(torch.cov(z_tr.double().T))
    assert det.n_damped_axes == int((evals < 1e-3).sum()) > 0


def test_pool_multiscale_modes_shapes_invariance_and_default_parity() -> None:
    """Every pooling ablation mode preserves causality, +15sigma shift invariance, and expected widths."""
    from src.models.invariant_attractor import POOL_MODES

    w_tr = _make_coupled_windows(n_win=32, win_len=64, k_ch=6, seed=41)
    w_te = _make_coupled_windows(n_win=12, win_len=64, k_ch=6, seed=43)
    ch_sd = w_tr.astype(np.float64).std(axis=(0, 1)).clip(min=1e-3)
    w_sh = (w_te.astype(np.float64) + 15.0 * ch_sd[None, None, :]).astype(np.float32)

    # Default constructor matches explicit pool_mode="full7" bitwise
    torch.manual_seed(9)
    m_def = QuotientScoreAttractor(input_dim=6).to(CPU)
    torch.manual_seed(9)
    m_f7 = QuotientScoreAttractor(input_dim=6, pool_mode="full7").to(CPU)
    assert torch.equal(m_def.encode_windows(w_te), m_f7.encode_windows(w_te))

    for mode, n_stats in POOL_MODES.items():
        torch.manual_seed(17)
        enc = QuotientMultiscaleEncoder(input_dim=6, pool_mode=mode).to(CPU).eval()
        expected_readout_in = n_stats * enc.hidden_dim
        assert enc.readout.in_features == expected_readout_in
        m = QuotientScoreAttractor(input_dim=6, pool_mode=mode).to(CPU)
        m.fit_nominal(w_tr, seed=17, vicreg_epochs=2, dsm_epochs=0, batch_size=16)
        z0 = m.encode_windows(w_te)
        z1 = m.encode_windows(w_sh)
        assert z0.shape == (len(w_te), 32)
        assert float((z0 - z1).abs().max()) <= 1e-4
        assert float((torch.linalg.norm(z0, dim=-1) - 1.0).abs().max()) <= 1e-5
        # Strictly single-window causal independence
        z_one = m.encode_windows(w_te[:1])
        assert float((z0[:1] - z_one).abs().max()) <= 1e-5

    with pytest.raises(ValueError, match="pool_mode"):
        QuotientMultiscaleEncoder(input_dim=6, pool_mode="invalid_mode")
