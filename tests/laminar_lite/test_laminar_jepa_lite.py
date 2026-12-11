"""Unit and mathematical invariant tests for Laminar-JEPA-Lite and PositionDriftLitePanel."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import CSMConfig
from src.engine.activation_tracer import autopsy_model
from src.engine.builder import build_ts_jepa_model
from src.models.laminar_lite import (
    DepthwiseLittlewoodPaleyBlock,
    LaminarJEPALiteModel,
    LaminarLiteEncoder,
    LiteLatentPredictor,
)
from src.models.registry import ablation_model_choices, canonical_model_type, primary_model_choices
from src.scoring.circuit_breaker_panel import MultiPerspectiveCircuitBreakerPanel, stabilize_whitened_subblocks
from src.scoring.laminar_lite_panel import PositionDriftLitePanel, build_position_drift_dials


def test_laminar_lite_channel_gating_depthwise_pou_and_parameter_parsimony() -> None:
    """Verify K<=1 stem bypass, K>=25 depthwise PoU shells, zero Dropout leaves, and >55% param reduction."""
    enc_k1 = LaminarLiteEncoder(input_dim=1, latent_dim=16, filters=16, tcn_layers=2)
    enc_k9 = LaminarLiteEncoder(input_dim=9, latent_dim=16, filters=16, tcn_layers=2)
    enc_k25 = LaminarLiteEncoder(input_dim=25, latent_dim=16, filters=16, tcn_layers=2)

    assert enc_k1.channel_stem is None and enc_k1.dyadic_block is None
    assert enc_k9.channel_stem is not None and enc_k9.dyadic_block is None
    assert enc_k25.channel_stem is not None and isinstance(enc_k25.dyadic_block, DepthwiseLittlewoodPaleyBlock)

    for conv_seq in enc_k25.dyadic_block.shell_convs:
        assert conv_seq[0].groups == 16

    pou = enc_k25.dyadic_block.compute_dyadic_filters(65, device=torch.device("cpu"))
    assert torch.allclose(pou.sum(dim=0), torch.ones(1, 65), atol=1e-6)

    for enc in (enc_k1, enc_k9, enc_k25):
        dropout_leaves = [m for m in enc.modules() if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout1d))]
        assert len(dropout_leaves) == 0

    assert canonical_model_type("laminar_jepa") == "laminar_jepa_lite"
    assert "laminar_jepa_lite" in primary_model_choices()
    assert "soliton_reynolds_jepa" in ablation_model_choices()

    device = torch.device("cpu")
    for k_ch in (9, 25):
        cfg_flag = CSMConfig(model_type="soliton_reynolds_jepa", context_size=64, suspect_size=16, latent_dim=32)
        cfg_lite = CSMConfig(model_type="laminar_jepa", context_size=64, suspect_size=16, latent_dim=32)
        m_flag = build_ts_jepa_model(cfg_flag, input_dim=k_ch, device=device)
        m_lite = build_ts_jepa_model(cfg_lite, input_dim=k_ch, device=device)
        p_flag = sum(p.numel() for p in m_flag.parameters() if p.requires_grad)
        p_lite = sum(p.numel() for p in m_lite.parameters() if p.requires_grad)
        assert p_lite < 0.45 * p_flag, f"Expected <45% params at K={k_ch}, got {p_lite} vs {p_flag}"


def test_lite_predictor_single_layernorm_and_parallel_horizons() -> None:
    """Verify LiteLatentPredictor has only one internal LayerNorm and matches per-horizon calls."""
    torch.manual_seed(42)
    pred = LiteLatentPredictor(latent_dim=8, hidden_dim=16)
    ln_modules = [m for m in pred.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(ln_modules) == 1 and ln_modules[0].normalized_shape == (16,)

    z_batch = torch.randn(6, 3, 8)
    out_parallel = pred(z_batch)
    out_serial = torch.stack([pred(z_batch[:, m, :]) for m in range(3)], dim=1)
    assert out_parallel.shape == (6, 3, 8)
    assert torch.allclose(out_parallel, out_serial, atol=1e-6)
    norms = torch.linalg.norm(out_parallel, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, float(np.sqrt(8.0))), atol=1e-3)


def test_laminar_lite_training_ema_barycenter_and_psd_whitening() -> None:
    """Verify finite backward gradients, native EMA centroid sync, zero hook wrappers, and PSD whitening."""
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = CSMConfig(
        model_type="laminar_jepa_lite",
        context_size=32,
        suspect_size=16,
        latent_dim=8,
        filters=16,
        tcn_layers=2,
    )
    model = build_ts_jepa_model(cfg, input_dim=6, device=torch.device("cpu"))
    assert isinstance(model, LaminarJEPALiteModel)
    assert not hasattr(model, "context_tap_head") and not hasattr(model, "target_tap_head")

    windows = np.random.randn(24, 48, 6).astype(np.float32)
    batch = torch.from_numpy(windows[:8])
    model.train()
    loss, stats = model.compute_objective(batch[:, :32], batch[:, 32:], cfg)
    assert torch.isfinite(loss) and stats["loss"] > 0.0
    loss.backward()

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)

    model.update_target_encoder()
    assert bool(model.target_encoder.has_centroid.item())
    assert torch.allclose(model.target_encoder.running_centroid, model.context_encoder.running_centroid)

    model.fit_resolvent_whitening(windows, context_len=32, batch_size=12)
    assert bool(model.precision_fitted.item())
    eigvals = torch.linalg.eigvalsh(model.precision_matrix)
    assert float(eigvals.min().item()) >= -1e-6

    raw3, white3 = model.extract_raw_and_whitened_residuals(windows, context_len=32, batch_size=12)
    assert raw3.shape == (24, 3, 8) and white3.shape == (24, 3, 8)
    assert np.all(np.isfinite(white3))


def test_laminar_lite_activation_tracer_zero_hook_leak_and_zero_dead_leaves() -> None:
    """Verify autopsy_model leaves zero hooks, zero dormant leaves, and strict context causality."""
    torch.manual_seed(42)
    enc = LaminarLiteEncoder(input_dim=25, latent_dim=8, filters=12, tcn_layers=2)
    model = LaminarJEPALiteModel(context_encoder=enc, latent_dim=8, predictor_hidden_dim=16, num_horizons=3).eval()

    x_ctx = torch.randn(4, 32, 25)
    x_tgt_nom = torch.randn(4, 16, 25)
    x_tgt_anom = x_tgt_nom.clone()
    x_tgt_anom[:, -4:, 0] += 6.0

    report = autopsy_model(
        model,
        sample_input=(x_ctx, x_tgt_nom),
        anomalous_input=(x_ctx, x_tgt_anom),
        model_name="Laminar-JEPA-Lite",
    )
    assert report.global_health != "CRITICAL_UNSTABLE"

    traced_bases = {r.name.split("#")[0] for r in report.records}
    zero_hit = [
        name for name, mod in model.named_modules() if name and len(list(mod.children())) == 0 and name not in traced_bases
    ]
    assert len(zero_hit) == 0, f"Expected zero dormant leaves in LaminarJEPALiteModel, found: {zero_hit}"

    pred_hits = [r.name for r in report.records if r.name.startswith("predictor.fc1")]
    tgt_tap_hits = [r.name for r in report.records if r.name.startswith("target_encoder.tap_net.0")]
    assert len(pred_hits) == 1
    assert len(tgt_tap_hits) == 3

    for k, div in report.anomaly_divergence.items():
        if k.startswith(("context_encoder.", "predictor.")):
            assert div == pytest.approx(0.0, abs=1e-6)
    last_tap_key = [r.name for r in report.records if r.name.startswith("target_encoder.tap_net.3")][-1]
    assert report.anomaly_divergence[last_tap_key] > 0.0

    for mod in model.modules():
        assert len(mod._forward_hooks) == 0


def test_position_drift_panel_energy_identity_and_causal_non_leakage() -> None:
    """Verify Reynolds energy decomposition and strict right-edge causal non-leakage."""
    rng = np.random.default_rng(42)
    ew = rng.normal(size=(80, 3, 8)).astype(np.float32)
    dials = build_position_drift_dials(ew)
    assert dials.shape == (80, 32) and np.all(dials >= 0.0)

    pos_energy = np.mean(dials[:, :24].reshape(80, 3, 8) ** 2, axis=1)
    drift_energy = dials[:, 24:] ** 2
    fluct_energy = np.mean((ew - ew.mean(axis=1, keepdims=True)) ** 2, axis=1)
    assert np.allclose(pos_energy, drift_energy + fluct_energy, atol=1e-5)

    va_ew = rng.normal(scale=0.5, size=(120, 3, 8)).astype(np.float32)
    te_clean = rng.normal(scale=0.5, size=(90, 3, 8)).astype(np.float32)
    te_spike = te_clean.copy()
    te_spike[50:, :, 0] += 12.0  # Fault enters window 50 -> causal timestamp 32 + 16 - 1 + 50 = 97

    panel = PositionDriftLitePanel(context_size=32, suspect_size=16)
    bits_clean = panel.calibrate_and_trip_windows(va_ew, te_clean, n_cal_w=60)
    bits_spike = panel.calibrate_and_trip_windows(va_ew, te_spike, n_cal_w=60)

    dec_clean = panel.evaluate_stream_decisions(bits_clean, len_va=120 + 47, len_test=90 + 47, mapping="trailing")
    dec_spike = panel.evaluate_stream_decisions(bits_spike, len_va=120 + 47, len_test=90 + 47, mapping="trailing")

    # Prior to window 50, causal decisions must be bitwise identical (zero future leakage).
    assert np.array_equal(dec_clean.test_pred_balanced[:50], dec_spike.test_pred_balanced[:50])
    assert dec_spike.test_pred_balanced[50:].sum() > dec_clean.test_pred_balanced[50:].sum()


def test_disjoint_adaptation_non_leakage_and_score_modes() -> None:
    """Verify X_q adaptation leaves X_cal untouched in Eq. (2) and score_mode preserves binary gates."""
    rng = np.random.default_rng(7)
    q_w = rng.normal(scale=1.4, size=(96, 4, 8)).astype(np.float32)
    q_r = rng.normal(scale=0.6, size=(96, 4, 8)).astype(np.float32)
    va_w = rng.normal(scale=0.9, size=(120, 4, 8)).astype(np.float32)
    va_r = rng.normal(scale=0.4, size=(120, 4, 8)).astype(np.float32)
    te_w = rng.normal(scale=1.0, size=(80, 4, 8)).astype(np.float32)
    te_r = rng.normal(scale=0.5, size=(80, 4, 8)).astype(np.float32)

    va_ew1, te_ew1 = stabilize_whitened_subblocks(va_w, te_w, va_r, te_r, n_cal_w=60, adapt_white4=q_w, adapt_raw4=q_r)
    va_w_perturbed = va_w.copy()
    va_r_perturbed = va_r.copy()
    va_w_perturbed[:60] += 50.0
    va_r_perturbed[:60] += 50.0
    va_ew2, te_ew2 = stabilize_whitened_subblocks(
        va_w_perturbed, te_w, va_r_perturbed, te_r, n_cal_w=60, adapt_white4=q_w, adapt_raw4=q_r
    )
    assert np.array_equal(te_ew1, te_ew2)
    assert np.array_equal(va_ew1[60:], va_ew2[60:])

    with pytest.raises(ValueError, match="must both be provided"):
        stabilize_whitened_subblocks(va_w, te_w, va_r, te_r, n_cal_w=60, adapt_white4=q_w, adapt_raw4=None)

    panel = MultiPerspectiveCircuitBreakerPanel(context_size=32, suspect_size=16)
    bits = panel.calibrate_and_trip_windows(va_ew1, te_ew1, n_cal_w=60)
    d_w = panel.evaluate_stream_decisions(bits, len_va=120 + 47, len_test=80 + 47, mapping="trailing", score_mode="weighted")
    d_u = panel.evaluate_stream_decisions(bits, len_va=120 + 47, len_test=80 + 47, mapping="trailing", score_mode="unweighted_224")
    d_ue = panel.evaluate_stream_decisions(bits, len_va=120 + 47, len_test=80 + 47, mapping="trailing", score_mode="unweighted_224_edge")
    assert np.array_equal(d_w.test_pred_balanced, d_u.test_pred_balanced)
    assert np.array_equal(d_w.test_pred_balanced, d_ue.test_pred_balanced)
    assert np.all(d_w.test_switch_counts >= d_ue.test_switch_counts - 1e-6)
    assert np.all(d_ue.test_switch_counts >= d_u.test_switch_counts - 1e-6)


def test_cached_precision_sqrt_invariance_invalidation_and_ema_decay_kwarg() -> None:
    """Verify cached Omega^{1/2} matches exact Mahalanobis quadratic form, invalidates on copy_, and keeps state_dict clean."""
    from src.models._jepa_utils import whiten_residuals

    torch.manual_seed(42)
    np.random.seed(42)
    enc = LaminarLiteEncoder(input_dim=6, latent_dim=8, filters=12, tcn_layers=2)
    model = LaminarJEPALiteModel(enc, latent_dim=8, predictor_hidden_dim=16, num_horizons=3)

    windows = np.random.randn(20, 48, 6).astype(np.float32)
    batch = torch.from_numpy(windows[:6])
    model.train()
    loss, _ = model.compute_objective(batch[:, :32], batch[:, 32:])
    loss.backward()
    model.update_target_encoder(decay=0.5)
    assert bool(model.target_encoder.has_centroid.item())
    assert torch.allclose(model.target_encoder.running_centroid, model.context_encoder.running_centroid)

    model.fit_resolvent_whitening(windows, context_len=32, batch_size=10)
    assert "_precision_sqrt_cache" not in model.state_dict()

    sqrt1 = model.get_precision_sqrt(torch.float32)
    sqrt2 = model.get_precision_sqrt(torch.float32)
    assert sqrt1 is sqrt2

    raw3, white3 = model.extract_raw_and_whitened_residuals(windows, context_len=32, batch_size=10)
    flat_c = torch.from_numpy(raw3.reshape(len(windows), -1)) - model.residual_mean
    ref_white = whiten_residuals(flat_c, model.precision_matrix)
    assert torch.allclose(torch.from_numpy(white3.reshape(len(windows), -1)), ref_white, atol=1e-5)

    # Exact Mahalanobis quadratic identity: ||e @ Omega^{1/2}||_2^2 == e^T Omega e
    quad_white = (torch.from_numpy(white3.reshape(len(windows), -1)) ** 2).sum(dim=-1)
    quad_exact = torch.einsum("bi,ij,bj->b", flat_c, model.precision_matrix, flat_c)
    assert torch.allclose(quad_white, quad_exact, atol=1e-4, rtol=1e-4)

    # Mutating precision_matrix via copy_ must invalidate cached square root immediately
    scaled_prec = 4.0 * torch.eye(24)
    model.precision_matrix.copy_(scaled_prec)
    sqrt_after = model.get_precision_sqrt(torch.float32)
    assert sqrt_after is not sqrt1
    assert torch.allclose(sqrt_after, 2.0 * torch.eye(24), atol=1e-6)


def test_depthwise_lp_block_prenorm_identity_and_perturbation_preservation() -> None:
    """Verify Pre-Norm DepthwiseLittlewoodPaleyBlock preserves skip identity, perturbation energy, and gradients."""
    from src.models.geometric_layers import LittlewoodPaleyDyadicBlock

    torch.manual_seed(42)
    pre_blk = DepthwiseLittlewoodPaleyBlock(channels=16, num_shells=4).eval()
    x = 3.5 * torch.randn(2, 16, 32) + 2.0
    delta = torch.zeros_like(x)
    delta[:, 0, -4:] = 6.0

    # 1. Exact Pre-Norm skip-path identity when gamma == 0 on non-unit-variance inputs
    orig_gamma = float(pre_blk.gamma.item())
    with torch.no_grad():
        pre_blk.gamma.zero_()
        assert torch.allclose(pre_blk(x), x, atol=1e-6)
        pre_blk.gamma.fill_(orig_gamma)

    # 2. Strictly higher perturbation ratio than weight-matched Post-Norm forward
    post_ref = LittlewoodPaleyDyadicBlock(channels=16, num_shells=4, dropout=0.0).eval()
    post_ref.shell_convs = pre_blk.shell_convs
    post_ref.scale_router = pre_blk.scale_router
    post_ref.out_proj = pre_blk.out_proj
    post_ref.norm = pre_blk.norm
    post_ref.gamma = pre_blk.gamma
    with torch.no_grad():
        d_norm = float(torch.linalg.norm(delta).item())
        ratio_pre = float(torch.linalg.norm(pre_blk(x + delta) - pre_blk(x)).item()) / d_norm
        ratio_post = float(torch.linalg.norm(post_ref(x + delta) - post_ref(x)).item()) / d_norm
    assert ratio_pre > ratio_post, f"Expected Pre-Norm ratio {ratio_pre:.4f} > Post-Norm ratio {ratio_post:.4f}"

    # 3. time_last=False equivalence and T < 4 passthrough
    with torch.no_grad():
        out_tl = pre_blk(x, time_last=True)
        out_tf = pre_blk(x.transpose(1, 2), time_last=False).transpose(1, 2)
        assert torch.allclose(out_tl, out_tf, atol=1e-6)
        x_short = torch.randn(2, 16, 3)
        assert torch.equal(pre_blk(x_short, time_last=True), x_short)
        assert torch.equal(pre_blk(x_short.transpose(1, 2), time_last=False), x_short.transpose(1, 2))

    # 4. Finite gradients through input, norm, shell_convs, scale_router, out_proj, and gamma
    pre_blk.train()
    x_req = x.clone().requires_grad_(True)
    loss = pre_blk(x_req).pow(2).mean()
    loss.backward()
    assert x_req.grad is not None and torch.all(torch.isfinite(x_req.grad))
    for name in ("norm", "shell_convs", "scale_router", "out_proj", "gamma"):
        sub = getattr(pre_blk, name)
        params = [sub] if isinstance(sub, torch.nn.Parameter) else list(sub.parameters())
        assert any(p.grad is not None and torch.all(torch.isfinite(p.grad)) and p.grad.abs().sum() > 0 for p in params), (
            f"Missing non-zero finite gradient on {name}"
        )
