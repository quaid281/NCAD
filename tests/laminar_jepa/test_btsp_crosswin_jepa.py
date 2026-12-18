"""Mathematical and causality unit tests for Cross-Window BTSP JEPA."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.btsp_crosswin_jepa import (
    build_crosswin_btsp_model,
    compute_adaptive_crosswin_lags,
    compute_behavioral_traces,
    extract_frozen_crosswin_residuals,
    train_crosswin_jepa,
)
from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel


def _prime_running_centroid(model: LaminarJEPAModel, seed_windows: torch.Tensor) -> None:
    """Populate `running_centroid` on context/target encoders as occurs during batch 1 of training."""
    model.train()
    with torch.no_grad():
        _ = model.context_encoder(seed_windows)
        model.update_target_encoder(0.0)
    model.eval()


def test_strict_causality_and_block_isolation() -> None:
    """Mutating future windows must leave all earlier causal cross-window residuals untouched."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = build_crosswin_btsp_model(
        input_dim=3, lags=(16, 32, 64), latent_dim=8, filters=16, tcn_layers=2, predictor_hidden_dim=16
    )
    wins = rng.normal(size=(120, 48, 3)).astype(np.float32)
    _prime_running_centroid(model, torch.from_numpy(wins[:16, :32]))

    wins_mut = wins.copy()
    wins_mut[80:] += 15.0  # Massive future perturbation after t0 = 79

    raw_ref, white_ref = model.extract_raw_and_whitened_residuals(wins, context_len=32, batch_size=32, window_step=1)
    raw_mut, white_mut = model.extract_raw_and_whitened_residuals(wins_mut, context_len=32, batch_size=32, window_step=1)

    assert np.allclose(raw_ref[:80], raw_mut[:80], atol=1e-6, rtol=1e-6)
    assert np.allclose(white_ref[:80], white_mut[:80], atol=1e-6, rtol=1e-6)
    assert np.max(np.abs(raw_ref[80:] - raw_mut[80:])) > 1e-2


def test_train_vs_inference_trace_equivalence() -> None:
    """Training batch trace indexing at stride 16 matches sequential `compute_behavioral_traces`."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    lags = (32, 64, 128)
    tr_step = 16
    model = build_crosswin_btsp_model(
        input_dim=3, lags=lags, latent_dim=8, filters=16, tcn_layers=2, predictor_hidden_dim=16
    )
    tr_w = rng.normal(size=(24, 48, 3)).astype(np.float32)
    ctx_t = torch.from_numpy(tr_w[:, :32])
    _prime_running_centroid(model, ctx_t[:8])

    with torch.no_grad():
        z_seq = model.context_encoder(ctx_t)
        e_med_seq, e_slow_seq = compute_behavioral_traces(z_seq, lags, window_step=tr_step)

        idx = torch.arange(len(tr_w))
        s0, s1, s2 = (lag // tr_step for lag in lags)
        z_l0 = model.context_encoder(ctx_t[torch.clamp(idx - s0, min=0)])
        z_l1 = model.context_encoder(ctx_t[torch.clamp(idx - s1, min=0)])
        z_l2 = model.context_encoder(ctx_t[torch.clamp(idx - s2, min=0)])
        w0 = 1.0 / (1.0 + np.exp(-1.0))
        w1 = 1.0 - w0
        e_med_bat = torch.nn.functional.layer_norm(w0 * z_l0 + w1 * z_l1, (8,))
        e_slow_bat = torch.nn.functional.layer_norm(w0 * z_l1 + w1 * z_l2, (8,))

    assert torch.allclose(e_med_seq, e_med_bat, atol=1e-6)
    assert torch.allclose(e_slow_seq, e_slow_bat, atol=1e-6)


def test_adaptive_lag_safety() -> None:
    """Fit-only adaptive lags yield (256, 512, 1024) on GHL and stay < 200 on short dev19 streams."""
    assert compute_adaptive_crosswin_lags(3207) == (256, 512, 1024)
    short_lags = compute_adaptive_crosswin_lags(37)
    assert all(lag % 16 == 0 for lag in short_lags)
    assert short_lags[0] < short_lags[1] < short_lags[2] < 200


def test_parameter_parsimony_gradient_flow_and_no_redundant_norms() -> None:
    """CrossWindow adds only 2 horizon rows, yields finite grads everywhere, and has no stacked norms."""
    torch.manual_seed(42)
    base = LaminarJEPAModel(
        LaminarEncoder(input_dim=4, latent_dim=32, filters=48, tcn_layers=4, proj_dim=64),
        latent_dim=32,
        predictor_hidden_dim=64,
    )
    cw = build_crosswin_btsp_model(
        input_dim=4, lags=(16, 32, 64), latent_dim=32, filters=48, tcn_layers=4, predictor_hidden_dim=64
    )

    n_base = sum(p.numel() for p in base.parameters() if p.requires_grad)
    n_cw = sum(p.numel() for p in cw.parameters() if p.requires_grad)
    assert n_cw - n_base == 2 * 32
    assert (n_cw - n_base) / n_base < 0.01

    for mod in cw.modules():
        if isinstance(mod, nn.Sequential):
            types = [type(c) for c in mod]
            assert not any(a is nn.LayerNorm and b is nn.LayerNorm for a, b in zip(types, types[1:]))

    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.normal(size=(8, 32, 4)).astype(np.float32))
    t = torch.from_numpy(rng.normal(size=(8, 16, 4)).astype(np.float32))
    loss, metrics = cw.compute_crosswin_objective(x, t, x.roll(1, 0), x.roll(2, 0), x.roll(3, 0))
    assert np.isfinite(metrics["loss"])
    loss.backward()

    assert cw.horizon_embeddings.grad is not None
    assert torch.all(cw.horizon_embeddings.grad.abs().sum(dim=1) > 0)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cw.context_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cw.predictor.parameters())


def test_slow_ramp_sensitivity_crosswin_vs_short_horizons() -> None:
    """On a slow ceiling-overshoot ramp at fixed local slope, cross-window horizons spike cleanly."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    c_len, s_len, w_len = 64, 16, 80

    def make_ghl_like_cycle(n_pts: int, add_overshoot: bool = False) -> np.ndarray:
        t = np.arange(n_pts, dtype=np.float32)
        # Triangle wave of period 240: slope +/- (1/60) per step between -1 and +1
        phase = t % 240.0
        tri = np.where(phase < 120.0, -1.0 + phase / 60.0, 1.0 - (phase - 120.0) / 60.0)
        x1 = np.cos(2.0 * np.pi * t / 240.0)
        x2 = 0.05 * rng.normal(size=n_pts).astype(np.float32)
        x = np.stack([tri, x1, x2], axis=1).astype(np.float32)
        if add_overshoot:
            # Instead of turning around at peak t=600, channel 0 keeps climbing at the SAME slope +1/60
            overshoot_start = 600
            dt = np.arange(n_pts - overshoot_start, dtype=np.float32)
            x[overshoot_start:, 0] = 1.0 + dt / 60.0
        return x

    tr_s = make_ghl_like_cycle(1600)
    sel_s = make_ghl_like_cycle(600)
    te_s = make_ghl_like_cycle(1200, add_overshoot=True)

    tr_w = np.lib.stride_tricks.sliding_window_view(tr_s, w_len, axis=0).transpose(0, 2, 1)[::16].copy()
    sel_w = np.lib.stride_tricks.sliding_window_view(sel_s, w_len, axis=0).transpose(0, 2, 1).copy()
    te_w = np.lib.stride_tricks.sliding_window_view(te_s, w_len, axis=0).transpose(0, 2, 1).copy()

    lags = (32, 64, 128)
    cw = build_crosswin_btsp_model(
        input_dim=3, lags=lags, latent_dim=8, filters=16, tcn_layers=2, predictor_hidden_dim=16
    )
    sel_idx = np.arange(0, len(sel_w), 4)
    train_crosswin_jepa(
        cw, tr_w, sel_w, sel_idx, torch.device("cpu"), epochs=8, patience=0, tr_step=16, sel_step=1, context_len=c_len
    )
    cw.fit_resolvent_whitening(tr_w, context_len=c_len, batch_size=64, window_step=16)

    raw_te, white_te = cw.extract_raw_and_whitened_residuals(te_w, context_len=c_len, batch_size=64, window_step=1)
    assert raw_te.shape == (len(te_w), 5, 8)
    assert white_te.shape == (len(te_w), 5, 8)
    assert np.all(np.isfinite(raw_te)) and np.all(np.isfinite(white_te))

    nom_tail = slice(160, 500)
    ramp_tail = slice(800, len(te_w))
    mag = np.linalg.norm(white_te, axis=-1)  # (N_te, 5)
    snr_cw = float(mag[ramp_tail, 3:].mean() / (mag[nom_tail, 3:].mean() + 1e-6))
    assert snr_cw > 2.0, f"Expected strong cross-window overshoot SNR > 2.0, got {snr_cw:.3f}"

    base = LaminarJEPAModel(
        LaminarEncoder(input_dim=3, latent_dim=8, filters=16, tcn_layers=2, proj_dim=16),
        latent_dim=8,
        predictor_hidden_dim=16,
    )
    frozen = extract_frozen_crosswin_residuals(
        base, tr_w, {"sel": (sel_w, 1), "te": (te_w, 1)}, lags=lags, context_len=c_len, batch_size=64
    )
    assert frozen["te"][0].shape == (len(te_w), 5, 8)
    assert np.all(np.isfinite(frozen["te"][1]))
