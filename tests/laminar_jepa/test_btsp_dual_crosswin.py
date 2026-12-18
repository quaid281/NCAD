"""Unit tests for DualCrossWindowBTSPJEPAModel and unnormalized level pathway."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.btsp_dual_crosswin import (
    build_dual_crosswin_btsp_model,
    compute_level_lags_and_eligibility,
    compute_stationarity_gate,
    extract_linear_crosswin_level_residuals,
    train_dual_crosswin_jepa,
)
from src.models.laminar_jepa import LaminarJEPAModel


def _prime_running_centroid(model: LaminarJEPAModel, seed_windows: torch.Tensor) -> None:
    model.train()
    with torch.no_grad():
        _ = model.context_encoder(seed_windows)
        model.update_target_encoder(0.0)
    model.eval()


def test_causality_and_warmup_masking() -> None:
    """Future mutations leave earlier level residuals identical, and `< lag` entries are 0.0."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    c_len, tr_step = 32, 4
    lags = (16, 32, 64)
    level_lags = (32, 64)

    model = build_dual_crosswin_btsp_model(
        input_dim=3, lags=lags, level_lags=level_lags, latent_dim=8, filters=16, tcn_layers=2, predictor_hidden_dim=16
    )
    tr_w = rng.normal(size=(40, 48, 3)).astype(np.float32)
    sel_w = rng.normal(size=(80, 48, 3)).astype(np.float32)
    q_w = rng.normal(size=(80, 48, 3)).astype(np.float32)
    te_w = rng.normal(size=(110, 48, 3)).astype(np.float32)
    _prime_running_centroid(model, torch.from_numpy(tr_w[:8, :c_len]))

    te_mut = te_w.copy()
    te_mut[80:] += 20.0

    res_ref, _, _ = model.extract_dual_level_residuals(
        tr_w, sel_w, q_w, {"q": (q_w, 1), "te": (te_w, 1)}, context_len=c_len, batch_size=32, tr_step=tr_step
    )
    res_mut, _, _ = model.extract_dual_level_residuals(
        tr_w, sel_w, q_w, {"q": (q_w, 1), "te": (te_mut, 1)}, context_len=c_len, batch_size=32, tr_step=tr_step
    )

    raw_ref, wht_ref = res_ref["te"]
    raw_mut, wht_mut = res_mut["te"]
    assert np.allclose(raw_ref[:80], raw_mut[:80], atol=1e-6, rtol=1e-6)
    assert np.allclose(wht_ref[:80], wht_mut[:80], atol=1e-6, rtol=1e-6)
    assert np.max(np.abs(raw_ref[80:] - raw_mut[80:])) > 1e-1

    # Warmup indices strictly zeroed per lag
    assert np.all(raw_ref[:32, 0, :] == 0.0)
    assert np.all(wht_ref[:32, 0, :] == 0.0)
    assert np.all(raw_ref[:64, 1, :] == 0.0)
    assert np.all(wht_ref[:64, 1, :] == 0.0)


def test_stationarity_gate_blocks_runaway_drift_channel() -> None:
    """Runaway drifting channel gets ~0 weight and cannot corrupt stationary test residuals."""
    rng = np.random.default_rng(7)
    tr_w = rng.normal(size=(160, 48, 3)).astype(np.float32)
    sel_w = rng.normal(size=(160, 48, 3)).astype(np.float32)
    q_w = rng.normal(size=(160, 48, 3)).astype(np.float32)
    # Channel 2 drifts in X_sel and X_q to +3.2 while channels 0,1 stay stationary around 0
    sel_w[:, :, 2] += 3.2
    q_w[:, :, 2] += 3.2

    g = compute_stationarity_gate(tr_w[:, 32:].mean(axis=1), sel_w[:, 32:].mean(axis=1), q_w[:, 32:].mean(axis=1))
    assert g[0] > 0.9 and g[1] > 0.9
    assert g[2] < 1e-6

    te_w = rng.normal(size=(160, 48, 3)).astype(np.float32)
    te_poison = te_w.copy()
    te_poison[:, :, 2] -= 1000.0  # Extreme non-stationary drift in test on channel 2

    res_clean, _, _ = extract_linear_crosswin_level_residuals(
        tr_w, sel_w, q_w, {"q": (q_w, 1), "te": (te_w, 1)}, level_lags=(32, 64), context_len=32, tr_step=16
    )
    res_poison, _, _ = extract_linear_crosswin_level_residuals(
        tr_w, sel_w, q_w, {"q": (q_w, 1), "te": (te_poison, 1)}, level_lags=(32, 64), context_len=32, tr_step=16
    )
    assert np.allclose(res_clean["te"][0][:, :, :2], res_poison["te"][0][:, :, :2], atol=1e-4, rtol=1e-4)
    assert np.max(np.abs(res_poison["te"][1][:, :, 2])) < 1e-3


def test_short_stream_level_eligibility_safety() -> None:
    """Short streams (`min_blk_len < 768`) cleanly disable the cross-window level pathway."""
    assert compute_level_lags_and_eligibility(3207, 2048, context_len=256, tr_step=16) == (512, 1024)
    assert compute_level_lags_and_eligibility(300, 900, context_len=256, tr_step=16) == (256, 512)
    assert compute_level_lags_and_eligibility(200, 400, context_len=256, tr_step=16) is None


def test_dual_gradient_flow_and_no_redundant_norms() -> None:
    """Dual model trains cleanly with finite gradients on all heads and zero stacked LayerNorms."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cw = build_dual_crosswin_btsp_model(
        input_dim=4, lags=(16, 32, 64), level_lags=(32, 64), latent_dim=8, filters=16, tcn_layers=2, predictor_hidden_dim=16
    )
    for mod in cw.modules():
        if isinstance(mod, nn.Sequential):
            types = [type(c) for c in mod]
            assert not any(a is nn.LayerNorm and b is nn.LayerNorm for a, b in zip(types, types[1:]))

    tr_w = rng.normal(size=(32, 48, 4)).astype(np.float32)
    sel_w = rng.normal(size=(48, 48, 4)).astype(np.float32)
    train_dual_crosswin_jepa(
        cw, tr_w, sel_w, np.arange(0, len(sel_w), 4), torch.device("cpu"), epochs=2, patience=0, tr_step=16, sel_step=1, context_len=32
    )
    assert cw.level_heads is not None
    x = torch.from_numpy(tr_w[:8, :32])
    t = torch.from_numpy(tr_w[:8, 32:])
    mu = t.mean(dim=1)
    cw.zero_grad()
    loss, m = cw.compute_dual_objective(
        x, t, x, x, x, mu_now=mu, mu_l1=mu, mu_2l1=mu, mu_l2=mu, mu_2l2=mu,
        valid_l1=torch.ones(8), valid_l2=torch.ones(8),
    )
    assert np.isfinite(m["loss"])
    loss.backward()
    for head in cw.level_heads:
        assert head.weight.grad is not None and torch.all(torch.isfinite(head.weight.grad))
        assert head.weight.grad.abs().sum() > 0
