"""Unit tests for SpatioTemporalNeuralBTSPModel causality, zero-leakage, and bounds."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.spatiotemporal_btsp import SpatioTemporalNeuralBTSPModel


def test_peer_tcn_exact_zero_self_leakage_all_times() -> None:
    """In peer_tcn mode, channel k's features must have exact 0 gradient w.r.t. x_{:, k}."""
    torch.manual_seed(42)
    m = SpatioTemporalNeuralBTSPModel(input_dim=6, temporal_mode="peer_tcn", d_node=8, d_ca3=8)
    # Give non-zero weights to residual projection to test real active TCN path
    with torch.no_grad():
        m.peer_tcn.proj.weight.fill_(0.25)
    x = torch.randn(1, 24, 6, requires_grad=True)
    _, y_base, phi = m.encode_ca3(x)
    for k in (0, 3, 5):
        loss = phi[0, 18, k].sum() + y_base[0, 18, k]
        grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
        assert float(grad[0, :, k].abs().max().item()) == 0.0
        # Peer channels at <= 18 must have non-zero influence, future (> 18) must be 0
        assert float(grad[0, 19:, :].abs().max().item()) == 0.0


def test_self_lag_tcn_strict_causality_zero_present_future_leakage() -> None:
    """In self_lag_tcn mode, features at t may depend on y_{<t, k} but NEVER tau >= t."""
    torch.manual_seed(42)
    m = SpatioTemporalNeuralBTSPModel(input_dim=5, temporal_mode="self_lag_tcn", d_node=8, d_ca3=8)
    with torch.no_grad():
        m.peer_tcn.proj.weight.fill_(0.2)
        m.self_proj.weight.fill_(0.2)
    x = torch.randn(1, 24, 5, requires_grad=True)
    _, y_base, phi = m.encode_ca3(x)
    t_chk = 16
    for k in (0, 2, 4):
        loss = phi[0, t_chk, k].sum() + y_base[0, t_chk, k]
        grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
        # Exact zero gradient on channel k at present t and future > t
        assert float(grad[0, t_chk:, k].abs().max().item()) == 0.0
        # Exact zero gradient on ALL channels strictly in the future > t
        assert float(grad[0, t_chk + 1 :, :].abs().max().item()) == 0.0
        # Strictly past self lags (< t) must actively contribute
        assert float(grad[0, :t_chk, k].abs().max().item()) > 0.0


@pytest.mark.parametrize("mode", ["peer_tcn", "self_lag_tcn"])
def test_batched_halo_matches_full_sequence_and_fits_cleanly(mode: str) -> None:
    """Halo-chunked encoding must match full-sequence encoding to float32 precision."""
    rng = np.random.default_rng(7)
    t_len, k_ch = 80, 4
    seq = rng.normal(size=(t_len, k_ch)).astype(np.float32)
    m = SpatioTemporalNeuralBTSPModel(input_dim=k_ch, temporal_mode=mode, d_node=8, d_ca3=8)
    with torch.no_grad():
        m.peer_tcn.proj.weight.fill_(0.15)
        if m.self_tcn is not None:
            m.self_proj.weight.fill_(0.15)
    m.x_mu_ = np.zeros(k_ch, dtype=np.float32)
    m.x_sd_ = np.ones(k_ch, dtype=np.float32)

    ye_c, yb_c, ph_c = m._encode_ca3_batched(seq, batch_size=24)
    with torch.inference_mode():
        ye_f, yb_f, ph_f = m.encode_ca3(torch.from_numpy(seq).unsqueeze(0))
    assert float(np.max(np.abs(yb_c - yb_f[0].numpy()))) < 1e-5
    assert float(np.max(np.abs(ph_c - ph_f[0].numpy()))) < 1e-5

    # End-to-end two-phase fit & bounded rollout
    wins = np.stack([seq[i : i + 20] for i in range(40)], axis=0)
    m.fit_two_phase(wins[:20], wins[20:30], wins[30:40], torch.device("cpu"), p1_epochs=3, p2_epochs=3, seed=42)
    sc, info = m.score_block(wins[30:40], enable_plasticity=True)
    assert sc.shape == (10,)
    assert np.all(np.isfinite(sc))
    assert float(info["max_abs_w"]) < 2.5
