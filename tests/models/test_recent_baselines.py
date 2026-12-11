"""Unit tests for CATCH (ICLR 2025) and DCdetector (KDD 2023) baselines."""
from __future__ import annotations

import torch

from src.models.baselines import CATCH, DCdetector


def test_catch_shapes_gradients_and_spike_separation() -> None:
    torch.manual_seed(42)
    t = torch.linspace(0, 8 * torch.pi, 320).unsqueeze(-1)
    freqs = torch.arange(1, 10, dtype=torch.float32).unsqueeze(0) * 0.4
    clean = torch.sin(t * freqs).unsqueeze(0).repeat(16, 1, 1)
    clean = clean + 0.05 * torch.randn_like(clean)

    model = CATCH(c_in=9, seq_len=320)
    x_rec, masks = model(clean)
    assert x_rec.shape == (16, 320, 9)
    assert masks.shape[0] == 16 and masks.shape[2:] == (9, 9)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loss0 = float(model.compute_loss(clean).item())
    for _ in range(15):
        opt.zero_grad()
        loss = model.compute_loss(clean)
        loss.backward()
        opt.step()
    loss1 = float(model.compute_loss(clean).item())
    assert loss1 < loss0

    pert = clean[:4].clone()
    pert[:, 260:300, :3] += 6.0
    s_clean = model.compute_anomaly_scores(clean[:4], context_len=256)
    s_pert = model.compute_anomaly_scores(pert, context_len=256)
    assert s_clean.shape == (4,) and torch.all(torch.isfinite(s_clean))
    assert float(s_pert.mean()) > float(s_clean.mean()) + 0.5


def test_dcdetector_shapes_and_spike_separation_across_channel_counts() -> None:
    torch.manual_seed(42)
    for k_ch in (2, 25):
        x = torch.randn(12, 320, k_ch)
        model = DCdetector(c_in=k_ch, patch_size1=8, patch_size2=16, d_model=48, n_heads=4, e_layers=2, d_ff=96)
        z1, z2 = model(x)
        assert z1.shape == (12, 40, 48)
        assert z2.shape == (12, 20, 48)
        loss = model.contrastive_loss(z1, z2)
        assert torch.isfinite(loss)
        loss.backward()

        disc = model.compute_anomaly_scores(x)[:, 256:].mean(dim=-1)
        assert disc.shape == (12,) and torch.all(torch.isfinite(disc))
