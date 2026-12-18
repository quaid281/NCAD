"""Unit tests for retraining BTSP architectural ablations on Laminar-JEPA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.btsp_laminar_jepa import (
    BTSP_ARCH_VARIANTS,
    BTSPLaminarEncoder,
    BTSPLaminarJEPAModel,
    build_btsp_laminar_model,
)


def test_btsp_variants_shapes_gradients_and_ema() -> None:
    """All 4 variants run forward, compute_objective, backward, step, and EMA cleanly for K=9 and K=30."""
    torch.manual_seed(42)
    for k_ch in (9, 30):
        ctx = torch.randn(4, 64, k_ch)
        tgt = torch.randn(4, 32, k_ch)
        for variant in BTSP_ARCH_VARIANTS:
            model = build_btsp_laminar_model(k_ch, variant, device=torch.device("cpu"))
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            z_ctx, z_tgt, z_pred, z_sub_pred, z_sub_tgt = model(ctx, tgt)
            assert z_ctx.shape == (4, 32)
            assert z_tgt is not None and z_tgt.shape == (4, 32)
            assert z_pred.shape == (4, 32)
            assert z_sub_pred.shape == (4, 3, 32)
            assert z_sub_tgt is not None and z_sub_tgt.shape == (4, 3, 32)

            loss, metrics = model.compute_objective(ctx, tgt)
            assert torch.isfinite(loss) and "loss" in metrics
            opt.zero_grad()
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"{variant} K={k_ch}: missing grad on {name}"
                    assert torch.all(torch.isfinite(p.grad)), f"{variant} K={k_ch}: non-finite grad on {name}"
            opt.step()
            model.update_target_encoder(None)


def test_dendritic_gate_reduces_to_base_at_zero_weights() -> None:
    """Zeroing dendritic_gate.weight with bias=0.35 matches LJEPA_Base identically."""
    torch.manual_seed(11)
    base = build_btsp_laminar_model(9, "LJEPA_Base")
    dend = build_btsp_laminar_model(9, "BTSP_Dendritic")

    base_sd = base.state_dict()
    dend.load_state_dict(base_sd, strict=False)
    assert isinstance(dend.context_encoder, BTSPLaminarEncoder)
    assert dend.context_encoder.dendritic_gate is not None
    with torch.no_grad():
        dend.context_encoder.dendritic_gate.weight.zero_()
        dend.context_encoder.dendritic_gate.bias.fill_(0.35)
        if isinstance(dend.target_encoder, BTSPLaminarEncoder) and dend.target_encoder.dendritic_gate is not None:
            dend.target_encoder.dendritic_gate.weight.zero_()
            dend.target_encoder.dendritic_gate.bias.fill_(0.35)

    base.eval()
    dend.eval()
    ctx = torch.randn(3, 64, 9)
    tgt = torch.randn(3, 32, 9)
    with torch.no_grad():
        b_out = base(ctx, tgt)
        d_out = dend(ctx, tgt)
    for t_b, t_d in zip(b_out, d_out):
        assert t_b is not None and t_d is not None
        assert torch.allclose(t_b, t_d, atol=1e-5)


def test_asymmetric_et_kernel_causal_normalized_and_ordered() -> None:
    """Verify causal ET weights sum to 1, grow toward recent steps, and satisfy causality."""
    torch.manual_seed(21)
    model = build_btsp_laminar_model(9, "BTSP_AsymET")
    assert isinstance(model, BTSPLaminarJEPAModel)
    assert isinstance(model.context_encoder, BTSPLaminarEncoder)

    w = model.context_encoder.compute_et_weights(256, torch.device("cpu"), torch.float32)
    assert w.shape == (3, 256)
    assert torch.allclose(w.sum(dim=-1), torch.ones(3), atol=1e-6)
    assert torch.all(w[:, 1:] >= w[:, :-1])

    assert model.context_encoder.et_log_tau is not None
    taus = 2.0 + F.softplus(model.context_encoder.et_log_tau)
    assert torch.allclose(taus, torch.tensor([8.0, 32.0, 128.0]), atol=1e-4)

    model.eval()
    ctx = torch.randn(2, 128, 9)
    tgt1 = torch.randn(2, 64, 9)
    tgt2 = tgt1 + 5.0
    with torch.no_grad():
        z_ctx1, _, _, z_sub_pred1, _ = model(ctx, tgt1)
        z_ctx2, _, _, z_sub_pred2, _ = model(ctx, tgt2)
    assert torch.allclose(z_ctx1, z_ctx2, atol=1e-6)
    assert torch.allclose(z_sub_pred1, z_sub_pred2, atol=1e-6)


def test_parsimony_param_overhead_and_no_redundant_norms() -> None:
    """Verify <3% parameter overhead, finite whitening residuals, and zero stacked LayerNorms."""
    torch.manual_seed(31)
    base = build_btsp_laminar_model(25, "LJEPA_Base")
    comb = build_btsp_laminar_model(25, "BTSP_Arch_Combined")
    n_base = sum(p.numel() for p in base.parameters())
    n_comb = sum(p.numel() for p in comb.parameters())
    overhead = (n_comb - n_base) / float(n_base)
    assert overhead < 0.03, f"Overhead {overhead:.4f} exceeds 3% budget"

    for mod in comb.modules():
        if isinstance(mod, nn.Sequential):
            children = list(mod.children())
            for a, b in zip(children[:-1], children[1:]):
                assert not (isinstance(a, nn.LayerNorm) and isinstance(b, nn.LayerNorm))

    win = torch.randn(16, 128, 25).numpy()
    comb.fit_resolvent_whitening(win, context_len=64, batch_size=8)
    raw, white = comb.extract_raw_and_whitened_residuals(win, context_len=64, batch_size=8)
    assert raw.shape == (16, 3, 32) and white.shape == (16, 3, 32)
    assert torch.isfinite(torch.from_numpy(raw)).all()
    assert torch.isfinite(torch.from_numpy(white)).all()
