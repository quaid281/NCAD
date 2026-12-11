"""Fast unit & causality tests for the Multi-Horizon Context Encoder Ablation."""

from __future__ import annotations

import numpy as np
import torch

from scripts.tnnls_revision.mh_context_ablation.models import (
    ALL_ARMS,
    MultiHorizonContextLiteModel,
    build_mh_ctx_arm,
    inspect_context_telemetry,
)
from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def test_single_scale_matches_base_bit_for_bit() -> None:
    """With identical weights and context_scales=(256, 256, 256), single-pass matches Base_SingleCtx."""
    torch.manual_seed(42)
    base = LaminarJEPALiteModel(LaminarLiteEncoder(input_dim=8, latent_dim=32), latent_dim=32, num_horizons=3)
    torch.manual_seed(99)
    mh = MultiHorizonContextLiteModel(
        LaminarLiteEncoder(input_dim=8, latent_dim=32),
        mode="single_pass_match",
        context_scales=(256, 256, 256),
        latent_dim=32,
        num_horizons=3,
    )
    mh.load_state_dict(base.state_dict(), strict=False)

    ctx = torch.randn(4, 256, 8)
    tgt = torch.randn(4, 64, 8)

    base.train()
    mh.train()
    _, _, _, p_base_tr, _ = base.forward(ctx, tgt)
    _, _, _, p_mh_tr, _ = mh.forward(ctx, tgt)
    assert torch.max(torch.abs(p_base_tr - p_mh_tr)).item() < 1e-5
    assert torch.max(torch.abs(base.context_encoder.running_centroid - mh.context_encoder.running_centroid)).item() < 1e-6

    base.eval()
    mh.eval()
    _, _, _, p_base_ev, _ = base.forward(ctx, tgt)
    _, _, _, p_mh_ev, _ = mh.forward(ctx, tgt)
    assert torch.max(torch.abs(p_base_ev - p_mh_ev)).item() < 1e-5


def test_all_arms_shapes_causality_and_gradients() -> None:
    """Verify zero target leakage, multi-pass suffix isolation, EMA update, and non-zero grads."""
    torch.manual_seed(42)
    dev = torch.device("cpu")
    for k_ch in (1, 30):
        ctx = torch.randn(4, 256, k_ch)
        tgt1 = torch.randn(4, 64, k_ch)
        tgt2 = tgt1 + 5.0
        for arm in ALL_ARMS:
            model = build_mh_ctx_arm(arm, input_dim=k_ch, device=dev)
            model.train()
            loss, _ = model.compute_objective(ctx, tgt1)
            assert torch.isfinite(loss)
            loss.backward()

            assert model.context_encoder.input_projection.weight.grad is not None
            assert torch.isfinite(model.context_encoder.input_projection.weight.grad).all()
            assert model.predictor.fc1.weight.grad is not None
            if getattr(model, "scale_gates", None) is not None:
                assert model.scale_gates.grad is not None
                assert float(model.scale_gates.grad.abs().sum().item()) > 0.0
            if getattr(model, "horizon_queries", None) is not None:
                assert model.horizon_queries.grad is not None
                assert float(model.horizon_queries.grad.abs().sum().item()) > 0.0

            model.update_target_encoder()
            model.eval()
            with torch.no_grad():
                _, _, _, p1, _ = model.forward(ctx, tgt1)
                _, _, _, p2, _ = model.forward(ctx, tgt2)
            assert p1.shape == (4, 3, 32)
            assert float(torch.max(torch.abs(p1 - p2)).item()) == 0.0

            if arm == "MHCtx_MultiPass_Match":
                ctx_pert = ctx.clone()
                ctx_pert[:, :-64, :] += 10.0
                with torch.no_grad():
                    _, _, _, p_pert, _ = model.forward(ctx_pert, tgt1)
                assert float(torch.max(torch.abs(p1[:, 0, :] - p_pert[:, 0, :])).item()) == 0.0


def test_end_to_end_whitening_and_panel() -> None:
    """Check resolvent whitening, residual extraction, telemetry, and 128-dial panel scoring."""
    torch.manual_seed(7)
    dev = torch.device("cpu")
    win = np.random.randn(24, 320, 6).astype(np.float32)
    for arm in ("MHCtx_DualAnchor_Gate", "MHCtx_HorizonAttn"):
        model = build_mh_ctx_arm(arm, input_dim=6, device=dev)
        model.fit_resolvent_whitening(win, context_len=256, batch_size=8)
        raw, white = model.extract_raw_and_whitened_residuals(win, context_len=256, batch_size=8)
        assert raw.shape == (24, 3, 32)
        assert white.shape == (24, 3, 32)
        assert np.all(np.isfinite(raw)) and np.all(np.isfinite(white))

        tel = inspect_context_telemetry(model, win, context_len=256, batch_size=8)
        assert len(tel) >= 2 and all(np.isfinite(v) for v in tel.values())

        panel = RelationalTransitionDialPanel().fit(white[:12], white[12:])
        scores = panel.score_windows(white[12:])
        assert scores.shape == (12,) and np.all(np.isfinite(scores))
