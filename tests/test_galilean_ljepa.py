"""CPU unit tests for GalileanLaminarJEPAModel and galilean_prefix_center."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.galilean_ljepa import GalileanLaminarJEPAModel, build_galilean_ljepa, galilean_prefix_center
from src.models.jepa.alien_jepas import _whitening_defect_loss
from src.models.laminar_jepa import LaminarJEPAModel

CPU = torch.device("cpu")
SRC_FILE = Path(__file__).resolve().parents[1] / "src" / "models" / "galilean_ljepa.py"


def _make_batch(bsz: int, ctx_len: int, tgt_len: int, k_ch: int, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    scales = torch.linspace(0.5, 2.5, k_ch)
    return torch.randn(bsz, ctx_len, k_ch, generator=g) * scales, torch.randn(bsz, tgt_len, k_ch, generator=g) * scales


def _rel_max_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a))))


def test_galilean_prefix_center_exact_float64_invariance_and_validation() -> None:
    ctx32, tgt32 = _make_batch(bsz=4, ctx_len=64, tgt_len=64, k_ch=6, seed=42)
    ch_std = ctx32.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
    off64 = (15.0 * ch_std).to(torch.float64).view(1, 1, -1)

    ctx64, tgt64 = ctx32.to(torch.float64), tgt32.to(torch.float64)
    c0, t0 = galilean_prefix_center(ctx64, tgt64)
    c1, t1 = galilean_prefix_center(ctx64 + off64, tgt64 + off64)
    assert t0 is not None and t1 is not None
    assert c0.dtype == torch.float64 and t0.dtype == torch.float64
    assert float((c0 - c1).abs().max()) == 0.0
    assert float((t0 - t1).abs().max()) == 0.0

    g = torch.Generator().manual_seed(7)
    x64 = torch.randn(3, 64, 5, generator=g, dtype=torch.float64)
    y64 = torch.randn(3, 32, 5, generator=g, dtype=torch.float64)
    s64 = (15.0 * x64.std(dim=(0, 1), unbiased=False)).view(1, 1, -1)
    xc0, yc0 = galilean_prefix_center(x64, y64)
    xc1, yc1 = galilean_prefix_center(x64 + s64, y64 + s64)
    assert yc0 is not None and yc1 is not None
    assert float((xc0 - xc1).abs().max()) <= 1e-12 and float((yc0 - yc1).abs().max()) <= 1e-12

    with pytest.raises(ValueError, match="ctx_win"):
        galilean_prefix_center(torch.zeros(4, 16))
    with pytest.raises(ValueError, match="Mismatched"):
        galilean_prefix_center(torch.zeros(4, 16, 3), torch.zeros(4, 16, 4))


@pytest.mark.parametrize("target_mode", ["prefix", "trailing"])
def test_end_to_end_shift_invariance_15sigma_cpu_float32(target_mode: str) -> None:
    torch.manual_seed(42)
    ctx, tgt = _make_batch(bsz=6, ctx_len=64, tgt_len=64, k_ch=9, seed=11)
    ch_std = ctx.std(dim=(0, 1), unbiased=False).clamp_min(1e-3)
    off = (15.0 * ch_std).view(1, 1, -1)

    model = build_galilean_ljepa(9, CPU, target_mode=target_mode)
    model.eval()
    win_clean = torch.cat([ctx, tgt], dim=1)
    win_shift = (win_clean.to(torch.float64) + off.to(torch.float64)).to(torch.float32)

    with torch.inference_mode():
        out_clean = model(win_clean[:, :64], win_clean[:, 64:])
        out_shift = model(win_shift[:, :64], win_shift[:, 64:])
    for a, b in zip(out_clean, out_shift):
        assert a is not None and b is not None
        assert float((a - b).abs().max()) <= 1e-5

    model.fit_resolvent_whitening(win_clean.numpy(), context_len=64, batch_size=6)
    raw_c, white_c = model.extract_raw_and_whitened_residuals(win_clean.numpy(), context_len=64, batch_size=6)
    raw_s, white_s = model.extract_raw_and_whitened_residuals(win_shift.numpy(), context_len=64, batch_size=6)
    assert _rel_max_err(raw_c, raw_s) <= 1e-5 and float(np.max(np.abs(raw_c - raw_s))) <= 2e-5
    assert _rel_max_err(white_c, white_s) <= 1e-5 and float(np.max(np.abs(white_c - white_s))) <= 2e-5


@pytest.mark.parametrize("target_mode", ["prefix", "trailing"])
def test_zero_target_leakage_bitwise_identical(target_mode: str) -> None:
    torch.manual_seed(42)
    ctx, tgt = _make_batch(bsz=4, ctx_len=64, tgt_len=64, k_ch=5, seed=19)
    tgt_perturbed = tgt + 1000.0

    c_base, _ = galilean_prefix_center(ctx, tgt)
    c_pert, _ = galilean_prefix_center(ctx, tgt_perturbed)
    c_none, t_none = galilean_prefix_center(ctx, None)
    assert t_none is None and torch.equal(c_base, c_pert) and torch.equal(c_base, c_none)

    model = build_galilean_ljepa(5, CPU, target_mode=target_mode)
    model.eval()
    with torch.inference_mode():
        z_ctx_base, _, _, z_sub_pred_base, _ = model(ctx, tgt)
        z_ctx_pert, _, _, z_sub_pred_pert, _ = model(ctx, tgt_perturbed)
        z_ctx_none, z_tgt_none, _, z_sub_pred_none, z_sub_tgt_none = model(ctx, None)

    assert z_tgt_none is None and z_sub_tgt_none is None
    assert torch.equal(z_ctx_base, z_ctx_pert) and torch.equal(z_ctx_base, z_ctx_none)
    assert torch.equal(z_sub_pred_base, z_sub_pred_pert) and torch.equal(z_sub_pred_base, z_sub_pred_none)


def test_trailing_sees_final_4_step_spike_across_all_horizons_unlike_prefix() -> None:
    torch.manual_seed(42)
    ctx, tgt_clean = _make_batch(bsz=3, ctx_len=64, tgt_len=64, k_ch=4, seed=23)
    tgt_spike = tgt_clean.clone()
    tgt_spike[:, -4:, :] += 25.0

    model_prefix = build_galilean_ljepa(4, CPU, target_mode="prefix")
    model_trailing = build_galilean_ljepa(4, CPU, target_mode="trailing")
    model_trailing.load_state_dict(model_prefix.state_dict())
    model_prefix.eval()
    model_trailing.eval()

    with torch.inference_mode():
        _, _, _, _, z_pre_clean = model_prefix(ctx, tgt_clean)
        _, _, _, _, z_pre_spike = model_prefix(ctx, tgt_spike)
        _, _, _, _, z_trl_clean = model_trailing(ctx, tgt_clean)
        _, _, _, _, z_trl_spike = model_trailing(ctx, tgt_spike)
    assert z_pre_clean is not None and z_pre_spike is not None
    assert z_trl_clean is not None and z_trl_spike is not None

    for m in range(3):
        assert float((z_trl_spike[:, m] - z_trl_clean[:, m]).abs().max()) > 1e-2
    assert torch.equal(z_pre_spike[:, 0], z_pre_clean[:, 0])
    assert torch.equal(z_pre_spike[:, 1], z_pre_clean[:, 1])
    assert float((z_pre_spike[:, 2] - z_pre_clean[:, 2]).abs().max()) > 1e-2
    assert torch.equal(z_pre_spike[:, 2], z_trl_spike[:, 2])


def test_untrained_identity_returns_exact_z_ctx_across_horizons() -> None:
    torch.manual_seed(42)
    ctx, tgt = _make_batch(bsz=4, ctx_len=64, tgt_len=64, k_ch=4, seed=31)
    model_id = build_galilean_ljepa(4, CPU, target_mode="trailing", untrained_identity=True)
    model_mlp = build_galilean_ljepa(4, CPU, target_mode="trailing", untrained_identity=False)
    model_id.eval()
    model_mlp.eval()

    with torch.inference_mode():
        z_ctx, _, z_pred, z_sub_pred, _ = model_id(ctx, tgt)
        z_ctx_m, _, _, z_sub_pred_m, _ = model_mlp(ctx, tgt)

    assert z_sub_pred.shape == (4, 3, 32) and torch.equal(z_pred, z_ctx)
    for m in range(3):
        assert torch.equal(z_sub_pred[:, m, :], z_ctx)
    assert float((z_sub_pred_m[:, 0, :] - z_ctx_m).abs().max()) > 1e-3

    with pytest.raises(ValueError, match="target_mode"):
        build_galilean_ljepa(4, CPU, target_mode="bogus")


@pytest.mark.parametrize("k_ch", [1, 2, 9, 55])
def test_finite_gradients_inference_mode_and_dormant_channels(k_ch: int) -> None:
    torch.manual_seed(42 + k_ch)
    ctx, tgt = _make_batch(bsz=4, ctx_len=64, tgt_len=64, k_ch=k_ch, seed=100 + k_ch)
    if k_ch == 1:
        ctx.fill_(7.5)
        tgt.fill_(7.5)
    else:
        ctx[:, :, 0] = tgt[:, :, 0] = 0.0
        ctx[:, :, -1] = tgt[:, :, -1] = 42.0

    model = build_galilean_ljepa(k_ch, CPU, target_mode="trailing")
    model.train()
    loss, metrics = model.compute_objective(ctx, tgt)
    assert torch.isfinite(loss) and set(metrics.keys()) == {"loss"}
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    model.eval()
    win_np = torch.cat([ctx, tgt], dim=1).numpy()
    model.fit_resolvent_whitening(win_np, context_len=64, batch_size=4)
    with torch.inference_mode():
        raw, white = model.extract_raw_and_whitened_residuals(win_np, context_len=64, batch_size=4)
        disc = model.compute_predictive_discrepancy(ctx, tgt)
    assert raw.shape == (4, 3, 32) and white.shape == (4, 3, 32)
    assert np.all(np.isfinite(raw)) and np.all(np.isfinite(white))
    assert disc.shape == (4,) and torch.isfinite(disc).all()


def test_compute_objective_strictly_two_terms_and_zero_scoring_imports() -> None:
    assert GalileanLaminarJEPAModel.compute_objective is LaminarJEPAModel.compute_objective
    torch.manual_seed(42)
    ctx, tgt = _make_batch(bsz=4, ctx_len=64, tgt_len=64, k_ch=6, seed=55)
    model = build_galilean_ljepa(6, CPU, target_mode="prefix")
    model.eval()
    loss, metrics = model.compute_objective(ctx, tgt)
    _, _, _, z_sub_pred, z_sub_tgt = model(ctx, tgt)
    assert z_sub_tgt is not None

    expected = sum(
        w_m * (F.mse_loss(z_sub_pred[:, m, :], z_sub_tgt[:, m, :]) + _whitening_defect_loss(z_sub_pred[:, m, :], gamma=0.75))
        for m, w_m in enumerate([0.25, 0.25, 0.50])
    )
    assert set(metrics.keys()) == {"loss"} and torch.allclose(loss, expected, atol=1e-6, rtol=1e-6)

    tree = ast.parse(SRC_FILE.read_text(encoding="utf-8"))
    imports = [
        *(alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names),
        *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module is not None),
    ]
    assert [m for m in imports if m == "src.scoring" or m.startswith("src.scoring.")] == []
