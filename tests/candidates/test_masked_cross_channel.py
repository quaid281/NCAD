"""CPU-only unit tests for Candidate 2: Masked-CrossChannel."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.candidates.masked_cross_channel import (
    _MultivariateMaskedXC,
    _UnivariateMaskedPatchAE,
    fit_and_score_stream,
)

W = 320
C = 256
S = 64


def _make_windows(x: np.ndarray, step: int = 1) -> np.ndarray:
    """Create contiguous `(N, W, K)` sliding windows without external imports."""
    idx = np.arange(0, len(x) - W + 1, step, dtype=np.int64)[:, None] + np.arange(W, dtype=np.int64)[None, :]
    return np.ascontiguousarray(x[idx], dtype=np.float32)


def _make_synthetic_bundle(
    k_ch: int,
    seed: int = 42,
    plateau_sigma: float = 0.0,
    n_train: int = 1200,
    n_test: int = 960,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build deterministic nominal train/post splits and test stream with optional 400-step plateau."""
    rng = np.random.default_rng(seed)
    t_all = np.arange(n_train + n_test, dtype=np.float64)
    if k_ch == 1:
        sig = 0.7 * np.sin(0.08 * t_all) + 0.3 * np.cos(0.03 * t_all) + 0.25 * rng.standard_normal(len(t_all))
        data = sig[:, None]
    else:
        base_a = np.sin(0.07 * t_all)
        base_b = np.cos(0.04 * t_all)
        cols = []
        for ch in range(k_ch):
            phase = 0.2 * ch
            c_sig = (
                0.6 * np.sin(0.07 * t_all + phase)
                + 0.4 * (base_a if ch % 2 == 0 else base_b)
                + 0.25 * rng.standard_normal(len(t_all))
            )
            cols.append(c_sig)
        data = np.stack(cols, axis=1)

    train_raw = data[:n_train].astype(np.float32)
    test_raw = data[n_train:].astype(np.float32).copy()

    if plateau_sigma > 0.0:
        ch0_std = float(np.std(train_raw[:, 0]))
        # 400-step plateau on channel 0 starting at step 440 -> [440, 840)
        test_raw[440:840, 0] += plateau_sigma * ch0_std

    n_fit = 640
    tr_w = _make_windows(train_raw[:n_fit], step=8)
    post_w = _make_windows(train_raw[n_fit:], step=1)
    offset_va = 120
    n_sel_w = 24
    val_mon_w = post_w[:n_sel_w]
    q_start = 48
    q_end = 104
    te_w = _make_windows(test_raw, step=1)
    sp = {
        "offset_va": offset_va,
        "n_sel_w": n_sel_w,
        "q_start": q_start,
        "q_end": q_end,
    }
    return tr_w, val_mon_w, post_w, te_w, sp


@pytest.mark.parametrize("k_ch", [1, 4])
def test_gradient_flow_and_param_update(k_ch: int) -> None:
    """Loss produces finite gradients across all parameters and updates weights."""
    torch.manual_seed(42)
    model: torch.nn.Module = (
        _MultivariateMaskedXC(k_ch=k_ch, seq_len=S)
        if k_ch >= 2
        else _UnivariateMaskedPatchAE(seq_len=S)
    )
    x_tgt = torch.randn(8, S, k_ch)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x_tgt)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    opt.step()
    changed = any(not torch.allclose(p.detach(), before[name]) for name, p in model.named_parameters())
    assert changed


@pytest.mark.parametrize("k_ch", [1, 4, 25])
def test_contract_shapes_dtypes_and_param_budget(k_ch: int) -> None:
    """Verify exact return contract, finite float32 arrays, and n_params <= 500_000."""
    tr_w, val_mon_w, post_w, te_w, sp = _make_synthetic_bundle(k_ch=k_ch, seed=7, n_train=1100, n_test=600)
    va_len = len(post_w) - sp["offset_va"]
    arms, meta = fit_and_score_stream(
        tr_w=tr_w,
        val_mon_w=val_mon_w,
        post_w=post_w,
        te_w=te_w,
        sp=sp,
        k_ch=k_ch,
        seed=7,
        device=torch.device("cpu"),
    )

    assert set(arms.keys()) == {"MaskedXC_Raw", "MaskedXC_Clamped"}
    assert "n_params" in meta
    assert 0 < meta["n_params"] <= 500_000

    for arm_name, (va_s, te_s) in arms.items():
        assert va_s.shape == (va_len,), f"{arm_name} va shape mismatch"
        assert te_s.shape == (len(te_w),), f"{arm_name} te shape mismatch"
        assert va_s.dtype == np.float32, f"{arm_name} va dtype must be float32"
        assert te_s.dtype == np.float32, f"{arm_name} te dtype must be float32"
        assert np.isfinite(va_s).all(), f"{arm_name} va contains non-finite values"
        assert np.isfinite(te_s).all(), f"{arm_name} te contains non-finite values"


def test_strict_causality_and_zero_xcal_leakage() -> None:
    """Mutating future test windows or X_cal windows must not alter earlier/disjoint scores."""
    tr_w, val_mon_w, post_w, te_w, sp = _make_synthetic_bundle(k_ch=4, seed=123, n_train=1200, n_test=600)
    va_w_len = len(post_w) - sp["offset_va"]
    n_cal_w = va_w_len // 2
    assert n_cal_w >= 40 and len(te_w) >= 100

    arms_ref, _ = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=123, device=torch.device("cpu")
    )

    # 1. Mutate future test windows te_w[50:]: te_scores[:50] must be bit-exact identical.
    te_mut = te_w.copy()
    te_mut[50:] += 15.0
    arms_te_mut, _ = fit_and_score_stream(
        tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=123, device=torch.device("cpu")
    )
    for arm in ("MaskedXC_Raw", "MaskedXC_Clamped"):
        np.testing.assert_allclose(arms_te_mut[arm][1][:50], arms_ref[arm][1][:50], rtol=0.0, atol=1e-6)
        assert np.mean(arms_te_mut[arm][1][60:]) > np.mean(arms_ref[arm][1][60:])

    # 2. Mutate X_cal (va_w[:n_cal_w]): va_scores[n_cal_w:] and te_scores must be unchanged.
    post_mut = post_w.copy()
    cal_start = sp["offset_va"]
    post_mut[cal_start : cal_start + n_cal_w] += 12.0
    arms_cal_mut, _ = fit_and_score_stream(
        tr_w, val_mon_w, post_mut, te_w, sp, k_ch=4, seed=123, device=torch.device("cpu")
    )
    for arm in ("MaskedXC_Raw", "MaskedXC_Clamped"):
        np.testing.assert_allclose(
            arms_cal_mut[arm][0][n_cal_w:], arms_ref[arm][0][n_cal_w:], rtol=0.0, atol=1e-6
        )
        np.testing.assert_allclose(arms_cal_mut[arm][1], arms_ref[arm][1], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("k_ch,min_ratio", [(4, 2.0), (1, 1.5)])
def test_non_absorption_400_step_plateau(k_ch: int, min_ratio: float) -> None:
    """400-step +4 sigma plateau stays strongly elevated at its tail for both Raw and Clamped."""
    tr_w, val_mon_w, post_w, te_w, sp = _make_synthetic_bundle(
        k_ch=k_ch, seed=42, plateau_sigma=4.0, n_train=1200, n_test=960
    )
    arms, _ = fit_and_score_stream(
        tr_w=tr_w,
        val_mon_w=val_mon_w,
        post_w=post_w,
        te_w=te_w,
        sp=sp,
        k_ch=k_ch,
        seed=42,
        device=torch.device("cpu"),
    )

    # Window i ends at step i + 319:
    # - Nominal prefix: i in [0, 119] -> ends in [319, 438] (before plateau at 440).
    # - Plateau tail: i in [450, 519] -> entire 320-step window lies inside plateau [440, 840).
    for arm_name, (_, te_s) in arms.items():
        nom_med = float(np.median(te_s[:120]))
        tail_med = float(np.median(te_s[450:520]))
        ratio = tail_med / max(nom_med, 1e-6)
        assert ratio > min_ratio, (
            f"{arm_name} (K={k_ch}) absorbed plateau: tail_med={tail_med:.4f}, "
            f"nom_med={nom_med:.4f}, ratio={ratio:.2f} <= {min_ratio}"
        )
