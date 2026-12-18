"""CPU-only unit tests for Candidate 3: `LIF-SelectiveSSM` (`src.models.candidates.lif_ssm_ad`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.candidates.lif_ssm_ad import LIFSelectiveSSM, fit_and_score_stream


def _make_windows(series: np.ndarray, w_len: int = 320, step: int = 1) -> np.ndarray:
    idx = np.arange(0, len(series) - w_len + 1, step)[:, None] + np.arange(w_len)[None, :]
    return series[idx].astype(np.float32)


def _synthetic_5block_data(
    k_ch: int,
    seed: int = 42,
    n_train: int = 2400,
    test_series: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    t_ax = np.linspace(0.0, 20.0 * np.pi, n_train)[:, None]
    base = 0.5 * np.sin(t_ax + np.arange(k_ch)[None, :] * 0.4)
    train = (base + 0.35 * rng.standard_normal((n_train, k_ch))).astype(np.float32)

    if test_series is None:
        t_te = np.linspace(0.0, 10.0 * np.pi, 900)[:, None]
        test_series = (0.5 * np.sin(t_te + np.arange(k_ch)[None, :] * 0.4) + 0.35 * rng.standard_normal((900, k_ch))).astype(np.float32)

    w_len, s_len = 320, 64
    n_val = int(n_train * 0.35)
    n_tr = n_train - n_val
    offset_va = max(416, int(n_train * 0.22))
    n_fit = n_tr - offset_va

    tr_w = _make_windows(train[:n_fit], w_len=w_len, step=8)
    post_w = _make_windows(train[n_fit:], w_len=w_len, step=1)
    avail = offset_va - 2 * s_len
    n_sel_w = max(96, int(0.38 * avail))
    sel_step = max(1, min(8, n_sel_w // 32))
    val_mon_w = post_w[:n_sel_w:sel_step]
    q_end = offset_va - s_len
    q_start = max(n_sel_w + s_len, q_end - 2048)
    te_w = _make_windows(test_series, w_len=w_len, step=1)

    sp = {
        "n_sel_w": int(n_sel_w),
        "q_start": int(q_start),
        "q_end": int(q_end),
        "offset_va": int(offset_va),
    }
    return tr_w, val_mon_w, post_w, te_w, sp


def test_gradient_flow_all_ssm_and_lif_params() -> None:
    """Verify every trainable SSM and LIF parameter (`alpha_leak`, `theta_raw`, etc.) gets non-zero `.grad`."""
    torch.manual_seed(42)
    model = LIFSelectiveSSM(k_ch=4)
    x_ctx = torch.randn(16, 256, 4)
    x_tgt = torch.randn(16, 64, 4)

    model.zero_grad(set_to_none=True)
    loss = model.compute_loss(x_ctx, x_tgt)
    assert torch.isfinite(loss)
    loss.backward()

    missing_or_zero: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None or float(param.grad.abs().max().item()) == 0.0:
            missing_or_zero.append(name)

    assert not missing_or_zero, f"Zero or missing gradients for: {missing_or_zero}"
    assert float(model.alpha_leak.grad.abs().item()) > 0.0
    assert float(model.theta_raw.grad.abs().item()) > 0.0


def test_contract_k1_and_k25() -> None:
    """Verify exact output keys, shapes, finite float32 arrays, and `n_params <= 500_000` for K=1 and K=25."""
    cpu = torch.device("cpu")
    for k_ch in (1, 25):
        tr_w, val_mon_w, post_w, te_w, sp = _synthetic_5block_data(k_ch=k_ch, seed=42)
        va_len = len(post_w) - sp["offset_va"]
        arms, meta = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=cpu)

        assert set(arms.keys()) == {"LIF_SSM_Membrane", "LIF_SSM_Clamped"}
        assert "n_params" in meta
        assert 0 < meta["n_params"] <= 500_000

        for arm_name, (va_s, te_s) in arms.items():
            assert va_s.dtype == np.float32 and te_s.dtype == np.float32, arm_name
            assert va_s.shape == (va_len,), (arm_name, va_s.shape, va_len)
            assert te_s.shape == (len(te_w),), (arm_name, te_s.shape, len(te_w))
            assert np.all(np.isfinite(va_s)), arm_name
            assert np.all(np.isfinite(te_s)), arm_name


def test_strict_causality_and_zero_xcal_leakage() -> None:
    """Verify zero future window leakage and zero `X_cal` leakage across both output arms."""
    cpu = torch.device("cpu")
    tr_w, val_mon_w, post_w, te_w, sp = _synthetic_5block_data(k_ch=4, seed=42)
    n_cal_w = (len(post_w) - sp["offset_va"]) // 2

    arms_base, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=cpu)

    # 1. Mutate future test windows te_w[50:] -> te_scores[:50] must be identical
    te_mut = te_w.copy()
    te_mut[50:] += 25.0
    arms_te_mut, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=42, device=cpu)
    for arm_name in ("LIF_SSM_Membrane", "LIF_SSM_Clamped"):
        np.testing.assert_allclose(
            arms_base[arm_name][1][:50],
            arms_te_mut[arm_name][1][:50],
            rtol=0.0,
            atol=1e-6,
        )

    # 2. Mutate X_cal (va_w[:n_cal_w]) -> va_scores[n_cal_w:] and te_scores must be identical
    post_mut = post_w.copy()
    cal_start = sp["offset_va"]
    post_mut[cal_start : cal_start + n_cal_w] += 30.0
    arms_cal_mut, _ = fit_and_score_stream(tr_w, val_mon_w, post_mut, te_w, sp, k_ch=4, seed=42, device=cpu)
    for arm_name in ("LIF_SSM_Membrane", "LIF_SSM_Clamped"):
        np.testing.assert_allclose(
            arms_base[arm_name][0][n_cal_w:],
            arms_cal_mut[arm_name][0][n_cal_w:],
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            arms_base[arm_name][1],
            arms_cal_mut[arm_name][1],
            rtol=0.0,
            atol=1e-6,
        )


@pytest.mark.parametrize("k_ch", [1, 4])
def test_spike_filtering_and_sustained_plateau_non_absorption(k_ch: int) -> None:
    """Verify 1-step glitch < 16-step anomaly on membrane score and >2x plateau tail retention."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    cpu = torch.device("cpu")
    rng = np.random.default_rng(7)

    # Nominal base train/test series (unit-scale stationary Gaussian + mild oscillation)
    n_train = 2400
    train_nom = (0.3 * np.sin(np.linspace(0, 18 * np.pi, n_train))[:, None] + 0.5 * rng.standard_normal((n_train, k_ch))).astype(np.float32)

    # Test series layout (1400 steps):
    #   [0..500): nominal
    #   [500]: 1-step isolated +4 sigma glitch on channel 0
    #   [650..666): 16-step sustained +4 sigma anomaly on channel 0
    #   [850..1250): 400-step sustained +4 sigma plateau on channel 0
    n_test = 1300
    test_s = (0.3 * np.sin(np.linspace(0, 10 * np.pi, n_test))[:, None] + 0.5 * rng.standard_normal((n_test, k_ch))).astype(np.float32)
    ch_sd = float(np.std(train_nom[:, 0]))
    shift = 4.0 * ch_sd

    test_s[500, 0] += shift
    test_s[650:666, 0] += shift
    test_s[850:1250, 0] += shift

    w_len, s_len = 320, 64
    n_val = int(n_train * 0.35)
    n_tr = n_train - n_val
    offset_va = max(416, int(n_train * 0.22))
    n_fit = n_tr - offset_va

    tr_w = _make_windows(train_nom[:n_fit], w_len=w_len, step=8)
    post_w = _make_windows(train_nom[n_fit:], w_len=w_len, step=1)
    avail = offset_va - 2 * s_len
    n_sel_w = max(96, int(0.38 * avail))
    sel_step = max(1, min(8, n_sel_w // 32))
    val_mon_w = post_w[:n_sel_w:sel_step]
    q_end = offset_va - s_len
    q_start = max(n_sel_w + s_len, q_end - 2048)
    te_w = _make_windows(test_s, w_len=w_len, step=1)
    sp = {"n_sel_w": n_sel_w, "q_start": q_start, "q_end": q_end, "offset_va": offset_va}

    arms, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=cpu)

    # Trailing mapping: te_w[i] ends at step t = i + 319 -> i = t - 319
    i_nom_end = 490 - (w_len - 1)
    i_glitch = 500 - (w_len - 1)
    i_anom_start = 650 - (w_len - 1)
    i_anom_end = 666 - (w_len - 1)
    i_plat_tail_start = 1150 - (w_len - 1)
    i_plat_tail_end = 1250 - (w_len - 1)

    mem_te = arms["LIF_SSM_Membrane"][1]
    glitch_peak = float(np.max(mem_te[i_glitch : i_glitch + 4]))
    anom16_peak = float(np.max(mem_te[i_anom_start : i_anom_end + 1]))
    assert glitch_peak < anom16_peak, f"Expected 1-step glitch ({glitch_peak:.4f}) < 16-step anomaly ({anom16_peak:.4f})"

    for arm_name in ("LIF_SSM_Membrane", "LIF_SSM_Clamped"):
        te_scores = arms[arm_name][1]
        nom_med = float(np.median(te_scores[:i_nom_end]))
        tail_med = float(np.median(te_scores[i_plat_tail_start:i_plat_tail_end]))
        assert tail_med > 2.0 * nom_med, (
            f"{arm_name}: plateau tail median {tail_med:.4f} <= 2.0x nominal median {nom_med:.4f}"
        )
