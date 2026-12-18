"""CPU-only unit tests for Safe-Scaled PMI-DiffAD (`src/models/candidates/pmi_safe_ad.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.candidates.pmi_safe_ad import (
    SafePMIDiffADModel,
    compute_safe_scaler,
    fit_and_score_stream,
)

CPU = torch.device("cpu")


def _make_split(n_tr: int, n_post: int, n_te: int, k_ch: int, seed: int = 42, w_len: int = 128):
    rng = np.random.default_rng(seed)
    tr_w = rng.normal(0.0, 1.0, size=(n_tr, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(max(16, n_tr // 3), w_len, k_ch)).astype(np.float32)
    post_w = rng.normal(0.0, 1.0, size=(n_post, w_len, k_ch)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(n_te, w_len, k_ch)).astype(np.float32)
    n_sel_w = n_post // 3
    q_end = (2 * n_post) // 3
    sp = {
        "n_sel_w": n_sel_w,
        "q_start": n_sel_w,
        "q_end": q_end,
        "offset_va": q_end,
        "len_va": n_post - q_end,
        "len_test": n_te,
    }
    return tr_w, val_mon_w, post_w, te_w, sp


def test_safe_scaler_dead_channel_no_explosion() -> None:
    rng = np.random.default_rng(7)
    tr = rng.normal(0.0, 1.0, size=(32, 80, 3)).astype(np.float32)
    tr[:, :, 0] = 0.0
    tr[:, :, 1] *= 1e-4
    mean_tr, std_tr = compute_safe_scaler(tr)
    assert std_tr[0, 0, 0] == pytest.approx(1.0)
    assert std_tr[0, 0, 1] == pytest.approx(0.05)
    te = np.zeros((4, 80, 3), dtype=np.float32)
    te[:, :, 0] = 1.0
    te_norm = (te - mean_tr) / std_tr
    assert float(np.max(np.abs(te_norm[:, :, 0]))) == pytest.approx(1.0, abs=1e-5)


def test_single_pass_feature_equivalence_and_grad_flow() -> None:
    torch.manual_seed(42)
    model = SafePMIDiffADModel(k_ch=4, ctx_len=64, tgt_len=16, d_model=16).to(CPU)
    x = torch.randn(6, 80, 4, device=CPU)

    model.eval()
    with torch.inference_mode():
        ref = model.score_batch(x)
        feats = model.extract_pmi_features(x)
    assert torch.allclose(feats["pmi_plus_cond"], ref, atol=1e-5)
    assert feats["pure_pmi"].shape == (6,)
    assert feats["pmi_ch"].shape == (6, 4)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model.compute_loss(x, rng=torch.Generator(device=CPU).manual_seed(9))
    assert torch.isfinite(loss) and loss.item() > 0.0
    opt.zero_grad()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("k_ch", [1, 25])
def test_contract_k1_and_k25_and_param_budget(k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 90, 40, k_ch=k_ch, seed=11)
    arms, info = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    assert 0 < info["n_params"] <= 500_000
    assert set(arms.keys()) == {"PMI_Safe_Raw", "PMI_Safe_Clamp", "PMI_Safe_ChClamp", "Classical_PMI_Clamp"}
    for va_sc, te_sc in arms.values():
        assert va_sc.shape == (sp["len_va"],) and va_sc.dtype == np.float32 and np.all(np.isfinite(va_sc))
        assert te_sc.shape == (sp["len_test"],) and te_sc.dtype == np.float32 and np.all(np.isfinite(te_sc))


def test_strict_causality_and_zero_xcal_leakage() -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_split(32, 120, 80, k_ch=4, seed=5)
    arms_base, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=4, seed=42, device=CPU)

    te_mut = te_w.copy()
    te_mut[50:] += 15.0
    arms_fut, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_mut, sp, k_ch=4, seed=42, device=CPU)

    post_cal_mut = post_w.copy()
    n_cal_w = sp["len_va"] // 2
    cal_start = sp["offset_va"]
    post_cal_mut[cal_start : cal_start + n_cal_w] += 20.0
    arms_cal, _ = fit_and_score_stream(tr_w, val_mon_w, post_cal_mut, te_w, sp, k_ch=4, seed=42, device=CPU)

    for arm in arms_base:
        va_0, te_0 = arms_base[arm]
        _, te_fut = arms_fut[arm]
        va_cal, te_cal = arms_cal[arm]
        assert np.array_equal(te_0[:50], te_fut[:50])
        assert np.array_equal(va_0[n_cal_w:], va_cal[n_cal_w:])
        assert np.array_equal(te_0, te_cal)


def test_sustained_plateau_non_absorption() -> None:
    rng = np.random.default_rng(19)
    w_len, k_ch = 128, 4
    tr_w = rng.normal(0.0, 1.0, size=(64, w_len, k_ch)).astype(np.float32)
    val_mon_w = rng.normal(0.0, 1.0, size=(24, w_len, k_ch)).astype(np.float32)
    post_w = rng.normal(0.0, 1.0, size=(120, w_len, k_ch)).astype(np.float32)
    te_stream = rng.normal(0.0, 1.0, size=(600 + w_len, k_ch)).astype(np.float32)
    te_stream[200:] += 4.0
    te_w = np.lib.stride_tricks.sliding_window_view(te_stream, w_len, axis=0).transpose(0, 2, 1)[:500].copy()

    sp = {"n_sel_w": 40, "q_start": 40, "q_end": 80, "offset_va": 80, "len_va": 40, "len_test": len(te_w)}
    arms, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=k_ch, seed=42, device=CPU)
    for arm in ("PMI_Safe_Raw", "PMI_Safe_Clamp", "PMI_Safe_ChClamp"):
        _, te_sc = arms[arm]
        assert float(np.median(te_sc[-150:])) > 2.0 * max(float(np.median(te_sc[:80])), 1e-6)
