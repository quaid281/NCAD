"""CPU-only unit tests for PMI-DiffAD (`src/models/candidates/pmi_diff_ad.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.candidates.pmi_diff_ad import PMIDiffADModel, fit_and_score_stream

W_LEN = 320
C_LEN = 256
S_LEN = 64


def _make_windows(x: np.ndarray, step: int = 1) -> np.ndarray:
    n = len(x)
    idx = np.arange(0, n - W_LEN + 1, step)[:, None] + np.arange(W_LEN)[None, :]
    return x[idx].astype(np.float32)


def _make_synthetic_stream(
    k_ch: int,
    n_tr: int = 900,
    n_post: int = 800,
    n_te: int = 420,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    t_all = np.arange(n_tr + n_post + n_te, dtype=np.float32)
    freq = 2.0 * np.pi / 32.0
    base = np.sin(freq * t_all)[:, None] * 0.6 + rng.normal(0.0, 0.5, size=(len(t_all), k_ch)).astype(np.float32)

    tr_s = base[:n_tr]
    post_s = base[n_tr : n_tr + n_post]
    te_s = base[n_tr + n_post :]

    tr_w = _make_windows(tr_s, step=16)
    post_w = _make_windows(post_s, step=1)
    te_w = _make_windows(te_s, step=1)

    offset_va = max(128, len(post_w) // 2)
    n_sel_w = max(32, offset_va // 3)
    val_mon_w = post_w[:n_sel_w:2]
    sp = {
        "offset_va": int(offset_va),
        "n_sel_w": int(n_sel_w),
        "q_start": int(n_sel_w + 16),
        "q_end": int(offset_va - 16),
    }
    return tr_w, val_mon_w, post_w, te_w, sp


def test_gradient_flow_and_param_update() -> None:
    torch.manual_seed(7)
    model = PMIDiffADModel(k_ch=4, ctx_len=C_LEN, tgt_len=S_LEN, d_model=32)
    x = torch.randn(8, W_LEN, 4)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad()
    loss = model.compute_loss(x)
    assert torch.isfinite(loss)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    opt.step()
    changed = sum(
        int((p.detach() - before[n]).abs().sum().item() > 0.0)
        for n, p in model.named_parameters()
    )
    assert changed == len(before)


@pytest.mark.parametrize("k_ch", [1, 25])
def test_contract_shapes_finite_and_param_budget(k_ch: int) -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_synthetic_stream(k_ch=k_ch, seed=42 + k_ch)
    out, info = fit_and_score_stream(
        tr_w=tr_w,
        val_mon_w=val_mon_w,
        post_w=post_w,
        te_w=te_w,
        sp=sp,
        k_ch=k_ch,
        seed=42,
        device=torch.device("cpu"),
    )
    assert "n_params" in info
    assert 0 < info["n_params"] <= 500_000

    va_len = len(post_w) - sp["offset_va"]
    te_len = len(te_w)
    for arm in ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped"):
        assert arm in out
        va_s, te_s = out[arm]
        assert va_s.dtype == np.float32 and te_s.dtype == np.float32
        assert va_s.shape == (va_len,) and te_s.shape == (te_len,)
        assert np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))


def test_strict_causality_and_zero_xcal_leakage() -> None:
    tr_w, val_mon_w, post_w, te_w, sp = _make_synthetic_stream(k_ch=3, n_te=440, seed=11)
    dev = torch.device("cpu")
    base_out, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch=3, seed=42, device=dev)

    # 1) Mutate future test windows te_w[50:] -> te_scores[:50] must be identical
    te_mut = te_w.copy()
    te_mut[50:] += 25.0
    mut_te_out, _ = fit_and_score_stream(tr_w, val_mon_w, post_w, te_mut, sp, k_ch=3, seed=42, device=dev)
    for arm in ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped"):
        np.testing.assert_array_equal(base_out[arm][1][:50], mut_te_out[arm][1][:50])

    # 2) Mutate calibration half va_w[:n_cal_w] -> va_scores[n_cal_w:] & te_scores unchanged
    post_mut = post_w.copy()
    offset_va = sp["offset_va"]
    n_cal_w = (len(post_w) - offset_va) // 2
    post_mut[offset_va : offset_va + n_cal_w] += 30.0
    mut_cal_out, _ = fit_and_score_stream(tr_w, val_mon_w, post_mut, te_w, sp, k_ch=3, seed=42, device=dev)
    for arm in ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped"):
        np.testing.assert_array_equal(base_out[arm][0][n_cal_w:], mut_cal_out[arm][0][n_cal_w:])
        np.testing.assert_array_equal(base_out[arm][1], mut_cal_out[arm][1])


def test_sustained_plateau_non_absorption() -> None:
    rng = np.random.default_rng(123)
    k_ch = 4
    n_tr, n_post, n_nom_te, n_plat = 900, 750, 400, 400
    t_all = np.arange(n_tr + n_post + n_nom_te + n_plat, dtype=np.float32)
    nom = 0.5 * np.sin(2.0 * np.pi * t_all / 24.0)[:, None] + rng.normal(
        0.0, 0.85, size=(len(t_all), k_ch)
    ).astype(np.float32)
    nom_std = np.std(nom[:n_tr], axis=0, keepdims=True)

    tr_w = _make_windows(nom[:n_tr], step=16)
    post_w = _make_windows(nom[n_tr : n_tr + n_post], step=1)
    te_series = nom[n_tr + n_post :].copy()
    te_series[n_nom_te:] += 4.0 * nom_std
    te_w = _make_windows(te_series, step=1)

    offset_va = max(128, len(post_w) // 2)
    n_sel_w = max(32, offset_va // 3)
    sp = {
        "offset_va": int(offset_va),
        "n_sel_w": int(n_sel_w),
        "q_start": int(n_sel_w + 16),
        "q_end": int(offset_va - 16),
    }
    out, _ = fit_and_score_stream(
        tr_w=tr_w,
        val_mon_w=post_w[:n_sel_w:2],
        post_w=post_w,
        te_w=te_w,
        sp=sp,
        k_ch=k_ch,
        seed=42,
        device=torch.device("cpu"),
    )

    nom_end = n_nom_te - W_LEN + 1
    plat_tail_start = len(te_w) - 80
    for arm in ("PMI_DiffAD_Raw", "PMI_DiffAD_Clamped"):
        te_scores = out[arm][1]
        nom_med = float(np.median(te_scores[:nom_end]))
        plat_tail_med = float(np.median(te_scores[plat_tail_start:]))
        assert plat_tail_med > 2.0 * nom_med, (
            f"{arm}: plateau tail median {plat_tail_med:.4f} <= 2x nominal median {nom_med:.4f}"
        )
