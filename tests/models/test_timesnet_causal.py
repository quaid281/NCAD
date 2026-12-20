"""Unit tests for strictly causal per-window FFT selection in TimesNet."""

from __future__ import annotations

import numpy as np
import torch

from src.data.data_loader import DataLoader
from src.models.baselines.timesnet import TimesNet


def test_timesnet_per_sample_fft_matches_batch_size_one_cpu() -> None:
    """Batched per_sample_fft=True must match B=1 streaming inference up to FP32 tolerance."""
    torch.manual_seed(42)
    model = TimesNet(c_in=6, d_model=16, d_ff=32, e_layers=2, top_k=3, num_kernels=3, dropout=0.0).eval()
    x = torch.randn(12, 64, 6)
    with torch.inference_mode():
        ref_scores = torch.cat([model.compute_anomaly_scores(x[i : i + 1], per_sample_fft=False) for i in range(12)], dim=0)
        got_scores = model.compute_anomaly_scores(x, per_sample_fft=True)
    max_diff = float((ref_scores - got_scores).abs().max().item())
    assert max_diff < 1e-5, f"per_sample_fft diverged from B=1 by {max_diff:.3e}"


def test_timesnet_per_sample_fft_zero_future_perturbation_batched() -> None:
    """Perturbing future timestamps t > t_check must produce zero score change for tau <= t_check even when batched."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    w_len, c_len = 64, 48
    x_raw = rng.normal(size=(96, 6)).astype(np.float32)
    model = TimesNet(c_in=6, d_model=16, d_ff=32, e_layers=1, top_k=3, num_kernels=3, dropout=0.0).eval()

    win_base = torch.from_numpy(DataLoader.create_windows(x_raw, w_len, step=1, copy=True))
    with torch.inference_mode():
        s_base = model.compute_anomaly_scores(win_base, per_sample_fft=True)[:, c_len:].mean(dim=-1).numpy()

    for t_check in (70, 82):
        x_pert = x_raw.copy()
        x_pert[t_check + 1 :] += 100.0
        win_pert = torch.from_numpy(DataLoader.create_windows(x_pert, w_len, step=1, copy=True))
        with torch.inference_mode():
            s_pert = model.compute_anomaly_scores(win_pert, per_sample_fft=True)[:, c_len:].mean(dim=-1).numpy()
        # Window i ends at timestamp t = i + w_len - 1, so t <= t_check <=> i <= t_check - w_len + 1
        n_past = t_check - w_len + 2
        past_diff = float(np.max(np.abs(s_base[:n_past] - s_pert[:n_past])))
        future_diff = float(np.max(np.abs(s_base[n_past:] - s_pert[n_past:])))
        assert past_diff < 1e-6, f"Future leak detected at t_check={t_check}: past_diff={past_diff:.3e}"
        assert future_diff > 1e-3, f"Expected nontrivial future response at t_check={t_check}: {future_diff:.3e}"
