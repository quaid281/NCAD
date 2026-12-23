"""Focused tests for Galilean encoder center switch (#1) and sustained-offset sensitivity."""

from __future__ import annotations

import numpy as np
import torch

from src.models.invariant_attractor import QuotientMultiscaleEncoder, QuotientScoreAttractor, QuotientZCA
from src.models.invariant_attractor.quotient_score import galilean_window_center
from scripts._quotient_rev3_helpers import encode_pre_sphere_std


def _synth_windows(n: int = 240, w: int = 64, k: int = 4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n + w, dtype=np.float32)[:, None]
    periods = np.array([7.0, 11.0, 17.0, 23.0], dtype=np.float32)[:k]
    x = np.sin(t / periods) + 0.1 * rng.normal(size=(n + w, k)).astype(np.float32)
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x, w, axis=0).transpose(0, 2, 1))


def test_center_default_matches_galilean_window_center_and_uncentered_preserves_offset() -> None:
    w = torch.from_numpy(_synth_windows(8, 16, 3))
    w[:, :, 0] += 5.0
    w[0, 5, 1] = float("nan")
    centered, _ = galilean_window_center(w, win_len=16, center=True)
    ref, _ = galilean_window_center(w, win_len=16)
    assert torch.equal(centered, ref)

    uncentered, _ = galilean_window_center(w, win_len=16, center=False)
    assert torch.isfinite(uncentered).all()
    # Mean offset is preserved when center=False and removed when center=True.
    assert float(uncentered[:, :, 0].mean()) > 4.0
    assert abs(float(centered[:, :, 0].mean())) < 1e-5
    # Missing value was carried forward from t=4.
    assert float(uncentered[0, 5, 1]) == float(uncentered[0, 4, 1])


def test_encode_pre_sphere_std_respects_center_switch() -> None:
    tr = _synth_windows(40, 32, 4)
    torch.manual_seed(42)
    m_c = QuotientScoreAttractor(input_dim=4, win_len=32, center=True).eval()
    m_u = QuotientScoreAttractor(input_dim=4, win_len=32, center=False).eval()
    m_u.load_state_dict(m_c.state_dict())

    shifted = tr.copy()
    shifted[:, :, :] += 10.0
    dev = torch.device("cpu")
    u_c_base = encode_pre_sphere_std(m_c, tr, dev, win_len=32)
    u_c_shift = encode_pre_sphere_std(m_c, shifted, dev, win_len=32)
    u_u_base = encode_pre_sphere_std(m_u, tr, dev, win_len=32)
    u_u_shift = encode_pre_sphere_std(m_u, shifted, dev, win_len=32)

    # Centered representation is shift-invariant; uncentered changes strongly under constant offset.
    assert float(torch.max(torch.abs(u_c_base - u_c_shift))) < 1e-5
    assert float(torch.mean(torch.abs(u_u_base - u_u_shift))) > 1.0


def test_sustained_offset_probe_uncentered_wins_past_window_horizon() -> None:
    tr = _synth_windows(200, 32, 4, seed=1)
    te_base = _synth_windows(120, 32, 4, seed=2)
    te_offset = te_base.copy()
    te_offset += 6.0  # sustained offset already constant across entire 32-step window

    det_c = QuotientZCA(4, win_len=32, center=True).fit(tr, seed=42, epochs=2)
    det_u = QuotientZCA(4, win_len=32, center=False).fit(tr, seed=42, epochs=2)

    sc_c_base, sc_c_off = det_c.score_windows(te_base), det_c.score_windows(te_offset)
    sc_u_base, sc_u_off = det_u.score_windows(te_base), det_u.score_windows(te_offset)

    # Centered is blind to a fully inside-window sustained offset; uncentered flags it cleanly.
    np.testing.assert_allclose(sc_c_off, sc_c_base, atol=1e-4)
    assert float(np.median(sc_u_off)) > 2.0 * float(np.quantile(sc_u_base, 0.95))
