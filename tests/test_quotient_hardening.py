"""Hardening, deployability, and opt-in building-block tests for QuotientZCA."""

from __future__ import annotations

import ast
import math
import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
import torch

from src.models.invariant_attractor import (
    QuotientMultiscaleEncoder,
    QuotientZCA,
    window_center,
)

CPU = torch.device("cpu")
PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "models" / "invariant_attractor"


def _make_windows_f64(n_win: int = 48, win_len: int = 64, k_ch: int = 6, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_tot = n_win + win_len + 8
    t = np.arange(t_tot, dtype=np.float64)[:, None]
    freqs = np.linspace(11.0, 29.0, k_ch)[None, :]
    series = np.sin(2.0 * math.pi * t / freqs) + 0.15 * rng.normal(size=(t_tot, k_ch))
    return np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(series, win_len, axis=0)[:n_win].transpose(0, 2, 1),
        dtype=np.float64,
    )


def test_nonfinite_and_fill_values_never_return_nan_or_pass_silently() -> None:
    """1e37, 1e20, +inf, -inf, and all-NaN channels alarm cleanly; isolated NaN follows nan_policy."""
    w_tr = _make_windows_f64(48, 64, 4, seed=1)
    w_te = _make_windows_f64(12, 64, 4, seed=2)

    det_cf = QuotientZCA(4, win_len=64, nan_policy="carry_forward").fit(
        w_tr, seed=42, epochs=1, cal_windows=w_tr, calibrate_quantile=0.95
    )
    assert det_cf.threshold_ is not None

    # Extreme fill/overflow values, infinities, and all-NaN channels must alarm (never NaN).
    cases = {
        "fill_1e37_one": (0, -1, 0, 1e37),
        "fill_1e37_all": (1, slice(None), 0, 1e37),
        "overflow_1e20_one": (2, -1, 1, 1e20),
        "pos_inf": (3, 10, 2, np.inf),
        "neg_inf": (4, 10, 2, -np.inf),
        "all_nan_channel": (5, slice(None), 3, np.nan),
    }
    w_bad = w_te.copy()
    for idx, t_sl, ch, val in cases.values():
        w_bad[idx, t_sl, ch] = val

    scores = det_cf.score_windows(w_bad)
    preds = det_cf.predict(w_bad)
    assert np.all(np.isfinite(scores)), f"Non-finite scores escaped: {scores}"
    for name, (idx, _, _, _) in cases.items():
        assert scores[idx] == pytest.approx(det_cf.alarm_sentinel), name
        assert scores[idx] > det_cf.threshold_, name
        assert preds[idx] == 1, name
    # Clean rows stay untouched and match scoring clean windows directly (within float32 Conv1d tolerance).
    np.testing.assert_allclose(scores[6:], det_cf.score_windows(w_te[6:]), rtol=1e-5, atol=1e-5)

    # Under nan_policy="alarm", even an isolated single-step NaN alarms immediately.
    det_alarm = QuotientZCA(4, win_len=64, nan_policy="alarm").fit(w_tr, seed=42, epochs=1, calibrate_quantile=0.95)
    w_iso_nan = w_te[:4].copy()
    w_iso_nan[0, 20, 1] = np.nan
    s_alarm = det_alarm.score_windows(w_iso_nan)
    assert np.all(np.isfinite(s_alarm))
    assert s_alarm[0] == pytest.approx(det_alarm.alarm_sentinel)
    assert det_alarm.predict(w_iso_nan)[0] == 1

    # Explicit alarm_score=np.inf is supported and still triggers predict() == 1.
    det_inf = QuotientZCA(4, win_len=64, nan_policy="alarm", alarm_score=float("inf")).fit(
        w_tr, seed=42, epochs=1, calibrate_quantile=0.95
    )
    s_inf = det_inf.score_windows(w_iso_nan)
    assert np.isinf(s_inf[0]) and det_inf.predict(w_iso_nan)[0] == 1

    # Under nan_policy="raise", any NaN, Inf, or 1e37 fill value raises ValueError.
    det_raise = QuotientZCA(4, win_len=64, nan_policy="raise").fit(w_tr, seed=42, epochs=1)
    for bad_val in (np.nan, np.inf, -np.inf, 1e37, 1e20):
        w_one = w_te[:2].copy()
        w_one[0, -1, 0] = bad_val
        with pytest.raises(ValueError):
            det_raise.score_windows(w_one)

    # fit() always rejects non-finite or extreme fill values regardless of nan_policy.
    for bad_val in (np.nan, np.inf, -np.inf, 1e37):
        w_tr_bad = w_tr.copy()
        w_tr_bad[0, 0, 0] = bad_val
        with pytest.raises(ValueError):
            QuotientZCA(4, win_len=64).fit(w_tr_bad, seed=42, epochs=1)

    # calibrate() fails closed on 1e37, +-inf, or all-NaN windows (never poisons threshold_).
    prev_tau = det_cf.threshold_
    for t_sl, bad_val in ((-1, 1e37), (10, np.inf), (10, -np.inf), (slice(None), np.nan)):
        w_cal_bad = w_tr.copy()
        w_cal_bad[0, t_sl, 0] = bad_val
        with pytest.raises(ValueError, match="Calibration"):
            det_cf.calibrate(w_cal_bad, quantile=0.995)
        assert det_cf.threshold_ == prev_tau
    # Under nan_policy="alarm", even an isolated NaN in cal_windows is rejected.
    with pytest.raises(ValueError, match="Calibration"):
        det_alarm.calibrate(w_iso_nan, quantile=0.95)
    # Under nan_policy="carry_forward", an isolated NaN with finite neighbors still calibrates cleanly.
    tau_iso = det_cf.calibrate(w_iso_nan, quantile=0.95)
    assert math.isfinite(tau_iso) and tau_iso < det_cf.alarm_sentinel
    det_cf.calibrate(w_tr, quantile=0.95)

    # Direct encoder forward pass stays finite on 1e37 spikes without NaN overflow.
    enc = QuotientMultiscaleEncoder(4).eval()
    w_enc = w_te[:2].copy()
    w_enc[0, -1, 0] = 1e37
    z = enc.encode_windows(w_enc, 64)
    assert torch.isfinite(z).all()
    assert torch.allclose(torch.linalg.norm(z, dim=-1), torch.ones(2), atol=1e-5)

    # Finite alarm sentinel works cleanly with EVTCalibrator (SPOT) and ranking metrics.
    from sklearn.metrics import roc_auc_score
    from src.scoring.evt_calibrator import EVTCalibrator

    cal_scores = det_cf.score_windows(w_tr)
    evt = EVTCalibrator(risk_level=1e-3, init_percentile=95.0, adaptive_kurtosis=False).fit(cal_scores)
    assert math.isfinite(float(evt.threshold_))
    assert np.all(scores[:6] > float(evt.threshold_))
    y_bin = np.array([1] * 6 + [0] * 6, dtype=np.int8)
    assert float(roc_auc_score(y_bin, scores)) == pytest.approx(1.0)


def test_float64_centering_preserves_precision_at_1e7_sigma_offset() -> None:
    """Float64 centering must not pre-truncate to float32 before subtracting a 1e7 * std offset."""
    w_tr = _make_windows_f64(48, 64, 5, seed=11)
    w_te = _make_windows_f64(16, 64, 5, seed=12)
    ch_sd = np.std(w_tr, axis=(0, 1))
    offset = (1e7 * ch_sd)[None, None, :]

    # Sanity check: float32 truncation WOULD destroy this signal completely.
    diff_f32 = (w_te + offset).astype(np.float32) - np.mean((w_te + offset).astype(np.float32), axis=1, keepdims=True)
    true_centered = w_te - np.mean(w_te, axis=1, keepdims=True)
    assert float(np.max(np.abs(diff_f32 - true_centered))) > 0.2

    # Both raw and built-in scaled QuotientZCA preserve shift invariance to <= 1e-4 at 1e7 * std.
    for scale_inputs in (False, True):
        det = QuotientZCA(5, win_len=64, scale_inputs=scale_inputs).fit(w_tr, seed=42, epochs=2)
        s0 = det.score_windows(w_te)
        s1 = det.score_windows(w_te + offset)
        rel_err = float(np.max(np.abs(s0 - s1) / np.maximum(1.0, np.abs(s0))))
        assert rel_err <= 1e-4, f"scale_inputs={scale_inputs}: rel_err={rel_err}"

        # Fitting directly on 1e7*std-offset float64 data also matches unshifted training.
        det_shifted = QuotientZCA(5, win_len=64, scale_inputs=scale_inputs).fit(w_tr + offset, seed=42, epochs=2)
        s2 = det_shifted.score_windows(w_te + offset)
        rel_fit = float(np.max(np.abs(s0 - s2) / np.maximum(1.0, np.abs(s0))))
        assert rel_fit <= 1e-4, f"shifted fit scale_inputs={scale_inputs}: rel_fit={rel_fit}"


def test_wrong_window_length_and_shape_raise_value_error() -> None:
    """Wrong window length (shorter or longer) or channel count must raise ValueError."""
    w_tr = _make_windows_f64(32, 64, 4, seed=5)
    det = QuotientZCA(4, win_len=64)
    assert det.window_size == 64

    for bad_shape in ((8, 32, 4), (8, 128, 4), (8, 64, 3), (8, 64)):
        bad = np.zeros(bad_shape, dtype=np.float64)
        with pytest.raises(ValueError):
            det.fit(bad, seed=42, epochs=1)

    det.fit(w_tr, seed=42, epochs=1)
    for bad_shape in ((4, 32, 4), (4, 128, 4), (4, 64, 5), (4, 64)):
        bad = np.zeros(bad_shape, dtype=np.float64)
        with pytest.raises(ValueError):
            det.score_windows(bad)
        with pytest.raises(ValueError):
            det.calibrate(bad)

    # window_center rejects shorter windows always, and longer windows when strict_win_len=True.
    with pytest.raises(ValueError):
        window_center(torch.zeros((2, 32, 4)), win_len=64)
    with pytest.raises(ValueError):
        window_center(torch.zeros((2, 80, 4)), win_len=64, strict_win_len=True)
    trimmed, _ = window_center(torch.zeros((2, 80, 4)), win_len=64, strict_win_len=False)
    assert trimmed.shape == (2, 64, 4)


def test_save_load_roundtrip_parity_with_scaler_and_cutoff(tmp_path: Path) -> None:
    """save/load preserves weights, config, float64 scaler, memory, opt-in checks, and cutoff bitwise."""
    w_tr = _make_windows_f64(48, 32, 6, seed=19)
    w_tr[:, :, 2] = 3.5  # constant channel
    w_cal = _make_windows_f64(24, 32, 6, seed=20)
    w_cal[:, :, 2] = 3.5
    w_te = _make_windows_f64(16, 32, 6, seed=21)
    w_te[:, :, 2] = 3.5
    w_te[0, -1, 2] = 4.5  # constant-channel flip

    unfitted = QuotientZCA(6, win_len=32)
    with pytest.raises(RuntimeError):
        unfitted.save(tmp_path / "fail.pt")

    det = QuotientZCA(
        6,
        win_len=32,
        reg=2e-3,
        pool_mode="no_tail_tv",
        precision_mode="ridge",
        scale_inputs=True,
        nan_policy="alarm",
        detect_constant_channels=True,
        per_sensor_check=True,
    ).fit(w_tr, seed=42, epochs=1, cal_windows=w_cal, calibrate_quantile=0.95)

    ckpt = tmp_path / "quotient_zca.pt"
    det.save(ckpt)
    loaded = QuotientZCA.load(ckpt, device=CPU)

    assert loaded.threshold_ == pytest.approx(det.threshold_)
    assert loaded.calibration_quantile_ == pytest.approx(0.95)
    assert loaded.n_params == det.n_params
    assert loaded.n_damped_axes == det.n_damped_axes
    assert loaded.pool_mode == "no_tail_tv"
    assert loaded.precision_mode == "ridge"
    assert loaded.scale_inputs is True
    assert loaded.detect_constant_channels is True
    assert loaded.per_sensor_check is True
    np.testing.assert_array_equal(loaded.score_windows(w_te), det.score_windows(w_te))
    np.testing.assert_array_equal(loaded.predict(w_te), det.predict(w_te))
    assert loaded.predict(w_te)[0] == 1


def test_opt_in_building_blocks_ridge_zero_epoch_4stat_const_and_wide_nullspace() -> None:
    """Verify epochs=0/1, ridge >= resolvent, 4-stat readout, constant-channel rule, and K>32 null-space catch."""
    w_tr = _make_windows_f64(64, 64, 6, seed=31)
    w_te = _make_windows_f64(16, 64, 6, seed=32)

    # 1. epochs=0 performs zero gradient steps and matches freshly seeded encoder weights exactly.
    det_ep0 = QuotientZCA(6, win_len=64, pool_mode="no_tail_tv").fit(w_tr, seed=42, epochs=0)
    torch.manual_seed(42)
    ref_enc = QuotientMultiscaleEncoder(6, pool_mode="no_tail_tv")
    assert det_ep0.encoder is not None
    assert det_ep0.encoder.readout.in_features == 4 * det_ep0.hidden_dim
    for (_, p0), (_, p1) in zip(ref_enc.named_parameters(), det_ep0.encoder.named_parameters()):
        assert torch.equal(p0, p1)

    det_ep1 = QuotientZCA(6, win_len=64, pool_mode="no_tail_tv").fit(w_tr, seed=42, epochs=1)
    assert det_ep1.encoder is not None
    diffs = [float((p0 - p1).detach().abs().max().item()) for (_, p0), (_, p1) in zip(ref_enc.named_parameters(), det_ep1.encoder.named_parameters())]
    assert max(diffs) > 1e-4

    # 2. Algebraic inequality: Ridge(u) >= Resolvent(u) pointwise on identical encoder latents.
    det_res = QuotientZCA(6, win_len=64, reg=1e-3, precision_mode="resolvent").fit(w_tr, seed=42, epochs=0)
    det_rid = QuotientZCA(6, win_len=64, reg=1e-3, precision_mode="ridge").fit(w_tr, seed=42, epochs=0)
    s_res = det_res.score_windows(w_te)
    s_rid = det_rid.score_windows(w_te)
    assert np.all(s_rid >= s_res - 1e-5)

    # 3. Constant-channel 0 -> 1 flip detection on wide K=38 stream.
    w_wide_tr = _make_windows_f64(64, 64, 38, seed=41)
    w_wide_te = _make_windows_f64(16, 64, 38, seed=42)
    w_wide_tr[:, :, 0] = 0.0
    w_wide_te[:, :, 0] = 0.0
    det_const = QuotientZCA(38, win_len=64, detect_constant_channels=True).fit(
        w_wide_tr, seed=42, epochs=0, cal_windows=w_wide_tr, calibrate_quantile=0.99
    )
    assert det_const.const_channel_mask_ is not None and bool(det_const.const_channel_mask_[0])
    w_flip = w_wide_te.copy()
    w_flip[:4, -1, 0] = 1.0  # 0 -> 1 binary flag flip
    preds_flip = det_const.predict(w_flip)
    assert np.all(preds_flip[:4] == 1)
    assert float(np.mean(preds_flip[4:])) <= 0.25

    # 4. Wide-stream K=48 > 32 exact input null-space fault: latent misses, per_sensor_check catches!
    w48_tr = _make_windows_f64(96, 64, 48, seed=51)
    w48_te = _make_windows_f64(16, 64, 48, seed=52)
    det_wide = QuotientZCA(48, win_len=64, per_sensor_check=True).fit(
        w48_tr, seed=42, epochs=0, cal_windows=w48_tr, calibrate_quantile=0.99
    )
    assert det_wide.encoder is not None and det_wide.threshold_ is not None
    w_mat = det_wide.encoder.in_proj.weight.detach().squeeze(-1).to(torch.float64).numpy()  # (32, 48)
    _, _, vt = np.linalg.svd(w_mat, full_matrices=True)
    v_null = vt[-1]  # exact unit vector in ker(in_proj)
    assert float(np.linalg.norm(w_mat @ v_null)) < 1e-6
    v_fault = 10.0 * v_null / float(np.max(np.abs(v_null)))  # max sensor jump = 10.0

    w48_fault = w48_te.copy()
    w48_fault[:4, -1, :] += v_fault[None, :]
    comp_nom = det_wide.score_components(w48_te)
    comp_flt = det_wide.score_components(w48_fault)
    # Latent score is mathematically blind to ker(in_proj), while combined per-sensor score catches all 4.
    assert float(np.max(np.abs(comp_flt["latent"][:4] - comp_nom["latent"][:4]))) < 1e-4
    assert np.all(comp_flt["score"][:4] > det_wide.threshold_)
    assert np.all(det_wide.predict(w48_fault)[:4] == 1)


def test_honest_naming_and_package_hygiene() -> None:
    """Verify honest naming ([INV-HONEST-NAMING]), LOC limits ([INV-800LOC]), and zero src.scoring imports."""
    banned = re.compile(r"\b(Fokker|Planck|equation-of-state|restoring-force|fluid|turbulen|laminar)\b", re.IGNORECASE)
    galilean_prose = re.compile(r"Galilean", re.IGNORECASE)
    for pyf in sorted(PKG_DIR.glob("*.py")):
        text = pyf.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 500, f"{pyf.name} has {len(lines)} LOC > 500"
        assert not banned.search(text), f"Misleading physics term found in {pyf.name}"
        for idx, line in enumerate(lines, start=1):
            # Allow only the two backward-compatible alias symbol identifiers.
            stripped = line.replace("galilean_window_center", "").replace("local_galilean_multilag_residual", "")
            assert not galilean_prose.search(stripped), f"Misleading 'Galilean' claim in {pyf.name}:{idx}"
        tree = ast.parse(text)
        imports = [
            *(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names),
            *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module),
        ]
        assert not any(m == "src.scoring" or m.startswith("src.scoring.") for m in imports), pyf.name
