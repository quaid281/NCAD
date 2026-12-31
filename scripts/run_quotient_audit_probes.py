#!/usr/bin/env python3
"""Controlled Synthetic Audit Probes for QuotientZCA (Probes 1-4).

Deterministic multi-seed GPU probes verifying strengths and blind spots of QuotientZCA:
  - Probe 1 (Single-sensor 8-sigma, 12-step fault at K={9, 38, 86}):
      Trained (6-ep) vs 1-ep vs Untrained (0-ep), Resolvent ZCA vs Ridge,
      with & without per-sensor max-abs centered check, plus input-matched classical
      controls (largest centered sensor, minor-subspace PCA).
  - Probe 2 (Ramp duration sweep, 10-sigma single-sensor drift over L={64..2048}):
      Exact pointwise detection fraction vs matched-window baseline FAR at K={9, 38}.
  - Probe 3 (Constant-channel 0 -> 1 flip at K={9, 38, 86}):
      Short (12-step) & sustained (200-step) flips before vs after constant-channel rule.
  - Probe 4 (Wide-stream K > 32 input null-space probe at K={38, 86}):
      Exact pattern in ker(W_in) (||W_in v||_2 < 1e-13); mathematically invisible to
      any latent score alone, verified caught by per-sensor centered check.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
from src.data.data_loader import DataLoader
from src.models.invariant_attractor import DEFAULT_WIN_LEN, QuotientZCA
from src.models.invariant_attractor._hardening import (
    compute_per_sensor_linf,
    fit_constant_channel_stats_f64,
    fit_per_sensor_scales_f64,
)

from scripts._quotient_vus_calib import compute_vus_metrics
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID, _TRAPZ
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

REPORTS = ROOT / "reports"
SEEDS_DEFAULT: tuple[int, ...] = (42, 123, 456)
WIDTHS_ALL: tuple[int, ...] = (9, 38, 86)
RAMP_LENS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
RAMP_WIDTHS: tuple[int, ...] = (9, 38)
CONST_BY_WIDTH: dict[int, int] = {9: 1, 38: 5, 86: 18}
WIN_LEN: int = DEFAULT_WIN_LEN
T_TRAIN: int = 6000
N_FIT: int = 3000
GAP: int = WIN_LEN
MAX_TR_WIN: int = 1536
SCORE_BATCH: int = 2048

_SCALE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _plant_params(k_act: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed deterministic orthonormal mixing matrices and unit-variance scale for `k_act` active channels."""
    key = (int(k_act), 202601)
    if key in _SCALE_CACHE:
        return _SCALE_CACHE[key]
    rng = np.random.default_rng(202601 + int(k_act) * 31)
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k_act, k_act)))
    # Scale rows by sqrt(k_act / 9) so per-sensor SNR of shared modes stays consistent across K
    gain = math.sqrt(float(k_act) / 9.0)
    a_osc = (q_mat[: min(6, k_act), :] * gain).astype(np.float64)
    a_nl = (q_mat[min(6, k_act - 1), :] * gain).astype(np.float64)
    ar_hi = min(k_act, 9)
    ar_lo = min(7, k_act - 1)
    a_ar = (q_mat[ar_lo:ar_hi, :] * gain).astype(np.float64)
    ref = _raw_active_series(30_000, k_act, 99991, a_osc, a_nl, a_ar)
    scale = np.maximum(np.std(ref, axis=0, keepdims=True), 1e-4).astype(np.float64)
    _SCALE_CACHE[key] = (a_osc, a_nl, a_ar, scale)
    return _SCALE_CACHE[key]


def _raw_active_series(
    n_steps: int,
    k_act: int,
    seed: int,
    a_osc: np.ndarray,
    a_nl: np.ndarray,
    a_ar: np.ndarray,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    t = np.arange(n_steps, dtype=np.float64)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=3)
    c1, s1 = np.cos(2.0 * math.pi * t / 64.0 + ph[0]), np.sin(2.0 * math.pi * t / 64.0 + ph[0])
    c2, s2 = np.cos(2.0 * math.pi * t / 24.0 + ph[1]), np.sin(2.0 * math.pi * t / 24.0 + ph[1])
    c3, s3 = np.cos(2.0 * math.pi * t / 11.0 + ph[2]), np.sin(2.0 * math.pi * t / 11.0 + ph[2])
    z_osc = np.stack([0.85 * c1, 0.85 * s1, 0.65 * c2, 0.65 * s2, 0.45 * c3, 0.45 * s3], axis=1)
    n_osc = int(a_osc.shape[0])
    nl_term = 0.22 * (c1 * s2)[:, None] * a_nl[None, :]
    n_ar = int(a_ar.shape[0])
    ar_lat = np.zeros((n_steps, n_ar), dtype=np.float64)
    innov = rng.normal(0.0, 0.22, size=(n_steps, n_ar))
    for i in range(1, n_steps):
        ar_lat[i] = 0.85 * ar_lat[i - 1] + innov[i]
    noise = rng.normal(0.0, 0.20, size=(n_steps, k_act))
    return z_osc[:, :n_osc] @ a_osc + nl_term + ar_lat @ a_ar + noise


def generate_coupled_telemetry(
    n_steps: int, k_ch: int, seed: int, *, n_const: int = 0
) -> np.ndarray:
    """Generate unit-variance coupled telemetry of width `k_ch` with `n_const` trailing zero channels."""
    k_act = int(k_ch) - int(n_const)
    if k_act < 1:
        raise ValueError(f"Need at least 1 active channel, got k_ch={k_ch}, n_const={n_const}.")
    a_osc, a_nl, a_ar, scale = _plant_params(k_act)
    act = (_raw_active_series(int(n_steps), k_act, int(seed), a_osc, a_nl, a_ar) / scale).astype(np.float64)
    if n_const <= 0:
        return act
    return np.concatenate([act, np.zeros((int(n_steps), int(n_const)), dtype=np.float64)], axis=1)


def make_probe_split(
    train_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly disjoint float64-standardized (tr64, cal64, hold64, mu, sd) from nominal `train_raw`."""
    fit_raw = train_raw[:N_FIT].astype(np.float64, copy=False)
    mu = fit_raw.mean(axis=0)
    sd_raw = fit_raw.std(axis=0)
    sd = np.where(sd_raw < 1e-8, 1.0, np.maximum(sd_raw, 0.01))

    def _std(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray((a.astype(np.float64, copy=False) - mu) / sd, dtype=np.float64)

    fit_s = _std(fit_raw)
    cal_s = _std(train_raw[N_FIT + GAP : N_FIT + GAP + 1436])
    hold_s = _std(train_raw[N_FIT + 2 * GAP + 1436 :])
    step = max(1, (len(fit_s) - WIN_LEN) // MAX_TR_WIN)
    tr64 = DataLoader.create_windows(fit_s, WIN_LEN, step=step, copy=True)
    if len(tr64) > MAX_TR_WIN:
        tr64 = tr64[np.linspace(0, len(tr64) - 1, MAX_TR_WIN, dtype=int)]
    cal64 = DataLoader.create_windows(cal_s, WIN_LEN, step=1, copy=True)
    hold64 = DataLoader.create_windows(hold_s, WIN_LEN, step=1, copy=True)
    return tr64, cal64, hold64, mu, sd


def to_test_windows(x_raw: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    xs = np.ascontiguousarray((x_raw.astype(np.float64, copy=False) - mu) / sd, dtype=np.float64)
    return DataLoader.create_windows(xs, WIN_LEN, step=1, copy=True)


class MaxAbsCenteredControl:
    """Input-matched classical control: trailing-step active-sensor L_inf after float64 centering."""

    def __init__(self, const_tol: float = 1e-8) -> None:
        self.const_tol = float(const_tol)
        self.const_mask_: np.ndarray | None = None
        self.sensor_scale_: np.ndarray | None = None

    def fit(self, tr64: np.ndarray) -> "MaxAbsCenteredControl":
        raw64 = np.asarray(tr64, dtype=np.float64)
        self.const_mask_, _ = fit_constant_channel_stats_f64(raw64, const_tol=self.const_tol)
        cen64 = raw64 - np.mean(raw64, axis=1, keepdims=True)
        self.sensor_scale_ = fit_per_sensor_scales_f64(cen64, self.const_mask_)
        return self

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        assert self.const_mask_ is not None and self.sensor_scale_ is not None
        raw64 = np.asarray(windows, dtype=np.float64)
        cen64 = raw64 - np.mean(raw64, axis=1, keepdims=True)
        return compute_per_sensor_linf(cen64, self.const_mask_, self.sensor_scale_).astype(np.float32)


class MinorSubspacePCAControl:
    """Input-matched classical control: minor-subspace PCA residual (SPE) on trailing centered vector."""

    def __init__(self, var_retained: float = 0.95, const_tol: float = 1e-8) -> None:
        self.var_retained = float(var_retained)
        self.const_tol = float(const_tol)
        self.active_: np.ndarray | None = None
        self.mu_: np.ndarray | None = None
        self.proj_minor_: np.ndarray | None = None
        self.rank_major_: int = 0

    def fit(self, tr64: np.ndarray) -> "MinorSubspacePCAControl":
        raw64 = np.asarray(tr64, dtype=np.float64)
        const_mask, _ = fit_constant_channel_stats_f64(raw64, const_tol=self.const_tol)
        self.active_ = ~const_mask
        cen64 = raw64 - np.mean(raw64, axis=1, keepdims=True)
        x_act = cen64[:, -1, self.active_]
        k_act = int(x_act.shape[1])
        if k_act == 0:
            self.mu_ = np.zeros(0, dtype=np.float64)
            self.proj_minor_ = np.zeros((0, 0), dtype=np.float64)
            self.rank_major_ = 0
            return self
        self.mu_ = np.mean(x_act, axis=0)
        xc = x_act - self.mu_
        if k_act == 1:
            self.proj_minor_ = np.ones((1, 1), dtype=np.float64)
            self.rank_major_ = 0
            return self
        cov = (xc.T @ xc) / float(max(len(xc) - 1, 1))
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        ev_desc = np.maximum(evals[::-1], 0.0)
        vec_desc = evecs[:, ::-1]
        tot = float(ev_desc.sum())
        if tot <= 1e-18:
            r = 0
        else:
            cum = np.cumsum(ev_desc) / tot
            r = int(np.searchsorted(cum, self.var_retained)) + 1
            r = max(1, min(r, k_act - 1))
        self.rank_major_ = r
        v_min = vec_desc[:, r:]
        self.proj_minor_ = (v_min @ v_min.T).astype(np.float64)
        return self

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        assert self.active_ is not None and self.mu_ is not None and self.proj_minor_ is not None
        if len(windows) == 0:
            return np.empty(0, dtype=np.float32)
        if not bool(np.any(self.active_)):
            return np.zeros(len(windows), dtype=np.float32)
        raw64 = np.asarray(windows, dtype=np.float64)
        cen64 = raw64 - np.mean(raw64, axis=1, keepdims=True)
        xc = cen64[:, -1, self.active_] - self.mu_
        res = xc @ self.proj_minor_
        return np.linalg.norm(res, axis=-1).astype(np.float32)


def _pauc_er_05(te_s: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]]) -> float:
    if not segs or not np.any(y_tl == 0):
        return float("nan")
    nom = te_s[y_tl == 0]
    peaks = np.array([float(np.max(te_s[a:b])) for a, b in segs], dtype=np.float64)
    ys = [0.0] + [float(np.mean(peaks > float(np.quantile(nom, 1.0 - f, method="higher")))) for f in FPR_GRID]
    xs = np.array([0.0, *FPR_GRID], dtype=np.float64)
    i5 = int(np.searchsorted(xs, 0.05)) + 1
    return float(_TRAPZ(np.array(ys[:i5], dtype=np.float64), xs[:i5]) / 0.05)


def _eval_probe_scores(
    cal_s: np.ndarray,
    hold_s: np.ndarray,
    te_s: np.ndarray,
    nom_s: np.ndarray,
    y_tl: np.ndarray,
    *,
    compute_vus: bool = True,
) -> dict[str, float]:
    tau = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > tau).astype(np.int8)
    pos = y_tl > 0
    nom = ~pos
    segs = _fast_segs(y_tl)
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    er = float(np.mean([float(np.any(pred[a:b] > 0)) for a, b in segs])) if segs else float("nan")
    pt_rec = float(np.mean(pred[pos] > 0)) if np.any(pos) else float("nan")
    has_both = bool(np.any(pos) and np.any(nom))
    auroc = float(roc_auc_score(y_tl, te_s)) if has_both else float("nan")
    vus = compute_vus_metrics(y_tl, te_s, window_size=WIN_LEN) if (compute_vus and segs) else {"vus_pr": float("nan"), "vus_roc": float("nan")}
    return {
        "tau_cal005": tau,
        "event_recall": er,
        "point_recall": pt_rec,
        "baseline_far": float(np.mean(nom_s > tau)),
        "hold_fpr": float(np.mean(hold_s > tau)),
        "test_fpr": float(np.mean(pred[nom] > 0)) if np.any(nom) else float("nan"),
        "auroc": auroc,
        "vus_pr": float(vus["vus_pr"]),
        "vus_roc": float(vus["vus_roc"]),
        "pauc_er_05": _pauc_er_05(te_s, y_tl, segs),
        "f1": float(f1),
        "peak_ratio_to_tau": float(np.max(te_s[pos]) / max(tau, 1e-12)) if np.any(pos) else float("nan"),
    }


def _latent_eff_rank(det: QuotientZCA, tr64: np.ndarray) -> float:
    assert det.encoder is not None
    z_tr = det.encoder.encode_windows(tr64, WIN_LEN, strict_win_len=True).detach().cpu().to(torch.float64)
    zc = z_tr - z_tr.mean(dim=0)
    cov = (zc.T @ zc) / float(max(len(zc) - 1, 1))
    ev = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov + cov.T)), min=0.0).numpy()
    tot = float(ev.sum())
    if tot <= 1e-18:
        return 0.0
    p = ev[ev > 1e-18] / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _fit_quotient_suite(
    tr64: np.ndarray, k_ch: int, seed: int, device: torch.device,
    specs: tuple[tuple[str, int, str, bool, bool], ...],
) -> dict[str, tuple[QuotientZCA, float]]:
    """Fit unique `(epochs, precision_mode)` QuotientZCA models and share encoder/memory across flags."""
    base_models: dict[tuple[int, str], tuple[QuotientZCA, float]] = {}
    out: dict[str, tuple[QuotientZCA, float]] = {}
    for name, ep, pmode, _, _ in specs:
        key = (int(ep), str(pmode))
        if key not in base_models:
            det = QuotientZCA(
                input_dim=int(k_ch), win_len=WIN_LEN, reg=1e-3,
                precision_mode=pmode, scale_inputs=False,
            ).fit(tr64, seed=int(seed), epochs=int(ep), device=device)
            base_models[key] = (det, _latent_eff_rank(det, tr64))
        out[name] = base_models[key]
    return out


def _score_with_flags(det: QuotientZCA, windows: np.ndarray, *, per_sensor: bool, const_ch: bool) -> np.ndarray:
    prev_ps, prev_cc = det.per_sensor_check, det.detect_constant_channels
    try:
        det.per_sensor_check = bool(per_sensor)
        det.detect_constant_channels = bool(const_ch)
        return det.score_windows(windows, batch_size=SCORE_BATCH)
    finally:
        det.per_sensor_check = prev_ps
        det.detect_constant_channels = prev_cc


# --------------------------------------------------------------------------------------------
# Probe 1: Single-Sensor 8-Sigma 12-Step Fault Across Widths K = {9, 38, 86}
# --------------------------------------------------------------------------------------------
def run_probe_1_single_sensor(seeds: tuple[int, ...], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs: tuple[tuple[str, int, str, bool, bool], ...] = (
        ("QuotZCA_Ep6_Res", 6, "resolvent", False, False),
        ("QuotZCA_Ep1_Res", 1, "resolvent", False, False),
        ("QuotZCA_Ep0_Res", 0, "resolvent", False, False),
        ("QuotZCA_Ep6_Ridge", 6, "ridge", False, False),
        ("QuotZCA_Ep1_Ridge", 1, "ridge", False, False),
        ("QuotZCA_Ep0_Ridge", 0, "ridge", False, False),
        ("QuotZCA_Ep6_Res_PerSensor", 6, "resolvent", True, False),
        ("QuotZCA_Ep1_Res_PerSensor", 1, "resolvent", True, False),
        ("QuotZCA_Ep0_Res_PerSensor", 0, "resolvent", True, False),
        ("QuotZCA_Ep6_Ridge_PerSensor", 6, "ridge", True, False),
    )
    rows: list[dict[str, Any]] = []
    for k_ch in WIDTHS_ALL:
        for sd in seeds:
            tr_raw = generate_coupled_telemetry(T_TRAIN, k_ch, seed=sd * 1000 + k_ch * 10 + 1)
            tr64, cal64, hold64, mu, sd_sc = make_probe_split(tr_raw)
            te_nom = generate_coupled_telemetry(4000, k_ch, seed=sd * 1000 + k_ch * 10 + 2)
            te_flt = te_nom.copy()
            y = np.zeros(len(te_flt), dtype=np.int8)
            for ep_idx, t0 in enumerate((600, 1200, 1800, 2400, 3000)):
                ch = (ep_idx * 7 + sd) % k_ch
                te_flt[t0 : t0 + 12, ch] += 8.0
                y[t0 : t0 + 12] = 1
            nom64 = to_test_windows(te_nom, mu, sd_sc)
            flt64 = to_test_windows(te_flt, mu, sd_sc)
            y_tl = y[WIN_LEN - 1 :]

            models = _fit_quotient_suite(tr64, k_ch, sd, device, specs)
            for name, ep, pmode, ps_flag, cc_flag in specs:
                det, erank = models[name]
                cal_s = _score_with_flags(det, cal64, per_sensor=ps_flag, const_ch=cc_flag)
                hold_s = _score_with_flags(det, hold64, per_sensor=ps_flag, const_ch=cc_flag)
                nom_s = _score_with_flags(det, nom64, per_sensor=ps_flag, const_ch=cc_flag)
                flt_s = _score_with_flags(det, flt64, per_sensor=ps_flag, const_ch=cc_flag)
                met = _eval_probe_scores(cal_s, hold_s, flt_s, nom_s, y_tl, compute_vus=True)
                rows.append({"probe": "P1_single_sensor_8sig_12step", "k_channels": k_ch, "seed": sd, "model": name, "epochs": ep, "precision": pmode, "per_sensor": int(ps_flag), "eff_rank": erank, **met})

            for cname, ctrl in (("Ctrl_MaxAbsCentered", MaxAbsCenteredControl().fit(tr64)), ("Ctrl_MinorSubspacePCA", MinorSubspacePCAControl().fit(tr64))):
                met = _eval_probe_scores(ctrl.score_windows(cal64), ctrl.score_windows(hold64), ctrl.score_windows(flt64), ctrl.score_windows(nom64), y_tl, compute_vus=True)
                rows.append({"probe": "P1_single_sensor_8sig_12step", "k_channels": k_ch, "seed": sd, "model": cname, "epochs": -1, "precision": "classical", "per_sensor": 0, "eff_rank": float("nan"), **met})
            del models; gc.collect()

    df = pd.DataFrame(rows)
    num = [c for c in df.select_dtypes("number").columns if c not in ("k_channels", "seed", "epochs", "per_sensor")]
    agg = df.groupby(["k_channels", "model"], as_index=False)[num].mean().to_dict("records")
    return rows, agg


# --------------------------------------------------------------------------------------------
# Probe 2: 10-Sigma Single-Sensor Ramp Duration Sweep L = {64, 128, 256, 512, 1024, 2048}
# --------------------------------------------------------------------------------------------
def run_probe_2_ramp_sweep(seeds: tuple[int, ...], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs: tuple[tuple[str, int, str, bool, bool], ...] = (
        ("QuotZCA_Ep6_Res", 6, "resolvent", False, False),
        ("QuotZCA_Ep0_Res", 0, "resolvent", False, False),
        ("QuotZCA_Ep6_Ridge", 6, "ridge", False, False),
        ("QuotZCA_Ep6_Res_PerSensor", 6, "resolvent", True, False),
    )
    t_start = 600
    post_hold = 300
    rows: list[dict[str, Any]] = []
    for k_ch in RAMP_WIDTHS:
        for sd in seeds:
            tr_raw = generate_coupled_telemetry(T_TRAIN, k_ch, seed=sd * 1000 + k_ch * 10 + 1)
            tr64, cal64, hold64, mu, sd_sc = make_probe_split(tr_raw)
            models = _fit_quotient_suite(tr64, k_ch, sd, device, specs)
            ctrls = [
                ("Ctrl_MaxAbsCentered", MaxAbsCenteredControl().fit(tr64)),
                ("Ctrl_MinorSubspacePCA", MinorSubspacePCAControl().fit(tr64)),
            ]
            # Calibrate once per (k_ch, seed)
            taus: dict[str, float] = {}
            hold_fprs: dict[str, float] = {}
            for name, _, _, ps_flag, cc_flag in specs:
                det, _ = models[name]
                cs = _score_with_flags(det, cal64, per_sensor=ps_flag, const_ch=cc_flag)
                hs = _score_with_flags(det, hold64, per_sensor=ps_flag, const_ch=cc_flag)
                taus[name] = float(_rate_threshold(cs, 0.005))
                hold_fprs[name] = float(np.mean(hs > taus[name]))
            for cname, ctrl in ctrls:
                cs, hs = ctrl.score_windows(cal64), ctrl.score_windows(hold64)
                taus[cname] = float(_rate_threshold(cs, 0.005))
                hold_fprs[cname] = float(np.mean(hs > taus[cname]))

            max_t = t_start + max(RAMP_LENS) + post_hold
            nom_base = generate_coupled_telemetry(max_t, k_ch, seed=sd * 1000 + k_ch * 10 + 3)
            ch = int(sd % k_ch)
            for ramp_len in RAMP_LENS:
                t_len = t_start + ramp_len + post_hold
                x_nom = nom_base[:t_len]
                x_ramp = x_nom.copy()
                x_ramp[t_start : t_start + ramp_len, ch] += np.linspace(0.0, 10.0, ramp_len, endpoint=True)
                x_ramp[t_start + ramp_len :, ch] += 10.0
                nom64 = to_test_windows(x_nom, mu, sd_sc)
                rmp64 = to_test_windows(x_ramp, mu, sd_sc)
                i0 = t_start - (WIN_LEN - 1)
                i1 = i0 + ramp_len
                ip0 = i1 + WIN_LEN  # post-ramp settled plateau
                ip1 = len(rmp64)
                y_ramp_vs_pre = np.zeros(i1, dtype=np.int8)
                y_ramp_vs_pre[i0:i1] = 1

                def _record_ramp(mname: str, s_nom: np.ndarray, s_rmp: np.ndarray) -> None:
                    tau = taus[mname]
                    det_frac = float(np.mean(s_rmp[i0:i1] > tau))
                    base_far = float(np.mean(s_nom[i0:i1] > tau))
                    plat_frac = float(np.mean(s_rmp[ip0:ip1] > tau)) if ip1 > ip0 else float("nan")
                    plat_base = float(np.mean(s_nom[ip0:ip1] > tau)) if ip1 > ip0 else float("nan")
                    auroc = float(roc_auc_score(y_ramp_vs_pre, s_rmp[:i1]))
                    rows.append({
                        "probe": "P2_ramp_10sigma_sweep",
                        "k_channels": int(k_ch),
                        "seed": int(sd),
                        "ramp_len": int(ramp_len),
                        "slope_sigma_per_step": 10.0 / float(ramp_len),
                        "centered_endpoint_sigma": 10.0 * 31.5 / float(ramp_len),
                        "model": mname,
                        "tau_cal005": tau,
                        "hold_fpr": hold_fprs[mname],
                        "ramp_det_frac": det_frac,
                        "baseline_far": base_far,
                        "excess_det_frac": det_frac - base_far,
                        "post_ramp_plateau_det_frac": plat_frac,
                        "post_ramp_plateau_base_far": plat_base,
                        "ramp_auroc": auroc,
                        "ramp_peak_to_tau": float(np.max(s_rmp[i0:i1]) / max(tau, 1e-12)),
                        "ramp_mean_to_tau": float(np.mean(s_rmp[i0:i1]) / max(tau, 1e-12)),
                        "ramp_any_alarm": float(np.any(s_rmp[i0:i1] > tau)),
                        "baseline_any_alarm": float(np.any(s_nom[i0:i1] > tau)),
                    })

                for name, _, _, ps_flag, cc_flag in specs:
                    det, _ = models[name]
                    _record_ramp(name, _score_with_flags(det, nom64, per_sensor=ps_flag, const_ch=cc_flag), _score_with_flags(det, rmp64, per_sensor=ps_flag, const_ch=cc_flag))
                for cname, ctrl in ctrls:
                    _record_ramp(cname, ctrl.score_windows(nom64), ctrl.score_windows(rmp64))
            del models; gc.collect()

    df = pd.DataFrame(rows)
    num = [c for c in df.select_dtypes("number").columns if c not in ("k_channels", "seed", "ramp_len")]
    agg = df.groupby(["k_channels", "model", "ramp_len"], as_index=False)[num].mean().to_dict("records")
    return rows, agg


# --------------------------------------------------------------------------------------------
# Probe 3: Constant-Channel 0 -> 1 Flip at K = {9, 38, 86}
# --------------------------------------------------------------------------------------------
def run_probe_3_const_channel(seeds: tuple[int, ...], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs: tuple[tuple[str, int, str, bool, bool], ...] = (
        ("QuotZCA_Ep6_Before", 6, "resolvent", False, False),
        ("QuotZCA_Ep0_Before", 0, "resolvent", False, False),
        ("QuotZCA_Ep6_Ridge_Before", 6, "ridge", False, False),
        ("QuotZCA_Ep6_PerSensor_Before", 6, "resolvent", True, False),
        ("QuotZCA_Ep6_AfterConst", 6, "resolvent", False, True),
        ("QuotZCA_Ep6_PerSensor_AfterConst", 6, "resolvent", True, True),
    )
    rows: list[dict[str, Any]] = []
    for k_ch in WIDTHS_ALL:
        n_const = CONST_BY_WIDTH[k_ch]
        for sd in seeds:
            tr_raw = generate_coupled_telemetry(T_TRAIN, k_ch, seed=sd * 1000 + k_ch * 10 + 11, n_const=n_const)
            tr64, cal64, hold64, mu, sd_sc = make_probe_split(tr_raw)
            te_nom = generate_coupled_telemetry(4000, k_ch, seed=sd * 1000 + k_ch * 10 + 12, n_const=n_const)
            nom64 = to_test_windows(te_nom, mu, sd_sc)
            models = _fit_quotient_suite(tr64, k_ch, sd, device, specs)
            c_idx = k_ch - 1  # zero-variance training channel

            scenarios = [
                ("flip_12step", [(600, 12), (1200, 12), (1800, 12), (2400, 12), (3000, 12)]),
                ("flip_200step", [(600, 200), (1600, 200), (2600, 200)]),
            ]
            for sc_name, eps in scenarios:
                te_flt = te_nom.copy()
                y = np.zeros(len(te_flt), dtype=np.int8)
                for t0, dur in eps:
                    te_flt[t0 : t0 + dur, c_idx] = 1.0
                    y[t0 : t0 + dur] = 1
                flt64 = to_test_windows(te_flt, mu, sd_sc)
                y_tl = y[WIN_LEN - 1 :]
                segs = _fast_segs(y_tl)

                for name, ep, pmode, ps_flag, cc_flag in specs:
                    det, _ = models[name]
                    cs = _score_with_flags(det, cal64, per_sensor=ps_flag, const_ch=cc_flag)
                    hs = _score_with_flags(det, hold64, per_sensor=ps_flag, const_ch=cc_flag)
                    ns = _score_with_flags(det, nom64, per_sensor=ps_flag, const_ch=cc_flag)
                    fs = _score_with_flags(det, flt64, per_sensor=ps_flag, const_ch=cc_flag)
                    met = _eval_probe_scores(cs, hs, fs, ns, y_tl, compute_vus=True)
                    tau = met["tau_cal005"]
                    plat_hits = [int(np.sum(fs[a + WIN_LEN : b] > tau)) for a, b in segs if b > a + WIN_LEN]
                    plat_tot = [int(b - (a + WIN_LEN)) for a, b in segs if b > a + WIN_LEN]
                    met["plateau_recall_post64"] = float(sum(plat_hits) / sum(plat_tot)) if sum(plat_tot) > 0 else float("nan")
                    rows.append({"probe": "P3_const_channel_flip", "scenario": sc_name, "k_channels": k_ch, "n_const": n_const, "seed": sd, "model": name, "const_rule": int(cc_flag), **met})
            del models; gc.collect()

    df = pd.DataFrame(rows)
    num = [c for c in df.select_dtypes("number").columns if c not in ("k_channels", "n_const", "seed", "const_rule")]
    agg = df.groupby(["scenario", "k_channels", "model"], as_index=False)[num].mean().to_dict("records")
    return rows, agg


# --------------------------------------------------------------------------------------------
# Probe 4: Wide-Stream K > 32 Null-Space Probe (K = {38, 86})
# --------------------------------------------------------------------------------------------
def run_probe_4_nullspace(seeds: tuple[int, ...], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_specs: tuple[tuple[str, int, str], ...] = (
        ("QuotZCA_Ep6_Res", 6, "resolvent"),
        ("QuotZCA_Ep1_Res", 1, "resolvent"),
        ("QuotZCA_Ep0_Res", 0, "resolvent"),
        ("QuotZCA_Ep6_Ridge", 6, "ridge"),
    )
    rows: list[dict[str, Any]] = []
    for k_ch in (38, 86):
        for sd in seeds:
            tr_raw = generate_coupled_telemetry(T_TRAIN, k_ch, seed=sd * 1000 + k_ch * 10 + 21)
            tr64, cal64, hold64, mu, sd_sc = make_probe_split(tr_raw)
            te_nom = generate_coupled_telemetry(4000, k_ch, seed=sd * 1000 + k_ch * 10 + 22)
            nom64 = to_test_windows(te_nom, mu, sd_sc)
            ctrl_max = MaxAbsCenteredControl().fit(tr64)
            ctrl_pca = MinorSubspacePCAControl().fit(tr64)

            for bname, ep, pmode in base_specs:
                det = QuotientZCA(input_dim=k_ch, win_len=WIN_LEN, reg=1e-3, precision_mode=pmode, scale_inputs=False).fit(
                    tr64, seed=sd, epochs=ep, device=device
                )
                assert det.encoder is not None
                w_in = det.encoder.in_proj.weight.detach().cpu().to(torch.float64).squeeze(-1).numpy()  # (32, K)
                _, _, vt = np.linalg.svd(w_in, full_matrices=True)
                null_dim = int(k_ch - w_in.shape[0])
                v_unit = vt[-1].astype(np.float64)
                # Normalize so peak sensor amplitude is exact 8.0 sigma while staying strictly in ker(W_in)
                v_fault = (8.0 / max(float(np.max(np.abs(v_unit))), 1e-12)) * v_unit
                ker_err = float(np.linalg.norm(w_in @ v_fault))
                if ker_err > 1e-11:
                    raise AssertionError(f"Null-space vector failed orthogonality: ||W_in v||={ker_err:.3e}")

                te_flt = te_nom.copy()
                y = np.zeros(len(te_flt), dtype=np.int8)
                for t0 in (600, 1200, 1800, 2400, 3000):
                    te_flt[t0 : t0 + 12] += v_fault[None, :] * sd_sc[None, :]
                    y[t0 : t0 + 12] = 1
                flt64 = to_test_windows(te_flt, mu, sd_sc)
                y_tl = y[WIN_LEN - 1 :]

                # Evaluate latent-only vs latent + per-sensor check
                lat_nom = _score_with_flags(det, nom64, per_sensor=False, const_ch=False)
                lat_flt = _score_with_flags(det, flt64, per_sensor=False, const_ch=False)
                max_lat_diff = float(np.max(np.abs(lat_flt - lat_nom)))

                for ps_flag, tag in ((False, f"{bname}_LatentOnly"), (True, f"{bname}_WithPerSensor")):
                    cs = _score_with_flags(det, cal64, per_sensor=ps_flag, const_ch=False)
                    hs = _score_with_flags(det, hold64, per_sensor=ps_flag, const_ch=False)
                    ns = lat_nom if not ps_flag else _score_with_flags(det, nom64, per_sensor=True, const_ch=False)
                    fs = lat_flt if not ps_flag else _score_with_flags(det, flt64, per_sensor=True, const_ch=False)
                    met = _eval_probe_scores(cs, hs, fs, ns, y_tl, compute_vus=True)
                    rows.append({
                        "probe": "P4_wide_nullspace", "k_channels": k_ch, "null_dim": null_dim, "seed": sd,
                        "model": tag, "backbone": bname, "per_sensor": int(ps_flag),
                        "kernel_residual_l2": ker_err, "fault_l2_sigma": float(np.linalg.norm(v_fault)),
                        "fault_linf_sigma": float(np.max(np.abs(v_fault))),
                        "max_latent_score_diff": max_lat_diff, **met,
                    })

                if bname == "QuotZCA_Ep6_Res":
                    for cname, ctrl in (("Ctrl_MaxAbsCentered", ctrl_max), ("Ctrl_MinorSubspacePCA", ctrl_pca)):
                        met = _eval_probe_scores(ctrl.score_windows(cal64), ctrl.score_windows(hold64), ctrl.score_windows(flt64), ctrl.score_windows(nom64), y_tl, compute_vus=True)
                        rows.append({
                            "probe": "P4_wide_nullspace", "k_channels": k_ch, "null_dim": null_dim, "seed": sd,
                            "model": cname, "backbone": bname, "per_sensor": 0,
                            "kernel_residual_l2": ker_err, "fault_l2_sigma": float(np.linalg.norm(v_fault)),
                            "fault_linf_sigma": float(np.max(np.abs(v_fault))),
                            "max_latent_score_diff": max_lat_diff, **met,
                        })
                del det
            gc.collect()

    df = pd.DataFrame(rows)
    num = [c for c in df.select_dtypes("number").columns if c not in ("k_channels", "null_dim", "seed", "per_sensor")]
    agg = df.groupby(["k_channels", "model"], as_index=False)[num].mean().to_dict("records")
    return rows, agg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    ap.add_argument("--probes", nargs="+", choices=("p1", "p2", "p3", "p4", "all"), default=["all"])
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    todo = {"p1", "p2", "p3", "p4"} if "all" in args.probes else set(args.probes)
    t0 = time.perf_counter()
    print(f"[AUDIT-PROBES] device={device} seeds={seeds} probes={sorted(todo)}", flush=True)

    summary: dict[str, Any] = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "seeds": list(seeds),
            "win_len": WIN_LEN,
            "t_train": T_TRAIN,
            "n_fit": N_FIT,
            "cal_rule": "cal0.005",
        }
    }

    if "p1" in todo:
        r1, a1 = run_probe_1_single_sensor(seeds, device)
        atomic_write_csv(pd.DataFrame(r1), REPORTS / "quotient_audit_probes_p1_single_sensor.csv")
        summary["probe_1_single_sensor_8sig_12step"] = {"agg": a1, "n_rows": len(r1)}
        print(f"[P1] done ({len(r1)} rows, {time.perf_counter() - t0:.1f}s)", flush=True)

    if "p2" in todo:
        r2, a2 = run_probe_2_ramp_sweep(seeds, device)
        atomic_write_csv(pd.DataFrame(r2), REPORTS / "quotient_audit_probes_p2_ramp_sweep.csv")
        summary["probe_2_ramp_duration_sweep"] = {"agg": a2, "n_rows": len(r2)}
        print(f"[P2] done ({len(r2)} rows, {time.perf_counter() - t0:.1f}s)", flush=True)

    if "p3" in todo:
        r3, a3 = run_probe_3_const_channel(seeds, device)
        atomic_write_csv(pd.DataFrame(r3), REPORTS / "quotient_audit_probes_p3_const_channel.csv")
        summary["probe_3_const_channel_flip"] = {"agg": a3, "n_rows": len(r3)}
        print(f"[P3] done ({len(r3)} rows, {time.perf_counter() - t0:.1f}s)", flush=True)

    if "p4" in todo:
        r4, a4 = run_probe_4_nullspace(seeds, device)
        atomic_write_csv(pd.DataFrame(r4), REPORTS / "quotient_audit_probes_p4_nullspace.csv")
        summary["probe_4_wide_nullspace"] = {"agg": a4, "n_rows": len(r4)}
        print(f"[P4] done ({len(r4)} rows, {time.perf_counter() - t0:.1f}s)", flush=True)

    summary["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json = REPORTS / "quotient_audit_probes.json"
    atomic_write_json(_sanitize_json(summary), out_json)
    print(f"[AUDIT-PROBES] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
