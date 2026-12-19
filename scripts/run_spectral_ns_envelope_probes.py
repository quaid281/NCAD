#!/usr/bin/env python3
"""Suite 2 Controlled Synthetic Operating Envelope & Step-Transition Benchmark (5 seeds).

Evaluates 6 detectors under the exact 5-block `S=64` protocol on a reproducible 9-channel
coupled multi-frequency telemetry generator across 5 seeds `{42, 123, 456, 7, 2024}`:
  - `SpectralNS_ShockOnly`
  - `SpectralNS_Max`
  - `BrenierFlow_ShockOnly`
  - `HelmholtzFluid_ShockOnly`
  - `Classical_SpectralH1_Max`
  - `MeanSub_Linear`

Two controlled probes address Reviewer Major Concerns 3 and 4:
  - Probe A (3-Category Anomaly Operating Envelope — Major Concern 3):
      (i)  `A1_TransientShock`      : short-duration 8-step zero-mean dynamic shocks
      (ii) `A2_OscillatoryCoupling` : sustained 128-step zero-DC frequency/phase-coupling faults
      (iii)`A3_DCShift_5sigma`      : persistent 300-step `+5 sigma` DC level-shift faults
      (iv) `A4_DCShift_10sigma`     : persistent 300-step `+10 sigma` DC level-shift faults
      Reports both event-level onset recall (`ER`), interior plateau recall (`plateau_recall`),
      and pointwise `Pt-F1` / `PR-AUC` / `pA@5` / `pA@1` / `tFPR` to quantify onset detection
      versus plateau suppression honestly.

  - Probe B (Benign In-Window Step & Gradual Ramp Transitions — Major Concern 4):
      1. Pure benign step transitions `c in {1, 2, 5, 10, 15}` sigma, logging exact score-to-cutoff
         ratios `S(tau_0) / tau_cal` at window positions `tau_0 in {0, 8, 16, 32, 48, 56, 60}`,
         peak ratio `max(S / tau_cal)`, false-alarm steps per transition (`total`, `in_64`, `post_64`),
         and settling time until `S(t) <= tau_cal` for 16 consecutive steps.
      2. Gradual benign ramps (`+15 sigma` over `L_ramp in {64, 256, 512, 1024}` steps followed by
         a 400-step steady hold), logging peak ratio, false-alarm steps during ramp & post-ramp hold,
         and post-ramp settling time.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.data.data_loader import DataLoader
from src.models.fluid_ad import (
    BrenierFlowAD,
    HelmholtzFluidNet,
    SpectralNSOperatorAD,
    TailMatchedUnion,
    extract_classical_spectral_h1,
    score_split_blocks,
)
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    _stride_cap,
    compute_safe_scaler,
    extract_model_observables,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)

from scripts.run_laminar_paired_benchmarks import S, W
from scripts.run_spectral_ns_reviewer_ablations import MeanSubLinearAD
from scripts.tnnls_revision.common_eval import (
    _rate_threshold,
    _series,
    atomic_write_csv,
    atomic_write_json,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456, 7, 2024)
K_CHANNELS = 9
T_TRAIN_NOM = 8000
STEP_AMPS = (1.0, 2.0, 5.0, 10.0, 15.0)
TAU0_GRID = (60, 56, 48, 32, 16, 8, 0)
RAMP_LENS = (64, 256, 512, 1024)
POST_HORIZON = 400
SETTLE_STREAK = 16

MODEL_ORDER = (
    "SpectralNS_ShockOnly",
    "SpectralNS_Max",
    "BrenierFlow_ShockOnly",
    "HelmholtzFluid_ShockOnly",
    "Classical_SpectralH1_Max",
    "MeanSub_Linear",
)


def _plant_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed deterministic 9-channel coupled physical mixing matrices (shared across all splits)."""
    rng = np.random.default_rng(202601)
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(K_CHANNELS, K_CHANNELS)))
    a_osc = q_mat[:6, :]  # (6, 9) orthonormal rows mixing 3 harmonic pairs
    a_nl = q_mat[6, :]  # (9,) nonlinear cross-mode coupling vector
    a_ar = q_mat[7:, :]  # (2, 9) correlated AR(1) background projection
    return a_osc.astype(np.float64), a_nl.astype(np.float64), a_ar.astype(np.float64)


def _calibrate_nominal_scale() -> np.ndarray:
    """Compute fixed per-channel nominal std on a long reference realization so +c == +c sigma."""
    x_ref = _raw_nominal_series(40_000, seed=99991)
    sd = np.std(x_ref, axis=0, keepdims=True)
    return np.maximum(sd, 1e-4)


def _raw_nominal_series(n_steps: int, seed: int) -> np.ndarray:
    a_osc, a_nl, a_ar = _plant_matrices()
    rng = np.random.default_rng(int(seed))
    t = np.arange(n_steps, dtype=np.float64)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=3)

    c1, s1 = np.cos(2.0 * math.pi * t / 64.0 + ph[0]), np.sin(2.0 * math.pi * t / 64.0 + ph[0])
    c2, s2 = np.cos(2.0 * math.pi * t / 24.0 + ph[1]), np.sin(2.0 * math.pi * t / 24.0 + ph[1])
    c3, s3 = np.cos(2.0 * math.pi * t / 11.0 + ph[2]), np.sin(2.0 * math.pi * t / 11.0 + ph[2])
    z_osc = np.stack([0.85 * c1, 0.85 * s1, 0.65 * c2, 0.65 * s2, 0.45 * c3, 0.45 * s3], axis=1)
    nl_term = 0.22 * (c1 * s2)[:, None] * a_nl[None, :]

    # 2-mode correlated smooth AR(1) background (vectorized innovation + recurrence)
    ar_lat = np.zeros((n_steps, 2), dtype=np.float64)
    innov = rng.normal(0.0, 0.22, size=(n_steps, 2))
    for i in range(1, n_steps):
        ar_lat[i] = 0.85 * ar_lat[i - 1] + innov[i]

    noise = rng.normal(0.0, 0.14, size=(n_steps, K_CHANNELS))
    return z_osc @ a_osc + nl_term + ar_lat @ a_ar + noise


NOM_SCALE = _calibrate_nominal_scale()


def generate_nominal_telemetry(n_steps: int, seed: int) -> np.ndarray:
    """Generate unit-variance 9-channel coupled multi-frequency nominal telemetry."""
    return (_raw_nominal_series(n_steps, seed) / NOM_SCALE).astype(np.float32)


def _make_probe_a_streams(seed: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build the 4 Probe A test streams (transient shocks, sustained oscillatory, +5/+10 DC shifts)."""
    out: list[tuple[str, np.ndarray, np.ndarray]] = []

    # (i) Short-duration 8-step zero-mean transient shocks (5 episodes)
    x1 = generate_nominal_telemetry(3500, seed=seed * 100 + 11)
    y1 = np.zeros(len(x1), dtype=np.int64)
    burst = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)[:, None]
    for idx_ep, t0 in enumerate((600, 1200, 1800, 2400, 3000)):
        chs = [(idx_ep * 2 + j) % K_CHANNELS for j in range(3)]
        x1[t0 : t0 + 8, chs] += 4.0 * burst
        y1[t0 : t0 + 8] = 1
    out.append(("A1_TransientShock", x1, y1))

    # (ii) Sustained 128-step zero-DC oscillatory frequency & phase-coupling faults (5 episodes)
    x2 = generate_nominal_telemetry(4100, seed=seed * 100 + 22)
    y2 = np.zeros(len(x2), dtype=np.int64)
    u = np.arange(128, dtype=np.float32)
    # Exact zero-mean sustained high-frequency & anti-phase coupling anomaly across 4 channels
    w_a = np.sin(2.0 * math.pi * u / 6.4)
    w_b = np.cos(2.0 * math.pi * u / 6.4)
    w_a = (w_a - w_a.mean()).astype(np.float32)
    w_b = (w_b - w_b.mean()).astype(np.float32)
    for idx_ep, t0 in enumerate((600, 1300, 2000, 2700, 3400)):
        c0 = (idx_ep * 2) % K_CHANNELS
        chs = [(c0 + j) % K_CHANNELS for j in range(4)]
        # Break nominal inter-channel phase lock + inject sustained zero-DC mismatched oscillation
        x2[t0 : t0 + 128, chs[0]] += 2.2 * w_a
        x2[t0 : t0 + 128, chs[1]] -= 2.2 * w_a
        x2[t0 : t0 + 128, chs[2]] += 2.2 * w_b
        x2[t0 : t0 + 128, chs[3]] -= 2.2 * w_b
        y2[t0 : t0 + 128] = 1
    out.append(("A2_OscillatoryCoupling", x2, y2))

    # (iii) Persistent 300-step DC level-shift faults (+5 sigma and +10 sigma, 4 episodes each)
    for tag, amp, s_off in (("A3_DCShift_5sigma", 5.0, 33), ("A4_DCShift_10sigma", 10.0, 44)):
        x3 = generate_nominal_telemetry(4600, seed=seed * 100 + s_off)
        y3 = np.zeros(len(x3), dtype=np.int64)
        for t0 in (600, 1600, 2600, 3600):
            x3[t0 : t0 + 300, :] += float(amp)
            y3[t0 : t0 + 300] = 1
        out.append((tag, x3, y3))

    return out


class FrozenDetectorBundle:
    """Holds frozen trained models, scalers, TailMatchedUnion scorers, and cal0.005 cutoffs for one seed."""

    def __init__(self, seed: int, device: torch.device) -> None:
        self.seed = int(seed)
        self.device = device
        train_nom = generate_nominal_telemetry(T_TRAIN_NOM, seed=seed * 100 + 1)
        dummy_te = generate_nominal_telemetry(W + 64, seed=seed * 100 + 2)
        self.sp = _split_nominal_5block_post(train_nom, dummy_te)

        # Match exact `_standardize_arrays` moments on `train[:n_fit]`
        n_tot = len(train_nom)
        n_val = int(n_tot * 0.35)
        n_tr = n_tot - n_val
        offset_va = max(416, int(n_tot * 0.22))
        n_fit = n_tr - offset_va
        tr64 = train_nom[:n_fit].astype(np.float64, copy=False)
        self.pre_mu = tr64.mean(0)
        sd_arr = tr64.std(0)
        self.pre_sc = np.where(sd_arr < 1e-8, 1.0, np.maximum(sd_arr, 0.01))

        tr_sub = slice_trailing(_stride_cap(self.sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
        val_src = self.sp["val_mon_w"] if len(self.sp["val_mon_w"]) > 0 else self.sp["tr_w"][-max(1, len(self.sp["tr_w"]) // 10) :]
        val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
        self.mean_tr, self.std_tr = compute_safe_scaler(tr_sub)
        splits, self.n_cal_w = slice_post_blocks(self.sp["post_w"], self.sp["te_w"], self.sp, TRAIL_LEN)

        # Train the 4 neural/linear architectures once per seed
        self.models: dict[str, torch.nn.Module] = {}
        self.scorers: dict[str, TailMatchedUnion] = {}
        self.va_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.tau_cal: dict[str, float] = {}
        self.n_params: dict[str, int] = {}

        def _fit_one(key: str, mod: torch.nn.Module, extra_fit: Any = None) -> dict[str, dict[str, np.ndarray]]:
            mod = mod.to(device)
            mod.set_scaler(self.mean_tr, self.std_tr)  # type: ignore[operator]
            train_fluid_model(mod, tr_sub, val_sub, seed=int(seed), device=device)
            if extra_fit is not None:
                extra_fit(mod)
            self.models[key] = mod
            return {k: extract_model_observables(mod, splits[k], device) for k in ("sel", "q", "va")}

        torch.manual_seed(int(seed))
        obs_sns = _fit_one("SpectralNS", SpectralNSOperatorAD(K_CHANNELS, s_len=TRAIL_LEN))
        torch.manual_seed(int(seed))
        obs_bre = _fit_one("BrenierFlow", BrenierFlowAD(K_CHANNELS, s_len=TRAIL_LEN))
        torch.manual_seed(int(seed))
        obs_hlm = _fit_one(
            "HelmholtzFluid",
            HelmholtzFluidNet(K_CHANNELS),
            extra_fit=lambda m: m.fit_forcing_whitener(tr_sub, device=device),
        )
        torch.manual_seed(int(seed))
        obs_lin = _fit_one("MeanSub_Linear", MeanSubLinearAD(K_CHANNELS, s_len=TRAIL_LEN))
        obs_cls = {k: extract_classical_spectral_h1(splits[k], self.mean_tr, self.std_tr, TRAIL_LEN) for k in ("sel", "q", "va")}

        arm_specs = [
            ("SpectralNS_ShockOnly", "SpectralNS", obs_sns, {"fusion": "max", "use_clamp": True, "mode": "shock_only"}),
            ("SpectralNS_Max", "SpectralNS", obs_sns, {"fusion": "max", "use_clamp": True, "mode": "both"}),
            ("BrenierFlow_ShockOnly", "BrenierFlow", obs_bre, {"fusion": "max", "use_clamp": True, "mode": "shock_only"}),
            ("HelmholtzFluid_ShockOnly", "HelmholtzFluid", obs_hlm, {"fusion": "max", "use_clamp": True, "mode": "shock_only"}),
            ("Classical_SpectralH1_Max", None, obs_cls, {"fusion": "max", "use_clamp": True, "mode": "both"}),
            ("MeanSub_Linear", "MeanSub_Linear", obs_lin, {"fusion": "max", "use_clamp": True, "mode": "shock_only"}),
        ]
        self.arm_backbone: dict[str, str | None] = {}
        for arm_name, bb_key, obs_map, cfg in arm_specs:
            self.arm_backbone[arm_name] = bb_key
            self.n_params[arm_name] = int(sum(p.numel() for p in self.models[bb_key].parameters())) if bb_key else 0
            sc = TailMatchedUnion(**cfg).fit(obs_map["sel"]["shock"], obs_map["q"]["shock"], obs_map["sel"]["state"], obs_map["q"]["state"])
            self.scorers[arm_name] = sc
            va_cal = sc.score(obs_map["va"]["shock"][: self.n_cal_w], obs_map["va"]["state"][: self.n_cal_w])
            va_hld = sc.score(obs_map["va"]["shock"][self.n_cal_w :], obs_map["va"]["state"][self.n_cal_w :])
            va_sc = np.concatenate([va_cal, va_hld], axis=0).astype(np.float32)
            v_s, _, _ = _series((va_sc, va_sc[:1]), self.sp["len_va"], W, "trailing")
            h_s = len(v_s) // 2
            c_, h_ = v_s[:h_s], v_s[h_s + S :]
            self.va_series[arm_name] = (c_, h_)
            self.tau_cal[arm_name] = float(_rate_threshold(c_, 0.005))

    def score_test_stream(self, x_test: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Standardize `x_test` with frozen training moments and return trailing score series per arm."""
        te_s = ((x_test.astype(np.float64, copy=False) - self.pre_mu) / self.pre_sc).astype(np.float32)
        te_w = slice_trailing(DataLoader.create_windows(te_s, W, step=1, copy=False), TRAIL_LEN)
        bb_obs: dict[str, dict[str, np.ndarray]] = {
            k: extract_model_observables(m, te_w, self.device) for k, m in self.models.items()
        }
        cls_obs = extract_classical_spectral_h1(te_w, self.mean_tr, self.std_tr, TRAIL_LEN)

        scores_tl: dict[str, np.ndarray] = {}
        tm_ref: np.ndarray | None = None
        for arm_name in MODEL_ORDER:
            bb_key = self.arm_backbone[arm_name]
            obs_te = bb_obs[bb_key] if bb_key is not None else cls_obs
            te_sc = self.scorers[arm_name].score(obs_te["shock"], obs_te["state"]).astype(np.float32)
            _, t_s, tm = _series((te_sc[:1], te_sc), W, len(x_test), "trailing")
            scores_tl[arm_name] = t_s
            tm_ref = tm
        assert tm_ref is not None
        return scores_tl, tm_ref

    def close(self) -> None:
        self.models.clear()
        gc.collect()


def _settling_time(scores_post: np.ndarray, tau: float, streak: int = SETTLE_STREAK) -> tuple[int, bool]:
    """Return `(settling_steps, permanently_saturated)`: first lag `d` with `streak` consecutive steps `<= tau`."""
    below = scores_post <= tau
    n = len(below)
    if n < streak:
        return (0, False) if np.all(below) else (n, True)
    # Vectorized sliding-window sum of consecutive below-threshold steps
    cs = np.concatenate([[0], np.cumsum(below.astype(np.int32))])
    win_ok = (cs[streak:] - cs[:-streak]) == streak
    hits = np.flatnonzero(win_ok)
    if hits.size == 0:
        return int(n), True
    return int(hits[0]), False


def _eval_probe_a_seed(bundle: FrozenDetectorBundle, rows: list[dict[str, Any]]) -> None:
    """Run Probe A (3-category anomaly operating envelope) for one seed."""
    for sc_name, x_te, y_te in _make_probe_a_streams(bundle.seed):
        scores_tl, tm = bundle.score_test_stream(x_te)
        y_tl = y_te[tm]
        segs = _fast_segs(y_tl)
        for arm_name in MODEL_ORDER:
            t_s = scores_tl[arm_name]
            c_, h_ = bundle.va_series[arm_name]
            tau_c = bundle.tau_cal[arm_name]
            ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))

            # Separate onset (first 64 steps) vs interior plateau (steps 64..end) recall at cal0.005
            onset_hits, plat_tp, plat_tot = [], 0, 0
            for a, b in segs:
                on_end = min(b, a + S)
                onset_hits.append(1.0 if np.any(t_s[a:on_end] > tau_c) else 0.0)
                if b > a + S:
                    plat_tp += int(np.sum(t_s[a + S : b] > tau_c))
                    plat_tot += int(b - (a + S))
            onset_er = float(np.mean(onset_hits)) if onset_hits else float("nan")
            plateau_rec = float(plat_tp / plat_tot) if plat_tot > 0 else float("nan")

            meta = {
                "probe": "ProbeA",
                "scenario": sc_name,
                "seed": int(bundle.seed),
                "n_params": int(bundle.n_params[arm_name]),
                "tau_cal005": float(tau_c),
                "exact_pauc_05": float(ep["exact_pauc_05"]),
                "exact_pauc_01": float(ep["exact_pauc_01"]),
                "onset_er_cal005": onset_er,
                "plateau_recall_cal005": plateau_rec,
            }
            eval_curve_and_rules(meta, arm_name, c_, h_, t_s, y_tl, segs, int(bundle.seed), rows, include_spot=True)


def _eval_probe_b_seed(
    bundle: FrozenDetectorBundle,
    step_rows: list[dict[str, Any]],
    ramp_rows: list[dict[str, Any]],
) -> None:
    """Run Probe B (benign in-window steps & gradual ramps) for one seed."""
    # 1. Pure benign steps c in {1, 2, 5, 10, 15} sigma at t_step = 600, post horizon = 400
    t_step = 600
    t_len_step = t_step + POST_HORIZON + 64
    x_base_step = generate_nominal_telemetry(t_len_step, seed=bundle.seed * 100 + 77)
    base_scores, tm_step = bundle.score_test_stream(x_base_step)
    offset_step = int(np.flatnonzero(tm_step)[0])  # raw index 319 -> score index 0
    idx_step = t_step - offset_step

    for c_amp in STEP_AMPS:
        x_st = x_base_step.copy()
        x_st[t_step:, :] += float(c_amp)
        sc_st, _ = bundle.score_test_stream(x_st)
        for arm_name in MODEL_ORDER:
            tau = max(bundle.tau_cal[arm_name], 1e-6)
            s_post = sc_st[arm_name][idx_step : idx_step + POST_HORIZON]
            s_nom_post = base_scores[arm_name][idx_step : idx_step + POST_HORIZON]
            ratios = s_post / tau
            settle_steps, sat = _settling_time(s_post, tau)

            # Exact residual difference from paired unperturbed stream at t >= t_step + 63 (tau_0 = 0)
            post64_max_abs_shift_err = float(np.max(np.abs(s_post[S - 1 :] - s_nom_post[S - 1 :])))

            row: dict[str, Any] = {
                "probe": "ProbeB_Step",
                "seed": int(bundle.seed),
                "model": arm_name,
                "step_sigma": float(c_amp),
                "tau_cal005": float(tau),
                "max_score_to_cutoff": float(np.max(ratios)),
                "fa_steps_total_400": int(np.sum(s_post > tau)),
                "fa_steps_in_64": int(np.sum(s_post[:S] > tau)),
                "fa_steps_post_64": int(np.sum(s_post[S:] > tau)),
                "post64_fpr": float(np.mean(s_post[S:] > tau)),
                "settling_steps": int(settle_steps),
                "permanently_saturated": int(sat),
                "post64_max_abs_shift_err": post64_max_abs_shift_err,
            }
            for tau0 in TAU0_GRID:
                lag = (S - 1) - int(tau0)  # tau0=60->lag 3, tau0=56->lag 7, ..., tau0=0->lag 63
                row[f"ratio_tau0_{tau0:02d}"] = float(s_post[lag] / tau)
            step_rows.append(row)

    # 2. Gradual benign ramps: +15 sigma over L_ramp in {64, 256, 512, 1024} steps + 400-step steady hold
    t_ramp = 600
    max_len_ramp = t_ramp + max(RAMP_LENS) + POST_HORIZON + 64
    x_base_ramp = generate_nominal_telemetry(max_len_ramp, seed=bundle.seed * 100 + 88)
    for l_ramp in RAMP_LENS:
        t_tot = t_ramp + l_ramp + POST_HORIZON + 32
        x_rmp = x_base_ramp[:t_tot].copy()
        ramp_profile = np.linspace(0.0, 15.0, l_ramp, dtype=np.float32)[:, None]
        x_rmp[t_ramp : t_ramp + l_ramp, :] += ramp_profile
        x_rmp[t_ramp + l_ramp :, :] += 15.0
        sc_rmp, tm_r = bundle.score_test_stream(x_rmp)
        off_r = int(np.flatnonzero(tm_r)[0])
        i_start = t_ramp - off_r
        i_end = i_start + l_ramp
        for arm_name in MODEL_ORDER:
            tau = max(bundle.tau_cal[arm_name], 1e-6)
            s_during = sc_rmp[arm_name][i_start:i_end]
            s_after = sc_rmp[arm_name][i_end : i_end + POST_HORIZON]
            settle_after, sat_after = _settling_time(s_after, tau)
            ramp_rows.append({
                "probe": "ProbeB_Ramp",
                "seed": int(bundle.seed),
                "model": arm_name,
                "ramp_sigma": 15.0,
                "ramp_len": int(l_ramp),
                "tau_cal005": float(tau),
                "max_ratio_during_ramp": float(np.max(s_during / tau)),
                "max_ratio_post_ramp": float(np.max(s_after / tau)),
                "fa_steps_during_ramp": int(np.sum(s_during > tau)),
                "fa_rate_during_ramp": float(np.mean(s_during > tau)),
                "fa_steps_post_ramp_400": int(np.sum(s_after > tau)),
                "fa_rate_post_ramp": float(np.mean(s_after > tau)),
                "fa_steps_total": int(np.sum(s_during > tau) + np.sum(s_after > tau)),
                "settling_steps_after_ramp": int(settle_after),
                "permanently_saturated": int(sat_after),
            })


def summarize_and_save(
    probe_a_rows: list[dict[str, Any]],
    step_rows: list[dict[str, Any]],
    ramp_rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
    out_csv: Path,
    out_json: Path,
) -> None:
    df_a = pd.DataFrame(probe_a_rows)
    df_s = pd.DataFrame(step_rows)
    df_r = pd.DataFrame(ramp_rows)

    # Save tidy combined CSV (all Probe A + Probe B rows with explicit `probe` column)
    df_all = pd.concat([df_a, df_s, df_r], ignore_index=True)
    atomic_write_csv(df_all, out_csv)

    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    payload: dict[str, Any] = {
        "meta": {
            "seeds": list(seeds),
            "k_channels": K_CHANNELS,
            "t_train_nom": T_TRAIN_NOM,
            "trail_len": TRAIL_LEN,
            "step_amps_sigma": list(STEP_AMPS),
            "tau0_grid": list(TAU0_GRID),
            "ramp_lens": list(RAMP_LENS),
            "post_horizon": POST_HORIZON,
            "settle_streak": SETTLE_STREAK,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "probe_a": {},
        "probe_b_steps": [],
        "probe_b_ramps": [],
    }

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)

    # Probe A summaries (cal0.005, SPOT, posthoc_f01)
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    for rule in ("cal0.005", "SPOT", "posthoc_f01"):
        sub = df_a[df_a["rule"] == rule].drop(columns=["pr_auc"], errors="ignore").merge(
            spot_pr, on=["scenario", "seed", "model"], how="left"
        )
        cols = [
            "event_recall", "onset_er_cal005", "plateau_recall_cal005", "f1", "precision", "recall",
            "pr_auc", "pauc_er_05", "pauc_er_01", "exact_pauc_05", "test_fpr", "hold_fpr", "mean_delay",
        ]
        cols = [c for c in cols if c in sub.columns]
        g = sub.groupby(["scenario", "model"], as_index=False)[cols].mean()
        g["m_ord"] = g["model"].map(order)
        g = g.sort_values(["scenario", "m_ord"]).drop(columns=["m_ord"])
        payload["probe_a"][rule] = g.to_dict("records")
        if rule == "cal0.005":
            print("\n=== PROBE A: 3-CATEGORY ANOMALY OPERATING ENVELOPE (cal0.005, 5-seed mean) ===")
            show = ["scenario", "model", "event_recall", "onset_er_cal005", "plateau_recall_cal005", "f1", "pr_auc", "pauc_er_05", "test_fpr", "mean_delay"]
            print(g[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    # Probe B Step summaries
    s_cols = [
        "max_score_to_cutoff", "fa_steps_total_400", "fa_steps_in_64", "fa_steps_post_64",
        "post64_fpr", "settling_steps", "permanently_saturated", "post64_max_abs_shift_err",
        *[f"ratio_tau0_{t0:02d}" for t0 in TAU0_GRID],
    ]
    g_s = df_s.groupby(["step_sigma", "model"], as_index=False)[s_cols].mean()
    g_s["m_ord"] = g_s["model"].map(order)
    g_s = g_s.sort_values(["step_sigma", "m_ord"]).drop(columns=["m_ord"])
    payload["probe_b_steps"] = g_s.to_dict("records")
    print("\n=== PROBE B1: BENIGN STEP TRANSITIONS (5-seed mean, post-horizon=400) ===")
    show_s = ["step_sigma", "model", "max_score_to_cutoff", "fa_steps_in_64", "fa_steps_post_64", "settling_steps", "permanently_saturated", "ratio_tau0_56", "ratio_tau0_32", "ratio_tau0_00"]
    print(g_s[show_s].to_string(index=False, float_format=lambda x: f"{x:.3f}" if math.isfinite(x) else "nan"))

    # Probe B Ramp summaries
    r_cols = [
        "max_ratio_during_ramp", "max_ratio_post_ramp", "fa_steps_during_ramp", "fa_rate_during_ramp",
        "fa_steps_post_ramp_400", "fa_rate_post_ramp", "fa_steps_total", "settling_steps_after_ramp",
        "permanently_saturated",
    ]
    g_r = df_r.groupby(["ramp_len", "model"], as_index=False)[r_cols].mean()
    g_r["m_ord"] = g_r["model"].map(order)
    g_r = g_r.sort_values(["ramp_len", "m_ord"]).drop(columns=["m_ord"])
    payload["probe_b_ramps"] = g_r.to_dict("records")
    print("\n=== PROBE B2: GRADUAL BENIGN RAMPS (+15 sigma, 5-seed mean) ===")
    show_r = ["ramp_len", "model", "max_ratio_during_ramp", "fa_steps_during_ramp", "fa_rate_during_ramp", "fa_steps_post_ramp_400", "settling_steps_after_ramp", "permanently_saturated"]
    print(g_r[show_r].to_string(index=False, float_format=lambda x: f"{x:.3f}" if math.isfinite(x) else "nan"))

    atomic_write_json(payload, out_json)
    print(f"\nSaved CSV -> {out_csv}\nSaved JSON -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="Run 1-seed smoke test.")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--out-csv", type=Path, default=ROOT / "reports" / "spectralns_envelope_probes.csv")
    ap.add_argument("--out-json", type=Path, default=ROOT / "reports" / "spectralns_envelope_probes.json")
    args = ap.parse_args()

    seeds = (int(args.seeds[0]),) if args.smoke else tuple(int(s) for s in args.seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    probe_a_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    ramp_rows: list[dict[str, Any]] = []

    for i, sd in enumerate(seeds, start=1):
        ts = time.perf_counter()
        bundle = FrozenDetectorBundle(sd, device)
        _eval_probe_a_seed(bundle, probe_a_rows)
        _eval_probe_b_seed(bundle, step_rows, ramp_rows)
        bundle.close()
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        print(f"[ENV-PROBE {i}/{len(seeds)}] seed={sd} done in {time.perf_counter() - ts:.1f}s (total {time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)

    out_csv = ROOT / "reports" / "_smoke_spectralns_envelope_probes.csv" if args.smoke else args.out_csv
    out_json = ROOT / "reports" / "_smoke_spectralns_envelope_probes.json" if args.smoke else args.out_json
    summarize_and_save(probe_a_rows, step_rows, ramp_rows, seeds, out_csv, out_json)
    if args.smoke:
        out_csv.unlink(missing_ok=True)
        out_json.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
