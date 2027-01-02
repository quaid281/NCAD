#!/usr/bin/env python3
"""Controlled Transition-Fault Visibility Experiment (Track S + Track R).

Answers the referee question: "Does per-sensor competition separate healthy
regime returns from genuine faults, or does it merely suppress alarms during
transitions?"

Reuses the exact existing model classes, Phase-1/Phase-2 schedules, variance-
damping covariance filters, and strictly causal frozen tau_99.5 cutoffs across
6 matched models:
  1. CA-NeuralBTSP
  2. CA Single-Pop.
  3. Bounded Delta-Rule Control
  4. Bounded Delta-Rule + Per-Sensor Comp.
  5. H_sig-Clip
  6. Online LOO NLMS

Tracks:
  - Track S (Synthetic A->B->C->A, 10 seeds, K=8, t_ret=2800):
      Independent 50-step rollouts at Pre [2650,2700), During [2800,2850),
      and Post [2900,2950) under three pre-registered fault specs:
        * S_std   : existing moderate fault (ch3 +1.5, ch5 -1.3, ch6 +1.1)
        * S_mod   : 0.5x harder amplitude   (ch3 +0.75, ch5 -0.65, ch6 +0.55)
        * S_adv_C : Regime-C-aligned worst-case (ch3 -1.5, ch5 -1.3, ch6 +1.1)
  - Track R (Real Track-2 sharp switches, 11 disjoint switches across 5 datasets,
      3 seeds {42, 123, 456}):
      Deterministic X_tr-only channel selection (median-variance active
      continuous channel k* with sd_tr > 1e-3 and >2 unique values).
      Independent 50-step single-channel peer-breaking rollouts at Pre
      [t_ret-100, t_ret-50), During [t_ret, t_ret+50), and Post
      [t_ret+50, t_ret+100) at three fixed amplitudes:
        * R_3x     : +3.0 * sd_tr[k*]
        * R_4x     : +4.0 * sd_tr[k*]
        * R_4x_neg : -4.0 * sd_tr[k*]

Outputs:
  - reports/transition_fault_visibility.csv
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
import src.models  # noqa: F401
from src.models import (
    BoundedDeltaFWP,
    CellAutonomousNeuralBTSPModel,
    OnlineLOO_NLMS,
    TwoPopNeuralBTSPModel,
)
from src.models.btsp_audit_controls import (
    CASinglePopPlasticBTSP,
    _ca_single_pop_btsp_rollout_numba,
)
from src.models.ca_clipped_delta import (
    ca_clipped_delta_rollout_numba,
    fit_ca_clipped_delta_phase2,
    warmup_clipped_delta_kernels,
)
from src.models.neural_btsp import _build_whitener_from_residuals
from src.models.online_adaptive_baselines import _to_asinh

from scripts.run_btsp_r5_audit_fixes import _bounded_delta_comp_rollout_numba
from scripts.run_tnnls_r2_scale_and_regime import _build_multiregime_episodes
from scripts.tnnls_r10_review.eval_real_recurring_regimes import (
    build_episode_blocks,
    build_episode_roster,
    load_real_csv,
)
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er

OUT_CSV = ROOT / "reports" / "transition_fault_visibility.csv"

MODEL_ORDER: tuple[str, ...] = (
    "CA_NeuralBTSP",
    "CA_SinglePop",
    "BoundedDeltaFWP",
    "BoundedDeltaFWP_CompPerCh",
    "Hsig_Clip",
    "OnlineLOO_NLMS",
)

DISPLAY_NAMES: dict[str, str] = {
    "CA_NeuralBTSP": "CA-NeuralBTSP",
    "CA_SinglePop": "CA Single-Pop.",
    "BoundedDeltaFWP": "Bounded Delta-Rule Control",
    "BoundedDeltaFWP_CompPerCh": "Bounded Delta-Rule + Per-Sensor Comp.",
    "Hsig_Clip": "H_sig-Clip",
    "OnlineLOO_NLMS": "Online LOO NLMS",
}

SYNTH_FAULT_SPECS: tuple[tuple[str, dict[int, float]], ...] = (
    ("S_std", {3: 1.5, 5: -1.3, 6: 1.1}),
    ("S_mod", {3: 0.75, 5: -0.65, 6: 0.55}),
    ("S_adv_C", {3: -1.5, 5: -1.3, 6: 1.1}),
)

REAL_FAULT_SPECS: tuple[tuple[str, float], ...] = (
    ("R_3x", 3.0),
    ("R_4x", 4.0),
    ("R_4x_neg", -4.0),
)


@dataclass
class FittedSuite:
    """Frozen fitted models, covariance whiteners, and calibration cutoffs."""

    m_v1: TwoPopNeuralBTSPModel
    m_v2: CellAutonomousNeuralBTSPModel
    m_sp: CASinglePopPlasticBTSP
    m_bd: BoundedDeltaFWP
    m_nl: OnlineLOO_NLMS
    hc_params: dict[str, Any]
    wh_hc: dict[str, np.ndarray]
    wh_bd0: dict[str, np.ndarray]
    wh_bd2: dict[str, np.ndarray]
    tau_map: dict[str, float]


def _whiten_scores(d_eff: np.ndarray, wh: dict[str, np.ndarray]) -> np.ndarray:
    return np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)


def _fit_six_models(
    tr: np.ndarray,
    sel: np.ndarray,
    q: np.ndarray,
    cal: np.ndarray,
    seed: int,
    p1_dev: torch.device,
    p2_dev: torch.device,
    p1_p2_epochs: int = 1,
) -> FittedSuite:
    """Fit all 6 exact models on (tr, sel, q) and lock frozen tau_99.5 on cal."""
    k_ch = int(tr.shape[2])
    p2_cpu = torch.device("cpu")
    x_sel = sel[:, -1, :].astype(np.float32, copy=False)
    x_q = q[:, -1, :].astype(np.float32, copy=False)
    x_cal = cal[:, -1, :].astype(np.float32, copy=False)

    torch.manual_seed(seed)
    np.random.seed(seed)
    m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
    m_v1.fit_two_phase(tr, sel, q, p1_dev, p1_epochs=30, p2_epochs=p1_p2_epochs, seed=seed)

    torch.manual_seed(seed)
    np.random.seed(seed)
    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
    m_v2.fit_two_phase(tr, sel, q, p2_dev, p2_epochs=45, seed=seed, phase1_source=m_v1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    m_sp = CASinglePopPlasticBTSP(input_dim=k_ch).to(p2_dev)
    m_sp.fit_two_phase(tr, sel, q, p2_dev, p2_epochs=45, seed=seed, phase1_source=m_v1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    m_bd = BoundedDeltaFWP(input_dim=k_ch).to(p2_dev)
    m_bd.fit_two_phase(tr, sel, q, p2_dev, p2_epochs=45, seed=seed, phase1_source=m_v1)

    with torch.inference_mode():
        enc_sel = m_v1._encode_ca3_batched(x_sel)
        enc_q = m_v1._encode_ca3_batched(x_q)
        enc_cal = m_v1._encode_ca3_batched(x_cal)

    empty_blk = (
        np.zeros((0, k_ch), np.float64),
        np.zeros((0, k_ch), np.float64),
        np.zeros((0, k_ch, m_v1.d_ca3), np.float64),
    )
    ys, ybs, _ = enc_sel
    warm_s = min(16, len(ys) // 4)
    sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
    enc_hc = {"sel": enc_sel, "q": enc_q, "cal": enc_cal, "hold": empty_blk, "te": empty_blk}
    hc_params, _ = fit_ca_clipped_delta_phase2(
        m_v1, k_ch, m_v1.d_ca3, sig_np, enc_hc, float(m_v1.telemetry_["p1_val_mse"]),
        p2_cpu, seed, drive_scale=float(m_v1.w_max), per_ch_eta=False, per_ch_theta=False,
    )
    d_hc_sel = ca_clipped_delta_rollout_numba(
        np.ascontiguousarray(enc_sel[0], np.float64),
        np.ascontiguousarray(enc_sel[1], np.float64),
        np.ascontiguousarray(enc_sel[2], np.float64),
        hc_params["lam_d"], hc_params["lam_p"], hc_params["lam_e"],
        hc_params["eta"], hc_params["theta"], hc_params["rho"],
        hc_params["w_max"], hc_params["drive_scale"], False,
    )[0]
    d_hc_q = ca_clipped_delta_rollout_numba(
        np.ascontiguousarray(enc_q[0], np.float64),
        np.ascontiguousarray(enc_q[1], np.float64),
        np.ascontiguousarray(enc_q[2], np.float64),
        hc_params["lam_d"], hc_params["lam_p"], hc_params["lam_e"],
        hc_params["eta"], hc_params["theta"], hc_params["rho"],
        hc_params["w_max"], hc_params["drive_scale"], False,
    )[0]
    wh_hc = _build_whitener_from_residuals([d_hc_sel, d_hc_q], gain_floor=0.0)

    eta_bd, rho_bd = m_bd._eta_rho_float()
    enc_bd_sel = m_bd.backbone._encode_ca3_batched(x_sel)
    enc_bd_q = m_bd.backbone._encode_ca3_batched(x_q)
    ds0, _ = _bounded_delta_comp_rollout_numba(*enc_bd_sel, eta_bd, rho_bd, m_bd.w_max, 0)
    dq0, _ = _bounded_delta_comp_rollout_numba(*enc_bd_q, eta_bd, rho_bd, m_bd.w_max, 0)
    wh_bd0 = _build_whitener_from_residuals([ds0, dq0], gain_floor=0.0)
    ds2, _ = _bounded_delta_comp_rollout_numba(*enc_bd_sel, eta_bd, rho_bd, m_bd.w_max, 2)
    dq2, _ = _bounded_delta_comp_rollout_numba(*enc_bd_q, eta_bd, rho_bd, m_bd.w_max, 2)
    wh_bd2 = _build_whitener_from_residuals([ds2, dq2], gain_floor=0.0)

    m_nl = OnlineLOO_NLMS(input_dim=k_ch)
    m_nl.fit(tr, sel, q)

    suite = FittedSuite(
        m_v1=m_v1, m_v2=m_v2, m_sp=m_sp, m_bd=m_bd, m_nl=m_nl,
        hc_params=hc_params, wh_hc=wh_hc, wh_bd0=wh_bd0, wh_bd2=wh_bd2, tau_map={},
    )
    cal_scores = _score_sequence(suite, x_cal)
    suite.tau_map = {m: float(_rate_threshold(cal_scores[m], 0.005)) for m in MODEL_ORDER}
    return suite


def _score_sequence(suite: FittedSuite, x_2d: np.ndarray) -> dict[str, np.ndarray]:
    """Run independent strictly causal rollouts for all 6 frozen models on x_2d [T, K]."""
    x_f32 = np.ascontiguousarray(x_2d, dtype=np.float32)
    with torch.inference_mode():
        enc_v2 = suite.m_v2.backbone._encode_ca3_batched(x_f32)
        enc_v1 = suite.m_v1._encode_ca3_batched(x_f32)
        enc_bd = suite.m_bd.backbone._encode_ca3_batched(x_f32)

    assert suite.m_v2._whiten_pl is not None
    d_ca = suite.m_v2._rollout_np(*enc_v2, enable_plasticity=True)[0]
    sc_ca = _whiten_scores(d_ca, suite.m_v2._whiten_pl)

    lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, wi_sp, bi_sp = suite.m_sp._params_np()
    d_sp = _ca_single_pop_btsp_rollout_numba(
        np.ascontiguousarray(enc_v2[0], np.float64),
        np.ascontiguousarray(enc_v2[2], np.float64),
        wi_sp, bi_sp, lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, suite.m_sp.w_bound_, True,
    )[0]
    assert suite.m_sp._whiten is not None
    sc_sp = _whiten_scores(d_sp, suite.m_sp._whiten)

    eta_bd, rho_bd = suite.m_bd._eta_rho_float()
    d_bd0 = _bounded_delta_comp_rollout_numba(*enc_bd, eta_bd, rho_bd, suite.m_bd.w_max, 0)[0]
    d_bd2 = _bounded_delta_comp_rollout_numba(*enc_bd, eta_bd, rho_bd, suite.m_bd.w_max, 2)[0]
    sc_bd0 = _whiten_scores(d_bd0, suite.wh_bd0)
    sc_bd2 = _whiten_scores(d_bd2, suite.wh_bd2)

    hp = suite.hc_params
    d_hc = ca_clipped_delta_rollout_numba(
        np.ascontiguousarray(enc_v1[0], np.float64),
        np.ascontiguousarray(enc_v1[1], np.float64),
        np.ascontiguousarray(enc_v1[2], np.float64),
        hp["lam_d"], hp["lam_p"], hp["lam_e"],
        hp["eta"], hp["theta"], hp["rho"],
        hp["w_max"], hp["drive_scale"], False,
    )[0]
    sc_hc = _whiten_scores(d_hc, suite.wh_hc)

    assert suite.m_nl.x_mu_ is not None and suite.m_nl.x_sd_ is not None and suite.m_nl._whiten is not None
    d_nl = suite.m_nl._run_residuals(_to_asinh(x_f32, suite.m_nl.x_mu_, suite.m_nl.x_sd_), suite.m_nl.selected_hp_)[0]
    sc_nl = _whiten_scores(d_nl, suite.m_nl._whiten)

    return {
        "CA_NeuralBTSP": sc_ca,
        "CA_SinglePop": sc_sp,
        "BoundedDeltaFWP": sc_bd0,
        "BoundedDeltaFWP_CompPerCh": sc_bd2,
        "Hsig_Clip": sc_hc,
        "OnlineLOO_NLMS": sc_nl,
    }


def _auroc_binary(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC = P(pos > neg) + 0.5 * P(pos == neg)."""
    p = np.asarray(pos_scores, dtype=np.float64).ravel()
    n = np.asarray(neg_scores, dtype=np.float64).ravel()
    if p.size == 0 or n.size == 0:
        return float("nan")
    gt = np.sum(p[:, None] > n[None, :])
    eq = np.sum(p[:, None] == n[None, :])
    return float((gt + 0.5 * eq) / float(p.size * n.size))


def _single_event_pauc05(fault_seg: np.ndarray, healthy_win: np.ndarray) -> float:
    """Exact full-sweep event-level pAUC@5% of 1 fault peak vs healthy_win."""
    comb = np.concatenate([healthy_win, fault_seg]).astype(np.float64)
    y = np.concatenate([np.zeros(len(healthy_win), dtype=np.int8), np.ones(len(fault_seg), dtype=np.int8)])
    segs = [(len(healthy_win), len(healthy_win) + len(fault_seg))]
    return float(exact_pauc_er(comb, y, segs, max_fprs=(0.05,))["exact_pauc_05"])


def _compute_window_metrics(
    sc_h: np.ndarray,
    sc_pre: np.ndarray,
    sc_dur: np.ndarray,
    sc_post: np.ndarray,
    tau: float,
    t_ret: int,
    pre_span: tuple[int, int],
    dur_span: tuple[int, int],
    post_span: tuple[int, int],
) -> dict[str, float]:
    """Compute all transition-fault visibility, attenuation, and separation metrics."""
    inv_tau = 1.0 / max(float(tau), 1e-6)
    h_ret100 = sc_h[t_ret : t_ret + 100].astype(np.float64)
    h_ret50 = sc_h[dur_span[0] : dur_span[1]].astype(np.float64)
    h_retfull = sc_h[t_ret : min(len(sc_h), t_ret + 850)].astype(np.float64)

    out: dict[str, float] = {
        "tau_995": float(tau),
        "healthy_ret100_fpr": float(np.mean(h_ret100 > tau)),
        "healthy_ret50_fpr": float(np.mean(h_ret50 > tau)),
        "healthy_ret100_peak_norm": float(np.max(h_ret100) * inv_tau),
        "healthy_ret50_peak_norm": float(np.max(h_ret50) * inv_tau),
        "healthy_pre50_peak_norm": float(np.max(sc_h[pre_span[0] : pre_span[1]]) * inv_tau),
        "healthy_post50_peak_norm": float(np.max(sc_h[post_span[0] : post_span[1]]) * inv_tau),
    }

    peaks: dict[str, float] = {}
    for lbl, arr, (s0, s1) in (
        ("pre", sc_pre, pre_span),
        ("dur", sc_dur, dur_span),
        ("post", sc_post, post_span),
    ):
        # Strictly causal prefix check: score before fault onset must match healthy rollout bit-for-bit.
        if s0 > 0 and float(np.max(np.abs(arr[:s0] - sc_h[:s0]))) != 0.0:
            raise AssertionError(f"Prefix leakage detected before {lbl} fault onset {s0}.")
        seg = arr[s0:s1].astype(np.float64)
        al = seg > tau
        hits = np.flatnonzero(al)
        det = hits.size > 0
        pk = float(np.max(seg))
        peaks[lbl] = pk
        out[f"{lbl}_er"] = 1.0 if det else 0.0
        out[f"{lbl}_delay"] = float(hits[0]) if det else float("nan")
        out[f"{lbl}_pt_rec"] = float(np.mean(al))
        out[f"{lbl}_peak_norm"] = float(pk * inv_tau)

    h50_pk = float(np.max(h_ret50))
    h100_pk = float(np.max(h_ret100))
    f_dur = sc_dur[dur_span[0] : dur_span[1]].astype(np.float64)
    out.update({
        "dur_vs_healthy50_peak_ratio": float(peaks["dur"] / max(h50_pk, 1e-6)),
        "dur_vs_healthy100_peak_ratio": float(peaks["dur"] / max(h100_pk, 1e-6)),
        "dur_vs_pre_peak_ratio": float(peaks["dur"] / max(peaks["pre"], 1e-6)),
        "dur_vs_post_peak_ratio": float(peaks["dur"] / max(peaks["post"], 1e-6)),
        "dur_peak_beats_h50": 1.0 if peaks["dur"] > h50_pk else 0.0,
        "dur_peak_beats_h100": 1.0 if peaks["dur"] > h100_pk else 0.0,
        "dur_evt_auroc_h100": _auroc_binary(np.array([peaks["dur"]]), h_ret100),
        "dur_evt_pauc05_h100": _single_event_pauc05(f_dur, h_ret100),
        "dur_evt_pauc05_hfull": _single_event_pauc05(f_dur, h_retfull),
        "dur_step_auroc_h50": _auroc_binary(f_dur, h_ret50),
    })
    return out


def select_track_r_channel(x_tr_2d: np.ndarray) -> tuple[int, float]:
    """Deterministic X_tr-only selection: median-variance active continuous channel."""
    tr64 = x_tr_2d.astype(np.float64)
    sd = tr64.std(axis=0)
    n_uniq = np.array([len(np.unique(tr64[:, k])) for k in range(tr64.shape[1])])
    cand = np.where((sd > 1e-3) & (n_uniq > 2))[0]
    if cand.size == 0:
        cand = np.where(sd > 1e-3)[0]
    if cand.size == 0:
        raise ValueError("No active non-constant channel found in X_tr.")
    order = sorted(cand.tolist(), key=lambda k: (float(sd[k]), int(k)))
    k_star = int(order[len(order) // 2])
    return k_star, float(sd[k_star])


def verify_causality_and_stock_parity(p1_dev: torch.device, p2_cpu: torch.device) -> dict[str, Any]:
    """Verify exact 0.0 prefix invariance under +100 future shock on Track S and Track R."""
    checks: dict[str, Any] = {}

    # Track S smoke check (seed 0, t_cut = 2825 inside return transition)
    ep0 = _build_multiregime_episodes(0)
    suite_s = _fit_six_models(ep0["tr"], ep0["sel"], ep0["q"], ep0["cal"], 42, p1_dev, p1_dev, p1_p2_epochs=45)
    x_s = ep0["abcab"][:3800, 0, :].copy()
    t_cut_s = 2825
    x_s_sh = x_s.copy()
    x_s_sh[t_cut_s:, :] += 100.0
    sc_s0, sc_s1 = _score_sequence(suite_s, x_s), _score_sequence(suite_s, x_s_sh)
    diffs_s = {m: float(np.max(np.abs(sc_s0[m][:t_cut_s] - sc_s1[m][:t_cut_s]))) for m in MODEL_ORDER}
    if max(diffs_s.values()) != 0.0:
        raise AssertionError(f"Track S causality violation: {diffs_s}")

    # Verify stock score_block parity
    x_s_3d = x_s[:, None, :]
    parity = {
        "CA_NeuralBTSP": float(np.max(np.abs(sc_s0["CA_NeuralBTSP"] - suite_s.m_v2.score_block(x_s_3d, True)[0]))),
        "CA_SinglePop": float(np.max(np.abs(sc_s0["CA_SinglePop"] - suite_s.m_sp.score_block(x_s_3d, True)[0]))),
        "BoundedDeltaFWP": float(np.max(np.abs(sc_s0["BoundedDeltaFWP"] - suite_s.m_bd.score_block(x_s_3d)[0]))),
        "OnlineLOO_NLMS": float(np.max(np.abs(sc_s0["OnlineLOO_NLMS"] - suite_s.m_nl.score_block(x_s_3d)[0]))),
    }
    if max(parity.values()) > 1e-6:
        raise AssertionError(f"Stock score_block parity failed: {parity}")
    checks["track_s_max_prefix_diff"] = max(diffs_s.values())
    checks["stock_parity_max_diff"] = max(parity.values())
    del suite_s

    # Track R smoke check (SMD_spl_m1_8, seed 42, t_cut = r_off + 25)
    sp = next(s for s in build_episode_roster() if s.episode_id == "SMD_spl_m1_8")
    x_full, y_full, _ = load_real_csv(sp.rel_path)
    blk = build_episode_blocks(sp, x_full, y_full)
    suite_r = _fit_six_models(blk["tr"], blk["sel"], blk["q"], blk["cal"], 42, p1_dev, p2_cpu, p1_p2_epochs=1)
    x_r = blk["ev"][:, 0, :].copy()
    t_cut_r = int(blk["r_off"] + 25)
    x_r_sh = x_r.copy()
    x_r_sh[t_cut_r:, :] += 100.0
    sc_r0, sc_r1 = _score_sequence(suite_r, x_r), _score_sequence(suite_r, x_r_sh)
    diffs_r = {m: float(np.max(np.abs(sc_r0[m][:t_cut_r] - sc_r1[m][:t_cut_r]))) for m in MODEL_ORDER}
    if max(diffs_r.values()) != 0.0:
        raise AssertionError(f"Track R causality violation: {diffs_r}")
    checks["track_r_max_prefix_diff"] = max(diffs_r.values())
    del suite_r, x_full, y_full
    return checks


def run_track_s(n_seeds: int, device: torch.device) -> tuple[list[dict[str, Any]], float]:
    """Run Track S (Synthetic A->B->C->A, 10 seeds, K=8, t_ret=2800)."""
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    t_ret = 2800
    pre_span, dur_span, post_span = (t_ret - 150, t_ret - 100), (t_ret, t_ret + 50), (t_ret + 100, t_ret + 150)

    for sd in range(n_seeds):
        ep = _build_multiregime_episodes(sd)
        m_seed = 42 + sd
        suite = _fit_six_models(ep["tr"], ep["sel"], ep["q"], ep["cal"], m_seed, device, device, p1_p2_epochs=45)
        x_base = ep["abcab"][:3800, 0, :].copy()
        sc_h = _score_sequence(suite, x_base)

        for spec_name, deltas in SYNTH_FAULT_SPECS:
            x_pre, x_dur, x_post = x_base.copy(), x_base.copy(), x_base.copy()
            for ch, dv in deltas.items():
                x_pre[pre_span[0] : pre_span[1], ch] += dv
                x_dur[dur_span[0] : dur_span[1], ch] += dv
                x_post[post_span[0] : post_span[1], ch] += dv
            sc_pre = _score_sequence(suite, x_pre)
            sc_dur = _score_sequence(suite, x_dur)
            sc_post = _score_sequence(suite, x_post)

            for m in MODEL_ORDER:
                met = _compute_window_metrics(
                    sc_h[m], sc_pre[m], sc_dur[m], sc_post[m],
                    suite.tau_map[m], t_ret, pre_span, dur_span, post_span,
                )
                rows.append({
                    "track": "Track_S",
                    "fault_spec": spec_name,
                    "dataset": "Synthetic_K8",
                    "episode_id": f"synth_seed_{sd:02d}",
                    "seed": int(m_seed),
                    "model": m,
                    "display_name": DISPLAY_NAMES[m],
                    "k_channels": 8,
                    "t_ret": t_ret,
                    "fault_channels": ",".join(f"ch{c}:{v:+.2f}" for c, v in deltas.items()),
                    "fault_amp_mult": 1.0 if spec_name != "S_mod" else 0.5,
                    **met,
                })
        del suite
        print(f"[TRACK-S seed {sd + 1:2d}/{n_seeds}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return rows, float(time.perf_counter() - t0)


def run_track_r(seeds: tuple[int, ...], dev_gpu: torch.device) -> tuple[list[dict[str, Any]], float]:
    """Run Track R (Real Track-2 sharp switches, 11 disjoint switches, 3 seeds)."""
    t0 = time.perf_counter()
    dev_cpu = torch.device("cpu")
    roster = [s for s in build_episode_roster() if s.track == "real_block_spliced"]
    rows: list[dict[str, Any]] = []

    for idx, sp in enumerate(roster, start=1):
        x_full, y_full, cols = load_real_csv(sp.rel_path)
        blk = build_episode_blocks(sp, x_full, y_full)
        k_ch = int(blk["tr"].shape[2])
        t_ret = int(blk["r_off"])
        k_star, sd_star = select_track_r_channel(blk["tr"][:, 0, :])
        pre_span, dur_span, post_span = (t_ret - 100, t_ret - 50), (t_ret, t_ret + 50), (t_ret + 50, t_ret + 100)
        ep_dev = dev_gpu if k_ch >= 64 else dev_cpu
        x_base = blk["ev"][:, 0, :].copy()

        for sd in seeds:
            suite = _fit_six_models(blk["tr"], blk["sel"], blk["q"], blk["cal"], int(sd), dev_gpu, ep_dev, p1_p2_epochs=1)
            sc_h = _score_sequence(suite, x_base)

            for spec_name, mult in REAL_FAULT_SPECS:
                delta = float(mult * sd_star)
                x_pre, x_dur, x_post = x_base.copy(), x_base.copy(), x_base.copy()
                x_pre[pre_span[0] : pre_span[1], k_star] += delta
                x_dur[dur_span[0] : dur_span[1], k_star] += delta
                x_post[post_span[0] : post_span[1], k_star] += delta
                sc_pre = _score_sequence(suite, x_pre)
                sc_dur = _score_sequence(suite, x_dur)
                sc_post = _score_sequence(suite, x_post)

                for m in MODEL_ORDER:
                    met = _compute_window_metrics(
                        sc_h[m], sc_pre[m], sc_dur[m], sc_post[m],
                        suite.tau_map[m], t_ret, pre_span, dur_span, post_span,
                    )
                    rows.append({
                        "track": "Track_R",
                        "fault_spec": spec_name,
                        "dataset": sp.dataset,
                        "episode_id": sp.episode_id,
                        "seed": int(sd),
                        "model": m,
                        "display_name": DISPLAY_NAMES[m],
                        "k_channels": k_ch,
                        "t_ret": t_ret,
                        "fault_channels": f"ch{k_star}({cols[k_star]}):{mult:+.1f}sd({delta:+.4g})",
                        "fault_amp_mult": float(mult),
                        **met,
                    })
            del suite

        print(
            f"[TRACK-R {idx:2d}/{len(roster)}] {sp.episode_id:18s} K={k_ch:2d} "
            f"k*={k_star:2d}({cols[k_star][:12]}) sd={sd_star:.3g} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del x_full, y_full
        gc.collect()

    return rows, float(time.perf_counter() - t0)


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if aa.size < 2:
        return float("nan"), float("nan")
    diff = aa - bb
    pv = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return float(np.mean(diff)), pv


def _verify_reference_parity(df: pd.DataFrame) -> None:
    """Verify exact healthy-return parity against existing saved reference artifacts."""
    pf_path = ROOT / "reports" / "btsp_postfix_switching_companions.json"
    t3_path = ROOT / "reports" / "btsp_t3_switching_seeded.json"
    r10_path = ROOT / "reports" / "tnnls_r10_real_recurring_regimes.csv"

    print("\n=== REFERENCE PARITY CHECK (MATCHED HEALTHY RETURNS) ===")
    if pf_path.exists() and t3_path.exists():
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        t3 = json.loads(t3_path.read_text(encoding="utf-8"))
        sub_s = df[(df["track"] == "Track_S") & (df["fault_spec"] == "S_std")]
        ref_map = {r["model"]: r["return_a_burst100_fpr_mean"] for r in pf["abcab_5800"]["aggregate_stats"]}
        ref_map["OnlineLOO_NLMS"] = next(
            r["return_a_burst100_fpr_mean"] for r in t3["abcab_5800"]["aggregate_stats"] if r["model"] == "OnlineLOO_NLMS"
        )
        for m in MODEL_ORDER:
            got = float(sub_s[sub_s["model"] == m]["healthy_ret100_fpr"].mean())
            ref = float(ref_map[m])
            print(f"  Track_S {m:26s}: got={100*got:5.2f}% vs ref={100*ref:5.2f}% (diff={abs(got-ref):.2e})")

    if r10_path.exists():
        r10 = pd.read_csv(r10_path)
        r10_t2 = r10[r10["track"] == "real_block_spliced"]
        sub_r = df[(df["track"] == "Track_R") & (df["fault_spec"] == "R_4x")]
        for m in MODEL_ORDER:
            if m == "Hsig_Clip":
                continue
            got = float(sub_r[sub_r["model"] == m].groupby("episode_id")["healthy_ret100_fpr"].mean().mean())
            ref = float(r10_t2[r10_t2["model"] == m].groupby("episode_id")["return_a_burst100_fpr"].mean().mean())
            print(f"  Track_R {m:26s}: got={100*got:5.2f}% vs ref={100*ref:5.2f}% (diff={abs(got-ref):.2e})")


def print_summary_tables(df: pd.DataFrame) -> None:
    """Print seed-averaged per-episode summary tables and paired Wilcoxon tests."""
    for (track, spec), g in df.groupby(["track", "fault_spec"], sort=True):
        # Average seeds within each independent unit (episode_id) before aggregation & Wilcoxon tests.
        ep = g.groupby(["dataset", "episode_id", "model"], as_index=False).mean(numeric_only=True)
        n_units = int(ep["episode_id"].nunique())
        print(f"\n================ {track} | {spec} (n={n_units} independent units) ================")
        hdr = (
            f"{'Model':38s} {'H100%':>6s} {'PreER':>6s} {'DurER':>6s} {'PstER':>6s} "
            f"{'PreDl':>6s} {'DurDl':>6s} {'PstDl':>6s} {'H50Pk':>6s} {'PrePk':>6s} {'DurPk':>6s} "
            f"{'D/H50':>6s} {'D/Pre':>6s} {'pAUC5':>6s} {'EvAUC':>6s} {'ChAUC':>6s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for m in MODEL_ORDER:
            gm = ep[ep["model"] == m]
            coh_auc = _auroc_binary(gm["dur_peak_norm"].to_numpy(), gm["healthy_ret50_peak_norm"].to_numpy())
            print(
                f"{DISPLAY_NAMES[m]:38s} "
                f"{100*gm['healthy_ret100_fpr'].mean():6.2f} "
                f"{100*gm['pre_er'].mean():6.1f} "
                f"{100*gm['dur_er'].mean():6.1f} "
                f"{100*gm['post_er'].mean():6.1f} "
                f"{gm['pre_delay'].mean():6.2f} "
                f"{gm['dur_delay'].mean():6.2f} "
                f"{gm['post_delay'].mean():6.2f} "
                f"{gm['healthy_ret50_peak_norm'].mean():6.2f} "
                f"{gm['pre_peak_norm'].mean():6.2f} "
                f"{gm['dur_peak_norm'].mean():6.2f} "
                f"{gm['dur_vs_healthy50_peak_ratio'].mean():6.2f} "
                f"{gm['dur_vs_pre_peak_ratio'].mean():6.2f} "
                f"{gm['dur_evt_pauc05_h100'].mean():6.3f} "
                f"{gm['dur_evt_auroc_h100'].mean():6.3f} "
                f"{coh_auc:6.3f}"
            )

        # Paired two-sided Wilcoxon contrasts
        print("  Paired Wilcoxon (two-sided, seed-averaged per unit):")
        piv = {
            col: ep.pivot(index="episode_id", columns="model", values=col)
            for col in (
                "healthy_ret100_fpr", "dur_er", "dur_vs_healthy50_peak_ratio",
                "dur_vs_pre_peak_ratio", "dur_evt_pauc05_h100", "dur_evt_auroc_h100",
            )
        }
        pairs = [
            ("CA_NeuralBTSP", "BoundedDeltaFWP"),
            ("CA_NeuralBTSP", "CA_SinglePop"),
            ("CA_NeuralBTSP", "OnlineLOO_NLMS"),
            ("BoundedDeltaFWP_CompPerCh", "BoundedDeltaFWP"),
            ("CA_NeuralBTSP", "Hsig_Clip"),
        ]
        for cand, base in pairs:
            parts = []
            for col, tag in (
                ("healthy_ret100_fpr", "dH100"),
                ("dur_er", "dDurER"),
                ("dur_vs_healthy50_peak_ratio", "dD/H50"),
                ("dur_vs_pre_peak_ratio", "dD/Pre"),
                ("dur_evt_pauc05_h100", "dpAUC5"),
            ):
                d_mean, pv = _paired_wilcoxon(piv[col][cand].to_numpy(float), piv[col][base].to_numpy(float))
                parts.append(f"{tag}={d_mean:+.3f}(p={pv:.4f})")
            print(f"    {cand:25s} vs {base:16s}: " + " | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled transition-fault visibility experiment.")
    parser.add_argument("--synth-seeds", type=int, default=10)
    parser.add_argument("--real-seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--skip-track-s", action="store_true")
    parser.add_argument("--skip-track-r", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")
    warmup_clipped_delta_kernels()

    print(f"[INIT] device={dev_gpu}, warming up causality & stock-parity smoke check...", flush=True)
    t_caus = time.perf_counter()
    caus = verify_causality_and_stock_parity(dev_gpu, dev_cpu)
    caus_sec = time.perf_counter() - t_caus
    print(f"[CAUSALITY PASSED] {caus} ({caus_sec:.1f}s)", flush=True)

    all_rows: list[dict[str, Any]] = []
    sec_s, sec_r = 0.0, 0.0
    if not args.skip_track_s:
        rows_s, sec_s = run_track_s(args.synth_seeds, dev_gpu)
        all_rows.extend(rows_s)
        atomic_write_csv(pd.DataFrame(all_rows), OUT_CSV)

    if not args.skip_track_r:
        rows_r, sec_r = run_track_r(tuple(args.real_seeds), dev_gpu)
        all_rows.extend(rows_r)

    df_all = (
        pd.DataFrame(all_rows)
        .sort_values(["track", "fault_spec", "dataset", "episode_id", "seed", "model"])
        .reset_index(drop=True)
    )
    atomic_write_csv(df_all, OUT_CSV)

    _verify_reference_parity(df_all)
    print_summary_tables(df_all)

    tot_sec = time.perf_counter() - t_start
    print(
        f"\n[DONE] Saved {len(df_all)} rows -> {OUT_CSV} | "
        f"wall_total={tot_sec:.1f}s (causality={caus_sec:.1f}s, Track_S={sec_s:.1f}s, Track_R={sec_r:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
