#!/usr/bin/env python3
"""IEEE TNNLS Reviewer Mechanism Probes (Issues 1, 2, 4 & Priorities 2, 3, 4, 5).

Executes 4 mechanism experiments without modifying ``src/models/``:
  1. Signed-residual competition-gate cancellation audit & nonnegative energy /
     hard-argmin scoring comparison on Pooled-35 (``act11 + rem24``, seed 42).
  2. Controlled synthetic ``A -> B -> A -> Fault`` stability-plasticity study
     (K=8 nonlinear cross-channel regimes, 10 seeds, 9 models, figure-ready CSV).
  3. Extended ``T=6000`` ramp-to-saturation & internal ``|V_d|>theta`` vs.
     whitened somatic ``s_t>tau_99.5`` crossing verification.
  4. Soft plateau-gate leakage audit, hard zero-deadzone spike-corruption &
     ``act11`` gate test, and ``(k_plat, eta_scale)`` sensitivity sweep.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from numba import njit
import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

OUT_JSON = ROOT / "reports" / "tnnls_rev_mechanism_probes.json"
OUT_ABA_CSV = ROOT / "reports" / "tnnls_rev_aba_trajectories.csv"
OUT_RAMP_CSV = ROOT / "reports" / "tnnls_rev_ramp_saturation.csv"


@njit(cache=True)
def _eval_gate(val: float, theta: float, k_plat: float, gate_mode: int, shift: float) -> float:
    """Plateau gate: 0=soft sigmoid, 1=hard zero-deadzone tanh, 2=shifted sigmoid."""
    if gate_mode == 1:
        ex = val - theta
        return float(np.tanh(k_plat * ex)) if ex > 0.0 else 0.0
    z = k_plat * (val - (theta + shift if gate_mode == 2 else theta))
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


@njit(cache=True)
def _milstein_row_update(
    w_row: np.ndarray, e_row: np.ndarray, b_val: float, qk: float, eta_k: float, one_m_rho: float, w_max: float
) -> tuple[float, float, float]:
    """In-place Milstein-Magee update for one channel row; returns ``(new_b, row_max_w, row_sq)``."""
    esq = 1.0
    for d in range(len(e_row)):
        esq += e_row[d] * e_row[d]
    inv_esq, rmax, rsq = eta_k / esq, 0.0, 0.0
    for d in range(len(e_row)):
        drv, wdec = qk * e_row[d] * inv_esq, one_m_rho * w_row[d]
        ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
        am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
        wn = wdec + (w_max - wdec) * ap - (w_max + wdec) * am
        w_row[d] = wn
        rsq += wn * wn
        rmax = max(rmax, abs(wn))
    drvb, bdec = qk * inv_esq, one_m_rho * b_val
    apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
    amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
    bn = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb
    return bn, max(rmax, abs(bn)), rsq + bn * bn


@njit(cache=True)
def _v1_probe_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray, lam_d: np.ndarray, lam_p: float,
    lam_e: np.ndarray, eta: float, theta: float, rho: float, w_max: float,
    enable_plasticity: bool, k_plat: float = 4.0, gate_mode: int = 0, theta_shift: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Parameterized mirror of ``_btsp_rollout_numba`` exposing ``mix_g`` and ``dy_pl``."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
    vd, q, b_btsp = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
    d_eff_out, vd_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    d_pl_out, dy_pl_out, mix_g_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch)), np.empty(n_steps)
    max_w, max_wfro, plat_sum, plat_cnt, one_m_p, one_m_rho = 0.0, 0.0, 0.0, 0, 1.0 - lam_p, 1.0 - rho

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        d_st_row, d_pl_row = np.empty(k_ch, dtype=np.float64), np.empty(k_ch, dtype=np.float64)
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            d_st_row[k], d_pl_row[k], dy_pl_out[t, k] = dst, dpl, dot_w
            n_st += dst * dst
            n_pl += dpl * dpl
        z_mix = 6.0 * (n_st - n_pl)
        mix_g = 1.0 if z_mix > 40.0 else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
        mix_g_out[t] = mix_g
        vd_sq = 0.0
        for k in range(k_ch):
            deff = (1.0 - mix_g) * d_st_row[k] + mix_g * d_pl_row[k]
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k] = deff, v, d_pl_row[k]
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if enable_plasticity and eta > 0.0 and t > 4:
            g_plat = _eval_gate(np.sqrt(vd_sq / float(k_ch) + 1e-6), theta, k_plat, gate_mode, theta_shift)
            plat_sum += g_plat
            plat_cnt += 1
            w_sq = 0.0
            for k in range(k_ch):
                q[k] = lam_p * q[k] + one_m_p * (g_plat * d_pl_row[k])
                bn, rmax, rsq = _milstein_row_update(w_pl[k], e[k], b_btsp[k], q[k], eta, one_m_rho, w_max)
                b_btsp[k] = bn
                w_sq += rsq
                if rmax > max_w:
                    max_w = rmax
            wf = np.sqrt(w_sq)
            if wf > max_wfro:
                max_wfro = wf
    return d_eff_out, vd_out, d_pl_out, mix_g_out, dy_pl_out, max_w, (plat_sum / float(plat_cnt) if plat_cnt else 0.0), max_wfro


@njit(cache=True)
def _v2_probe_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray, lam_d: np.ndarray, lam_p: float,
    lam_e: np.ndarray, eta: np.ndarray, theta: np.ndarray, rho: float, w_max: float,
    enable_plasticity: bool, k_plat: float, gate_mode: int, theta_shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Parameterized mirror of ``_ca_btsp_rollout_numba`` exposing per-channel ``mix_g``."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
    vd, q, b_btsp = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
    d_eff_out, vd_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    d_pl_out, mix_g_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    max_w, plat_sum, plat_cnt, one_m_p, one_m_rho, any_eta = 0.0, 0.0, 0, 1.0 - lam_p, 1.0 - rho, bool(np.any(eta > 0.0))

    for t in range(n_steps):
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            z_mix = 6.0 * (dst * dst - dpl * dpl)
            mg = 1.0 if z_mix > 40.0 else (0.0 if z_mix < -40.0 else 1.0 / (1.0 + np.exp(-z_mix)))
            deff = (1.0 - mg) * dst + mg * dpl
            vd[k] = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k], mix_g_out[t, k] = deff, vd[k], dpl, mg
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if enable_plasticity and any_eta and t > 4:
            step_g = 0.0
            for k in range(k_ch):
                g_plat = _eval_gate(np.sqrt(vd[k] * vd[k] + 1e-6), theta[k], k_plat, gate_mode, theta_shift[k])
                step_g += g_plat
                q[k] = lam_p * q[k] + one_m_p * (g_plat * d_pl_out[t, k])
                if eta[k] <= 0.0:
                    continue
                bn, rmax, _ = _milstein_row_update(w_pl[k], e[k], b_btsp[k], q[k], eta[k], one_m_rho, w_max)
                b_btsp[k] = bn
                if rmax > max_w:
                    max_w = rmax
            plat_sum += step_g / float(k_ch)
            plat_cnt += 1
    return d_eff_out, vd_out, d_pl_out, mix_g_out, max_w, (plat_sum / float(plat_cnt) if plat_cnt else 0.0)


def _whiten_vec(res: np.ndarray, wh: dict[str, Any]) -> np.ndarray:
    return (res - wh["mu_d"][None, :]) @ wh["w_d"]


def _whiten_norm(res: np.ndarray, wh: dict[str, Any]) -> np.ndarray:
    return np.linalg.norm(_whiten_vec(res, wh), axis=1).astype(np.float32)


def _eval_trailing_scores(
    cal_raw: np.ndarray, hold_raw: np.ndarray, te_raw: np.ndarray,
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
) -> dict[str, float]:
    clean = lambda a: np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=0.0)
    cal_pt, hold_pt, te_pt = _to_trailing_points(clean(cal_raw), clean(hold_raw), clean(te_raw), len_va, len_test)
    th = float(_rate_threshold(cal_pt, 0.005))
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
    er, dl = _fast_event_stats(segs, pred)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er), "f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
    }


def _analytic_counterexample() -> dict[str, Any]:
    """Exact Issue 2 analytic cancellation counterexample (scalar + K=4 partial)."""
    d_st, d_pl = np.array([2.0]), np.array([-2.0])
    n_st, n_pl = float(np.sum(d_st**2)), float(np.sum(d_pl**2))
    g = float(1.0 / (1.0 + np.exp(-6.0 * (n_st - n_pl))))
    d_eff = (1.0 - g) * d_st + g * d_pl
    s_en = float(np.sqrt((1.0 - g) * n_st + g * n_pl))
    d_hd = d_st if n_st <= n_pl else d_pl
    e_min = min(n_st, n_pl)

    v_st, v_pl = np.array([2.0, 1.0, 0.5, -0.5]), np.array([-2.0, 1.0, 0.5, -0.5])
    vn_st, vn_pl = float(np.sum(v_st**2)), float(np.sum(v_pl**2))
    v_g = float(1.0 / (1.0 + np.exp(-6.0 * (vn_st - vn_pl))))
    v_eff = (1.0 - v_g) * v_st + v_g * v_pl
    return {
        "scalar_exact": {
            "d_st": 2.0, "d_pl": -2.0, "gamma": g, "d_eff": float(d_eff[0]),
            "norm_d_eff": float(np.linalg.norm(d_eff)),
            "signed_rel_energy_attenuation": float(1.0 - float(np.sum(d_eff**2)) / e_min),
            "energy_mix_score": s_en, "energy_mix_rel_attenuation": float(1.0 - (s_en**2) / e_min),
            "hard_argmin_value": float(d_hd[0]), "hard_argmin_norm": float(np.linalg.norm(d_hd)),
            "hard_argmin_rel_attenuation": float(1.0 - float(np.sum(d_hd**2)) / e_min),
        },
        "k4_partial_opposition": {
            "norm_sq_st": vn_st, "norm_sq_pl": vn_pl, "gamma": v_g, "norm_sq_eff": float(np.sum(v_eff**2)),
            "signed_rel_energy_attenuation": float(1.0 - float(np.sum(v_eff**2)) / min(vn_st, vn_pl)),
            "energy_mix_norm_sq": float((1.0 - v_g) * vn_st + v_g * vn_pl),
        },
    }


def _cancellation_stats(d_st: np.ndarray, d_pl: np.ndarray, d_eff: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Coordinate- and vector-level opposite-sign cancellation statistics on ``mask``."""
    keys = (
        "opp_sign_elem_rate", "cancel_elem_rate", "cancel_any_step_rate", "vec_cancel_step_rate",
        "vec_atten_mean", "vec_atten_p99", "vec_atten_max", "vec_atten_gt5pct_rate",
        "vec_atten_gt50pct_rate", "elem_atten_p99", "elem_atten_max",
    )
    if not np.any(mask):
        return {k: float("nan") for k in keys}
    ds, dp, de = d_st[mask], d_pl[mask], d_eff[mask]
    opp = (ds * dp) < 0.0
    cancel_e = opp & (np.abs(de) < np.minimum(np.abs(ds), np.abs(dp)) - 1e-12)
    ns, np_sq, ne = np.sum(ds * ds, axis=1), np.sum(dp * dp, axis=1), np.sum(de * de, axis=1)
    min_e = np.minimum(ns, np_sq)
    atten_v = np.where(min_e > 1e-12, np.maximum(0.0, 1.0 - ne / np.maximum(min_e, 1e-12)), 0.0)
    min_e2 = np.minimum(ds * ds, dp * dp)
    atten_e = np.where(min_e2 > 1e-12, np.maximum(0.0, 1.0 - (de * de) / np.maximum(min_e2, 1e-12)), 0.0)
    return {
        "opp_sign_elem_rate": float(np.mean(opp)), "cancel_elem_rate": float(np.mean(cancel_e)),
        "cancel_any_step_rate": float(np.mean(np.any(cancel_e, axis=1))),
        "vec_cancel_step_rate": float(np.mean(ne < min_e - 1e-12)),
        "vec_atten_mean": float(np.mean(atten_v)), "vec_atten_p99": float(np.percentile(atten_v, 99.0)),
        "vec_atten_max": float(np.max(atten_v)), "vec_atten_gt5pct_rate": float(np.mean(atten_v > 0.05)),
        "vec_atten_gt50pct_rate": float(np.mean(atten_v > 0.50)),
        "elem_atten_p99": float(np.percentile(atten_e, 99.0)), "elem_atten_max": float(np.max(atten_e)),
    }


def _score_three_heads(
    enc_blks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], roll_fn: Any, per_channel_mix: bool
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Compute SignedMix, EnergyMix, and HardArgmin scores on frozen rollout outputs."""
    ro: dict[str, dict[str, np.ndarray]] = {}
    for bk, (ye, yb, ph) in enc_blks.items():
        if len(ye) == 0:
            ro[bk] = {"d_st": ye, "d_eff": ye, "d_pl": ye, "mix_g": np.zeros(0), "vd": ye}
            continue
        de, vd, dp, mg = roll_fn(ye, yb, ph)
        ro[bk] = {"d_st": ye - yb, "d_eff": de, "d_pl": dp, "mix_g": mg, "vd": vd}

    def _hard(d_st: np.ndarray, d_pl: np.ndarray) -> np.ndarray:
        if len(d_st) == 0:
            return d_st
        if per_channel_mix:
            return np.where(d_st * d_st <= d_pl * d_pl, d_st, d_pl)
        return np.where(np.sum(d_st * d_st, axis=1, keepdims=True) <= np.sum(d_pl * d_pl, axis=1, keepdims=True), d_st, d_pl)

    wh_eff = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
    wh_st = _build_whitener_from_residuals([ro["sel"]["d_st"], ro["q"]["d_st"]])
    wh_pl = _build_whitener_from_residuals([ro["sel"]["d_pl"], ro["q"]["d_pl"]])
    wh_hd = _build_whitener_from_residuals([_hard(ro["sel"]["d_st"], ro["sel"]["d_pl"]), _hard(ro["q"]["d_st"], ro["q"]["d_pl"])])

    scores: dict[str, dict[str, np.ndarray]] = {"SignedMix": {}, "EnergyMix": {}, "HardArgmin": {}}
    for bk in ("cal", "hold", "te"):
        d_st, d_pl, d_eff, mg = ro[bk]["d_st"], ro[bk]["d_pl"], ro[bk]["d_eff"], ro[bk]["mix_g"]
        if len(d_st) == 0:
            for head in scores:
                scores[head][bk] = np.zeros(0, dtype=np.float32)
            continue
        scores["SignedMix"][bk] = _whiten_norm(d_eff, wh_eff)
        scores["HardArgmin"][bk] = _whiten_norm(_hard(d_st, d_pl), wh_hd)
        if per_channel_mix:
            z_st, z_pl = _whiten_vec(d_st, wh_st), _whiten_vec(d_pl, wh_pl)
            scores["EnergyMix"][bk] = np.sqrt(np.maximum(0.0, np.sum((1.0 - mg) * (z_st * z_st) + mg * (z_pl * z_pl), axis=1))).astype(np.float32)
        else:
            s_st, s_pl = _whiten_norm(d_st, wh_st).astype(np.float64), _whiten_norm(d_pl, wh_pl).astype(np.float64)
            scores["EnergyMix"][bk] = np.sqrt(np.maximum(0.0, (1.0 - mg) * (s_st * s_st) + mg * (s_pl * s_pl))).astype(np.float32)
    return scores, ro["te"]


def _wilcoxon_diff(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if len(aa) < 2:
        return {"n": int(len(aa)), "diff_mean": float("nan"), "p_wilcoxon": float("nan")}
    diff = aa - bb
    pv = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return {"n": int(len(aa)), "diff_mean": float(np.mean(diff)), "p_wilcoxon": pv}


def _run_spike_corruption_probe() -> dict[str, Any]:
    """Synthetic spike-corruption probe comparing soft sigmoid vs. hard zero-deadzone gate."""
    rng = np.random.default_rng(42)
    n_steps, k_ch, d_ca3 = 2000, 8, 8
    lam_d, lam_p, lam_e = np.full(k_ch, 0.90), 0.92, np.full(d_ca3, 0.80)
    eta, theta, rho, w_max = 0.12, 0.55, 0.002, 2.5
    phi = rng.normal(0.0, 0.4, size=(n_steps, k_ch, d_ca3))
    phi /= np.sqrt(1.0 + np.mean(phi * phi, axis=-1, keepdims=True))
    y_base, y_nom = np.zeros((n_steps, k_ch), dtype=np.float64), 0.04 * rng.normal(size=(n_steps, k_ch))
    spike_idx = np.arange(100, 1900, 40)
    y_spikes = y_nom.copy()
    y_spikes[spike_idx, :4] += 4.0
    y_shift = y_nom.copy()
    y_shift[spike_idx[spike_idx < 980], :4] += 4.0
    y_shift[1000:, :4] += 1.5
    nom_mask = np.ones(n_steps, dtype=bool)
    nom_mask[spike_idx] = False

    out: dict[str, Any] = {
        "theta_plat": theta, "soft_resting_leakage_g0": float(1.0 / (1.0 + np.exp(4.0 * theta))),
        "isolated_spikes_only": {}, "spikes_then_sustained_shift": {},
    }
    for name, mode in (("soft_sigmoid", 0), ("hard_deadzone", 1), ("shifted_sigmoid", 2)):
        _, vd, dp, _, _, mw, mg, wf = _v1_probe_rollout_numba(y_spikes, y_base, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, 4.0, mode, 0.5)
        out["isolated_spikes_only"][name] = {
            "max_vd_rms": float(np.max(np.sqrt(np.mean(vd * vd, axis=1) + 1e-6))),
            "max_abs_w": float(mw), "max_w_fro": float(wf), "mean_plat_gate": float(mg),
            "post_spike_pl_to_st_mse_ratio": float(np.mean(dp[nom_mask] ** 2) / max(float(np.mean(y_spikes[nom_mask] ** 2)), 1e-12)),
        }
        de2, _, _, _, _, mw2, mg2, _ = _v1_probe_rollout_numba(y_shift, y_base, phi, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, 4.0, mode, 0.5)
        wf_pre = _v1_probe_rollout_numba(y_shift[:1000], y_base[:1000], phi[:1000], lam_d, lam_p, lam_e, eta, theta, rho, w_max, True, 4.0, mode, 0.5)[7]
        late_eff, late_st = float(np.mean(de2[1600:] ** 2)), float(np.mean(y_shift[1600:] ** 2))
        out["spikes_then_sustained_shift"][name] = {
            "pre_shift_max_w_fro": float(wf_pre), "late_shift_eff_mse": late_eff, "late_shift_st_mse": late_st,
            "late_shift_reduction_pct": float(100.0 * (1.0 - late_eff / max(late_st, 1e-12))),
            "max_abs_w": float(mw2), "mean_plat_gate": float(mg2),
        }
    return out


def run_part1_and_part4(device: torch.device, seed: int = 42, limit: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Exp 1 (Pooled-35 cancellation & scoring heads) and Exp 4 (leakage + act11 sensitivity)."""
    act11, rem24 = _resolve_unified_streams("act11", None), _resolve_unified_streams("rem24", None)
    act11_set = set(act11)
    streams = (act11 + rem24)[:limit] if limit > 0 else (act11 + rem24)
    cancel_rows, head_rows, leak_rows, gate_rows, sens_rows = [], [], [], [], []
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
        m_v1.fit_two_phase(tr_w, sel_w, q_w, device, p1_epochs=30, p2_epochs=45, seed=seed)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
        m_v2.fit_two_phase(tr_w, sel_w, q_w, device, p2_epochs=45, seed=seed, phase1_source=m_v1)

        enc_blks = {
            bk: (m_v1._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False)) if len(bw) > 0
                 else (np.zeros((0, k_ch)), np.zeros((0, k_ch)), np.zeros((0, k_ch, m_v1.d_ca3))))
            for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))
        }
        ld1, lp1, le1, eta1, th1, rho1 = m_v1._btsp_params_numpy()
        ld2, lp2, le2, eta2, th2, rho2 = m_v2._btsp_params_numpy()
        sig2 = m_v2.sig_nom.detach().cpu().numpy().astype(np.float64)

        def _roll_v1(ye: np.ndarray, yb: np.ndarray, ph: np.ndarray, kp: float = 4.0, gm: int = 0, es: float = 1.0):
            de, vd, dp, mg, _, mw, g_m, _ = _v1_probe_rollout_numba(np.ascontiguousarray(ye), np.ascontiguousarray(yb), np.ascontiguousarray(ph), ld1, lp1, le1, eta1 * es, th1, rho1, m_v1.w_max, bool(eta1 * es > 0.0), kp, gm, 0.5)
            return de, vd, dp, mg, mw, g_m

        def _roll_v2(ye: np.ndarray, yb: np.ndarray, ph: np.ndarray, kp: float = 4.0, gm: int = 0, es: float = 1.0):
            return _v2_probe_rollout_numba(np.ascontiguousarray(ye), np.ascontiguousarray(yb), np.ascontiguousarray(ph), ld2, lp2, le2, eta2 * es, th2, rho2, m_v2.w_max, bool(np.any(eta2 * es > 0.0)), kp, gm, 0.5 * sig2)

        for m_name, rfn, per_ch in (
            ("NeuralBTSP_V1", lambda ye, yb, ph: _roll_v1(ye, yb, ph)[:4], False),
            ("CA_NeuralBTSP_V2", lambda ye, yb, ph: _roll_v2(ye, yb, ph)[:4], True),
        ):
            scores_3, te_ro = _score_three_heads(enc_blks, rfn, per_ch)
            is_act = bool(eta1 > 0.0) if m_name == "NeuralBTSP_V1" else True
            c_nom = _cancellation_stats(te_ro["d_st"], te_ro["d_pl"], te_ro["d_eff"], nom)
            c_anom = _cancellation_stats(te_ro["d_st"], te_ro["d_pl"], te_ro["d_eff"], pos)
            cancel_rows.append({"stream": s_key, "dataset": ds, "k_channels": k_ch, "model": m_name, "active_plast": is_act,
                                **{f"nom_{k}": v for k, v in c_nom.items()}, **{f"anom_{k}": v for k, v in c_anom.items()}})
            for head, blk_sc in scores_3.items():
                ev = _eval_trailing_scores(blk_sc["cal"], blk_sc["hold"], blk_sc["te"], sp["len_va"], sp["len_test"], y_tl, segs, pos, nom)
                head_rows.append({"stream": s_key, "dataset": ds, "k_channels": k_ch, "model": m_name, "head": head, "active_plast": is_act, **ev})

        # Part 4(a): Soft sigmoid resting leakage across all 35 real fitted models
        for m_name, th_v, g_cal, g_te, is_act in (
            ("NeuralBTSP_V1", np.array([th1]), _roll_v1(*enc_blks["cal"])[5],
             1.0 / (1.0 + np.exp(-np.clip(4.0 * (np.sqrt(np.mean(_roll_v1(*enc_blks["te"])[1] ** 2, axis=1) + 1e-6) - th1), -40.0, 40.0))),
             bool(eta1 > 0.0)),
            ("CA_NeuralBTSP_V2", th2, _roll_v2(*enc_blks["cal"])[5],
             1.0 / (1.0 + np.exp(-np.clip(4.0 * (np.sqrt(_roll_v2(*enc_blks["te"])[1] ** 2 + 1e-6) - th2[None, :]), -40.0, 40.0))),
             True),
        ):
            g0_v = 1.0 / (1.0 + np.exp(4.0 * th_v))
            leak_rows.append({
                "stream": s_key, "dataset": ds, "model": m_name, "active_plast": is_act,
                "theta_mean": float(np.mean(th_v)), "theta_min": float(np.min(th_v)), "theta_max": float(np.max(th_v)),
                "g0_mean": float(np.mean(g0_v)), "g0_min": float(np.min(g0_v)), "g0_max": float(np.max(g0_v)),
                "emp_g_cal": float(g_cal),
                "emp_g_test_nom": float(np.mean(g_te[nom])) if np.any(nom) else float("nan"),
                "emp_g_test_anom": float(np.mean(g_te[pos])) if np.any(pos) else float("nan"),
            })

        if (ds, ch) in act11_set:
            def _eval_cfg(m_name: str, kp: float, gm: int, es: float) -> dict[str, Any]:
                fn = _roll_v1 if m_name == "NeuralBTSP_V1" else _roll_v2
                wh = _build_whitener_from_residuals([fn(*enc_blks["sel"], kp, gm, es)[0], fn(*enc_blks["q"], kp, gm, es)[0]])
                dc, dh = fn(*enc_blks["cal"], kp, gm, es)[0], fn(*enc_blks["hold"], kp, gm, es)[0]
                dt, _, _, _, mw, gm_te = fn(*enc_blks["te"], kp, gm, es)
                ev = _eval_trailing_scores(_whiten_norm(dc, wh), _whiten_norm(dh, wh), _whiten_norm(dt, wh), sp["len_va"], sp["len_test"], y_tl, segs, pos, nom)
                return {"stream": s_key, "dataset": ds, "model": m_name, "max_abs_w": float(mw), "mean_plat_gate": float(gm_te), **ev}

            for m_name in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2"):
                for g_label, g_mode in (("soft_sigmoid", 0), ("hard_deadzone", 1), ("shifted_sigmoid", 2)):
                    gate_rows.append({"gate": g_label, **_eval_cfg(m_name, 4.0, g_mode, 1.0)})
                for kp in (2.0, 4.0, 8.0):
                    for es in (0.5, 1.0, 1.5):
                        sens_rows.append({"k_plat": kp, "eta_scale": es, **_eval_cfg(m_name, kp, 0, es)})

        del m_v1, m_v2
        print(f"[P1+P4 {idx:2d}/{len(streams)}] {s_key} (K={k_ch}, eta1={eta1:.3f}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    cdf, hdf, ldf, gdf, sdf = map(pd.DataFrame, (cancel_rows, head_rows, leak_rows, gate_rows, sens_rows))
    cancel_summary, head_summary, head_contrasts = {}, {}, []
    head_metrics = ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay"]
    for m_name in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2"):
        sub, sub_act = cdf[cdf["model"] == m_name], cdf[(cdf["model"] == m_name) & cdf["active_plast"]]
        c_cols = [c for c in sub.columns if c.startswith(("nom_", "anom_"))]
        cancel_summary[m_name] = {
            "n_streams": int(len(sub)), "n_active_plast": int(len(sub_act)),
            "all_streams_mean": {c: float(sub[c].mean()) for c in c_cols},
            "all_streams_max": {k: float(sub[k].max()) for k in ("nom_vec_atten_max", "anom_vec_atten_max", "nom_elem_atten_max", "anom_elem_atten_max")},
            "active_plast_mean": {c: float(sub_act[c].mean()) for c in c_cols} if len(sub_act) else {},
        }
        sh = hdf[hdf["model"] == m_name]
        head_summary[m_name] = sh.groupby("head", as_index=False)[head_metrics].mean(numeric_only=True).to_dict("records")
        base = sh[sh["head"] == "SignedMix"].set_index("stream")
        for cand_h in ("EnergyMix", "HardArgmin"):
            cand = sh[sh["head"] == cand_h].set_index("stream")
            common = base.index.intersection(cand.index)
            for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"):
                head_contrasts.append({"model": m_name, "comparison": f"{cand_h} vs SignedMix", "metric": col,
                                       **_wilcoxon_diff(cand.loc[common, col].to_numpy(float), base.loc[common, col].to_numpy(float))})

    leak_summary, sens_spread = {}, {}
    gate_cols = ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_plat_gate", "max_abs_w"]
    for m_name in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2"):
        sl = ldf[ldf["model"] == m_name]
        leak_summary[m_name] = {
            "n_streams": int(len(sl)), "n_active_plast": int(sl["active_plast"].sum()),
            "theta_mean": float(sl["theta_mean"].mean()), "theta_median": float(sl["theta_mean"].median()),
            "g0_mean": float(sl["g0_mean"].mean()), "g0_median": float(sl["g0_mean"].median()),
            "g0_q25": float(sl["g0_mean"].quantile(0.25)), "g0_q75": float(sl["g0_mean"].quantile(0.75)),
            "g0_min": float(sl["g0_min"].min()), "g0_max": float(sl["g0_max"].max()),
            "emp_g_cal_mean": float(sl["emp_g_cal"].mean()), "emp_g_test_nom_mean": float(sl["emp_g_test_nom"].mean()),
            "emp_g_test_anom_mean": float(sl["emp_g_test_anom"].mean()),
        }
        ss = sdf[sdf["model"] == m_name]
        if not ss.empty:
            km = ss[ss["eta_scale"] == 1.0].groupby("k_plat")[["exact_pauc_05", "test_fpr"]].mean()
            em = ss[ss["k_plat"] == 4.0].groupby("eta_scale")[["exact_pauc_05", "test_fpr"]].mean()
            sens_spread[m_name] = {
                "k_plat_max_pauc05_spread": float(km["exact_pauc_05"].max() - km["exact_pauc_05"].min()),
                "eta_scale_max_pauc05_spread": float(em["exact_pauc_05"].max() - em["exact_pauc_05"].min()),
                "k_plat_max_fpr_spread": float(km["test_fpr"].max() - km["test_fpr"].min()),
                "eta_scale_max_fpr_spread": float(em["test_fpr"].max() - em["test_fpr"].min()),
            }

    part1 = {
        "analytic_counterexample": _analytic_counterexample(), "cancellation_audit": cancel_summary,
        "head_to_head_pooled35_seed42": head_summary, "head_to_head_contrasts": head_contrasts,
    }
    part4 = {
        "resting_leakage_pooled35_seed42": leak_summary, "synthetic_spike_corruption": _run_spike_corruption_probe(),
        "act11_gate_comparison_seed42": gdf.groupby(["model", "gate"], as_index=False)[gate_cols].mean(numeric_only=True).to_dict("records") if not gdf.empty else [],
        "act11_sensitivity_grid_seed42": sdf.groupby(["model", "k_plat", "eta_scale"], as_index=False)[gate_cols].mean(numeric_only=True).to_dict("records") if not sdf.empty else [],
        "act11_sensitivity_spread": sens_spread,
    }
    return part1, part4


def run_part3_ramp_saturation() -> dict[str, Any]:
    """Exp 3: Extended T=6000 ramp-to-saturation & |V_d|>theta vs. s_t>tau_99.5 verification."""
    t_len, k_ch, d_ca3, w_max = 6000, 4, 8, 2.5
    lam_d, lam_p, lam_e = np.full(k_ch, 0.90), 0.92, np.full(d_ca3, 0.80)
    eta, theta, rho = 0.12, 0.40, 0.002
    phi_c = np.zeros((t_len, k_ch, d_ca3), dtype=np.float64)
    phi_c[:, :, 0] = 0.5
    dy_cap = float(w_max * (1.0 + np.sum(np.abs(phi_c[0, 0]))))
    y_b, t_ax = np.zeros((t_len, k_ch), dtype=np.float64), np.arange(t_len, dtype=np.float64)

    rng = np.random.default_rng(42)
    sigma_levels = (0.02, 0.05, 0.10, 0.20, 0.40)
    calibs: dict[float, tuple[dict[str, Any], float, np.ndarray]] = {}
    yb_b, ph_b = np.zeros((1500, k_ch), dtype=np.float64), phi_c[:1500]
    for sig in sigma_levels:
        roll_n = lambda: _v1_probe_rollout_numba(sig * rng.normal(size=(1500, k_ch)), yb_b, ph_b, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True)[0]
        wh = _build_whitener_from_residuals([roll_n(), roll_n()])
        calibs[sig] = (wh, float(_rate_threshold(_whiten_norm(roll_n(), wh), 0.005)), sig * rng.normal(size=(t_len, k_ch)))

    def _first_sust5(mask: np.ndarray) -> int:
        hits = np.flatnonzero(np.convolve(mask.astype(np.int32), np.ones(5, dtype=np.int32), mode="valid") >= 5)
        return int(hits[0]) if hits.size else -1

    curve_rows, rate_summaries, crossing_table = [], [], []
    for mu_dot in (0.0010, 0.0025, 0.0060):
        y_ramp = np.repeat((mu_dot * t_ax)[:, None], k_ch, axis=1)
        de, vd, dp, _, dy, mw, _, _ = _v1_probe_rollout_numba(y_ramp, y_b, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True)
        d_pl_1d, dy_1d = dp[:, 0], dy[:, 0]
        vd_rms = np.sqrt(np.mean(vd * vd, axis=1) + 1e-6)
        g_plat = 1.0 / (1.0 + np.exp(-np.clip(4.0 * (vd_rms - theta), -40.0, 40.0)))
        inst_slope, secant_slope = np.gradient(d_pl_1d), d_pl_1d / np.maximum(t_ax, 1.0)

        t_sat20 = int(np.argmax(dy_1d >= 0.20 * dy_cap)) if np.any(dy_1d >= 0.20 * dy_cap) else t_len - 1
        t_sat50 = int(np.argmax(dy_1d >= 0.50 * dy_cap)) if np.any(dy_1d >= 0.50 * dy_cap) else t_len - 1
        t_sat95 = int(np.argmax(dy_1d >= 0.95 * dy_cap)) if np.any(dy_1d >= 0.95 * dy_cap) else t_len - 1
        t_plat_cross = int(np.argmax(vd_rms > theta)) if np.any(vd_rms > theta) else -1

        e_lo, e_hi = min(40, max(10, t_sat20 // 3)), max(60, t_sat20)
        p_lo, p_hi = min(80, max(10, t_sat50 // 4)), max(120, t_sat50)
        g_e, g_p = float(np.mean(g_plat[e_lo:e_hi])), float(np.mean(g_plat[p_lo:p_hi]))
        kap_e, kap_p = w_max * eta * g_e, w_max * eta * g_p
        c1_theo_e, c1_theo = float((rho / (rho + kap_e)) * mu_dot), float((rho / (rho + kap_p)) * mu_dot)
        c0_theo = float((kap_p / ((rho + kap_p) ** 2)) * (1.0 + rho * lam_p / (1.0 - lam_p)) * mu_dot)
        d_pl_lin = c1_theo * t_ax + c0_theo
        emp_e = float(np.polyfit(t_ax[e_lo:e_hi], d_pl_1d[e_lo:e_hi], 1)[0])
        emp_p = float(np.polyfit(t_ax[p_lo:p_hi], d_pl_1d[p_lo:p_hi], 1)[0])
        emp_post = float(np.mean(inst_slope[max(t_sat95 + 200, t_len - 500) :]))

        s02 = _whiten_norm(de, calibs[0.02][0]) / calibs[0.02][1]
        s05 = _whiten_norm(de, calibs[0.05][0]) / calibs[0.05][1]
        s40 = _whiten_norm(de, calibs[0.40][0]) / calibs[0.40][1]

        for sig in sigma_levels:
            wh_s, tau_s, eps_te = calibs[sig]
            s_clean = _whiten_norm(de, wh_s)
            t_al_c = int(np.argmax(s_clean > tau_s)) if np.any(s_clean > tau_s) else -1
            de_n, vd_n = _v1_probe_rollout_numba(y_ramp + eps_te, y_b, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max, True)[:2]
            t_pl_n = _first_sust5(np.sqrt(np.mean(vd_n * vd_n, axis=1) + 1e-6) > theta)
            t_al_n = _first_sust5(_whiten_norm(de_n, wh_s) > tau_s)
            crossing_table.append({
                "mu_dot": mu_dot, "sigma_nom": sig, "tau_995": tau_s, "t_plat_clean": t_plat_cross, "t_alarm_clean": t_al_c,
                "gap_clean_alarm_minus_plat": (t_al_c - t_plat_cross) if (t_al_c >= 0 and t_plat_cross >= 0) else None,
                "t_plat_noisy_sust5": t_pl_n, "t_alarm_noisy_sust5": t_al_n,
                "gap_noisy_alarm_minus_plat": (t_al_n - t_pl_n) if (t_al_n >= 0 and t_pl_n >= 0) else None,
            })

        rate_summaries.append({
            "mu_dot": mu_dot, "dy_cap_theoretical": dy_cap, "dy_end": float(dy_1d[-1]),
            "dy_end_frac_cap": float(dy_1d[-1] / dy_cap), "max_abs_w": float(mw),
            "t_sat20": t_sat20, "t_sat50": t_sat50, "t_sat95": t_sat95, "t_plat_cross": t_plat_cross,
            "g_early_mean": g_e, "c1_theo_early": c1_theo_e, "c1_emp_early": emp_e,
            "g_pre_mean": g_p, "c1_theo_pre": c1_theo, "c1_emp_pre": emp_p,
            "pre_slope_ratio_to_mudot": float(emp_p / mu_dot), "post_inst_slope": emp_post,
            "post_inst_slope_ratio_to_mudot": float(emp_post / mu_dot),
            "end_secant_ratio_to_mudot": float(secant_slope[-1] / mu_dot),
            "end_secant_theoretical": float(1.0 - dy_cap / (t_ax[-1] * mu_dot)),
        })
        for t in sorted(set(list(range(0, t_len, 5)) + [t_len - 1])):
            curve_rows.append({
                "mu_dot": mu_dot, "step": int(t), "d_st": float(mu_dot * t), "d_pl": float(d_pl_1d[t]),
                "d_pl_lin_pre": float(d_pl_lin[t]), "dy_pl": float(dy_1d[t]), "dy_cap": dy_cap,
                "vd_rms": float(vd_rms[t]), "theta_plat": theta, "g_plat": float(g_plat[t]),
                "inst_slope_ratio": float(inst_slope[t] / mu_dot),
                "secant_slope_ratio": float(secant_slope[t] / mu_dot) if t > 0 else 0.0,
                "s_norm_sig002": float(s02[t]), "s_norm_sig005": float(s05[t]), "s_norm_sig040": float(s40[t]),
            })

    atomic_write_csv(pd.DataFrame(curve_rows), OUT_RAMP_CSV)
    return {
        "horizon": t_len, "w_max": w_max, "dy_cap": dy_cap, "theta_plat": theta,
        "g0_resting": float(1.0 / (1.0 + np.exp(4.0 * theta))), "rate_summaries": rate_summaries,
        "threshold_vs_alarm_crossings": crossing_table,
        "csv_path": str(OUT_RAMP_CSV.relative_to(ROOT)).replace("\\", "/"),
    }


def _gen_aba_series(rng: np.random.Generator, n_steps: int, mode: str, drift: np.ndarray | None = None) -> np.ndarray:
    """Generate K=8 nonlinear cross-channel telemetry under Regime A or Regime B."""
    t = np.arange(n_steps, dtype=np.float64)
    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    u1 = 1.4 * np.sin(2.0 * np.pi * t / 240.0 + p1) + 0.4 * np.sin(2.0 * np.pi * t / 83.0 + p2)
    u2 = 1.2 * np.cos(2.0 * np.pi * t / 190.0 + p2) + 0.3 * np.sin(2.0 * np.pi * t / 61.0 + p3)
    u3 = 1.1 * np.sin(2.0 * np.pi * t / 310.0 + p3)
    if mode == "A":
        x = np.stack([u1, u2, u3, 0.8 * (u1**2) - 0.5 * u2, np.sin(u1 + u2) + 0.4 * u3,
                      0.7 * u1 * u2 - 0.3 * u3, np.tanh(u1 - u2) + 0.5 * u3, 0.5 * (u1**2 + u2**2) - 0.6 * u3], axis=1)
    else:
        x = np.stack([u1, u2, u3, 0.95 * (u1**2) - 0.35 * u2 + 1.85, np.sin(u1 + u2) + 0.55 * u3 - 1.65,
                      0.50 * u1 * u2 - 0.15 * u3 + 1.55, np.tanh(u1 - u2) + 0.35 * u3 - 1.50,
                      0.65 * (u1**2 + u2**2) - 0.45 * u3 + 1.65], axis=1)
    if drift is not None:
        x = x + drift
    return (x + 0.04 * rng.normal(size=(n_steps, 8))).astype(np.float32)


def _build_aba_episode(seed: int) -> dict[str, Any]:
    """Deterministic K=8 Regime A training + 4,000-step A->B->A->Fault test benchmark."""
    rng = np.random.default_rng(1000 + seed)
    x_tr = _gen_aba_series(rng, 2400, "A")
    # Consistent benign operating drift across nominal (X_sel, X_q) so every online arm learns active adaptation
    d_sel = np.zeros((1600, 8), dtype=np.float64)
    d_sel[:, 3:] = np.array([0.95, -0.85, 0.80, -0.75, 0.85])
    x_sel = _gen_aba_series(rng, 1600, "A", drift=d_sel)
    d_q = np.zeros((1600, 8), dtype=np.float64)
    d_q[:, 3:] = np.array([-0.90, 0.80, -0.75, 0.80, -0.85])
    x_q = _gen_aba_series(rng, 1600, "A", drift=d_q)
    x_cal = _gen_aba_series(rng, 1600, "A")

    x_a0, x_b, x_a1, x_f = _gen_aba_series(rng, 800, "A"), _gen_aba_series(rng, 1200, "B"), _gen_aba_series(rng, 1000, "A"), _gen_aba_series(rng, 1000, "A")
    x_f[100:350, 3] += 1.5
    x_f[100:350, 5] -= 1.3
    x_f[100:350, 6] += 1.1
    x_f[550:750, 0] += 3.8
    x_f[550:750, 4] -= 3.2
    x_f[550:750, 7] += 3.4
    x_te = np.concatenate([x_a0, x_b, x_a1, x_f], axis=0)
    return {k: v[:, None, :] for k, v in (("tr", x_tr), ("sel", x_sel), ("q", x_q), ("cal", x_cal), ("te", x_te))}


def _aba_metrics(te_sc: np.ndarray, tau: float) -> dict[str, float]:
    """Compute Regime-B adaptation, Return-to-A recovery burst, and fault recall/delay."""
    al = te_sc > tau
    b_al, late_b_fpr = al[800:2000], float(np.mean(al[1400:2000]))
    adapt_settled = 1200.0
    if late_b_fpr < 0.25:
        for k in range(0, 1200 - 20 + 1):
            if not np.any(b_al[k : k + 20]):
                adapt_settled = float(k)
                break
    first_below = float(np.argmax(~b_al)) if np.any(~b_al) else 1200.0
    mod_hit, shp_hit = np.flatnonzero(al[3100:3350]), np.flatnonzero(al[3550:3750])
    mod_det, shp_det = int(mod_hit.size > 0), int(shp_hit.size > 0)
    delays = ([float(mod_hit[0])] if mod_det else []) + ([float(shp_hit[0])] if shp_det else [])
    fmask = np.zeros(4000, dtype=bool)
    fmask[3100:3350] = True
    fmask[3550:3750] = True
    return {
        "regime_a0_fpr": float(np.mean(al[:800])), "regime_b_adapt_settled20": adapt_settled,
        "regime_b_adapt_first_below": first_below, "regime_b_fpr": float(np.mean(b_al)),
        "regime_b_late_fpr": late_b_fpr, "return_a_burst100_fpr": float(np.mean(al[2000:2100])),
        "return_a_total_fpr": float(np.mean(al[2000:3000])), "fault_event_recall": 0.5 * (mod_det + shp_det),
        "fault_mod_detected": float(mod_det), "fault_sharp_detected": float(shp_det),
        "fault_point_recall": float(np.mean(al[fmask])),
        "fault_onset_delay": float(np.mean(delays)) if delays else float("nan"),
        "fault_mod_delay": float(mod_hit[0]) if mod_det else float("nan"),
        "fault_sharp_delay": float(shp_hit[0]) if shp_det else float("nan"),
        "post_fault_recovery_fpr": float(np.mean(al[3750:4000])),
    }


def run_part2_aba_experiment(device: torch.device, n_seeds: int = 10) -> dict[str, Any]:
    """Exp 2: Controlled A -> B -> A -> Fault stability-plasticity study across 9 models."""
    from src.models.tnnls_revision_controls import BoundedDeltaFWP, BoundedRefNLMS, SinglePopPlasticBTSP

    model_names = (
        "NeuralBTSP", "CA_NeuralBTSP", "NoPlast", "OnlineLOO_NLMS", "BoundedRefNLMS",
        "NeuralDeltaFWP", "BoundedDeltaFWP", "NoCompetition", "TrueSinglePop",
    )
    rows: list[dict[str, Any]] = []
    norm_traces: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    t0 = time.perf_counter()

    def _eval_part2_seed(sd: int) -> None:
        ep = _build_aba_episode(sd)
        tr, sel, q, cal, te = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["te"]
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(device)
        t_v1 = m_v1.fit_two_phase(tr, sel, q, device, p1_epochs=30, p2_epochs=45, seed=42 + sd)
        snap = {k: v.detach().cpu().clone() for k, v in m_v1.state_dict().items()}
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=8).to(device); m_v2.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        m_nc = TwoPopNeuralBTSPModel(input_dim=8, single_pop=True).to(device); m_nc.load_state_dict({k: v.to(device) for k, v in snap.items()}); m_nc.x_mu_, m_nc.x_sd_ = m_v1.x_mu_.copy(), m_v1.x_sd_.copy(); t_nc = m_nc.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=42 + sd, run_phase1=False)
        m_sp = SinglePopPlasticBTSP(input_dim=8).to(device); t_sp = m_sp.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        m_df = NeuralDeltaFWP(input_dim=8).to(device); m_df.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        m_bd = BoundedDeltaFWP(input_dim=8).to(device); m_bd.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        m_nl, m_br = OnlineLOO_NLMS(input_dim=8), BoundedRefNLMS(input_dim=8); m_nl.fit(tr, sel, q); m_br.fit(tr, sel, q)
        scorers = {
            "NeuralBTSP": (m_v1.score_block(cal, True)[0], m_v1.score_block(te, True)[0]),
            "CA_NeuralBTSP": (m_v2.score_block(cal, True)[0], m_v2.score_block(te, True)[0]),
            "NoPlast": (m_v1.score_block(cal, False)[0], m_v1.score_block(te, False)[0]),
            "OnlineLOO_NLMS": (m_nl.score_block(cal)[0], m_nl.score_block(te)[0]),
            "BoundedRefNLMS": (m_br.score_block(cal)[0], m_br.score_block(te)[0]),
            "NeuralDeltaFWP": (m_df.score_block(cal)[0], m_df.score_block(te)[0]),
            "BoundedDeltaFWP": (m_bd.score_block(cal)[0], m_bd.score_block(te)[0]),
            "NoCompetition": (m_nc.score_block(cal, True)[0], m_nc.score_block(te, True)[0]),
            "TrueSinglePop": (m_sp.score_block(cal, True)[0], m_sp.score_block(te, True)[0]),
        }
        for name, (c_sc, t_sc) in scorers.items():
            tau = float(_rate_threshold(c_sc, 0.005))
            rows.append({"seed": sd, "model": name, "tau_995": tau, **_aba_metrics(t_sc, tau)})
            norm_traces[name].append(t_sc.astype(np.float64) / max(tau, 1e-6))
        del m_v1, m_v2, m_nc, m_sp, m_df, m_bd
        print(f"[P2 A->B->A seed {sd+1:2d}/{n_seeds}] eta(V1/NC/SP)={t_v1['learned_eta']:.2f}/{t_nc['learned_eta']:.2f}/{t_sp['learned_eta']:.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for sd in range(n_seeds):
        _eval_part2_seed(sd)

    phases = [
        "RegimeA_init" if t < 800 else ("RegimeB_shift" if t < 2000 else ("RegimeA_return" if t < 3000 else
        ("Fault_moderate" if 3100 <= t < 3350 else ("Fault_sharp" if 3550 <= t < 3750 else "RegimeA_nominal_late"))))
        for t in range(4000)
    ]
    traj_dict: dict[str, Any] = {"step": np.arange(4000, dtype=int), "phase": phases}
    for name in model_names:
        mat = np.stack(norm_traces[name], axis=0)
        traj_dict[f"{name}_median"] = np.median(mat, axis=0)
        traj_dict[f"{name}_q25"] = np.percentile(mat, 25.0, axis=0)
        traj_dict[f"{name}_q75"] = np.percentile(mat, 75.0, axis=0)
    atomic_write_csv(pd.DataFrame(traj_dict), OUT_ABA_CSV)

    df = pd.DataFrame(rows)
    met_cols = [c for c in df.columns if c not in ("seed", "model")]
    summary_rows = [
        {"model": name, "n_seeds": int((df["model"] == name).sum()),
         **{f"{c}_mean": float(df.loc[df["model"] == name, c].mean()) for c in met_cols},
         **{f"{c}_std": float(df.loc[df["model"] == name, c].std(ddof=1)) if (df["model"] == name).sum() > 1 else 0.0 for c in met_cols}}
        for name in model_names
    ]
    return {
        "n_seeds": n_seeds, "k_channels": 8,
        "sequence_layout": {"regime_a_init": [0, 799], "regime_b_shift": [800, 1999], "regime_a_return": [2000, 2999],
                            "fault_moderate": [3100, 3349], "fault_sharp": [3550, 3749], "post_fault_recovery": [3750, 3999]},
        "trajectories_csv": str(OUT_ABA_CSV.relative_to(ROOT)).replace("\\", "/"),
        "aggregate_stats": summary_rows,
    }


def _merge_save_json(updates: dict[str, Any]) -> None:
    payload: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload.update(updates)
    atomic_write_json(payload, OUT_JSON)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run IEEE TNNLS Reviewer Mechanism Probes (Parts 1-4).")
    ap.add_argument("--parts", nargs="+", type=int, choices=(1, 2, 3, 4), default=[1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aba-seeds", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device, parts = torch.device("cuda" if torch.cuda.is_available() else "cpu"), set(args.parts)
    updates: dict[str, Any] = {"device": str(device), "seed": int(args.seed)}
    if 3 in parts:
        updates["part3_ramp_saturation"] = run_part3_ramp_saturation()
        _merge_save_json(updates)
    if 1 in parts or 4 in parts:
        p1, p4 = run_part1_and_part4(device, seed=args.seed, limit=args.limit)
        if 1 in parts:
            updates["part1_cancellation_and_energy_scoring"] = p1
        if 4 in parts:
            updates["part4_soft_gate_and_sensitivity"] = p4
        _merge_save_json(updates)
    if 2 in parts:
        updates["part2_aba_stability_plasticity"] = run_part2_aba_experiment(device, n_seeds=args.aba_seeds)
        _merge_save_json(updates)
    print(f"All requested parts {sorted(parts)} persisted atomically to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
