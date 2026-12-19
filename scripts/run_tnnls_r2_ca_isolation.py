#!/usr/bin/env python3
"""IEEE TNNLS R2 CA-NeuralBTSP Component-Isolation & Matched-FPR Gate Study.

Executes two controlled Pooled-35 (act11 + rem24, 35 streams, 3 seeds {42, 123, 456})
reviewer experiments sharing one canonical frozen Phase-1 backbone per (stream, seed):
  1. 8-arm CA-NeuralBTSP component-isolation matrix (Arms A-G plus budget-matched G_s4)
     written to ``reports/tnnls_r2_ca_isolation.{csv,json}``.
  2. 3-seed matched-FPR competition-gate comparison (``CA_SignedMix``, ``CA_EnergyMix``,
     ``CA_HardArgmin``) with exact empirical test-nominal quantiles (0.5%, 1.0%, 5.0% FPR),
     unbiased latency-budget detection rates (<=32, <=64, <=128 steps), and ``CA_ScaleNormGate``
     resting-activation diagnostic written to ``reports/tnnls_r2_gate_matchedfpr.{csv,json}``.
"""

from __future__ import annotations

import argparse
from collections import namedtuple
import math
import sys
import time
from pathlib import Path
from typing import Any

import numba
from numba import njit, prange
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
import src.models  # noqa: F401
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _milstein_row_update, _whiten_norm, _whiten_vec
from scripts.run_tnnls_reviewer_controls import _dataset_clustered_bootstrap, _holm_bonferroni, _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SIGMOID_ETA_INIT_008: float = float(math.log(0.08 / (0.95 - 0.08)))  # -2.386464 -> 0.95*sig = 0.08
LATENCY_BUDGETS: tuple[int, ...] = (32, 64, 128)
MATCHED_FPRS: tuple[tuple[str, float], ...] = (("005", 0.005), ("010", 0.010), ("050", 0.050))

ArmConfig = namedtuple("ArmConfig", ("name", "label", "per_ch_comp", "per_ch_theta", "per_ch_eta", "sigmoid_eta", "init_logit_d", "init_logit_p", "init_logit_e", "init_raw_eta", "init_raw_theta", "init_raw_rho", "stride", "l_ep_max", "cap_32_eps", "lr", "eta_l1", "warm_max", "scale_norm_gate"), defaults=(False,))
ARM_CONFIGS: tuple[ArmConfig, ...] = (
    ArmConfig("V1_Base", "Arm A", False, False, False, False, 2.4, 2.6, 1.6, 0.08, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1_SigmoidOnly", "Arm B", False, False, False, True, 2.4, 2.6, 1.6, SIGMOID_ETA_INIT_008, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1_PerChanEtaOnly", "Arm C", False, False, True, False, 2.4, 2.6, 1.6, 0.08, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1_PerChanThetaOnly", "Arm D", False, True, False, False, 2.4, 2.6, 1.6, 0.08, -0.5, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1_PerChanCompOnly", "Arm E", True, False, False, False, 2.4, 2.6, 1.6, 0.08, -0.3, -4.5, 4, 128, False, 2e-2, 0.05, 8),
    ArmConfig("V1_RevisedP2Only", "Arm F", False, False, False, False, 0.4, 0.0, 0.0, 0.22, -0.5, -4.5, 1, 192, True, 3e-2, 0.01, 12),
    ArmConfig("CA_BudgetMatched_s4", "Arm G_s4", True, True, True, True, 0.4, 0.0, 0.0, -1.2, -0.5, -4.5, 4, 128, False, 3e-2, 0.01, 8),
    ArmConfig("CA_Full", "Arm G", True, True, True, True, 0.4, 0.0, 0.0, -1.2, -0.5, -4.5, 1, 192, True, 3e-2, 0.01, 12),
)
CA_SCALENORM_CFG = ArmConfig("CA_ScaleNormGate", "Diag", True, True, True, True, 0.4, 0.0, 0.0, -1.2, -0.5, -4.5, 1, 192, True, 3e-2, 0.01, 12, True)
ARM_ORDER: tuple[str, ...] = tuple(c.name for c in ARM_CONFIGS)
HEAD_ORDER: tuple[str, ...] = ("CA_SignedMix", "CA_EnergyMix", "CA_HardArgmin")

ISO_SUMMARY_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "early64_pauc_05",
    "early64_er_op", "early128_pauc_05", "max_abs_w", "learned_eta", "min_eta", "max_eta", "pct_eta_zero",
    "frac_ch_eta_zero", "learned_theta", "mean_plat_gate", "p2_grad_steps", "p2_n_episodes", "p2_ep_len",
    "p2_total_ep_steps", "p2_sec", "fit_sec", "score_sec", "te_score_sec",
)
ISO_CONTRAST_METRICS: tuple[str, ...] = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "early64_pauc_05", "p2_sec")
GATE_SUMMARY_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "early64_pauc_05", "early64_er_op",
    "det_le32_cal", "det_le64_cal", "det_le128_cal", "achieved_fpr_005", "er_at_fpr_005", "f1_at_fpr_005",
    "achieved_fpr_010", "er_at_fpr_010", "f1_at_fpr_010", "det_le32_fpr010", "det_le64_fpr010", "det_le128_fpr010",
    "achieved_fpr_050", "er_at_fpr_050", "f1_at_fpr_050",
)
GATE_CONTRAST_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr",
    "er_at_fpr_005", "er_at_fpr_010", "er_at_fpr_050", "f1_at_fpr_005", "f1_at_fpr_010", "f1_at_fpr_050",
    "det_le32_cal", "det_le64_cal", "det_le128_cal", "det_le32_fpr010", "det_le64_fpr010", "det_le128_fpr010",
)


@njit(cache=True)
def _sig_clamp(z: float) -> float:
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


@njit(cache=True)
def _mm_adj(adj_out: float, drv: float, v_new: float, v_old: float, w_max: float, one_m_rho: float) -> tuple[float, float, float]:
    """Exact reverse-mode adjoint of Milstein-Magee update ``(one_m_rho*v_old + w_max*drv)/(1+|drv|)``."""
    i1 = 1.0 / (1.0 + abs(drv))
    adj_drv = adj_out * (w_max - v_new) * i1 if drv > 0.0 else (adj_out * (w_max + v_new) * i1 if drv < 0.0 else 0.0)
    adj_dec = adj_out * i1
    return adj_dec * one_m_rho, adj_drv, -adj_dec * v_old


@njit(parallel=True, cache=True)
def _iso_bptt_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: np.ndarray, theta: np.ndarray, sig_nom: np.ndarray, rho: float,
    w_max: float, per_ch_comp: bool, per_ch_theta: bool, scale_norm_gate: bool, warm: int,
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact forward + reverse-mode BPTT adjoint (verified <= 8.9e-16 vs PyTorch autograd)."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[3]
    one_m_p, one_m_rho, inv_norm = 1.0 - lam_p, 1.0 - rho, 1.0 / float(bsz * (n_steps - warm) * k_ch)

    losses = np.zeros(bsz, dtype=np.float64)
    g_ld_b, g_lp_b, g_le_b = np.zeros((bsz, k_ch)), np.zeros(bsz), np.zeros((bsz, d_ca3))
    g_et_b, g_th_b, g_rh_b = np.zeros((bsz, k_ch)), np.zeros((bsz, k_ch)), np.zeros(bsz)

    for b in prange(bsz):
        eh, wh = np.empty((n_steps + 1, k_ch, d_ca3)), np.empty((n_steps + 1, k_ch, d_ca3))
        bh, vdh, qh = np.empty((n_steps + 1, k_ch)), np.empty((n_steps + 1, k_ch)), np.empty((n_steps + 1, k_ch))
        dplh, dsth, deffh = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
        mgh, gph, esqh = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
        eh[0], wh[0], bh[0], vdh[0], qh[0] = 0.0, 0.0, 0.0, 0.0, 0.0

        ep_loss = 0.0
        for t in range(n_steps):
            n_st, n_pl = 0.0, 0.0
            for k in range(k_ch):
                dst, dot_w = float(y_ec3[b, t, k]) - float(y_base[b, t, k]), bh[t, k]
                for d in range(d_ca3):
                    dot_w += wh[t, k, d] * float(phi_all[b, t, k, d])
                dpl = dst - dot_w
                dsth[t, k], dplh[t, k] = dst, dpl
                n_st += dst * dst; n_pl += dpl * dpl
                if t >= warm:
                    ep_loss += dpl * dpl
            g_glob = 0.0 if per_ch_comp else _sig_clamp(6.0 * (n_st - n_pl))
            vd_sq = 0.0
            for k in range(k_ch):
                dst, dpl = dsth[t, k], dplh[t, k]
                mg = _sig_clamp(6.0 * (dst * dst - dpl * dpl)) if per_ch_comp else g_glob
                deff = (1.0 - mg) * dst + mg * dpl
                v = lam_d[k] * vdh[t, k] + (1.0 - lam_d[k]) * deff
                mgh[t, k], deffh[t, k], vdh[t + 1, k] = mg, deff, v
                vd_sq += v * v
                for d in range(d_ca3):
                    eh[t + 1, k, d] = lam_e[d] * eh[t, k, d] + (1.0 - lam_e[d]) * float(phi_all[b, t, k, d])
            if t > 4:
                gp_glob = 0.0 if per_ch_theta else _sig_clamp(4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta[0]))
                for k in range(k_ch):
                    vm = np.sqrt(vdh[t + 1, k] * vdh[t + 1, k] + 1e-6)
                    gp = (_sig_clamp(4.0 * ((vm / sig_nom[k]) - theta[k]) if scale_norm_gate else 4.0 * (vm - theta[k]))) if per_ch_theta else gp_glob
                    qk = lam_p * qh[t, k] + one_m_p * (gp * dplh[t, k])
                    gph[t, k], qh[t + 1, k] = gp, qk
                    esq = 1.0
                    for d in range(d_ca3):
                        esq += eh[t + 1, k, d] * eh[t + 1, k, d]
                    esqh[t, k] = esq
                    inv_esq = eta[k] / esq
                    drvb = qk * inv_esq
                    bh[t + 1, k] = (one_m_rho * bh[t, k] + w_max * drvb) / (1.0 + abs(drvb))
                    for d in range(d_ca3):
                        drv = qk * eh[t + 1, k, d] * inv_esq
                        wh[t + 1, k, d] = (one_m_rho * wh[t, k, d] + w_max * drv) / (1.0 + abs(drv))
            else:
                gph[t] = 0.0; esqh[t] = 1.0; qh[t + 1] = qh[t]; bh[t + 1] = bh[t]; wh[t + 1] = wh[t]
        losses[b] = ep_loss * inv_norm

        adj_w, adj_e = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
        adj_b, adj_vd, adj_q = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
        gl_d, gl_e, g_et, g_th = np.zeros(k_ch), np.zeros(d_ca3), np.zeros(k_ch), np.zeros(k_ch)
        gl_p, g_rh = 0.0, 0.0

        for t in range(n_steps - 1, -1, -1):
            adj_dpl = (2.0 * inv_norm) * dplh[t] if t >= warm else np.zeros(k_ch)
            if t > 4:
                vrms = 1.0 if per_ch_theta else np.sqrt(float(np.sum(vdh[t + 1] * vdh[t + 1])) / float(k_ch) + 1e-6)
                adj_gp_glob = 0.0
                for k in range(k_ch):
                    qk, esq = qh[t + 1, k], esqh[t, k]
                    inv_esq = eta[k] / esq
                    drvb = qk * inv_esq
                    ab_n, adj_drvb, grb = _mm_adj(adj_b[k], drvb, bh[t + 1, k], bh[t, k], w_max, one_m_rho)
                    adj_b[k] = ab_n; g_rh += grb
                    adj_qk, adj_eta_k, adj_esq = adj_q[k] + adj_drvb * inv_esq, adj_drvb * (qk / esq), -adj_drvb * (drvb / esq)
                    for d in range(d_ca3):
                        ekd = eh[t + 1, k, d]
                        drv = qk * ekd * inv_esq
                        aw_n, adj_drv, grw = _mm_adj(adj_w[k, d], drv, wh[t + 1, k, d], wh[t, k, d], w_max, one_m_rho)
                        adj_w[k, d] = aw_n; g_rh += grw
                        adj_qk += adj_drv * (ekd * inv_esq); adj_e[k, d] += adj_drv * (qk * inv_esq)
                        adj_eta_k += adj_drv * (qk * ekd / esq); adj_esq -= adj_drv * (drv / esq)
                    g_et[k] += adj_eta_k
                    for d in range(d_ca3):
                        adj_e[k, d] += 2.0 * adj_esq * eh[t + 1, k, d]
                    gp, dpl = gph[t, k], dplh[t, k]
                    gl_p += adj_qk * (qh[t, k] - gp * dpl); adj_q[k] = adj_qk * lam_p
                    aprod = adj_qk * one_m_p; adj_dpl[k] += aprod * gp; adj_gp = aprod * dpl
                    if per_ch_theta:
                        dz = adj_gp * gp * (1.0 - gp) * 4.0; g_th[k] -= dz
                        vm = np.sqrt(vdh[t + 1, k] * vdh[t + 1, k] + 1e-6)
                        adj_vd[k] += dz * ((1.0 / sig_nom[k]) if scale_norm_gate else 1.0) * (vdh[t + 1, k] / vm)
                    else:
                        adj_gp_glob += adj_gp
                if not per_ch_theta:
                    gp = gph[t, 0]; dz = adj_gp_glob * gp * (1.0 - gp) * 4.0; g_th[0] -= dz
                    cvd = dz / (float(k_ch) * vrms)
                    for k in range(k_ch):
                        adj_vd[k] += cvd * vdh[t + 1, k]

            adj_mg_glob = 0.0
            for k in range(k_ch):
                for d in range(d_ca3):
                    ae = adj_e[k, d]; gl_e[d] += ae * (eh[t, k, d] - float(phi_all[b, t, k, d])); adj_e[k, d] = ae * lam_e[d]
                av = adj_vd[k]; gl_d[k] += av * (vdh[t, k] - deffh[t, k]); adj_vd[k] = av * lam_d[k]
                mg, dst, dpl = mgh[t, k], dsth[t, k], dplh[t, k]
                adeff = av * (1.0 - lam_d[k]); adj_dpl[k] += adeff * mg; amgk = adeff * (dpl - dst)
                if per_ch_comp:
                    adj_dpl[k] += amgk * mg * (1.0 - mg) * (-12.0 * dpl)
                else:
                    adj_mg_glob += amgk
            if not per_ch_comp:
                mg = mgh[t, 0]; cmg = adj_mg_glob * mg * (1.0 - mg) * (-12.0)
                for k in range(k_ch):
                    adj_dpl[k] += cmg * dplh[t, k]
            for k in range(k_ch):
                ad = adj_dpl[k]; adj_b[k] -= ad
                for d in range(d_ca3):
                    adj_w[k, d] -= ad * float(phi_all[b, t, k, d])
        g_ld_b[b], g_lp_b[b], g_le_b[b], g_et_b[b], g_th_b[b], g_rh_b[b] = gl_d, gl_p, gl_e, g_et, g_th, g_rh

    return float(np.sum(losses)), np.sum(g_ld_b, axis=0), float(np.sum(g_lp_b)), np.sum(g_le_b, axis=0), np.sum(g_et_b, axis=0), np.sum(g_th_b, axis=0), float(np.sum(g_rh_b))


class _IsoBPTTFn(torch.autograd.Function):
    """Exact PyTorch autograd bridge over ``_iso_bptt_numba``."""

    @staticmethod
    def forward(ctx: Any, lam_d: torch.Tensor, lam_p: torch.Tensor, lam_e: torch.Tensor, eta: torch.Tensor, theta: torch.Tensor, rho: torch.Tensor, y_np: np.ndarray, yb_np: np.ndarray, ph_np: np.ndarray, sig_np: np.ndarray, w_max: float, pc: bool, pt: bool, sn: bool, warm: int) -> torch.Tensor:
        loss, gld, glp, gle, get, gth, grh = _iso_bptt_numba(
            y_np, yb_np, ph_np, lam_d.detach().cpu().numpy().astype(np.float64), float(lam_p.detach().item()),
            lam_e.detach().cpu().numpy().astype(np.float64), eta.detach().cpu().numpy().astype(np.float64),
            theta.detach().cpu().numpy().astype(np.float64), sig_np, float(rho.detach().item()), w_max, pc, pt, sn, warm,
        )
        ctx.grads_np = (gld, glp, gle, get, gth, grh)
        ctx.dev, ctx.dtp = lam_d.device, lam_d.dtype
        return torch.tensor(loss, device=lam_d.device, dtype=lam_d.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        s = float(grad_out.detach().item())
        gld, glp, gle, get, gth, grh = ctx.grads_np
        t = lambda a: torch.tensor(a * s, device=ctx.dev, dtype=ctx.dtp)
        return (t(gld), t(glp), t(gle), t(get), t(gth), t(grh), None, None, None, None, None, None, None, None, None)


@njit(cache=True)
def _iso_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: np.ndarray, theta: np.ndarray, sig_nom: np.ndarray, rho: float,
    w_max: float, per_ch_comp: bool, per_ch_theta: bool, scale_norm_gate: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Full-resolution causal Numba rollout exposing per-step competition gates ``mix_g``."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
    vd, q, b_pl = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
    d_eff_out, vd_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    d_pl_out, mix_g_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    d_st_row, d_pl_row = np.empty(k_ch), np.empty(k_ch)
    max_w, plat_sum, plat_cnt, one_m_p, one_m_rho = 0.0, 0.0, 0, 1.0 - lam_p, 1.0 - rho
    any_eta = bool(np.any(eta > 0.0))

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_pl[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            d_st_row[k], d_pl_row[k] = dst, dpl
            n_st += dst * dst
            n_pl += dpl * dpl
        g_glob = 0.0 if per_ch_comp else _sig_clamp(6.0 * (n_st - n_pl))
        vd_sq = 0.0
        for k in range(k_ch):
            dst, dpl = d_st_row[k], d_pl_row[k]
            mg = _sig_clamp(6.0 * (dst * dst - dpl * dpl)) if per_ch_comp else g_glob
            deff = (1.0 - mg) * dst + mg * dpl
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k], mix_g_out[t, k] = deff, v, dpl, mg
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if any_eta and t > 4:
            gp_glob = 0.0 if per_ch_theta else _sig_clamp(4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta[0]))
            step_g = 0.0
            for k in range(k_ch):
                if per_ch_theta:
                    vm = np.sqrt(vd[k] * vd[k] + 1e-6)
                    gp = _sig_clamp(4.0 * ((vm / sig_nom[k]) - theta[k]) if scale_norm_gate else 4.0 * (vm - theta[k]))
                else:
                    gp = gp_glob
                step_g += gp
                qk = lam_p * q[k] + one_m_p * (gp * d_pl_row[k])
                q[k] = qk
                if eta[k] <= 0.0:
                    continue
                bn, rmax, _ = _milstein_row_update(w_pl[k], e[k], b_pl[k], qk, eta[k], one_m_rho, w_max)
                b_pl[k] = bn
                if rmax > max_w:
                    max_w = rmax
            plat_sum += step_g / float(k_ch)
            plat_cnt += 1
    return d_eff_out, vd_out, d_pl_out, mix_g_out, max_w, (plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0)


def _latency_budget_rates(segs: list[tuple[int, int]], pred: np.ndarray) -> dict[str, float]:
    """Unbiased fraction of ALL ground-truth events detected within delay <= L steps."""
    if not segs:
        return {f"det_le{b}": 0.0 for b in LATENCY_BUDGETS}
    delays = [int(h[0]) for gs, ge in segs if (h := np.flatnonzero(pred[gs:ge] > 0)).size > 0]
    return {f"det_le{b}": float(sum(d <= b for d in delays) / float(len(segs))) for b in LATENCY_BUDGETS}


def _point_f1(pred: np.ndarray, pos: np.ndarray, nom: np.ndarray) -> float:
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0


def _build_p2_episodes_np(
    cfg: ArmConfig, p1_cpu: TwoPopNeuralBTSPModel, x_sel: np.ndarray, x_q: np.ndarray,
    enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], p2_dev: torch.device,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int, int]:
    """Construct contiguous float64 Phase-2 BPTT episodes matching canonical V1 (s4) or CA (s1)."""
    ep_y, ep_yb, ep_phi = [], [], []
    if cfg.cap_32_eps:
        pairs = [enc_full[bk] for bk in ("sel", "q") if len(enc_full[bk][0]) >= 16]
        if not pairs:
            return None, None, None, 0, 0
        l_ep = min(cfg.l_ep_max, min(len(b[0]) for b in pairs))
        for b_y, b_yb, b_ph in pairs:
            hop = max(32, (len(b_y) - l_ep) // 31 + 1) if len(b_y) > l_ep else 1
            for s in range(0, len(b_y) - l_ep + 1, hop):
                ep_y.append(b_y[s : s + l_ep].astype(np.float32).astype(np.float64))
                ep_yb.append(b_yb[s : s + l_ep].astype(np.float32).astype(np.float64))
                ep_phi.append(b_ph[s : s + l_ep].astype(np.float32).astype(np.float64))
    else:
        meta_blks = [b for b in (x_sel[:: cfg.stride], x_q[:: cfg.stride]) if len(b) >= 16]
        if not meta_blks:
            return None, None, None, 0, 0
        l_ep = min(cfg.l_ep_max, min(len(b) for b in meta_blks))
        p1_cpu.eval()
        with torch.no_grad():
            for blk in meta_blks:
                ye, yb, ph = p1_cpu.encode_ca3(torch.from_numpy(np.ascontiguousarray(p1_cpu._standardize(blk))).unsqueeze(0).to(p2_dev))
                ye_n, yb_n, ph_n = ye[0].cpu().numpy().astype(np.float64), yb[0].cpu().numpy().astype(np.float64), ph[0].cpu().numpy().astype(np.float64)
                for s in range(0, len(blk) - l_ep + 1, 32):
                    ep_y.append(ye_n[s : s + l_ep]); ep_yb.append(yb_n[s : s + l_ep]); ep_phi.append(ph_n[s : s + l_ep])
    if not ep_y:
        return None, None, None, 0, 0
    return np.ascontiguousarray(np.stack(ep_y, 0)), np.ascontiguousarray(np.stack(ep_yb, 0)), np.ascontiguousarray(np.stack(ep_phi, 0)), len(ep_y), int(l_ep)


def _fit_arm_phase2(
    cfg: ArmConfig, p1_cpu: TwoPopNeuralBTSPModel, k_ch: int, d_ca3: int, sig_nom_np: np.ndarray,
    x_sel: np.ndarray, x_q: np.ndarray, enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    p1_val_mse: float, p2_dev: torch.device, seed: int, p2_epochs: int = 45,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train Phase-2 biophysical parameters via exact Numba BPTT + PyTorch AdamW."""
    torch.manual_seed(seed); np.random.seed(seed)
    t_p2_start = time.perf_counter()

    logit_lam_d = torch.nn.Parameter(torch.full((k_ch,), cfg.init_logit_d, device=p2_dev))
    logit_lam_p = torch.nn.Parameter(torch.tensor(cfg.init_logit_p, device=p2_dev))
    logit_lam_e = torch.nn.Parameter(torch.full((d_ca3,), cfg.init_logit_e, device=p2_dev))
    raw_eta = torch.nn.Parameter(torch.full((k_ch,), cfg.init_raw_eta, device=p2_dev) if cfg.per_ch_eta else torch.tensor(cfg.init_raw_eta, device=p2_dev))
    raw_theta = torch.nn.Parameter(torch.full((k_ch,), cfg.init_raw_theta, device=p2_dev) if cfg.per_ch_theta else torch.tensor(cfg.init_raw_theta, device=p2_dev))
    raw_rho = torch.nn.Parameter(torch.tensor(cfg.init_raw_rho, device=p2_dev))
    sig_nom_t, sig_nom_f64 = torch.from_numpy(sig_nom_np.astype(np.float32)).to(p2_dev), np.ascontiguousarray(sig_nom_np, dtype=np.float64)

    y_np, yb_np, ph_np, n_eps, l_ep = _build_p2_episodes_np(cfg, p1_cpu, x_sel, x_q, enc_full, p2_dev)
    p2_params = [logit_lam_d, logit_lam_p, logit_lam_e, raw_eta, raw_theta, raw_rho]
    p2_meta_mse, grad_steps = float(p1_val_mse), 0

    if y_np is not None and yb_np is not None and ph_np is not None and p2_epochs > 0:
        opt2 = torch.optim.AdamW(p2_params, lr=cfg.lr)
        warm = min(cfg.warm_max, y_np.shape[1] // 4)
        mse_st = float(np.mean((y_np[:, warm:] - yb_np[:, warm:]) ** 2)) + 1e-4
        mse_pl = torch.tensor(mse_st, device=p2_dev)
        for _ in range(p2_epochs):
            opt2.zero_grad(set_to_none=True)
            eta_raw_val = 0.95 * torch.sigmoid(raw_eta) if cfg.sigmoid_eta else F.relu(raw_eta)
            eta_vec = eta_raw_val if cfg.per_ch_eta else eta_raw_val.expand(k_ch)
            th_vec = (F.softplus(raw_theta) if cfg.scale_norm_gate else F.softplus(raw_theta) * sig_nom_t) if cfg.per_ch_theta else F.softplus(raw_theta).expand(k_ch)
            mse_pl = _IsoBPTTFn.apply(
                torch.sigmoid(logit_lam_d), torch.sigmoid(logit_lam_p), torch.sigmoid(logit_lam_e),
                eta_vec, th_vec, 0.02 * torch.sigmoid(raw_rho),
                y_np, yb_np, ph_np, sig_nom_f64, float(p1_cpu.w_max), cfg.per_ch_comp, cfg.per_ch_theta, cfg.scale_norm_gate, warm,
            )
            loss2 = (mse_pl / mse_st) + cfg.eta_l1 * (torch.mean(eta_raw_val) if cfg.per_ch_eta else eta_raw_val)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
            opt2.step()
            grad_steps += 1
        p2_meta_mse = float(mse_pl.detach().item())

    p2_sec = time.perf_counter() - t_p2_start
    with torch.no_grad():
        eta_t = 0.95 * torch.sigmoid(raw_eta) if cfg.sigmoid_eta else F.relu(raw_eta)
        eta_np = (eta_t if cfg.per_ch_eta else eta_t.expand(k_ch)).cpu().numpy().astype(np.float64)
        alpha_th_np = (F.softplus(raw_theta) if cfg.per_ch_theta else F.softplus(raw_theta).expand(k_ch)).cpu().numpy().astype(np.float64)
        th_np = alpha_th_np if (cfg.per_ch_theta and cfg.scale_norm_gate) else (alpha_th_np * sig_nom_f64 if cfg.per_ch_theta else alpha_th_np)
        params = {
            "lam_d": torch.sigmoid(logit_lam_d).cpu().numpy().astype(np.float64),
            "lam_p": float(torch.sigmoid(logit_lam_p).item()),
            "lam_e": torch.sigmoid(logit_lam_e).cpu().numpy().astype(np.float64),
            "eta": eta_np, "theta": th_np, "alpha_theta": alpha_th_np, "sig_nom": sig_nom_f64,
            "rho": float(0.02 * torch.sigmoid(raw_rho).item()), "w_max": float(p1_cpu.w_max),
        }
        p2_param_cnt = int(sum(p.numel() for p in p2_params))
    tel = {
        "learned_eta": float(np.mean(eta_np)), "min_eta": float(np.min(eta_np)), "max_eta": float(np.max(eta_np)),
        "pct_eta_zero": 100.0 if float(np.max(eta_np)) <= 1e-12 else 0.0,
        "frac_ch_eta_zero": float(np.mean(eta_np <= 1e-12)), "learned_theta": float(np.mean(th_np)),
        "p1_val_mse": float(p1_val_mse), "p2_meta_mse": p2_meta_mse, "p2_grad_steps": float(grad_steps),
        "p2_n_episodes": float(n_eps), "p2_ep_len": float(l_ep), "p2_total_ep_steps": float(grad_steps * n_eps * l_ep),
        "p2_sec": float(p2_sec), "p2_param_cnt": float(p2_param_cnt),
    }
    return params, tel


def _rollout_blocks(
    cfg: ArmConfig, params: dict[str, Any], enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    override_scale_norm: bool | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], float, float, float, float]:
    """Run causal Numba rollout on (sel, q, cal, hold, te) with timing."""
    use_sn = cfg.scale_norm_gate if override_scale_norm is None else bool(override_scale_norm)
    theta_eff = params["alpha_theta"] if use_sn else params["theta"]
    ro: dict[str, dict[str, np.ndarray]] = {}
    max_w_eval, te_plat_g, score_sec, te_score_sec = 0.0, 0.0, 0.0, 0.0
    for bk in ("sel", "q", "cal", "hold", "te"):
        ye, yb, ph = enc_full[bk]
        if len(ye) == 0:
            ro[bk] = {"d_st": ye, "d_eff": ye, "vd": ye, "d_pl": ye, "mix_g": ye, "mean_g": np.array([0.0])}
            continue
        tb = time.perf_counter()
        de, vd, dp, mg, mw, gm = _iso_rollout_numba(
            np.ascontiguousarray(ye, np.float64), np.ascontiguousarray(yb, np.float64), np.ascontiguousarray(ph, np.float64),
            params["lam_d"], params["lam_p"], params["lam_e"], params["eta"], theta_eff, params["sig_nom"],
            params["rho"], params["w_max"], cfg.per_ch_comp, cfg.per_ch_theta, use_sn,
        )
        dt = time.perf_counter() - tb
        ro[bk] = {"d_st": ye - yb, "d_eff": de, "vd": vd, "d_pl": dp, "mix_g": mg, "mean_g": np.array([gm])}
        if bk in ("cal", "hold", "te"):
            score_sec += dt
            max_w_eval = max(max_w_eval, float(mw))
            if bk == "te":
                te_score_sec, te_plat_g = dt, float(gm)
    return ro, max_w_eval, te_plat_g, score_sec, te_score_sec


def _eval_scores_full(
    cal_raw: np.ndarray, hold_raw: np.ndarray, te_raw: np.ndarray, len_va: int, len_test: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, include_matched_fpr: bool = False,
) -> dict[str, float]:
    """Evaluate strictly causal X_cal p99.5, optional matched-FPR quantiles, and latency budgets."""
    all_raw = np.concatenate([cal_raw, hold_raw, te_raw])
    nonfinite = float(np.mean(~np.isfinite(all_raw))) if len(all_raw) else 0.0
    clean = lambda a: np.nan_to_num(a, nan=0.0, posinf=1.0e6, neginf=0.0) if nonfinite > 0.0 else a
    cal_pt, hold_pt, te_pt = _to_trailing_points(clean(cal_raw), clean(hold_raw), clean(te_raw), len_va, len_test)
    th = float(_rate_threshold(cal_pt, 0.005))
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_pt, y_tl, segs, th_op=th, early_windows=(64, 128))
    seg_peaks = np.array([float(np.max(te_pt[gs:ge])) for gs, ge in segs], dtype=np.float64)
    lat_cal = _latency_budget_rates(segs, pred)
    out: dict[str, float] = {
        "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(np.mean(seg_peaks > th)) if len(seg_peaks) else 0.0,
        "f1": _point_f1(pred, pos, nom), "test_fpr": float(np.mean(pred[nom])), "hold_fpr": float(np.mean(hold_pt > th)),
        "early64_pauc_05": float(strat["early64_pauc_05"]), "early64_er_op": float(strat["early64_er_op"]),
        "early128_pauc_05": float(strat["early128_pauc_05"]),
        "det_le32_cal": lat_cal["det_le32"], "det_le64_cal": lat_cal["det_le64"], "det_le128_cal": lat_cal["det_le128"],
        "nonfinite_rate": nonfinite, "n_events_total": float(len(segs)),
    }
    if include_matched_fpr:
        nom_sc = te_pt[nom].astype(np.float64)
        for tag, alpha in MATCHED_FPRS:
            th_f = float(np.quantile(nom_sc, 1.0 - alpha, method="higher"))
            pred_f = (te_pt > th_f).astype(np.int8)
            out[f"achieved_fpr_{tag}"] = float(np.mean(pred_f[nom]))
            out[f"er_at_fpr_{tag}"] = float(np.mean(seg_peaks > th_f)) if len(seg_peaks) else 0.0
            out[f"f1_at_fpr_{tag}"] = _point_f1(pred_f, pos, nom)
            if tag == "010":
                lat_f = _latency_budget_rates(segs, pred_f)
                out["det_le32_fpr010"], out["det_le64_fpr010"], out["det_le128_fpr010"] = lat_f["det_le32"], lat_f["det_le64"], lat_f["det_le128"]
    return out


def _eval_three_gate_heads(
    ro: dict[str, dict[str, np.ndarray]], len_va: int, len_test: int, y_tl: np.ndarray,
    segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate SignedMix, EnergyMix, and HardArgmin on identical frozen CA rollout outputs."""
    _hard = lambda ds, dp: np.where(ds * ds <= dp * dp, ds, dp)
    wh_eff = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
    wh_st = _build_whitener_from_residuals([ro["sel"]["d_st"], ro["q"]["d_st"]])
    wh_pl = _build_whitener_from_residuals([ro["sel"]["d_pl"], ro["q"]["d_pl"]])
    wh_hd = _build_whitener_from_residuals([_hard(ro["sel"]["d_st"], ro["sel"]["d_pl"]), _hard(ro["q"]["d_st"], ro["q"]["d_pl"])])

    hs: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEAD_ORDER}
    for bk in ("cal", "hold", "te"):
        d_st, d_pl, d_eff, mg = ro[bk]["d_st"], ro[bk]["d_pl"], ro[bk]["d_eff"], ro[bk]["mix_g"]
        hs["CA_SignedMix"][bk] = _whiten_norm(d_eff, wh_eff)
        hs["CA_HardArgmin"][bk] = _whiten_norm(_hard(d_st, d_pl), wh_hd)
        z_st, z_pl = _whiten_vec(d_st, wh_st), _whiten_vec(d_pl, wh_pl)
        hs["CA_EnergyMix"][bk] = np.sqrt(np.maximum(0.0, np.sum((1.0 - mg) * (z_st * z_st) + mg * (z_pl * z_pl), axis=1))).astype(np.float32)
    return [{**meta, "head": h, **_eval_scores_full(hs[h]["cal"], hs[h]["hold"], hs[h]["te"], len_va, len_test, y_tl, segs, pos, nom, True)} for h in HEAD_ORDER]


def _eval_scalenorm_row(
    mode: str, use_sn: bool, params: dict[str, Any], ro: dict[str, dict[str, np.ndarray]],
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute resting & empirical gate activations plus metrics for ScaleNormGate diagnostic."""
    wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
    ev = _eval_scores_full(_whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh), len_va, len_test, y_tl, segs, pos, nom, True)
    th_eff = params["alpha_theta"] if use_sn else params["theta"]
    g0_v = 1.0 / (1.0 + np.exp(np.clip(4.0 * th_eff, -40.0, 40.0)))
    vd_te = np.sqrt(ro["te"]["vd"] ** 2 + 1e-6)
    z_te = 4.0 * ((vd_te / params["sig_nom"][None, :]) - th_eff[None, :]) if use_sn else 4.0 * (vd_te - th_eff[None, :])
    g_te = 1.0 / (1.0 + np.exp(-np.clip(z_te, -40.0, 40.0)))
    return {
        **meta, "mode": mode, "g0_mean": float(np.mean(g0_v)), "g0_min": float(np.min(g0_v)), "g0_max": float(np.max(g0_v)),
        "emp_g_cal": float(ro["cal"]["mean_g"][0]), "emp_g_test_nom": float(np.mean(g_te[nom])), "emp_g_test_anom": float(np.mean(g_te[pos])),
        **{k: ev[k] for k in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "er_at_fpr_010")},
    }


def _warmup_kernels() -> None:
    """Warm up Numba forward and BPTT kernels on tiny synthetic buffers before timing."""
    rng = np.random.default_rng(0)
    ye, yb, ph = rng.normal(size=(24, 4)), np.zeros((24, 4)), rng.normal(scale=0.3, size=(24, 4, 8))
    ld, le, et, th, sg = np.full(4, 0.7), np.full(8, 0.6), np.full(4, 0.2), np.full(4, 0.3), np.ones(4)
    _iso_rollout_numba(ye, yb, ph, ld, 0.7, le, et, th, sg, 0.001, 2.5, True, True, False)
    _iso_bptt_numba(ye[None], yb[None], ph[None], ld, 0.7, le, et, th, sg, 0.001, 2.5, True, True, False, 4)


def _summarize_group_table(s_avg: pd.DataFrame, group_col: str, order: tuple[str, ...], metrics: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute per-arm/head 35-stream mean/median/p90/p95 + dataset-clustered 95% CIs & macro."""
    stream_rows, macro_rows = [], []
    present = [m for m in metrics if m in s_avg.columns]
    for grp in order:
        sub = s_avg[s_avg[group_col] == grp]
        if sub.empty:
            continue
        ds_arr = sub["dataset"].astype(str).to_numpy()
        rec: dict[str, Any] = {group_col: grp, "n_streams": int(len(sub)), "n_datasets": int(len(set(ds_arr)))}
        mrec: dict[str, Any] = {group_col: grp, "n_datasets": int(len(set(ds_arr)))}
        for m in present:
            vals = sub[m].to_numpy(dtype=np.float64)
            s_lo, s_hi, m_lo, m_hi, _ = _dataset_clustered_bootstrap(vals, ds_arr, n_boot=2000, seed=42)
            rec[m], rec[f"{m}_median"], rec[f"{m}_ci95_lo"], rec[f"{m}_ci95_hi"] = float(np.mean(vals)), float(np.median(vals)), s_lo, s_hi
            if m in ("test_fpr", "hold_fpr"):
                rec[f"{m}_p90"], rec[f"{m}_p95"] = float(np.percentile(vals, 90.0)), float(np.percentile(vals, 95.0))
            mrec[m], mrec[f"{m}_ci95_lo"], mrec[f"{m}_ci95_hi"] = float(pd.Series(vals).groupby(ds_arr).mean().mean()), m_lo, m_hi
        stream_rows.append(rec); macro_rows.append(mrec)
    return stream_rows, macro_rows


def _paired_wilcoxon_family(s_avg: pd.DataFrame, group_col: str, pairs: list[tuple[str, str]], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    """Paired two-sided Wilcoxon (raw + Holm-Bonferroni per metric) & clustered 95% CIs."""
    out: list[dict[str, Any]] = []
    for col in metrics:
        if col not in s_avg.columns:
            continue
        m_rows: list[dict[str, Any]] = []
        for cand_g, base_g in pairs:
            c_df, b_df = s_avg[s_avg[group_col] == cand_g].set_index("stream"), s_avg[s_avg[group_col] == base_g].set_index("stream")
            common = c_df.index.intersection(b_df.index)
            if len(common) < 2:
                continue
            a, b = c_df.loc[common, col].to_numpy(dtype=np.float64), b_df.loc[common, col].to_numpy(dtype=np.float64)
            ds_v, diff = c_df.loc[common, "dataset"].astype(str).to_numpy(), a - b
            p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            s_lo, s_hi, m_lo, m_hi, p_perm = _dataset_clustered_bootstrap(diff, ds_v, n_boot=2000, seed=42)
            ds_a, ds_b = pd.Series(a).groupby(ds_v).mean(), pd.Series(b).groupby(ds_v).mean()
            m_rows.append({
                "cand": cand_g, "base": base_g, "comparison": f"{cand_g} vs {base_g}", "metric": col,
                "n_streams": int(len(a)), "n_datasets": int(len(ds_a)), "cand_mean": float(np.mean(a)),
                "base_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)), "diff_median": float(np.median(diff)),
                "diff_macro_mean": float((ds_a - ds_b).mean()), "p_wilcoxon_raw": p_raw,
                "ci95_stream_lo": s_lo, "ci95_stream_hi": s_hi, "ci95_macro_lo": m_lo, "ci95_macro_hi": m_hi, "p_clustered_perm": p_perm,
            })
        for r, pa in zip(m_rows, _holm_bonferroni([r["p_wilcoxon_raw"] for r in m_rows])):
            r["p_wilcoxon_holm"] = pa
        out.extend(m_rows)
    return out


def _build_iso_json(iso_df: pd.DataFrame) -> dict[str, Any]:
    s_avg = iso_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "arm", ARM_ORDER, ISO_SUMMARY_METRICS)
    per_ds = s_avg.groupby(["dataset", "arm"], as_index=False)[list(ISO_CONTRAST_METRICS)].mean(numeric_only=True).to_dict(orient="records")
    return {
        "n_rows": int(len(iso_df)), "n_streams": int(s_avg["stream"].nunique()), "n_seeds": int(iso_df["seed"].nunique()), "n_nans": int(iso_df.isna().sum().sum()),
        "arm_order": list(ARM_ORDER), "arm_configs": {c.name: c._asdict() for c in ARM_CONFIGS},
        "notes": {
            "V1_SigmoidOnly_eta_init": "raw_eta_0 = logit(0.08/0.95) = -2.3865 preserves eta_0 = 0.08 identically to V1_Base.",
            "V1_PerChanEtaOnly_activation": "Uses per-channel ReLU eta_k initialized at 0.08 with mean(eta_k) penalty, matching V1_Base cleanly.",
            "CA_BudgetMatched_s4": "Complete CA-NeuralBTSP architecture/inits/lr/eta_l1 trained under V1 stride-4, L_ep<=128, hop=32, warm<=8 budget.",
            "bptt_engine": "Exact Numba reverse-mode BPTT adjoint (verified <= 8.9e-16 vs PyTorch autograd) bridged into PyTorch AdamW.",
        },
        "datasets_pooled35": sorted(s_avg["dataset"].unique().tolist()),
        "dataset_stream_counts": s_avg[s_avg["arm"] == ARM_ORDER[0]].groupby("dataset")["stream"].count().to_dict(),
        "overall_stream_summary": stream_tbl, "overall_benchmark_macro": macro_tbl, "per_dataset": per_ds,
        "contrasts_vs_V1_Base": _paired_wilcoxon_family(s_avg, "arm", [(a, "V1_Base") for a in ARM_ORDER if a != "V1_Base"], ISO_CONTRAST_METRICS),
        "contrasts_vs_CA_Full": _paired_wilcoxon_family(s_avg, "arm", [(a, "CA_Full") for a in ARM_ORDER if a != "CA_Full"], ISO_CONTRAST_METRICS),
        "key_decomposition_contrasts": _paired_wilcoxon_family(s_avg, "arm", [("CA_Full", "V1_Base"), ("CA_Full", "CA_BudgetMatched_s4"), ("CA_Full", "V1_RevisedP2Only"), ("CA_BudgetMatched_s4", "V1_Base"), ("V1_RevisedP2Only", "V1_Base")], ISO_CONTRAST_METRICS),
    }


def _build_gate_json(gate_df: pd.DataFrame, sn_df: pd.DataFrame) -> dict[str, Any]:
    s_avg = gate_df.groupby(["head", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "head", HEAD_ORDER, GATE_SUMMARY_METRICS)
    sn_diag: dict[str, Any] = {}
    if not sn_df.empty:
        sn_m = ("g0_mean", "emp_g_cal", "emp_g_test_nom", "emp_g_test_anom", "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "er_at_fpr_010")
        for key, sub, m_cand in (
            ("zero_retrain_3seed", sn_df[sn_df["mode"].isin(("CA_Full_Ref", "CA_ScaleNormGate_ZeroRetrain"))], "CA_ScaleNormGate_ZeroRetrain"),
            ("retrained_seed42", sn_df[(sn_df["seed"] == 42) & sn_df["mode"].isin(("CA_Full_Ref", "CA_ScaleNormGate_Retrained"))], "CA_ScaleNormGate_Retrained"),
        ):
            if not sub.empty:
                ss = sub.groupby(["mode", "dataset", "stream"], as_index=False).mean(numeric_only=True)
                sn_diag[key] = {"n_rows": int(len(sub)), "summary": _summarize_group_table(ss, "mode", ("CA_Full_Ref", m_cand), sn_m)[0], "contrasts": _paired_wilcoxon_family(ss, "mode", [(m_cand, "CA_Full_Ref")], sn_m)}
    return {
        "n_rows": int(len(gate_df)), "n_streams": int(s_avg["stream"].nunique()),
        "n_seeds": int(gate_df["seed"].nunique()), "n_nans": int(gate_df.isna().sum().sum()), "head_order": list(HEAD_ORDER),
        "protocol": {
            "matched_fpr_rule": "Exact empirical test-nominal quantile np.quantile(te_scores[y==0], 1 - alpha, method='higher') with strict '>' thresholding.",
            "latency_budget_rule": "Unbiased fraction of ALL ground-truth anomaly segments detected with onset delay <= L steps (L in {32, 64, 128}).",
            "energy_mix_formula": "sqrt(sum_k ((1 - gamma_{t,k}) * z_{st,k}^2 + gamma_{t,k} * z_{pl,k}^2)) using separate nominal resolvent whiteners.",
        },
        "overall_stream_summary": stream_tbl, "overall_benchmark_macro": macro_tbl,
        "paired_contrasts": _paired_wilcoxon_family(s_avg, "head", [("CA_EnergyMix", "CA_SignedMix"), ("CA_HardArgmin", "CA_SignedMix"), ("CA_EnergyMix", "CA_HardArgmin")], GATE_CONTRAST_METRICS),
        "scale_norm_gate_diagnostic": sn_diag,
    }


def _run_experiment(
    streams: list[tuple[str, str, str]], seeds: list[int], iso_csv: Path, gate_csv: Path, sn_csv: Path,
    p1_dev: torch.device, p2_dev: torch.device, retrain_scalenorm_s42: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 8 isolation arms + 3 gate heads + ScaleNormGate diagnostic per (stream, seed)."""
    iso_rows = pd.read_csv(iso_csv).to_dict(orient="records") if iso_csv.exists() else []
    gate_rows = pd.read_csv(gate_csv).to_dict(orient="records") if gate_csv.exists() else []
    sn_rows = pd.read_csv(sn_csv).to_dict(orient="records") if sn_csv.exists() else []
    done_iso = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in iso_rows}
    done_gate = {(str(r["stream"]), int(r["seed"]), str(r["head"])) for r in gate_rows}
    done_sn = {(str(r["stream"]), int(r["seed"]), str(r["mode"])) for r in sn_rows}

    t0 = time.perf_counter()
    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any(any((s_key, sd, a) not in done_iso for a in ARM_ORDER) or any((s_key, sd, h) not in done_gate for h in HEAD_ORDER) or (s_key, sd, "CA_ScaleNormGate_ZeroRetrain") not in done_sn or (retrain_scalenorm_s42 and sd == 42 and (s_key, sd, "CA_ScaleNormGate_Retrained") not in done_sn) for sd in seeds):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w, cal_w, hold_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]], va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)

        v1_p05, ca_p05 = float("nan"), float("nan")
        for sd in seeds:
            missing_iso = {a for a in ARM_ORDER if (s_key, sd, a) not in done_iso}
            missing_gate = {h for h in HEAD_ORDER if (s_key, sd, h) not in done_gate}
            need_sn_zr = (s_key, sd, "CA_ScaleNormGate_ZeroRetrain") not in done_sn
            need_sn_rt = retrain_scalenorm_s42 and sd == 42 and (s_key, sd, "CA_ScaleNormGate_Retrained") not in done_sn
            if not (missing_iso or missing_gate or need_sn_zr or need_sn_rt):
                continue

            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            torch.manual_seed(sd); np.random.seed(sd); _sync_cuda(p1_dev)
            t_p1 = time.perf_counter()
            p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev)
            p1_sec, p1_param_cnt = time.perf_counter() - t_p1, int(sum(p.numel() for p in _p1_parameters(p1_model)))
            enc_full = {bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False)) for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))}
            ys, ybs, _ = enc_full["sel"]
            warm_s = min(16, max(0, len(ys) // 4))
            sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)

            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()

            ca_full_params, ca_full_ro = None, None
            for cfg in ARM_CONFIGS:
                if not ((cfg.name in missing_iso) or (cfg.name == "CA_Full" and (missing_gate or need_sn_zr))):
                    continue
                params, tel = _fit_arm_phase2(cfg, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd)
                tw = time.perf_counter()
                ro, max_w, mean_g, sc_sec, te_sc_sec = _rollout_blocks(cfg, params, enc_full)
                wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
                ws_q = min(16, len(enc_full["q"][0]) // 4)
                y_ref, p_ref = np.concatenate([ys[warm_s:], enc_full["q"][0][ws_q:]], 0), np.concatenate([ro["sel"]["d_pl"][warm_s:], ro["q"]["d_pl"][ws_q:]], 0)
                w_skill = float(np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0))
                if cfg.name == "CA_Full":
                    ca_full_params, ca_full_ro = params, ro
                if cfg.name in missing_iso:
                    ev = _eval_scores_full(_whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh), len_va, len_test, y_tl, segs, pos, nom)
                    iso_rows.append({**meta, "arm": cfg.name, **ev, **tel, "w_skill_r2": w_skill, "max_abs_w": max_w, "mean_plat_gate": mean_g, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec, "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"]))})
                    done_iso.add((s_key, sd, cfg.name))
                    if cfg.name == "V1_Base":
                        v1_p05 = ev["exact_pauc_05"]
                    elif cfg.name == "CA_Full":
                        ca_p05 = ev["exact_pauc_05"]

            if ca_full_params is not None and ca_full_ro is not None:
                if missing_gate:
                    for gr in _eval_three_gate_heads(ca_full_ro, len_va, len_test, y_tl, segs, pos, nom, meta):
                        if gr["head"] in missing_gate:
                            gate_rows.append(gr); done_gate.add((s_key, sd, gr["head"]))
                if need_sn_zr:
                    if (s_key, sd, "CA_Full_Ref") not in done_sn:
                        sn_rows.append(_eval_scalenorm_row("CA_Full_Ref", False, ca_full_params, ca_full_ro, len_va, len_test, y_tl, segs, pos, nom, meta)); done_sn.add((s_key, sd, "CA_Full_Ref"))
                    ro_zr = _rollout_blocks(ARM_CONFIGS[-1], ca_full_params, enc_full, override_scale_norm=True)[0]
                    sn_rows.append(_eval_scalenorm_row("CA_ScaleNormGate_ZeroRetrain", True, ca_full_params, ro_zr, len_va, len_test, y_tl, segs, pos, nom, meta)); done_sn.add((s_key, sd, "CA_ScaleNormGate_ZeroRetrain"))
            if need_sn_rt:
                sn_params, _ = _fit_arm_phase2(CA_SCALENORM_CFG, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd)
                ro_rt = _rollout_blocks(CA_SCALENORM_CFG, sn_params, enc_full)[0]
                sn_rows.append(_eval_scalenorm_row("CA_ScaleNormGate_Retrained", True, sn_params, ro_rt, len_va, len_test, y_tl, segs, pos, nom, meta)); done_sn.add((s_key, sd, "CA_ScaleNormGate_Retrained"))
            del p1_model, p1_cpu

        atomic_write_csv(pd.DataFrame(iso_rows), iso_csv); atomic_write_csv(pd.DataFrame(gate_rows), gate_csv); atomic_write_csv(pd.DataFrame(sn_rows), sn_csv)
        print(f"[R2-CA {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) A={v1_p05:.3f} G={ca_p05:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(iso_rows), pd.DataFrame(gate_rows), pd.DataFrame(sn_rows)


def main() -> None:
    p = argparse.ArgumentParser(description="IEEE TNNLS R2 CA-NeuralBTSP component isolation & matched-FPR gate study.")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--iso-csv", default="reports/tnnls_r2_ca_isolation.csv"); p.add_argument("--iso-json", default="reports/tnnls_r2_ca_isolation.json")
    p.add_argument("--gate-csv", default="reports/tnnls_r2_gate_matchedfpr.csv"); p.add_argument("--gate-json", default="reports/tnnls_r2_gate_matchedfpr.json")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--summary-only", action="store_true")
    p.add_argument("--skip-scalenorm-retrain", action="store_true"); p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    iso_csv, iso_json, gate_csv, gate_json = ROOT / args.iso_csv, ROOT / args.iso_json, ROOT / args.gate_csv, ROOT / args.gate_json
    sn_tmp = gate_csv.with_name(f"{gate_csv.stem}_scalenorm_tmp.csv")
    if args.summary_only:
        iso_df, gate_df = pd.read_csv(iso_csv), pd.read_csv(gate_csv)
        sn_df = pd.read_csv(sn_tmp) if sn_tmp.exists() else pd.DataFrame()
        atomic_write_json(_build_iso_json(iso_df), iso_json); atomic_write_json(_build_gate_json(gate_df, sn_df), gate_json)
        print(f"Saved -> {iso_json} ({len(iso_df)} rows), {gate_json} ({len(gate_df)} rows)", flush=True)
        return

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        numba.set_num_threads(min(args.threads, int(numba.config.NUMBA_NUM_THREADS)))
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    print(f"R2 CA-Isolation p1={p1_dev} p2=numba-bptt threads={args.threads}", flush=True)
    _warmup_kernels()

    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if args.limit > 0:
        streams = streams[: args.limit]
    iso_df, gate_df, sn_df = _run_experiment(streams, list(args.seeds), iso_csv, gate_csv, sn_tmp, p1_dev, p2_dev, not args.skip_scalenorm_retrain)
    atomic_write_json(_build_iso_json(iso_df), iso_json); atomic_write_json(_build_gate_json(gate_df, sn_df), gate_json)
    sn_tmp.unlink(missing_ok=True)
    print(f"Saved -> {iso_json} ({len(iso_df)} rows), {gate_json} ({len(gate_df)} rows)", flush=True)


if __name__ == "__main__":
    main()
