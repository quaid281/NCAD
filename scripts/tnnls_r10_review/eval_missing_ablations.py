#!/usr/bin/env python3
"""IEEE TNNLS R10 Missing Ablations & Theoretical-Tightness Diagnostics.

Closes Reviewer 3.2, 4.2, 4.4, and 5.2 without modifying ``src/`` or ``paper/``:
  1. Independent Eligibility-Trace Ablation (``No Elig.``, ``lam_e == 0``) on
     Pooled-35 (35 streams x 3 seeds) and Fig. 4 10-seed regime switching.
  2. Controlled Transient-Disturbance Probe for the Slow-Error Gate on Fig. 4's
     8-channel generator (10 seeds x 6 durations L x 3 amplitudes A = 18 cells).
  3. Independent ``asinh`` Compression Ablation (linear z-score, ``1e-4`` floor)
     on exact Pooled-35 splits (35 streams x 3 seeds).
  4. Empirical tightness of Eq. (6) capacity bound + ``sigma_min(W_d)`` across
     105 canonical Pooled-35 runs + 1e-12 numerical & Fig. 4 empirical
     verification of the exact regime-return suppression bound (0.11343...).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numba
from numba import njit
import numpy as np
import pandas as pd
from scipy import optimize, stats
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
import src.models  # noqa: F401
from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _build_whitener_from_residuals,
    _uni_ema_traces_jit,
    _uni_ema_traces_numba,
)
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _milstein_row_update, _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
    ARM_CONFIGS, _build_p2_episodes_np, _eval_scores_full, _fit_arm_phase2,
    _IsoBPTTFn, _rollout_blocks, _warmup_kernels,
)
from scripts.run_tnnls_r2_scale_and_regime import (
    _build_multiregime_episodes, _eval_regime_sequence, _gen_regime_series,
)
from scripts.run_tnnls_reviewer_controls import _dataset_clustered_bootstrap, _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
OUT_CSV = REP / "tnnls_r10_missing_ablations.csv"
OUT_JSON = REP / "tnnls_r10_missing_ablations.json"
REF_P35_CSV = REP / "btsp_postfix_table4_hsig.csv"
REF_FIG4_JSON = REP / "btsp_postfix_switching_companions.json"

CA_CFG = next(c for c in ARM_CONFIGS if c.name == "CA_Full")
SEEDS_3: tuple[int, ...] = (42, 123, 456)
TRANSIENT_L: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
TRANSIENT_A: tuple[float, ...] = (3.0, 6.0, 10.0)
TRANSIENT_CH: tuple[int, ...] = (3, 5, 6)
TRANSIENT_SIGNS: tuple[float, ...] = (1.0, -1.0, 1.0)
P35_METRICS: tuple[str, ...] = (
    "exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall",
    "f1", "test_fpr", "hold_fpr", "max_abs_w", "nonfinite_rate",
)


class _LinearZScoreBackbone(TwoPopNeuralBTSPModel):
    """Canonical LOO CA3 backbone bypassing ``asinh`` (linear z-score, 1e-4 floor)."""

    def encode_ca3(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_steps, k_ch = x_seq.shape
        y_ec3 = x_seq
        emb = self.ch_emb.view(1, 1, k_ch, self.d_node).expand(bsz, n_steps, k_ch, self.d_node)
        if k_ch > 1:
            h_node = self.node_mlp(torch.cat([y_ec3.unsqueeze(-1), emb], dim=-1))
            peer_ctx = torch.einsum("kj,btjd->btkd", self.mix_w * self.off_diag, h_node)
        else:
            assert self.uni_proj is not None and self.logit_lam_uni is not None
            tr_buf = _uni_ema_traces_jit(y_ec3, torch.sigmoid(self.logit_lam_uni))
            peer_ctx = self.uni_proj(tr_buf).unsqueeze(2)
        phi_raw = self.ca3_mlp(torch.cat([peer_ctx, emb], dim=-1))
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = torch.sum(self.w_base.view(1, 1, k_ch, self.d_ca3) * phi, dim=-1) + self.b_base.view(1, 1, k_ch)
        return y_ec3, y_base, phi

    @torch.inference_mode()
    def _encode_ca3_batched(self, x_raw: np.ndarray, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.input_dim > 1:
            return super()._encode_ca3_batched(x_raw, batch_size=batch_size)
        self.eval()
        x_norm = self._standardize(x_raw)
        dev = next(self.parameters()).device
        assert self.uni_proj is not None and self.logit_lam_uni is not None
        y_e = x_norm.astype(np.float64).reshape(-1, 1)
        lams = torch.sigmoid(self.logit_lam_uni).detach().cpu().numpy().astype(np.float64)
        tr_np = _uni_ema_traces_numba(y_e, float(lams[0]), float(lams[1]))
        ybs, phis = [], []
        for i in range(0, len(tr_np), batch_size):
            tc = torch.from_numpy(np.ascontiguousarray(tr_np[i : i + batch_size], np.float32)).unsqueeze(0).to(dev)
            emb = self.ch_emb.view(1, 1, 1, self.d_node).expand(1, tc.shape[1], 1, self.d_node)
            pr = self.ca3_mlp(torch.cat([self.uni_proj(tc).unsqueeze(2), emb], dim=-1))
            ph = pr / torch.sqrt(1.0 + torch.mean(pr * pr, dim=-1, keepdim=True))
            ybs.append((torch.sum(self.w_base.view(1, 1, 1, self.d_ca3) * ph, -1) + self.b_base.view(1, 1, 1))[0].cpu().numpy().astype(np.float64))
            phis.append(ph[0].cpu().numpy().astype(np.float64))
        return y_e, np.concatenate(ybs, 0), np.concatenate(phis, 0)


@njit(cache=True)
def _ca_rollout_probe_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray, eta: np.ndarray,
    theta: np.ndarray, rho: float, w_max: float, enable_plasticity: bool,
    ungated_plateau: bool, snap_start: int, snap_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal CA rollout exposing ``dy_pl``, ``g_plat``, ``mix_g``, and weight snapshots."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3), np.float64), np.zeros((k_ch, d_ca3), np.float64)
    vd, q, b_pl = np.zeros(k_ch, np.float64), np.zeros(k_ch, np.float64), np.zeros(k_ch, np.float64)
    w_s, b_s = np.zeros((k_ch, d_ca3), np.float64), np.zeros(k_ch, np.float64)
    w_e, b_e = np.zeros((k_ch, d_ca3), np.float64), np.zeros(k_ch, np.float64)
    d_eff_out, vd_out = np.empty((n_steps, k_ch), np.float64), np.empty((n_steps, k_ch), np.float64)
    d_pl_out, dy_pl_out = np.empty((n_steps, k_ch), np.float64), np.empty((n_steps, k_ch), np.float64)
    mix_g_out, g_plat_out = np.empty((n_steps, k_ch), np.float64), np.zeros((n_steps, k_ch), np.float64)
    max_w, plat_sum, plat_cnt, one_m_p, one_m_rho = 0.0, 0.0, 0, 1.0 - lam_p, 1.0 - rho
    any_eta = bool(np.any(eta > 0.0))

    for t in range(n_steps):
        if t == snap_start:
            w_s[:, :] = w_pl
            b_s[:] = b_pl
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_pl[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            zm = 6.0 * (dst * dst - dpl * dpl)
            mg = 1.0 if zm > 40.0 else (0.0 if zm < -40.0 else 1.0 / (1.0 + np.exp(-zm)))
            deff = (1.0 - mg) * dst + mg * dpl
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k], dy_pl_out[t, k], mix_g_out[t, k] = deff, v, dpl, dot_w, mg
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if enable_plasticity and any_eta and t > 4:
            step_g = 0.0
            for k in range(k_ch):
                if ungated_plateau:
                    gp = 1.0
                else:
                    zp = 4.0 * (np.sqrt(vd[k] * vd[k] + 1e-6) - theta[k])
                    gp = 1.0 if zp > 40.0 else (0.0 if zp < -40.0 else 1.0 / (1.0 + np.exp(-zp)))
                g_plat_out[t, k] = gp
                step_g += gp
                q[k] = lam_p * q[k] + one_m_p * (gp * d_pl_out[t, k])
                if eta[k] <= 0.0:
                    continue
                bn, rmax, _ = _milstein_row_update(w_pl[k], e[k], b_pl[k], q[k], eta[k], one_m_rho, w_max)
                b_pl[k] = bn
                if rmax > max_w:
                    max_w = rmax
            plat_sum += step_g / float(k_ch)
            plat_cnt += 1
        if t + 1 == snap_end:
            w_e[:, :] = w_pl
            b_e[:] = b_pl
    return d_eff_out, vd_out, d_pl_out, dy_pl_out, mix_g_out, g_plat_out, max_w, (plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0), w_s, b_s, w_e, b_e


def _freeze_backbone_cpu(
    cls: type[TwoPopNeuralBTSPModel], k_ch: int, state: dict[str, torch.Tensor], x_mu: np.ndarray, x_sd: np.ndarray, dev: torch.device
) -> TwoPopNeuralBTSPModel:
    m = cls(input_dim=k_ch).to(dev)
    m.load_state_dict({k: v.to(dev) for k, v in state.items()})
    m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def _fit_ca_phase2_numba(
    p1_cpu: TwoPopNeuralBTSPModel, k_ch: int, d_ca3: int, sig_nom_np: np.ndarray,
    x_sel: np.ndarray, x_q: np.ndarray, enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    p1_val_mse: float, p2_dev: torch.device, seed: int,
    zero_elig: bool = False, ungated_plateau: bool = False, p2_epochs: int = 45,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train CA-NeuralBTSP Phase-2 via exact Numba BPTT supporting ``lam_e=0`` and ``g_plat=1``."""
    torch.manual_seed(seed); np.random.seed(seed); t_s = time.perf_counter()
    logit_lam_d = torch.nn.Parameter(torch.full((k_ch,), CA_CFG.init_logit_d, device=p2_dev))
    logit_lam_p = torch.nn.Parameter(torch.tensor(CA_CFG.init_logit_p, device=p2_dev))
    logit_lam_e = torch.nn.Parameter(torch.full((d_ca3,), CA_CFG.init_logit_e, device=p2_dev))
    raw_eta = torch.nn.Parameter(torch.full((k_ch,), CA_CFG.init_raw_eta, device=p2_dev))
    raw_theta = torch.nn.Parameter(torch.full((k_ch,), CA_CFG.init_raw_theta, device=p2_dev))
    raw_rho = torch.nn.Parameter(torch.tensor(CA_CFG.init_raw_rho, device=p2_dev))
    lam_e_zero = torch.zeros(d_ca3, device=p2_dev, dtype=torch.float32)
    # theta=-100 => 4*(vm - theta) >= 400 > 40 => _sig_clamp == 1.0 identically (zero gate grad).
    theta_ungated = torch.full((k_ch,), -100.0, device=p2_dev, dtype=torch.float32)
    sig_nom_t, sig_nom_f64 = torch.from_numpy(sig_nom_np.astype(np.float32)).to(p2_dev), np.ascontiguousarray(sig_nom_np, np.float64)
    y_np, yb_np, ph_np, _, _ = _build_p2_episodes_np(CA_CFG, p1_cpu, x_sel, x_q, enc_full, p2_dev)

    p2_params = [logit_lam_d, logit_lam_p] + ([] if zero_elig else [logit_lam_e]) + [raw_eta] + ([] if ungated_plateau else [raw_theta]) + [raw_rho]
    p2_meta_mse = float(p1_val_mse)
    if y_np is not None and yb_np is not None and ph_np is not None and p2_epochs > 0:
        opt2 = torch.optim.AdamW(p2_params, lr=CA_CFG.lr)
        warm = min(CA_CFG.warm_max, y_np.shape[1] // 4)
        mse_st = float(np.mean((y_np[:, warm:] - yb_np[:, warm:]) ** 2)) + 1e-4
        mse_pl = torch.tensor(mse_st, device=p2_dev)
        for _ in range(p2_epochs):
            opt2.zero_grad(set_to_none=True)
            eta_t = 0.95 * torch.sigmoid(raw_eta)
            le_t = lam_e_zero if zero_elig else torch.sigmoid(logit_lam_e)
            th_t = theta_ungated if ungated_plateau else (F.softplus(raw_theta) * sig_nom_t)
            mse_pl = _IsoBPTTFn.apply(
                torch.sigmoid(logit_lam_d), torch.sigmoid(logit_lam_p), le_t,
                eta_t, th_t, 0.02 * torch.sigmoid(raw_rho),
                y_np, yb_np, ph_np, sig_nom_f64, float(p1_cpu.w_max), True, True, False, warm,
            )
            ((mse_pl / mse_st) + CA_CFG.eta_l1 * torch.mean(eta_t)).backward()
            torch.nn.utils.clip_grad_norm_(p2_params, 1.0); opt2.step()
        p2_meta_mse = float(mse_pl.detach().item())

    with torch.no_grad():
        eta_np = (0.95 * torch.sigmoid(raw_eta)).cpu().numpy().astype(np.float64)
        alpha_th = F.softplus(raw_theta).cpu().numpy().astype(np.float64)
        th_np = alpha_th * sig_nom_f64
        lam_e_np = np.zeros(d_ca3, np.float64) if zero_elig else torch.sigmoid(logit_lam_e).cpu().numpy().astype(np.float64)
        params = {
            "lam_d": torch.sigmoid(logit_lam_d).cpu().numpy().astype(np.float64),
            "lam_p": float(torch.sigmoid(logit_lam_p).item()), "lam_e": lam_e_np,
            "eta": eta_np, "theta": th_np, "alpha_theta": alpha_th, "sig_nom": sig_nom_f64,
            "rho": float(0.02 * torch.sigmoid(raw_rho).item()), "w_max": float(p1_cpu.w_max),
            "ungated_plateau": bool(ungated_plateau),
        }
    if zero_elig:
        assert float(np.max(np.abs(params["lam_e"]))) == 0.0
    tel = {
        "learned_eta": float(np.mean(eta_np)), "learned_theta": float(np.mean(th_np)),
        "p1_val_mse": float(p1_val_mse), "p2_meta_mse": p2_meta_mse,
        "p2_sec": float(time.perf_counter() - t_s), "p2_param_cnt": float(sum(p.numel() for p in p2_params)),
    }
    return params, tel


def _eq6_diagnostics(ro_te: dict[str, np.ndarray], dy_pl: np.ndarray, phi_te: np.ndarray, wh: dict[str, Any], w_max: float) -> dict[str, float]:
    """Compute Eq. (6) capacity tightness, ``sigma_min(W_d)``, and exact lower-bound verification."""
    abs_dy = np.abs(dy_pl)
    phi_l1 = np.sum(np.abs(phi_te), axis=-1)
    c_tk = w_max * (1.0 + phi_l1)
    sv = np.linalg.svd(wh["w_d"].astype(np.float64), compute_uv=False)
    sig_min, sig_max = float(sv[-1]), float(sv[0])
    mu_d = wh["mu_d"].astype(np.float64)
    l_tk = np.maximum(0.0, np.abs(ro_te["d_st"]) - ro_te["mix_g"] * c_tk - np.abs(mu_d)[None, :])
    lb_t = sig_min * np.sqrt(np.sum(l_tk * l_tk, axis=1))
    s_f64 = np.linalg.norm((ro_te["d_eff"] - mu_d[None, :]) @ wh["w_d"].astype(np.float64), axis=1)
    finite_all = bool(np.isfinite(abs_dy).all() and np.isfinite(c_tk).all() and np.isfinite(s_f64).all())
    idx_max = int(np.nanargmax(abs_dy)) if abs_dy.size else 0
    max_dy = float(abs_dy.flat[idx_max]) if abs_dy.size else 0.0
    c_at_max = float(c_tk.flat[idx_max]) if c_tk.size else 1.0
    viol_max = float(np.nanmax(lb_t - s_f64)) if len(s_f64) else 0.0
    cap_viol = float(np.nanmax(abs_dy - c_tk)) if abs_dy.size else 0.0
    if finite_all:
        assert cap_viol <= 1e-8, f"Eq. (6) capacity bound violated: {cap_viol}"
        assert float(np.max(c_tk)) <= 62.5 + 1e-8, f"C_tk exceeded 62.5: {np.max(c_tk)}"
        s_scale = max(float(np.max(s_f64)) if len(s_f64) else 1.0, 1.0)
        assert viol_max <= 1e-8 + 1e-11 * s_scale, f"Eq. (6) score lower bound violated: {viol_max}"
    return {
        "max_abs_dy_pl": max_dy, "p95_abs_dy_pl": float(np.nanpercentile(abs_dy, 95.0)),
        "median_abs_dy_pl": float(np.nanmedian(abs_dy)), "max_c_tk": float(np.nanmax(c_tk)),
        "median_c_tk": float(np.nanmedian(c_tk)), "c_tk_at_max_dy": c_at_max,
        "ratio_max_dy_to_realized_c": max_dy / max(c_at_max, 1e-12),
        "max_step_ratio_dy_to_c": float(np.nanmax(abs_dy / np.maximum(c_tk, 1e-12))),
        "ratio_max_dy_to_62_5": max_dy / 62.5, "max_phi_l1": float(np.nanmax(phi_l1)),
        "median_phi_l1": float(np.nanmedian(phi_l1)), "sigma_min_wd": sig_min, "sigma_max_wd": sig_max,
        "sigma_median_wd": float(np.median(sv)), "frac_sv_lt_1e3": float(np.mean(sv < 1e-3)),
        "cond_wd": float(sig_max / max(sig_min, 1e-15)), "eq6_bound_violation_max": viol_max,
        "eq6_cap_violation_max": cap_viol, "eq6_frac_steps_lb_gt0": float(np.mean(lb_t > 0.0)),
    }


def _dist_summary(vals: np.ndarray) -> dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "iqr": float("nan"), "p95": float("nan"), "max": float("nan")}
    q25, q50, q75 = np.percentile(v, [25.0, 50.0, 75.0])
    return {
        "n": int(v.size), "mean": float(np.mean(v)), "median": float(q50),
        "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25),
        "p95": float(np.percentile(v, 95.0)), "min": float(np.min(v)), "max": float(np.max(v)),
        "frac_lt_1e3": float(np.mean(v < 1e-3)), "frac_lt_1e6": float(np.mean(v < 1e-6)),
        "frac_eq_0": float(np.mean(v == 0.0)),
    }


def _wilcoxon_paired(a: np.ndarray, b: np.ndarray, ds_arr: np.ndarray | None = None) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if len(aa) < 2:
        return {"n": int(len(aa)), "cand_mean": float("nan"), "base_mean": float("nan"), "diff_mean": float("nan"), "p_wilcoxon": float("nan")}
    diff = aa - bb
    pv = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    out = {"n": int(len(aa)), "cand_mean": float(np.mean(aa)), "base_mean": float(np.mean(bb)),
           "diff_mean": float(np.mean(diff)), "diff_median": float(np.median(diff)), "p_wilcoxon": pv}
    if ds_arr is not None:
        dv = ds_arr[ok]
        s_lo, s_hi, m_lo, m_hi, p_perm = _dataset_clustered_bootstrap(diff, dv, n_boot=2000, seed=42)
        ds_diff = pd.Series(aa).groupby(dv).mean() - pd.Series(bb).groupby(dv).mean()
        out.update({"diff_macro_mean": float(ds_diff.mean()), "ci95_stream_lo": s_lo, "ci95_stream_hi": s_hi,
                    "ci95_macro_lo": m_lo, "ci95_macro_hi": m_hi, "p_clustered_perm": p_perm})
    return out


def verify_exact_regime_return_bound() -> dict[str, Any]:
    """Verify ``max_c |c| / (1 + exp(6*c^2)) = 0.11343...`` to ``1e-12`` precision."""
    u_star = float(optimize.brentq(lambda u: (2.0 * u - 1.0) * math.exp(u) - 1.0, 0.5, 1.0, xtol=1e-15, rtol=1e-15))
    c_star = math.sqrt(u_star / 6.0)
    h_fn = lambda c: abs(c) * math.exp(-6.0 * c * c) / (1.0 + math.exp(-6.0 * c * c))
    b_exact = h_fn(c_star)
    b_alg = c_star * (2.0 * u_star - 1.0) / (2.0 * u_star)
    root_res = abs((2.0 * u_star - 1.0) * math.exp(u_star) - 1.0)
    eu = math.exp(u_star)
    h_d1 = (1.0 + (1.0 - 2.0 * u_star) * eu) / ((1.0 + eu) ** 2)
    h_d2 = -12.0 * c_star * eu * (3.0 - 2.0 * u_star + (3.0 + 2.0 * u_star) * eu) / ((1.0 + eu) ** 3)

    opt = optimize.minimize_scalar(lambda c: -h_fn(c), bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-14})
    c_opt, b_opt = float(opt.x), float(-opt.fun)
    grid = np.linspace(0.0, 10.0, 1_000_001, dtype=np.float64)
    g_em = np.exp(-6.0 * grid * grid)
    b_grid = float(np.max(grid * g_em / (1.0 + g_em)))
    tail_max = max(h_fn(x) for x in (10.0, 20.0, 50.0, 100.0))

    assert root_res < 1e-14 and abs(b_exact - b_alg) < 1e-15
    assert abs(h_d1) < 1e-14 and h_d2 < 0.0 and abs(b_exact - b_opt) < 1e-12 and abs(b_exact - b_grid) < 1e-10
    return {
        "u_star": u_star, "c_star": c_star, "bound_exact": b_exact, "bound_algebraic": b_alg,
        "root_residual": root_res, "first_deriv_at_c_star": h_d1, "second_deriv_at_c_star": h_d2,
        "minimize_scalar_c": c_opt, "minimize_scalar_bound": b_opt,
        "abs_diff_vs_minimize_scalar": abs(b_exact - b_opt), "dense_grid_1e6_bound": b_grid,
        "abs_diff_vs_dense_grid": abs(b_exact - b_grid), "tail_max_c_ge_10": tail_max,
        "precision_verified_1e12": bool(abs(b_exact - b_opt) < 1e-12 and root_res < 1e-14),
    }


def verify_causality_all_variants(device: torch.device) -> dict[str, Any]:
    """Verify exact ``0.0`` strict-causality prefix invariance across all 4 variants."""
    rng = np.random.default_rng(777)
    x_tr, x_a = rng.normal(size=(120, 4)).astype(np.float32), rng.normal(size=(80, 4)).astype(np.float32)
    x_b = x_a.copy(); x_b[40:] += 25.0
    results: dict[str, float] = {}
    for label, no_asinh, zero_elig, ungated in (
        ("CA_Canonical", False, False, False), ("CA_NoElig", False, True, False),
        ("CA_NoAsinh", True, False, False), ("CA_NoGate", False, False, True),
    ):
        torch.manual_seed(42)
        bb = (_LinearZScoreBackbone(input_dim=4) if no_asinh else TwoPopNeuralBTSPModel(input_dim=4)).to(device)
        bb.x_mu_, bb.x_sd_ = x_tr.mean(0).astype(np.float32), np.maximum(x_tr.std(0), 1e-4).astype(np.float32)
        bb.eval()
        ea, eb = bb._encode_ca3_batched(x_a), bb._encode_ca3_batched(x_b)
        ld, et, th = np.full(4, 0.7, np.float64), np.full(4, 0.25, np.float64), np.full(4, 0.4, np.float64)
        le = np.zeros(bb.d_ca3, np.float64) if zero_elig else np.full(bb.d_ca3, 0.6, np.float64)
        ra = _ca_rollout_probe_numba(*ea, ld, 0.7, le, et, th, 0.002, 2.5, True, ungated, -1, -1)[0]
        rb = _ca_rollout_probe_numba(*eb, ld, 0.7, le, et, th, 0.002, 2.5, True, ungated, -1, -1)[0]
        diff = float(np.max(np.abs(ra[:40] - rb[:40])))
        assert diff == 0.0, f"Causality violation in {label}: {diff}"
        results[label] = diff
        del bb
    return {"prefix_len": 40, "total_len": 80, "max_abs_prefix_diff": results, "all_zero": all(v == 0.0 for v in results.values())}


def _eval_and_pack_p35_arm(
    arm: str, par: dict[str, Any], tel: dict[str, float], enc: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    p1_sec: float, p1_cnt: int, w_max: float, meta: dict[str, Any],
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
) -> dict[str, Any]:
    """Roll out one Pooled-35 arm, fit resolvent whitener, evaluate metrics + Eq. (6) diagnostics."""
    ro, mw, mg, sc_sec, _ = _rollout_blocks(CA_CFG, par, enc)
    wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
    ev = _eval_scores_full(_whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh), len_va, len_test, y_tl, segs, pos, nom)
    dy_te = _ca_rollout_probe_numba(*enc["te"], par["lam_d"], par["lam_p"], par["lam_e"], par["eta"], par["theta"], par["rho"], w_max, True, False, -1, -1)[3]
    eq6 = _eq6_diagnostics(ro["te"], dy_te, enc["te"][2], wh, w_max)
    return {
        **meta, "arm": arm, **ev, **eq6, "max_abs_w": mw, "mean_plat_gate": mg,
        "learned_eta": tel["learned_eta"], "learned_theta": tel["learned_theta"],
        "lam_e_mean": float(np.mean(par["lam_e"])), "lam_e_min": float(np.min(par["lam_e"])), "lam_e_max": float(np.max(par["lam_e"])),
        "p1_val_mse": tel["p1_val_mse"], "p2_meta_mse": tel["p2_meta_mse"],
        "fit_sec": p1_sec + tel["p2_sec"], "score_sec": sc_sec,
        "n_params": float(p1_cnt + int(tel["p2_param_cnt"])), "max_abs_y_te": float(np.max(np.abs(enc["te"][0]))),
    }


def run_pooled35_ablations_and_eq6(
    p1_dev: torch.device, p2_dev: torch.device, seeds: tuple[int, ...] = SEEDS_3, limit: int = 0, resume: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Pooled-35 (CA_Canonical, CA_NoElig, CA_NoAsinh) + Eq. (6) tightness & sigma_min(W_d)."""
    streams = [("act11", d, c) for d, c in ACT11_STREAMS] + [("rem24", d, c) for d, c in REM24_STREAMS]
    if limit > 0:
        streams = streams[:limit]
    rows: list[dict[str, Any]] = pd.read_csv(OUT_CSV).to_dict(orient="records") if (resume and OUT_CSV.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if all((s_key, sd, a) in done for sd in seeds for a in ("CA_Canonical", "CA_NoElig", "CA_NoAsinh")):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
        blk_map = (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))

        for sd in seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}

            # Shared asinh Phase-1 backbone for CA_Canonical and CA_NoElig
            torch.manual_seed(sd); np.random.seed(sd); _sync_cuda(p1_dev); t_p1 = time.perf_counter()
            p1_m = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_st, x_mu, x_sd, p1_val = fit_phase1_backbone(p1_m, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev); p1_sec = time.perf_counter() - t_p1
            p1_cnt = int(sum(p.numel() for p in _p1_parameters(p1_m)))
            enc_std = {bk: p1_m._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False)) for bk, bw in blk_map}
            ys, ybs, _ = enc_std["sel"]
            ws = min(16, max(0, len(ys) // 4))
            sig_std = np.sqrt(np.mean((ys[ws:] - ybs[ws:]) ** 2, axis=0) + 1e-4).astype(np.float32)

            p1_cpu = _freeze_backbone_cpu(TwoPopNeuralBTSPModel, k_ch, p1_st, x_mu, x_sd, p2_dev)
            par_c, tel_c = _fit_arm_phase2(CA_CFG, p1_cpu, k_ch, p1_m.d_ca3, sig_std, x_sel, x_q, enc_std, p1_val, p2_dev, sd)
            rows.append(_eval_and_pack_p35_arm("CA_Canonical", par_c, tel_c, enc_std, p1_sec, p1_cnt, float(p1_m.w_max), meta, len_va, len_test, y_tl, segs, pos, nom))
            par_e, tel_e = _fit_ca_phase2_numba(p1_cpu, k_ch, p1_m.d_ca3, sig_std, x_sel, x_q, enc_std, p1_val, p2_dev, sd, zero_elig=True)
            rows.append(_eval_and_pack_p35_arm("CA_NoElig", par_e, tel_e, enc_std, p1_sec, p1_cnt, float(p1_m.w_max), meta, len_va, len_test, y_tl, segs, pos, nom))
            del p1_m, p1_cpu

            torch.manual_seed(sd); np.random.seed(sd); _sync_cuda(p1_dev); t_p1a = time.perf_counter()
            p1_lin = _LinearZScoreBackbone(input_dim=k_ch)
            st_l, mu_l, sd_l, val_l = fit_phase1_backbone(p1_lin, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev); p1a_sec = time.perf_counter() - t_p1a
            enc_lin = {bk: p1_lin._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False)) for bk, bw in blk_map}
            ysl, ybsl, _ = enc_lin["sel"]
            sig_lin = np.sqrt(np.mean((ysl[ws:] - ybsl[ws:]) ** 2, axis=0) + 1e-4).astype(np.float32)
            p1l_cpu = _freeze_backbone_cpu(_LinearZScoreBackbone, k_ch, st_l, mu_l, sd_l, p2_dev)
            par_a, tel_a = _fit_arm_phase2(CA_CFG, p1l_cpu, k_ch, p1_lin.d_ca3, sig_lin, x_sel, x_q, enc_lin, val_l, p2_dev, sd)
            rows.append(_eval_and_pack_p35_arm("CA_NoAsinh", par_a, tel_a, enc_lin, p1a_sec, p1_cnt, float(p1_lin.w_max), meta, len_va, len_test, y_tl, segs, pos, nom))
            del p1_lin, p1l_cpu

        atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
        print(f"[P35 {idx:2d}/{len(streams)}] {s_key} K={k_ch} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, OUT_CSV)

    parity: dict[str, Any] = {}
    if REF_P35_CSV.exists():
        ref_ca = pd.read_csv(REF_P35_CSV).query("arm == 'CA_Full'").set_index(["stream", "seed"])
        cur_ca = df.query("arm == 'CA_Canonical'").set_index(["stream", "seed"])
        common = cur_ca.index.intersection(ref_ca.index)
        for m in ("exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr", "max_abs_w"):
            diff = np.abs(cur_ca.loc[common, m].to_numpy(float) - ref_ca.loc[common, m].to_numpy(float))
            parity[m] = {"n_matched": int(len(common)), "cur_mean": float(cur_ca.loc[common, m].mean()),
                         "ref_mean": float(ref_ca.loc[common, m].mean()), "max_run_abs_diff": float(np.max(diff)) if len(diff) else float("nan")}

    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    arm_summaries: dict[str, Any] = {}
    for arm in ("CA_Canonical", "CA_NoElig", "CA_NoAsinh"):
        sub = s_avg[s_avg["arm"] == arm]
        ds_arr = sub["dataset"].astype(str).to_numpy()
        rec: dict[str, Any] = {"n_streams": int(len(sub)), "n_datasets": int(len(set(ds_arr)))}
        for m in P35_METRICS:
            v = sub[m].to_numpy(float)
            s_lo, s_hi, m_lo, m_hi, _ = _dataset_clustered_bootstrap(v, ds_arr, n_boot=2000, seed=42)
            rec[m] = {"stream_mean": float(np.mean(v)), "stream_median": float(np.median(v)),
                      "ci95_lo": s_lo, "ci95_hi": s_hi,
                      "macro_mean": float(pd.Series(v).groupby(ds_arr).mean().mean()), "macro_ci95_lo": m_lo, "macro_ci95_hi": m_hi}
        rec["test_fpr_p95"] = float(np.percentile(sub["test_fpr"].to_numpy(float), 95.0))
        rec["hold_fpr_p95"] = float(np.percentile(sub["hold_fpr"].to_numpy(float), 95.0))
        sub_r = df[df["arm"] == arm]
        rec["n_runs"], rec["n_runs_with_nonfinite"] = int(len(sub_r)), int((sub_r["nonfinite_rate"] > 0.0).sum())
        rec["lam_e_mean_dist"] = _dist_summary(sub_r["lam_e_mean"].to_numpy(float))
        arm_summaries[arm] = rec

    contrasts: dict[str, list[dict[str, Any]]] = {}
    base_s = s_avg[s_avg["arm"] == "CA_Canonical"].set_index("stream")
    for cand_arm in ("CA_NoElig", "CA_NoAsinh"):
        cand_s = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
        common = base_s.index.intersection(cand_s.index)
        ds_v = base_s.loc[common, "dataset"].astype(str).to_numpy()
        contrasts[f"{cand_arm}_vs_CA_Canonical"] = [
            {"metric": m, **_wilcoxon_paired(cand_s.loc[common, m].to_numpy(float), base_s.loc[common, m].to_numpy(float), ds_v)}
            for m in P35_METRICS
        ]

    ca_r, ca_s = df[df["arm"] == "CA_Canonical"], s_avg[s_avg["arm"] == "CA_Canonical"]
    eq6_cols = (
        "max_abs_dy_pl", "p95_abs_dy_pl", "median_abs_dy_pl", "max_c_tk", "median_c_tk", "c_tk_at_max_dy",
        "ratio_max_dy_to_realized_c", "max_step_ratio_dy_to_c", "ratio_max_dy_to_62_5", "max_phi_l1",
        "median_phi_l1", "sigma_min_wd", "sigma_max_wd", "sigma_median_wd", "frac_sv_lt_1e3", "cond_wd",
        "eq6_bound_violation_max", "eq6_cap_violation_max", "eq6_frac_steps_lb_gt0",
    )
    eq6_summary = {
        "n_runs": int(len(ca_r)), "n_streams": int(len(ca_s)),
        "runs_105": {c: _dist_summary(ca_r[c].to_numpy(float)) for c in eq6_cols},
        "streams_35": {c: _dist_summary(ca_s[c].to_numpy(float)) for c in eq6_cols},
        "per_dataset_sigma_min_lt_1e3": {
            str(ds): {"n_runs": int(len(g)), "frac_sigma_min_lt_1e3": float(np.mean(g["sigma_min_wd"] < 1e-3)), "median_sigma_min": float(np.median(g["sigma_min_wd"]))}
            for ds, g in ca_r.groupby("dataset")
        },
    }
    return df, {"parity_vs_ref": parity, "arm_summaries": arm_summaries, "paired_contrasts": contrasts, "eq6_and_sigma_min": eq6_summary}


def run_fig4_noelig_and_transient_probe(
    p1_dev: torch.device, p2_dev: torch.device, bound_exact: float, n_seeds: int = 10
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Fig. 4 No-Elig., empirical regime-return bound check, and Transient-Disturbance gate probe."""
    aba_ph = [("regime_b", 800, 2000), ("return_a", 2000, 3000)]
    ext_ph = [("regime_b1", 800, 1800), ("regime_c1", 1800, 2800), ("return_a", 2800, 3800), ("return_b", 3800, 4800)]
    rows_aba, rows_ext, td_rows = [], [], []
    ret_rec: dict[str, dict[str, list[np.ndarray]]] = {k: {"d_st": [], "dy_pl": [], "d_eff": []} for k in ("aba_return_a", "abcab_return_a")}
    t0 = time.perf_counter()

    for sd in range(n_seeds):
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, te_aba, te_ext = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["aba"], ep["abcab"]
        m_seed = 42 + sd

        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_p1 = TwoPopNeuralBTSPModel(input_dim=8).to(p1_dev)
        p1_st, x_mu, x_sd, p1_val = fit_phase1_backbone(m_p1, tr, sel, p1_dev, p1_epochs=30, seed=m_seed)
        p1_cpu = _freeze_backbone_cpu(TwoPopNeuralBTSPModel, 8, p1_st, x_mu, x_sd, p2_dev)
        enc_f = {bk: m_p1._encode_ca3_batched(bw[:, -1, :].astype(np.float32)) for bk, bw in (("sel", sel), ("q", q), ("cal", cal), ("aba", te_aba), ("ext", te_ext))}
        ys, ybs, _ = enc_f["sel"]
        ws = min(16, max(0, len(ys) // 4))
        sig_np = np.sqrt(np.mean((ys[ws:] - ybs[ws:]) ** 2, axis=0) + 1e-4).astype(np.float32)
        x_sel_f, x_q_f = sel[:, -1, :].astype(np.float32), q[:, -1, :].astype(np.float32)

        par_ca, _ = _fit_ca_phase2_numba(p1_cpu, 8, m_p1.d_ca3, sig_np, x_sel_f, x_q_f, enc_f, p1_val, p2_dev, m_seed)
        par_ne, _ = _fit_ca_phase2_numba(p1_cpu, 8, m_p1.d_ca3, sig_np, x_sel_f, x_q_f, enc_f, p1_val, p2_dev, m_seed, zero_elig=True)
        par_ng, _ = _fit_ca_phase2_numba(p1_cpu, 8, m_p1.d_ca3, sig_np, x_sel_f, x_q_f, enc_f, p1_val, p2_dev, m_seed, ungated_plateau=True)
        par_ng_m = {**par_ca, "ungated_plateau": True}

        def _roll_enc(par: dict[str, Any], enc_b: tuple[np.ndarray, np.ndarray, np.ndarray], t_s: int = -1, t_e: int = -1) -> tuple[Any, ...]:
            return _ca_rollout_probe_numba(*enc_b, par["lam_d"], par["lam_p"], par["lam_e"], par["eta"], par["theta"], par["rho"], par["w_max"], True, par["ungated_plateau"], t_s, t_e)

        wh_ca = _build_whitener_from_residuals([_roll_enc(par_ca, enc_f[bk])[0] for bk in ("sel", "q")])
        wh_ne = _build_whitener_from_residuals([_roll_enc(par_ne, enc_f[bk])[0] for bk in ("sel", "q")])
        wh_ng = _build_whitener_from_residuals([_roll_enc(par_ng, enc_f[bk])[0] for bk in ("sel", "q")])
        wh_ng_m = _build_whitener_from_residuals([_roll_enc(par_ng_m, enc_f[bk])[0] for bk in ("sel", "q")])

        ro_aba_ca, ro_ext_ca = _roll_enc(par_ca, enc_f["aba"]), _roll_enc(par_ca, enc_f["ext"])
        sc_cal_ca, sc_aba_ca, sc_ext_ca = _whiten_norm(_roll_enc(par_ca, enc_f["cal"])[0], wh_ca), _whiten_norm(ro_aba_ca[0], wh_ca), _whiten_norm(ro_ext_ca[0], wh_ca)
        for key, bk, ro_b, sl in (("aba_return_a", "aba", ro_aba_ca, slice(2000, 2100)), ("abcab_return_a", "ext", ro_ext_ca, slice(2800, 2900))):
            dst = enc_f[bk][0][sl] - enc_f[bk][1][sl]
            ret_rec[key]["d_st"].append(dst); ret_rec[key]["dy_pl"].append(ro_b[3][sl]); ret_rec[key]["d_eff"].append(ro_b[0][sl])

        sc_cal_ne = _whiten_norm(_roll_enc(par_ne, enc_f["cal"])[0], wh_ne)
        sc_aba_ne, sc_ext_ne = _whiten_norm(_roll_enc(par_ne, enc_f["aba"])[0], wh_ne), _whiten_norm(_roll_enc(par_ne, enc_f["ext"])[0], wh_ne)
        for name, cs, a_s, e_s in (("CA_Canonical", sc_cal_ca, sc_aba_ca, sc_ext_ca), ("CA_NoElig", sc_cal_ne, sc_aba_ne, sc_ext_ne)):
            tau = float(_rate_threshold(cs, 0.005))
            rows_aba.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(a_s, tau, aba_ph, 3000)})
            rows_ext.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(e_s, tau, ext_ph, 4800)})

        # Diagnostic 2: Controlled Transient-Disturbance Probe (encode each cell ONCE, share across all 3 arms)
        tau_map = {
            "CA_Canonical": float(_rate_threshold(sc_cal_ca, 0.005)),
            "CA_NoGate_Retrained": float(_rate_threshold(_whiten_norm(_roll_enc(par_ng, enc_f["cal"])[0], wh_ng), 0.005)),
            "CA_NoGate_MatchedParams": float(_rate_threshold(_whiten_norm(_roll_enc(par_ng_m, enc_f["cal"])[0], wh_ng_m), 0.005)),
        }
        arm_specs = (("CA_Canonical", par_ca, wh_ca), ("CA_NoGate_Retrained", par_ng, wh_ng), ("CA_NoGate_MatchedParams", par_ng_m, wh_ng_m))
        x_base_full = _gen_regime_series(np.random.default_rng(3000 + sd), 800, "A")

        def _eval_td(enc_td: tuple[np.ndarray, np.ndarray, np.ndarray], t_s: int, t_e: int, f_s: int, f_e: int, par: dict[str, Any], wh: dict[str, Any], tau: float) -> dict[str, float]:
            de, _, _, _, _, gp, mw, _, ws_m, bs_v, we_m, be_v = _roll_enc(par, enc_td, t_s, t_e)
            sc = _whiten_norm(de, wh)
            nsc, al = sc.astype(np.float64) / max(tau, 1e-6), sc > tau
            dw, db = we_m - ws_m, be_v - bs_v
            dw_fro = float(np.linalg.norm(dw, ord="fro"))
            sp_sl, f_sl = slice(t_e, t_e + 50), slice(f_s, f_e)
            fh = np.flatnonzero(al[f_sl])
            return {
                "dw_fro": dw_fro, "dwb_fro": float(math.sqrt(dw_fro * dw_fro + float(np.sum(db * db)))),
                "dw_affected_fro": float(np.linalg.norm(dw[list(TRANSIENT_CH), :], ord="fro")),
                "spillover_fpr_50": float(np.mean(al[sp_sl])), "spillover_mean_norm_50": float(np.mean(nsc[sp_sl])),
                "spillover_peak_norm_50": float(np.max(nsc[sp_sl])), "fault_mean_norm": float(np.mean(nsc[f_sl])),
                "fault_peak_norm": float(np.max(nsc[f_sl])), "fault_first20_mean_norm": float(np.mean(nsc[f_s : f_s + 20])),
                "fault_point_recall": float(np.mean(al[f_sl])), "fault_detected": float(fh.size > 0),
                "fault_onset_delay": float(fh[0]) if fh.size > 0 else float("nan"),
                "resting_g_plat_mean": float(np.mean(gp[200:400, list(TRANSIENT_CH)])),
                "transient_g_plat_mean": float(np.mean(gp[t_s:t_e, list(TRANSIENT_CH)])) if t_e > t_s else float("nan"),
                "transient_g_plat_max": float(np.max(gp[t_s:t_e, list(TRANSIENT_CH)])) if t_e > t_s else float("nan"),
                "max_abs_w": float(mw),
            }

        x_clean = x_base_full[:750].copy()
        x_clean[450:700, 3] += 1.5; x_clean[450:700, 5] -= 1.3; x_clean[450:700, 6] += 1.1
        enc_clean = m_p1._encode_ca3_batched(x_clean)
        clean_ref = {a: _eval_td(enc_clean, 400, 400, 450, 700, p, w, tau_map[a]) for a, p, w in arm_specs}
        for dur_l in TRANSIENT_L:
            t_s, t_e, f_s, f_e = 400, 400 + dur_l, 450 + dur_l, 700 + dur_l
            for amp_a in TRANSIENT_A:
                x_td = x_base_full[: f_e + 50].copy()
                for ci, sgn in zip(TRANSIENT_CH, TRANSIENT_SIGNS):
                    x_td[t_s:t_e, ci] += sgn * amp_a
                x_td[f_s:f_e, 3] += 1.5; x_td[f_s:f_e, 5] -= 1.3; x_td[f_s:f_e, 6] += 1.1
                enc_td = m_p1._encode_ca3_batched(x_td)
                for aname, par, wh in arm_specs:
                    met = _eval_td(enc_td, t_s, t_e, f_s, f_e, par, wh, tau_map[aname])
                    met["fault_mean_drop_vs_clean"] = met["fault_mean_norm"] - clean_ref[aname]["fault_mean_norm"]
                    met["fault_first20_drop_vs_clean"] = met["fault_first20_mean_norm"] - clean_ref[aname]["fault_first20_mean_norm"]
                    td_rows.append({"seed": sd, "L": int(dur_l), "A": float(amp_a), "arm": aname, "learned_eta_mean": float(np.mean(par["eta"])), "learned_lam_d_mean": float(np.mean(par["lam_d"])), "learned_theta_mean": float(np.mean(par["theta"])), **met})

        del m_p1, p1_cpu
        print(f"[FIG4+TRANSIENT seed {sd+1:2d}/{n_seeds}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    fig4_out: dict[str, Any] = {"n_seeds": n_seeds}
    ref_sw = json.loads(REF_FIG4_JSON.read_text(encoding="utf-8")) if REF_FIG4_JSON.exists() else {}
    for suite, rlist, key_cols in (
        ("aba_4000", rows_aba, ("regime_a0_fpr", "regime_b_adapt_settled20", "regime_b_late_fpr", "return_a_burst100_fpr", "return_a_total_fpr", "fault_event_recall", "post_fault_recovery_fpr")),
        ("abcab_5800", rows_ext, ("regime_a0_fpr", "regime_b1_adapt_settled20", "regime_c1_adapt_settled20", "return_a_burst100_fpr", "return_b_burst100_fpr", "fault_event_recall", "post_fault_recovery_fpr")),
    ):
        df_s = pd.DataFrame(rlist)
        g_ca, g_ne = df_s[df_s["model"] == "CA_Canonical"].sort_values("seed"), df_s[df_s["model"] == "CA_NoElig"].sort_values("seed")
        agg = {m: {c: {"mean": float(df_s.loc[df_s["model"] == m, c].mean()), "std": float(df_s.loc[df_s["model"] == m, c].std(ddof=1)) if n_seeds > 1 else 0.0} for c in key_cols} for m in ("CA_Canonical", "CA_NoElig")}
        contr = {c: _wilcoxon_paired(g_ne[c].to_numpy(float), g_ca[c].to_numpy(float)) for c in key_cols}
        par_chk: dict[str, Any] = {}
        if suite in ref_sw:
            gr = pd.DataFrame(ref_sw[suite]["per_seed_rows"]).query("model == 'CA_NeuralBTSP'").sort_values("seed")
            gr = gr[gr["seed"].isin(g_ca["seed"])]
            for c in ("return_a_burst100_fpr", "return_b_burst100_fpr", "post_fault_recovery_fpr"):
                if c in gr.columns and c in g_ca.columns:
                    par_chk[c] = {"cur_mean": float(g_ca[c].mean()), "ref_mean": float(gr[c].mean()), "max_seed_abs_diff": float(np.max(np.abs(g_ca[c].to_numpy(float) - gr[c].to_numpy(float))))}
        fig4_out[suite] = {"aggregate": agg, "paired_NoElig_vs_Canonical": contr, "parity_vs_ref": par_chk}

    td_df = pd.DataFrame(td_rows)
    td_metrics = (
        "dw_fro", "dwb_fro", "dw_affected_fro", "spillover_fpr_50", "spillover_mean_norm_50", "spillover_peak_norm_50",
        "fault_mean_norm", "fault_peak_norm", "fault_first20_mean_norm", "fault_point_recall", "fault_detected",
        "fault_mean_drop_vs_clean", "fault_first20_drop_vs_clean", "resting_g_plat_mean", "transient_g_plat_mean",
        "transient_g_plat_max", "learned_eta_mean", "learned_lam_d_mean", "learned_theta_mean",
    )
    seed_avg_td = td_df.groupby(["seed", "arm"], as_index=False)[list(td_metrics)].mean(numeric_only=True)
    overall_td = {
        arm: {m: {"mean": float(seed_avg_td.loc[seed_avg_td["arm"] == arm, m].mean()), "std": float(seed_avg_td.loc[seed_avg_td["arm"] == arm, m].std(ddof=1)) if n_seeds > 1 else 0.0} for m in td_metrics}
        for arm in ("CA_Canonical", "CA_NoGate_Retrained", "CA_NoGate_MatchedParams")
    }
    td_contrasts: dict[str, Any] = {}
    ca_sd = seed_avg_td[seed_avg_td["arm"] == "CA_Canonical"].sort_values("seed")
    for comp in ("CA_NoGate_Retrained", "CA_NoGate_MatchedParams"):
        co_sd = seed_avg_td[seed_avg_td["arm"] == comp].sort_values("seed")
        td_contrasts[f"CA_Canonical_vs_{comp}_overall"] = {m: _wilcoxon_paired(ca_sd[m].to_numpy(float), co_sd[m].to_numpy(float)) for m in ("dw_fro", "dwb_fro", "spillover_fpr_50", "spillover_mean_norm_50", "fault_mean_norm", "fault_first20_mean_norm", "fault_point_recall")}
        td_contrasts[f"CA_Canonical_vs_{comp}_by_L"] = {
            f"L={dur_l}": {
                m: _wilcoxon_paired(
                    td_df[(td_df["L"] == dur_l) & (td_df["arm"] == "CA_Canonical")].groupby("seed")[m].mean().sort_index().to_numpy(float),
                    td_df[(td_df["L"] == dur_l) & (td_df["arm"] == comp)].groupby("seed")[m].mean().sort_index().to_numpy(float),
                )
                for m in ("dw_fro", "spillover_fpr_50", "fault_mean_norm", "fault_first20_mean_norm")
            }
            for dur_l in TRANSIENT_L
        }
    td_out = {
        "n_seeds": n_seeds, "durations_L": list(TRANSIENT_L), "amplitudes_A": list(TRANSIENT_A),
        "perturbed_channels": list(TRANSIENT_CH), "signs": list(TRANSIENT_SIGNS),
        "timeline": "0..399 clean A; 400..400+L-1 transient; 400+L..450+L-1 spillover-50; 450+L..700+L-1 real moderate fault",
        "overall_18cell_summary": overall_td,
        "by_duration_L": td_df.groupby(["L", "arm"], as_index=False)[list(td_metrics)].mean(numeric_only=True).to_dict(orient="records"),
        "by_amplitude_A": td_df.groupby(["A", "arm"], as_index=False)[list(td_metrics)].mean(numeric_only=True).to_dict(orient="records"),
        "by_cell_18": td_df.groupby(["L", "A", "arm"], as_index=False)[list(td_metrics)].mean(numeric_only=True).to_dict(orient="records"),
        "paired_contrasts": td_contrasts,
    }

    ret_emp: dict[str, Any] = {"exact_bound": bound_exact}
    for key, rec in ret_rec.items():
        dst, dy, deff = np.concatenate(rec["d_st"], 0), np.concatenate(rec["dy_pl"], 0), np.concatenate(rec["d_eff"], 0)
        adst, ady, adeff = np.abs(dst), np.abs(dy), np.abs(deff)
        em = np.exp(-6.0 * ady * ady)
        cf_zero = ady * em / (1.0 + em)
        assert float(np.max(cf_zero)) <= bound_exact + 1e-15
        strata: dict[str, Any] = {"counterfactual_dst0_max": float(np.max(cf_zero))}
        for s_name, mask in (
            ("dst_lt_0.005", adst < 0.005), ("dst_lt_0.01", adst < 0.01), ("dst_lt_0.02", adst < 0.02), ("dst_lt_0.05", adst < 0.05),
            ("shifted_ch3_7_all", np.broadcast_to(np.arange(8)[None, :] >= 3, adst.shape)),
            ("shifted_ch3_7_dst_lt_0.01", (adst < 0.01) & (np.arange(8)[None, :] >= 3)),
            ("all_return_steps", np.ones_like(adst, dtype=bool)),
        ):
            n_m = int(np.sum(mask))
            strata[s_name] = {"n": 0} if n_m == 0 else {
                "n": n_m, "median_abs_dy_pl": float(np.median(ady[mask])), "p95_abs_dy_pl": float(np.percentile(ady[mask], 95.0)),
                "median_abs_d_st": float(np.median(adst[mask])), "median_abs_d_eff": float(np.median(adeff[mask])),
                "p95_abs_d_eff": float(np.percentile(adeff[mask], 95.0)), "max_abs_d_eff": float(np.max(adeff[mask])),
                "frac_le_exact_bound": float(np.mean(adeff[mask] <= bound_exact + 1e-12)),
                "frac_le_dst_plus_bound": float(np.mean(adeff[mask] <= adst[mask] + bound_exact + 1e-12)),
                "max_excess_over_dst_plus_bound": float(np.max(adeff[mask] - (adst[mask] + bound_exact))),
            }
        ret_emp[key] = strata
    return fig4_out, td_out, ret_emp


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TNNLS R10 missing ablations & tightness diagnostics.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_3))
    parser.add_argument("--fig4-seeds", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    numba.set_num_threads(min(2, int(numba.config.NUMBA_NUM_THREADS)))
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    print(f"[R10-ABL] p1_dev={p1_dev} p2_dev={p2_dev} torch_threads=2", flush=True)

    t_all = time.perf_counter()
    _warmup_kernels()
    causality = verify_causality_all_variants(p1_dev)
    exact_bound = verify_exact_regime_return_bound()
    print(f"[R10-ABL] Causality={causality['all_zero']} ExactBound={exact_bound['bound_exact']:.12f} (c*={exact_bound['c_star']:.12f})", flush=True)

    p35_df, p35_res = run_pooled35_ablations_and_eq6(p1_dev, p2_dev, tuple(args.seeds), limit=args.limit, resume=args.resume)
    fig4_noelig, td_probe, ret_emp = run_fig4_noelig_and_transient_probe(p1_dev, p2_dev, exact_bound["bound_exact"], n_seeds=args.fig4_seeds)
    gc.collect()

    payload = {
        "meta": {
            "device": str(p1_dev), "torch_num_threads": 2, "pooled35_seeds": list(args.seeds),
            "pooled35_streams": int(p35_df["stream"].nunique()), "pooled35_rows": int(len(p35_df)),
            "fig4_seeds": int(args.fig4_seeds), "total_wall_sec": float(time.perf_counter() - t_all),
            "causality_verification": causality,
            "lam_e_zero_max_abs": float(p35_df.loc[p35_df["arm"] == "CA_NoElig", "lam_e_max"].abs().max()),
        },
        "diag1_no_elig_pooled35": {
            "parity_vs_ref": p35_res["parity_vs_ref"],
            "CA_Canonical": p35_res["arm_summaries"]["CA_Canonical"],
            "CA_NoElig": p35_res["arm_summaries"]["CA_NoElig"],
            "paired_wilcoxon": p35_res["paired_contrasts"]["CA_NoElig_vs_CA_Canonical"],
        },
        "diag1_no_elig_fig4": fig4_noelig,
        "diag2_transient_gate_probe": td_probe,
        "diag3_no_asinh_pooled35": {
            "CA_Canonical": p35_res["arm_summaries"]["CA_Canonical"],
            "CA_NoAsinh": p35_res["arm_summaries"]["CA_NoAsinh"],
            "paired_wilcoxon": p35_res["paired_contrasts"]["CA_NoAsinh_vs_CA_Canonical"],
            "per_dataset_no_asinh": p35_df[p35_df["arm"] == "CA_NoAsinh"].groupby("dataset", as_index=False)[list(P35_METRICS)].mean(numeric_only=True).to_dict(orient="records"),
        },
        "diag4_eq6_and_regime_return": {
            "eq6_and_sigma_min": p35_res["eq6_and_sigma_min"],
            "regime_return_exact_bound": exact_bound,
            "regime_return_fig4_empirical": ret_emp,
        },
    }
    atomic_write_json(payload, OUT_JSON)
    print(f"[R10-ABL DONE] Saved {OUT_CSV} ({len(p35_df)} rows) & {OUT_JSON} in {payload['meta']['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
