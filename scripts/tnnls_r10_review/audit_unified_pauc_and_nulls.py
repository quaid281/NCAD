#!/usr/bin/env python3
"""IEEE TNNLS R10 Unified Exact-vs-Grid12 pAUC & Model-Specific Circular-Shift Audit.

Outputs: ``reports/tnnls_r10_unified_pauc.csv`` & ``reports/tnnls_r10_unified_pauc.json``.
"""
from __future__ import annotations
import argparse, glob, math, os, sys, time
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd, torch
import torch.nn.functional as F, torch.optim as optim
from numba import njit
from scipy import stats
torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import src.models  # noqa: F401 (import before scripts.tnnls_revision.* to prevent circular imports)
from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.engine.builder import build_encoder
from src.models import CellAutonomousNeuralBTSPModel, NeuralDeltaFWP, OnlineLOO_NLMS, TwoPopNeuralBTSPModel
from src.models.baselines import AnomalyTransformer, CATCH, DCdetector, TranAD
from src.models.encoders.tcn_encoder import contrastive_loss
from src.models.losses.anomaly_injector import AnomalyInjectionConfig, ContextualAnomalyInjector
from src.models.neural_btsp import _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import _delta_fwp_rollout_numba

from scripts.analyze_btsp_point_vs_contextual import load_table2_main118
from scripts.run_btsp_r3_null_pauc_and_fig4 import analytical_random_pauc
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_multiseed_heldout_benchmark import train_model
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import ARM_CONFIGS, _fit_arm_phase2, _rollout_blocks, _warmup_kernels
from scripts.run_tnnls_stats_and_calib_audit import _cluster_bootstrap
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID
from scripts.tnnls_revision.r8_revision.run_prospective_external_baselines import _ncad_encode_no_traj, fit_eval_pca_linpred_gpu
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
OUT_CSV, OUT_JSON = REP / "tnnls_r10_unified_pauc.csv", REP / "tnnls_r10_unified_pauc.json"
SEEDS_3, N_PERM, N_BOOT, BOOT_SEED = (42, 123, 456), 200, 5000, 42
TRAPZ = getattr(np, "trapezoid", np.trapz)
FPR_XS = np.array([0.0, *FPR_GRID], dtype=np.float64)
IDX_05, IDX_01 = int(np.searchsorted(FPR_XS, 0.05)) + 1, int(np.searchsorted(FPR_XS, 0.01)) + 1
CA_FULL_CFG = next(c for c in ARM_CONFIGS if c.name == "CA_Full")
POOLED35_SET = {f"{d}:{c}" for d, c in list(ACT11_STREAMS) + list(REM24_STREAMS)}
STATIC_NEURAL_5 = ("NCAD", "DCdetector", "CATCH", "TranAD", "AnomalyTransformer")
ONLINE_5 = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone")


# ==================== 1. Exact & Grid-12 pAUC + Exact Numba Circular Shift ====================

def grid12_pauc_er(scores: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]]) -> tuple[float, float]:
    """Exact replica of legacy 12-point FPR_GRID trapezoidal pAUC from common_r6.py."""
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1):
        return float("nan"), float("nan")
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    nom = sc[y_tl == 0]
    peaks = np.array([float(np.max(sc[a:b])) for a, b in segs], dtype=np.float64)
    ys = np.empty(len(FPR_XS), dtype=np.float64)
    ys[0] = 0.0
    for i, f in enumerate(FPR_GRID, start=1):
        ys[i] = float(np.mean(peaks > float(np.quantile(nom, 1.0 - f, method="higher"))))
    return float(TRAPZ(ys[:IDX_05], FPR_XS[:IDX_05]) / 0.05), float(TRAPZ(ys[:IDX_01], FPR_XS[:IDX_01]) / 0.01)


@njit(cache=True)
def _trapz_step(px: float, py: float, nx: float, ny: float, lim: float, area: float, done: bool) -> tuple[float, bool]:
    if done or nx <= px:
        return area, done
    if nx <= lim:
        return area + 0.5 * (py + ny) * (nx - px), False
    return area + 0.5 * (py + py + ((lim - px) / (nx - px)) * (ny - py)) * (lim - px), True


@njit(cache=True)
def _circ_pauc_batch_numba(
    sc: np.ndarray, sc_sorted: np.ndarray, order: np.ndarray, nom_mask: np.ndarray,
    starts: np.ndarray, ends: np.ndarray, shifts: np.ndarray, a0: float, a1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-safe circular-shift exact_pauc_er over B shifts (parity <= 1e-12)."""
    n, n_seg, n_sh = sc.shape[0], starts.shape[0], shifts.shape[0]
    n_nom = int(np.sum(nom_mask))
    out0, out1 = np.empty(n_sh, dtype=np.float64), np.empty(n_sh, dtype=np.float64)
    k_need = min(n_nom, int(np.ceil(max(a0, a1) * n_nom)) + 2)
    inv_n, inv_s = 1.0 / n_nom, 1.0 / n_seg
    nom_u, nom_gt = np.empty(k_need + 2, dtype=np.float64), np.empty(k_need + 2, dtype=np.int64)
    peaks = np.empty(n_seg, dtype=np.float64)

    for b in range(n_sh):
        sh, n_u, cum_nom, idx = shifts[b], 0, 0, n - 1
        while idx >= 0:
            v, c_nom = sc_sorted[idx], 0
            while idx >= 0 and sc_sorted[idx] == v:
                rp = order[idx] + sh
                if rp >= n:
                    rp -= n
                if nom_mask[rp]:
                    c_nom += 1
                idx -= 1
            if c_nom > 0:
                nom_u[n_u], nom_gt[n_u] = v, cum_nom; n_u += 1; cum_nom += c_nom
                if cum_nom >= k_need: break
        t_min, after_nom = nom_u[n_u - 1], cum_nom
        for m in range(n_seg):
            mx = -1e300
            for t in range(starts[m], ends[m]):
                p = t - sh
                if p < 0: p += n
                if sc[p] > mx: mx = sc[p]
            peaks[m] = mx
        peaks_s = np.sort(peaks)
        in_i, ip_i, cur_gt, px, py, ar0, ar1, d0, d1 = 0, n_seg - 1, 0, 0.0, 0.0, 0.0, 0.0, False, False
        while in_i < n_u or (ip_i >= 0 and peaks_s[ip_i] >= t_min):
            vn = nom_u[in_i] if in_i < n_u else -1e300
            vp = peaks_s[ip_i] if (ip_i >= 0 and peaks_s[ip_i] >= t_min) else -1e300
            u = vn if vn >= vp else vp
            if in_i < n_u and nom_u[in_i] == u:
                nx = nom_gt[in_i] * inv_n; in_i += 1; cur_gt = nom_gt[in_i] if in_i < n_u else after_nom
            else:
                nx = cur_gt * inv_n
            ny = (n_seg - 1 - ip_i) * inv_s
            while ip_i >= 0 and peaks_s[ip_i] == u: ip_i -= 1
            if nx > px:
                ar0, d0 = _trapz_step(px, py, nx, ny, a0, ar0, d0)
                ar1, d1 = _trapz_step(px, py, nx, ny, a1, ar1, d1)
                px, py = nx, ny
                if d0 and d1: break
            elif ny > py: py = ny
        if not (d0 and d1):
            has_below = (idx >= 0) or (ip_i >= 0)
            nx, ny = ((after_nom * inv_n), ((n_seg - 1 - ip_i) * inv_s)) if has_below else (1.0, 1.0)
            ar0, d0 = _trapz_step(px, py, nx, ny, a0, ar0, d0)
            ar1, d1 = _trapz_step(px, py, nx, ny, a1, ar1, d1)
            px, py = max(px, nx), max(py, ny)
        ar0, _ = _trapz_step(px, py, 1.0, 1.0, a0, ar0, d0)
        ar1, _ = _trapz_step(px, py, 1.0, 1.0, a1, ar1, d1)
        out0[b], out1[b] = ar0 / a0, ar1 / a1
    return out0, out1


def circular_shift_null_exact(
    scores: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]], n_perm: int = N_PERM, seed: int = 42,
) -> dict[str, float]:
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1) or len(scores) < 4:
        return {k: float("nan") for k in ("circ_null_05", "circ_null_05_sd", "circ_null_01", "circ_null_01_sd", "circ_null_e64", "circ_null_e64_sd")}
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    order = np.argsort(sc, kind="mergesort")
    starts, ends = np.array([a for a, _ in segs], dtype=np.int64), np.array([b for _, b in segs], dtype=np.int64)
    shifts = np.random.default_rng(seed).integers(1, len(sc), size=n_perm, dtype=np.int64)
    c05, c01 = _circ_pauc_batch_numba(sc, sc[order], order, y_tl == 0, starts, ends, shifts, 0.05, 0.01)
    ce64, _ = _circ_pauc_batch_numba(sc, sc[order], order, y_tl == 0, starts, np.minimum(ends, starts + 64), shifts, 0.05, 0.01)
    return {
        "circ_null_05": float(np.mean(c05)), "circ_null_05_sd": float(np.std(c05, ddof=1)),
        "circ_null_01": float(np.mean(c01)), "circ_null_01_sd": float(np.std(c01, ddof=1)),
        "circ_null_e64": float(np.mean(ce64)), "circ_null_e64_sd": float(np.std(ce64, ddof=1)),
    }


def verify_numba_circ_shift_kernel() -> dict[str, Any]:
    """Verify Numba exact circular-shift kernel against exact_pauc_er on edge cases."""
    rng, y = np.random.default_rng(1234), np.zeros(1200, dtype=np.int8)
    y[100:180] = y[500:540] = y[900:990] = 1
    segs = _fast_segs(y)
    starts, ends = np.array([a for a, _ in segs], dtype=np.int64), np.array([b for _, b in segs], dtype=np.int64)
    shifts = rng.integers(1, len(y), size=15, dtype=np.int64)
    cases = {"continuous": rng.random(len(y)), "heavy_ties": np.round(rng.random(len(y)), 2),
             "binary": (rng.random(len(y)) > 0.92).astype(np.float64), "constant": np.full(len(y), 3.14)}
    per_case: dict[str, float] = {}
    for name, sc in cases.items():
        order = np.argsort(sc, kind="mergesort")
        o0, o1 = _circ_pauc_batch_numba(sc, sc[order], order, y == 0, starts, ends, shifts, 0.05, 0.01)
        per_case[name] = float(max(
            max(abs(o0[k] - ref["exact_pauc_05"]), abs(o1[k] - ref["exact_pauc_01"]))
            for k, sh in enumerate(shifts)
            for ref in (exact_pauc_er(np.roll(sc, int(sh)), y, segs, max_fprs=(0.05, 0.01)),)
        ))
    max_err = max(per_case.values())
    if max_err > 1e-11:
        raise RuntimeError(f"Numba circular-shift parity failed: max_err={max_err:.3e}")
    return {"pass": True, "max_abs_err": float(max_err), "per_case": per_case}


def _eval_unified_metrics(
    cal_pt: np.ndarray, hold_pt: np.ndarray, te_pt: np.ndarray, y_tl: np.ndarray,
    segs: list[tuple[int, int]], n_perm: int, perm_seed: int,
) -> dict[str, float]:
    cl = lambda a: np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    c_pt, h_pt, t_pt = cl(cal_pt), cl(hold_pt), cl(te_pt)
    segs_e64 = [(a, min(b, a + 64)) for a, b in segs]
    ex, ex_e64 = exact_pauc_er(t_pt, y_tl, segs, (0.05, 0.01)), exact_pauc_er(t_pt, y_tl, segs_e64, (0.05,))
    g05, g01 = grid12_pauc_er(t_pt, y_tl, segs)
    ge64, _ = grid12_pauc_er(t_pt, y_tl, segs_e64)
    cn, ana = circular_shift_null_exact(t_pt, y_tl, segs, n_perm=n_perm, seed=perm_seed), analytical_random_pauc(segs)
    th = float(_rate_threshold(c_pt, 0.005))
    pred = (t_pt > th).astype(np.int8)
    er, _ = _fast_event_stats(segs, pred)
    pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    ex05, ex01, exe64 = float(ex["exact_pauc_05"]), float(ex["exact_pauc_01"]), float(ex_e64["exact_pauc_05"])
    return {
        "exact_pauc_05": ex05, "grid12_pauc_05": g05, "diff_05": ex05 - g05 if math.isfinite(ex05) and math.isfinite(g05) else float("nan"),
        "exact_pauc_01": ex01, "grid12_pauc_01": g01, "diff_01": ex01 - g01 if math.isfinite(ex01) and math.isfinite(g01) else float("nan"),
        "early64_exact_05": exe64, "early64_grid10_05": ge64, "event_recall": float(er),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(h_pt > th)) if len(h_pt) else float("nan"),
        **cn, "n_perm": int(n_perm),
        "excess_circ_05": ex05 - cn["circ_null_05"] if math.isfinite(ex05) else float("nan"),
        "excess_circ_01": ex01 - cn["circ_null_01"] if math.isfinite(ex01) else float("nan"),
        "excess_circ_e64": exe64 - cn["circ_null_e64"] if math.isfinite(exe64) else float("nan"),
        **ana,
    }


# ==================== 2. Pure-FP32 Batched Static Baselines (0.00000 Parity) ====================

def _score_fp32(w: np.ndarray, bs: int, device: torch.device, fn: Any) -> np.ndarray:
    with torch.inference_mode():
        return np.concatenate([
            fn(torch.from_numpy(np.ascontiguousarray(w[i : i + bs])).float().to(device)).detach().cpu().numpy().astype(np.float32)
            for i in range(0, len(w), bs)
        ], axis=0)


def _train_eval_static_fp32(
    mod: str, tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, sd: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-fp32 static trainer matching r6/r7 early stopping with fast batched GPU scoring."""
    torch.manual_seed(sd); np.random.seed(sd)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    bs = 64 if len(tr_sub) >= 256 else 16

    if mod == "NCAD":
        cfg = CSMConfig(model_type="ncad", context_size=C, suspect_size=S, latent_dim=32)
        m = build_encoder(cfg, input_dim=k_ch, device=device)
        opt = optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=sd)
        vinj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=sd + 1)
        best_l, ni, best_st = float("inf"), 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        for _ in range(10):
            m.train(); perm = np.random.permutation(len(tr_sub))
            for i in range(0, len(perm), bs):
                cl = tr_sub[perm[i : i + bs]]; mw, lb = inj.inject_batch(cl, C)
                opt.zero_grad(set_to_none=True)
                loss = contrastive_loss(m(torch.from_numpy(mw).float().to(device)), m(torch.from_numpy(cl[:, :C]).float().to(device)), torch.from_numpy(lb).float().to(device), margin=cfg.margin)
                if torch.isfinite(loss):
                    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.inference_mode():
                vls = [float(contrastive_loss(m(torch.from_numpy(mw).float().to(device)), m(torch.from_numpy(cl[:, :C]).float().to(device)), torch.from_numpy(lb).float().to(device), margin=cfg.margin).item())
                       for i in range(0, len(val_mon_w), 128) for cl in (val_mon_w[i : i + 128],) for mw, lb in (vinj.inject_batch(cl, C),)]
            vl = float(np.mean(vls)) if vls else float("inf")
            if vl < best_l - 1e-5: best_l, ni, best_st = vl, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            else:
                ni += 1
                if ni >= 4: break
        m.load_state_dict(best_st); m.eval()
        fn = lambda b: torch.norm(_ncad_encode_no_traj(m, b, False) - _ncad_encode_no_traj(m, b[:, :C], False), dim=-1)
        out = (_score_fp32(va_w, 1024, device, fn), _score_fp32(te_w, 1024, device, fn))
        del m
        return out

    tr_g = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_g = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)
    if mod == "DCdetector":
        m, sc_bs, sc_raw = DCdetector(c_in=k_ch, patch_size1=8, patch_size2=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device), 1024, (lambda m, b: m.compute_anomaly_scores(b)[:, C:].mean(dim=-1))
    elif mod == "CATCH":
        m, sc_bs, sc_raw = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device), 1024, (lambda m, b: m.compute_anomaly_scores(b, context_len=C))
    elif mod == "TranAD":
        m, sc_bs, sc_raw = TranAD(c_in=k_ch, d_model=48, n_heads=4, e_layers=2, d_layers=2, d_ff=96).to(device), 2048, (lambda m, b: m.compute_anomaly_scores(b)[:, C:].mean(dim=-1))
    elif mod == "AnomalyTransformer":
        m, sc_bs, sc_raw = AnomalyTransformer(c_in=k_ch, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device), 512, (lambda m, b: m.compute_anomaly_scores(b)[:, C:].mean(dim=-1))
    else:
        raise ValueError(f"Unknown static model: {mod}")
    opt = optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5) if mod == "TranAD" else None
    best_l, ni, best_st = float("inf"), 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for ep in range(1, 11):
        m.train(); perm = torch.randperm(len(tr_g), device=device)
        for i in range(0, len(perm), bs):
            b = tr_g[perm[i : i + bs]]
            if mod == "DCdetector" and len(b) < 2: continue
            opt.zero_grad(set_to_none=True)
            if mod == "AnomalyTransformer":
                lp, ls = m.minimax_losses(b, lambda_weight=3.0)
                if not (torch.isfinite(lp) and torch.isfinite(ls)): continue
                lp.backward(retain_graph=True); ls.backward()
            else:
                loss = m.contrastive_loss(*m(b)) if mod == "DCdetector" else (m.compute_loss(b) if mod == "CATCH" else sum(m.adversarial_loss(*m(b), b, epoch=ep)))
                if not torch.isfinite(loss): continue
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if sch is not None: sch.step()
        m.eval()
        with torch.inference_mode():
            if mod == "TranAD":
                vl = sum(float((0.5 * sum(F.mse_loss(r, val_g[i : i + 512]) for r in m(val_g[i : i + 512]))).item()) * len(val_g[i : i + 512]) for i in range(0, len(val_g), 512)) / max(len(val_g), 1)
                if ep == 1 or vl < best_l - 1e-4: best_l, ni, best_st = vl, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                else: ni += 1
                if ep >= 4 and ni >= 3: break
            else:
                vls = ([float(m.contrastive_loss(*m(val_g[i : i + 64])).item()) for i in range(0, len(val_g), 64) if len(val_g[i : i + 64]) >= 2] if mod == "DCdetector"
                       else ([float(m.compute_loss(val_g[i : i + 64]).item()) for i in range(0, len(val_g), 64)] if mod == "CATCH"
                             else [float(F.mse_loss(m(val_g[i : i + 64])[0], val_g[i : i + 64]).item()) for i in range(0, len(val_g), 64)]))
                vl = float(np.mean(vls)) if vls else float("inf")
                if vl < best_l - 1e-5: best_l, ni, best_st = vl, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                else:
                    ni += 1
                    if ni >= 4: break
    m.load_state_dict(best_st); m.eval()
    out = (_score_fp32(va_w, sc_bs, device, lambda b: sc_raw(m, b)), _score_fp32(te_w, sc_bs, device, lambda b: sc_raw(m, b)))
    del m, tr_g, val_g
    return out


# ==================== 3. Strict Causality Self-Test & Read-Only Audits ====================

def run_causality_probe() -> dict[str, Any]:
    """Verify exact 0.0 prefix diff under future +100 perturbation across all scorers."""
    rng, k_ch, cpu = np.random.default_rng(42), 6, torch.device("cpu")
    x_tr, x_te = rng.normal(size=(520, k_ch)).astype(np.float32), rng.normal(size=(380, k_ch)).astype(np.float32)
    t_cut = 350
    x_pert = x_te.copy(); x_pert[t_cut + 1 :] += 100.0
    tr_w = DataLoader.create_windows(x_tr, W, step=2, copy=True)
    w_base, w_pert = DataLoader.create_windows(x_te, W, step=1, copy=True), DataLoader.create_windows(x_pert, W, step=1, copy=True)
    n_prefix = t_cut - W + 2

    torch.manual_seed(42)
    m_ncad = build_encoder(CSMConfig(model_type="ncad", context_size=C, suspect_size=S, latent_dim=16), k_ch, cpu).eval()
    m_dc = DCdetector(c_in=k_ch, patch_size1=8, patch_size2=16, d_model=16, n_heads=2, e_layers=1, d_ff=32, dropout=0.0).eval()
    m_ct = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=16, n_heads=2, e_layers=1, d_ff=32, dropout=0.0).eval()
    m_tr = TranAD(c_in=k_ch, d_model=16, n_heads=2, e_layers=1, d_layers=1, d_ff=32, dropout=0.0).eval()
    m_at = AnomalyTransformer(c_in=k_ch, d_model=16, n_heads=2, e_layers=1, d_ff=32, dropout=0.0).eval()
    m_nl = OnlineLOO_NLMS(input_dim=k_ch); m_nl.fit(tr_w, tr_w[:16], tr_w[16:32])
    m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=12).to(cpu)
    m_nb.fit_two_phase(tr_w, tr_w[:16], tr_w[16:32], cpu, p1_epochs=2, p2_epochs=2, seed=42)
    m_ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=12).to(cpu)
    m_ca.fit_two_phase(tr_w, tr_w[:16], tr_w[16:32], cpu, p2_epochs=2, seed=42, phase1_source=m_nb)

    scorers = {
        "PCA-LinPred-LN": lambda w: fit_eval_pca_linpred_gpu(tr_w, w, w, cpu)[1],
        "NCAD": lambda w: _score_fp32(w, 64, cpu, lambda b: torch.norm(_ncad_encode_no_traj(m_ncad, b, False) - _ncad_encode_no_traj(m_ncad, b[:, :C], False), dim=-1)),
        "DCdetector": lambda w: _score_fp32(w, 64, cpu, lambda b: m_dc.compute_anomaly_scores(b)[:, C:].mean(dim=-1)),
        "CATCH": lambda w: _score_fp32(w, 64, cpu, lambda b: m_ct.compute_anomaly_scores(b, context_len=C)),
        "TranAD": lambda w: _score_fp32(w, 64, cpu, lambda b: m_tr.compute_anomaly_scores(b)[:, C:].mean(dim=-1)),
        "AnomalyTransformer": lambda w: _score_fp32(w, 64, cpu, lambda b: m_at.compute_anomaly_scores(b)[:, C:].mean(dim=-1)),
        "OnlineLOO_NLMS": lambda w: m_nl.score_block(w)[0],
        "NeuralBTSP": lambda w: m_nb.score_block(w, True)[0],
        "CA_NeuralBTSP": lambda w: m_ca.score_block(w, True)[0],
    }
    diffs = {name: float(np.max(np.abs(fn(w_base)[:n_prefix] - fn(w_pert)[:n_prefix]))) for name, fn in scorers.items()}
    max_d = max(diffs.values())
    if max_d > 0.0:
        raise RuntimeError(f"Causality prefix violation detected: {diffs}")
    return {"all_zero_prefix_diff": True, "max_prefix_diff": float(max_d), "per_model": diffs}


def _diff_stats(ex: np.ndarray, gr: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(ex) & np.isfinite(gr)
    a, b = ex[ok], gr[ok]
    if len(a) == 0:
        return {"n": 0, "exact_mean": float("nan"), "grid12_mean": float("nan"), "mean_diff": float("nan"),
                "median_diff": float("nan"), "abs_p95": float("nan"), "max_abs_diff": float("nan")}
    d = a - b
    return {
        "n": int(len(d)), "exact_mean": float(np.mean(a)), "grid12_mean": float(np.mean(b)),
        "mean_diff": float(np.mean(d)), "median_diff": float(np.median(d)),
        "std_diff": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
        "abs_p95": float(np.percentile(np.abs(d), 95.0)), "max_abs_diff": float(np.max(np.abs(d))),
    }


def audit_score_dumps_and_r9() -> dict[str, Any]:
    """Audit all 4,074 .npz files in reports/score_dumps/ plus existing R9 dual-metric CSVs."""
    all_npz = sorted(glob.glob(str(REP / "score_dumps" / "*.npz")))
    inv: dict[str, dict[str, Any]] = {}
    rows_tr: list[dict[str, Any]] = []
    for p in all_npz:
        ds, ch, sd, mod, mp = Path(p).stem.split("__")
        slot = inv.setdefault(mod, {"files": 0, "streams": set(), "seeds": set(), "mappings": set(), "datasets": set()})
        slot["files"] += 1; slot["streams"].add(f"{ds}:{ch}"); slot["seeds"].add(int(sd)); slot["mappings"].add(mp); slot["datasets"].add(ds)
        if mp == "trailing":
            d = np.load(p)
            sc, y = np.asarray(d["test_scores"], dtype=np.float64), np.asarray(d["test_labels"], dtype=np.int8)
            segs = _fast_segs(y)
            ex, (g05, g01) = exact_pauc_er(sc, y, segs, (0.05, 0.01)), grid12_pauc_er(sc, y, segs)
            rows_tr.append({"dataset": ds, "stream": f"{ds}:{ch}", "seed": int(sd), "model": mod,
                            "exact_05": ex["exact_pauc_05"], "grid12_05": g05, "exact_01": ex["exact_pauc_01"], "grid12_01": g01})

    inv_clean = {m: {"files": v["files"], "n_streams": len(v["streams"]), "seeds": sorted(v["seeds"]),
                     "mappings": sorted(v["mappings"]), "datasets": sorted(v["datasets"])} for m, v in sorted(inv.items())}
    df_tr = pd.DataFrame(rows_tr)
    per_mod_tr = {
        str(mod): {
            "run_level_pauc05": _diff_stats(g["exact_05"].to_numpy(), g["grid12_05"].to_numpy()),
            "run_level_pauc01": _diff_stats(g["exact_01"].to_numpy(), g["grid12_01"].to_numpy()),
            "stream_mean_pauc05": _diff_stats(sa["exact_05"].to_numpy(), sa["grid12_05"].to_numpy()),
            "stream_mean_pauc01": _diff_stats(sa["exact_01"].to_numpy(), sa["grid12_01"].to_numpy()),
        }
        for mod, g in df_tr.groupby("model")
        for sa in (g.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True),)
    }
    r9_out = {}
    for tag, paths in (("r9_fullcap_ext37", [str(REP / "r9_fullcap_ext37.csv")]), ("r9_factorial_main118", sorted(glob.glob(str(REP / "r9_factorial_shard*.csv"))))):
        d9 = pd.concat([pd.read_csv(p) for p in paths if os.path.exists(p)], ignore_index=True)
        sub = d9[d9["rule"].astype(str).str.contains("cal0.005|SPOT", regex=True)].drop_duplicates(["dataset", "channel", "seed", "model"])
        r9_out[tag] = {
            str(mod): {
                "run_level_pauc05": _diff_stats(g["exact_pauc_05"].to_numpy(), g["pauc_er_05"].to_numpy()),
                "run_level_pauc01": _diff_stats(g["exact_pauc_01"].to_numpy(), g["pauc_er_01"].to_numpy()),
                "stream_mean_pauc05": _diff_stats(sa["exact_pauc_05"].to_numpy(), sa["pauc_er_05"].to_numpy()),
                "stream_mean_pauc01": _diff_stats(sa["exact_pauc_01"].to_numpy(), sa["pauc_er_01"].to_numpy()),
            }
            for mod, g in sub.groupby("model")
            for sa in (g.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True),)
        }
    return {
        "total_npz_files": len(all_npz), "trailing_npz_files": len(rows_tr), "smear_npz_files": len(all_npz) - len(rows_tr),
        "cohort_covered": "Dev-19 only (19 streams, 2-block held-out protocol; 0 Main-118 / 0 TE-131 5-block dumps)",
        "table2_models_present_in_score_dumps": [m for m in ("PCA-LinPred-LN", "TimesNet", "TranAD") if m in inv_clean],
        "table2_models_absent_from_score_dumps": ["CA-NeuralBTSP", "NeuralBTSP", "Delta-Rule Control", "Online LOO NLMS", "No-Plast.", "NCAD", "DCdetector", "CATCH", "AnomalyTransformer"],
        "inventory_by_model": inv_clean, "trailing_exact_vs_grid12_by_model": per_mod_tr, "existing_r9_exact_vs_grid12": r9_out,
    }


# ==================== 4. Execution Runners (PCA-249, Online-249, SMAP+MSL-51 Static) ====================

def _load_refs() -> tuple[dict[tuple[str, str, int, str], tuple[float, float]], dict[tuple[str, int, str], tuple[float, float]]]:
    st_df = pd.concat([pd.read_csv(p) for pat in ("r6_external_shard*.csv", "r7_recent_ext_shard*.csv", "r8_prospective_ext_shard*.csv") for p in sorted(glob.glob(str(REP / pat)))], ignore_index=True)
    st_df = st_df[st_df["rule"] == "cal0.005"]
    ref_st = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])): (float(r["pauc_er_05"]), float(r["pauc_er_01"])) for r in st_df.to_dict(orient="records")}
    ref_on: dict[tuple[str, int, str], tuple[float, float]] = {}
    for fn, arms in (
        ("ca_neural_btsp_v2_archive118_real.csv", ("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS")),
        ("ca_neural_btsp_v2_prospective131_real.csv", ("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS")),
        ("btsp_t3_nbtsp_sigmoid_main118.csv", ("NeuralBTSP_Standalone",)),
        ("btsp_t3_nbtsp_sigmoid_te131.csv", ("NeuralBTSP_Standalone",)),
        ("nbtsp_scale_archive118_real.csv", ("NeuralBTSP_NoPlast_Standalone",)),
        ("nbtsp_scale_prospective131_real.csv", ("NeuralBTSP_NoPlast_Standalone",)),
    ):
        d = pd.read_csv(REP / fn)
        for r in d[(d["seed"] == 42) & (d["arm"].isin(arms))].to_dict(orient="records"):
            ref_on[(str(r["stream"]), int(r["seed"]), str(r["arm"]))] = (float(r["exact_pauc_05"]), float(r["exact_pauc_01"]))
    return ref_st, ref_on


def _run_all_experiments(device: torch.device, run_pca: bool, run_smap_static: bool, run_online: bool, limit: int) -> pd.DataFrame:
    """Run resumable checkpointed experiments -> reports/tnnls_r10_unified_pauc.csv."""
    dm = pd.read_csv(REP / "dataset_manifest_282.csv")
    dm["cohort"] = dm["cohort"].replace({"Archive-118": "Main-118", "Prospective-131": "Tuning-Excluded-131"})
    dm_249 = dm[dm["cohort"].isin(["Main-118", "Tuning-Excluded-131"])].reset_index(drop=True)
    cls_map = {str(r["stream"]): str(r["post_warmup_class"]) for r in pd.read_csv(REP / "smap_msl_class_manifest.csv").to_dict(orient="records")}
    pure51_set = {st for st, c in cls_map.items() if c in ("point", "contextual")}
    ref_st, ref_on = _load_refs()

    rows: list[dict[str, Any]] = pd.read_csv(OUT_CSV).to_dict(orient="records") if OUT_CSV.exists() else []
    done = {(str(r["section"]), str(r["stream"]), int(r["seed"]), str(r["model"])) for r in rows}
    t0 = time.perf_counter()

    def _mk_row(sec: str, coh: str, ds: str, ch: str, st: str, k_ch: int, n_ev: int, sd: int, mod: str, ev: dict[str, float], r05: float, r01: float, cmp_key: str) -> dict[str, Any]:
        return {
            "section": sec, "cohort": coh, "smap_msl_class": cls_map.get(st, ""), "is_pooled35": int(st in POOLED35_SET),
            "dataset": ds, "channel": ch, "stream": st, "k_channels": k_ch, "n_events": n_ev, "seed": sd, "model": mod,
            **ev, "ref_metric_05": r05, "ref_metric_01": r01, "ref_diff_05": ev[cmp_key] - r05 if math.isfinite(r05) else float("nan"),
        }

    if run_pca:
        recs = dm_249.to_dict(orient="records")[: limit or None]
        for idx, rec in enumerate(recs, start=1):
            coh, ds, ch, st = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
            if ("static_pca_all249", st, 42, "PCA-LinPred-LN") in done:
                continue
            train, test, y = load_stream(ds, ch)
            sp = _split_nominal_5block_post(train, test)
            if coh == "Main-118":
                tr_p = sp["tr_w"][np.linspace(0, len(sp["tr_w"]) - 1, min(len(sp["tr_w"]), 1536), dtype=int)]
                sc_fn = train_model("PCA-LinPred-LN", tr_p, int(train.shape[1]), device, 1)
                va_s = np.concatenate([sc_fn(sp["va_w"][i : i + 2048]) for i in range(0, len(sp["va_w"]), 2048)])
                te_s = np.concatenate([sc_fn(sp["te_w"][i : i + 2048]) for i in range(0, len(sp["te_w"]), 2048)])
            else:
                va_s, te_s = fit_eval_pca_linpred_gpu(sp["tr_w"], sp["va_w"], sp["te_w"], device)
            v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
            h_s, y_tl = len(v_s) // 2, y[tm]
            segs = _fast_segs(y_tl)
            ev = _eval_unified_metrics(v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, N_PERM, 10000 + idx)
            r05, r01 = ref_st.get((ds, ch, 42, "PCA-LinPred-LN"), (float("nan"), float("nan")))
            rows.append(_mk_row("static_pca_all249", coh, ds, ch, st, int(train.shape[1]), len(segs), 42, "PCA-LinPred-LN", ev, r05, r01, "grid12_pauc_05"))
            done.add(("static_pca_all249", st, 42, "PCA-LinPred-LN"))
            if idx % 25 == 0 or idx == len(recs):
                atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
                print(f"[PCA-249 {idx:3d}/{len(recs)}] {coh} {st} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if run_smap_static:
        recs = dm_249[dm_249["stream"].isin(pure51_set)].sort_values(["dataset", "stream"]).to_dict(orient="records")[: limit or None]
        for idx, rec in enumerate(recs, start=1):
            coh, ds, ch, st = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
            if all(("static_smap_msl_51", st, sd, m) in done for sd in SEEDS_3 for m in STATIC_NEURAL_5):
                continue
            train, test, y = load_stream(ds, ch)
            sp = _split_nominal_5block_post(train, test)
            tr_w, val_mon_w, va_w, te_w, len_va, len_test, k_ch = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], int(sp["len_va"]), int(sp["len_test"]), int(train.shape[1])
            for sd in SEEDS_3:
                for m_i, mod in enumerate(STATIC_NEURAL_5):
                    if ("static_smap_msl_51", st, sd, mod) in done:
                        continue
                    va_s, te_s = _train_eval_static_fp32(mod, tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                    v_s, t_s, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                    h_s, y_tl = len(v_s) // 2, y[tm]
                    segs = _fast_segs(y_tl)
                    ev = _eval_unified_metrics(v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, N_PERM, 70000 + 1000 * m_i + 10 * idx + sd)
                    r05, r01 = ref_st.get((ds, ch, sd, mod), (float("nan"), float("nan")))
                    rows.append(_mk_row("static_smap_msl_51", coh, ds, ch, st, k_ch, len(segs), sd, mod, ev, r05, r01, "grid12_pauc_05"))
                    done.add(("static_smap_msl_51", st, sd, mod))
            if idx % 3 == 0 or idx == len(recs):
                atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
                print(f"[STATIC-SMAP51 {idx:2d}/{len(recs)}] {st:14s} ({cls_map.get(st,''):10s}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    if run_online:
        _warmup_kernels()
        dev_cpu = torch.device("cpu")
        recs = dm_249.to_dict(orient="records")[: limit or None]
        for idx, rec in enumerate(recs, start=1):
            coh, ds, ch, st = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
            if all(("online_all249", st, 42, m) in done for m in ONLINE_5):
                continue
            train, test, y = load_stream(ds, ch)
            sp = _split_nominal_5block_post(train, test)
            tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
            len_va, len_test, n_cal_w, sel_end = int(sp["len_va"]), int(sp["len_test"]), len(va_w) // 2, int(sp["n_sel_w"])
            sel_w, q_w, cal_w, hold_w, k_ch = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]], va_w[:n_cal_w], va_w[n_cal_w:], int(train.shape[1])
            y_tl = y[W - 1 :] if len(y) > W - 1 else y
            segs = _fast_segs(y_tl)

            torch.manual_seed(42); np.random.seed(42)
            p1_gpu = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_st, x_mu, x_sd, p1_mse = fit_phase1_backbone(p1_gpu, tr_w, sel_w, device, p1_epochs=30, seed=42)
            enc_full = {bk: p1_gpu._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))}
            ys, ybs, _ = enc_full["sel"]
            sig_nom = np.sqrt(np.mean((ys[min(16, len(ys) // 4) :] - ybs[min(16, len(ybs) // 4) :]) ** 2, axis=0) + 1e-4).astype(np.float32)

            m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_cpu)
            m_nb.load_state_dict({k: v.to(dev_cpu) for k, v in p1_st.items()})
            m_nb.x_mu_, m_nb.x_sd_, m_nb.telemetry_ = x_mu.copy(), x_sd.copy(), {"p1_val_mse": float(p1_mse)}
            m_nb.fit_two_phase(tr_w, sel_w, q_w, dev_cpu, p2_epochs=45, seed=42, run_phase1=False)
            assert m_nb._whiten_pl is not None and m_nb._whiten_nopl is not None
            nb_pl = {k: _whiten_norm(m_nb._rollout_np(*enc_full[k], enable_plasticity=True)[0], m_nb._whiten_pl) for k in ("cal", "hold", "te")}
            nb_np = {k: _whiten_norm(m_nb._rollout_np(*enc_full[k], enable_plasticity=False)[0], m_nb._whiten_nopl) for k in ("cal", "hold", "te")}

            p1_frz = TwoPopNeuralBTSPModel(input_dim=k_ch).to(dev_cpu)
            p1_frz.load_state_dict({k: v.to(dev_cpu) for k, v in p1_st.items()})
            p1_frz.x_mu_, p1_frz.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_frz.parameters():
                p.requires_grad_(False)
            p1_frz.eval()
            x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
            ca_par, _ = _fit_arm_phase2(CA_FULL_CFG, p1_frz, k_ch, p1_gpu.d_ca3, sig_nom, x_sel, x_q, enc_full, p1_mse, dev_cpu, 42)
            ro_ca, _, _, _, _ = _rollout_blocks(CA_FULL_CFG, ca_par, enc_full)
            wh_ca = _build_whitener_from_residuals([ro_ca["sel"]["d_eff"], ro_ca["q"]["d_eff"]])
            ca_sc = {k: _whiten_norm(ro_ca[k]["d_eff"], wh_ca) for k in ("cal", "hold", "te")}

            torch.manual_seed(42); np.random.seed(42)
            m_dr = NeuralDeltaFWP(input_dim=k_ch).to(dev_cpu)
            m_dr.fit_two_phase(tr_w, sel_w, q_w, dev_cpu, p2_epochs=45, seed=42, phase1_source=p1_frz)
            eta_d, rho_d = m_dr._eta_rho_float()
            assert m_dr._whiten is not None
            dr_sc = {k: _whiten_norm(_delta_fwp_rollout_numba(*enc_full[k], eta_d, rho_d)[0], m_dr._whiten) for k in ("cal", "hold", "te")}

            nl = OnlineLOO_NLMS(input_dim=k_ch); nl.fit(tr_w, sel_w, q_w)
            nl_sc = {k: nl.score_block(bw)[0] for k, bw in (("cal", cal_w), ("hold", hold_w), ("te", te_w))}

            for mod, sc_d, s_off in (("CA_NeuralBTSP_V2", ca_sc, 20000), ("NeuralBTSP_Standalone", nb_pl, 30000),
                                     ("NeuralDeltaFWP", dr_sc, 40000), ("OnlineLOO_NLMS", nl_sc, 50000), ("NeuralBTSP_NoPlast_Standalone", nb_np, 60000)):
                if ("online_all249", st, 42, mod) in done:
                    continue
                c_pt, h_pt, t_pt = _to_trailing_points(sc_d["cal"], sc_d["hold"], sc_d["te"], len_va, len_test)
                ev = _eval_unified_metrics(c_pt, h_pt, t_pt, y_tl, segs, N_PERM, s_off + idx)
                r05, r01 = ref_on.get((st, 42, mod), (float("nan"), float("nan")))
                rows.append(_mk_row("online_all249", coh, ds, ch, st, k_ch, len(segs), 42, mod, ev, r05, r01, "exact_pauc_05"))
                done.add(("online_all249", st, 42, mod))
            del p1_gpu, m_nb, p1_frz, m_dr, nl
            if idx % 10 == 0 or idx == len(recs):
                atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
                print(f"[ONLINE-249 {idx:3d}/{len(recs)}] {coh} {st} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        atomic_write_csv(df_out, OUT_CSV)
    return df_out


# ==================== 5. Aggregation: Table VI, Table II Grid12, & Reviewer 5.3 ====================

def _paired_vs_ref(vals: np.ndarray, ref: np.ndarray, datasets: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(vals) & np.isfinite(ref)
    a, b, ds = vals[ok], ref[ok], datasets[ok]
    if len(a) < 2:
        return {"n_streams": int(len(a))}
    diff = a - b
    pw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    ds_a, ds_b = pd.Series(a).groupby(ds).mean(), pd.Series(b).groupby(ds).mean()
    return {
        "n_streams": int(len(a)), "n_datasets": int(len(ds_a)),
        "obs_stream_mean": float(np.mean(a)), "ref_stream_mean": float(np.mean(b)), "excess_stream_mean": float(np.mean(diff)),
        "obs_dataset_macro": float(ds_a.mean()), "ref_dataset_macro": float(ds_b.mean()), "excess_dataset_macro": float((ds_a - ds_b).mean()),
        "p_wilcoxon": pw, **_cluster_bootstrap(diff, ds, n_boot=N_BOOT, seed=BOOT_SEED),
    }


def _load_canonical_table2() -> dict[str, pd.DataFrame]:
    m118 = load_table2_main118()
    nb_m = pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_main118.csv").assign(model="NeuralBTSP_Standalone")
    m118 = pd.concat([m118[m118["model"] != "NeuralBTSP_Standalone"], nb_m[[c for c in m118.columns if c in nb_m.columns]]], ignore_index=True)
    r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2_p = r2[(r2["suite"] == "prospective131") & (r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    ext_p = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(REP / "r8_prospective_ext_shard*.csv")))], ignore_index=True)
    ext_p = ext_p[ext_p["rule"] == "cal0.005"].assign(
        stream=lambda d: d["dataset"].astype(str) + ":" + d["channel"].astype(str),
        exact_pauc_05=lambda d: d["pauc_er_05"], exact_pauc_01=lambda d: d["pauc_er_01"],
    )
    nopl_p = pd.read_csv(REP / "nbtsp_scale_prospective131_real.csv")
    keep = ["model", "dataset", "stream", "seed", "exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
    te_parts = [
        pd.concat([pd.read_csv(REP / "ca_neural_btsp_v2_prospective131_real.csv"), r2_p], ignore_index=True).assign(model=lambda d: d["arm"]),
        pd.read_csv(REP / "btsp_t3_nbtsp_sigmoid_te131.csv").assign(model=lambda d: d["arm"]),
        nopl_p[nopl_p["arm"] == "NeuralBTSP_NoPlast_Standalone"].assign(model=lambda d: d["arm"]), ext_p,
    ]
    te131 = pd.concat([f[[c for c in keep if c in f.columns]] for f in te_parts], ignore_index=True)
    te131["seed"] = te131["seed"].astype(int)
    return {"Main-118": m118, "Tuning-Excluded-131": te131}


def build_summary_json(df_new: pd.DataFrame, sd_audit: dict[str, Any], caus: dict[str, Any], numba_chk: dict[str, Any]) -> dict[str, Any]:
    """Assemble Table VI unified, Table II exact-vs-grid12, and Reviewer 5.3 summaries."""
    t2 = _load_canonical_table2()
    null_csv = pd.read_csv(REP / "btsp_r3_null_pauc_baselines.csv")
    null_csv["cohort"] = null_csv["cohort"].replace({"Archive-118": "Main-118"})
    pure_cls = {str(r["stream"]): str(r["post_warmup_class"]) for r in pd.read_csv(REP / "smap_msl_class_manifest.csv").to_dict(orient="records")
                if str(r["post_warmup_class"]) in ("point", "contextual")}

    t6_out: dict[str, Any] = {}
    st_s51, pca_s51, onl_s51 = df_new[df_new["section"] == "static_smap_msl_51"], df_new[(df_new["section"] == "static_pca_all249") & (df_new["stream"].isin(pure_cls))], df_new[(df_new["section"] == "online_all249") & (df_new["stream"].isin(pure_cls))]
    for cls in ("point", "contextual"):
        cset, panel = {st for st, c in pure_cls.items() if c == cls}, {}
        for mod, sub in [("PCA-LinPred-LN", pca_s51[pca_s51["stream"].isin(cset)])] + [(m, st_s51[(st_s51["model"] == m) & (st_s51["stream"].isin(cset))]) for m in STATIC_NEURAL_5]:
            if sub.empty:
                continue
            sa = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
            panel[mod] = {
                "source": "recomputed_fp32_3seed" if mod != "PCA-LinPred-LN" else "recomputed_gpu_deterministic",
                "n_streams": int(len(sa)), "seeds": sorted(sub["seed"].astype(int).unique().tolist()),
                "exact_pauc_05": float(sa["exact_pauc_05"].mean()), "grid12_pauc_05": float(sa["grid12_pauc_05"].mean()),
                "pauc05_diff_stats": _diff_stats(sa["exact_pauc_05"].to_numpy(), sa["grid12_pauc_05"].to_numpy()),
                "run_level_pauc05_diff_stats": _diff_stats(sub["exact_pauc_05"].to_numpy(), sub["grid12_pauc_05"].to_numpy()),
                "exact_pauc_01": float(sa["exact_pauc_01"].mean()), "grid12_pauc_01": float(sa["grid12_pauc_01"].mean()),
                "pauc01_diff_stats": _diff_stats(sa["exact_pauc_01"].to_numpy(), sa["grid12_pauc_01"].to_numpy()),
                "run_level_pauc01_diff_stats": _diff_stats(sub["exact_pauc_01"].to_numpy(), sub["grid12_pauc_01"].to_numpy()),
                "early64_exact_05": float(sa["early64_exact_05"].mean()), "event_recall": float(sa["event_recall"].mean()),
                "f1": float(sa["f1"].mean()), "test_fpr_pct": float(100.0 * sa["test_fpr"].mean()), "hold_fpr_pct": float(100.0 * sa["hold_fpr"].mean()),
                "circ_null_05": float(sa["circ_null_05"].mean()), "circ_null_01": float(sa["circ_null_01"].mean()),
                "excess_circ_05": float(sa["excess_circ_05"].mean()),
                "parity_max_abs_vs_r6r7_grid12_05": float(sub["ref_diff_05"].abs().max()), "parity_mean_vs_r6r7_grid12_05": float(sub["ref_diff_05"].mean()),
            }
        for mod in (*ONLINE_5, "TimesNet"):
            sc = t2["Main-118"][(t2["Main-118"]["model"] == mod) & (t2["Main-118"]["stream"].isin(cset))].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
            ent: dict[str, Any] = {"source": "canonical_3seed_exact", "n_streams": int(len(sc)), "exact_pauc_05_3seed": float(sc["exact_pauc_05"].mean()),
                                   "exact_pauc_01_3seed": float(sc["exact_pauc_01"].mean()), "event_recall_3seed": float(sc["event_recall"].mean()), "test_fpr_pct_3seed": float(100.0 * sc["test_fpr"].mean())}
            s42 = onl_s51[(onl_s51["model"] == mod) & (onl_s51["stream"].isin(cset))]
            if not s42.empty:
                ent.update({
                    "seed42_exact_pauc_05": float(s42["exact_pauc_05"].mean()), "seed42_grid12_pauc_05": float(s42["grid12_pauc_05"].mean()),
                    "seed42_pauc05_diff_stats": _diff_stats(s42["exact_pauc_05"].to_numpy(), s42["grid12_pauc_05"].to_numpy()),
                    "seed42_exact_pauc_01": float(s42["exact_pauc_01"].mean()), "seed42_grid12_pauc_01": float(s42["grid12_pauc_01"].mean()),
                    "seed42_pauc01_diff_stats": _diff_stats(s42["exact_pauc_01"].to_numpy(), s42["grid12_pauc_01"].to_numpy()),
                    "seed42_circ_null_05": float(s42["circ_null_05"].mean()), "seed42_circ_null_01": float(s42["circ_null_01"].mean()), "seed42_excess_circ_05": float(s42["excess_circ_05"].mean()),
                })
            panel[mod] = ent
        s_mods = [m for m in ("PCA-LinPred-LN", *STATIC_NEURAL_5) if m in panel]
        ord_ex, ord_gr = sorted(s_mods, key=lambda m: panel[m]["exact_pauc_05"], reverse=True), sorted(s_mods, key=lambda m: panel[m]["grid12_pauc_05"], reverse=True)
        t6_out[cls] = {"n_streams": len(cset), "static6_order_exact_05": ord_ex, "static6_order_grid12_05": ord_gr, "static6_any_rank_flip": bool(ord_ex != ord_gr),
                       "static6_max_abs_mean_bias_05": float(max((abs(panel[m]["pauc05_diff_stats"]["mean_diff"]) for m in s_mods), default=0.0)), "models": panel}

    t2_unified: dict[str, Any] = {}
    for coh in ("Main-118", "Tuning-Excluded-131"):
        sub_c = df_new[(df_new["cohort"] == coh) & (df_new["section"].isin(["online_all249", "static_pca_all249"]))]
        mod_map = {
            str(mod): {
                "n_valid_streams": int(len(v)), "n_datasets": int(v["dataset"].nunique()),
                "exact_pauc_05_stream": float(v["exact_pauc_05"].mean()), "grid12_pauc_05_stream": float(v["grid12_pauc_05"].mean()),
                "exact_pauc_05_macro": float(v.groupby("dataset")["exact_pauc_05"].mean().mean()), "grid12_pauc_05_macro": float(v.groupby("dataset")["grid12_pauc_05"].mean().mean()),
                "pauc05_diff_stats": _diff_stats(v["exact_pauc_05"].to_numpy(), v["grid12_pauc_05"].to_numpy()),
                "pauc01_diff_stats": _diff_stats(v["exact_pauc_01"].to_numpy(), v["grid12_pauc_01"].to_numpy()),
                "parity_max_abs_diff_05": float(v["ref_diff_05"].abs().max()) if v["ref_diff_05"].notna().any() else float("nan"),
                "parity_mean_diff_05": float(v["ref_diff_05"].mean()) if v["ref_diff_05"].notna().any() else float("nan"),
            }
            for mod, g in sub_c.groupby("model") for v in (g[g["n_events"] > 0],)
        }
        grid12_all = {m: d["grid12_pauc_05_stream"] for m, d in mod_map.items()}
        for m in t2[coh]["model"].unique():
            if m not in grid12_all:
                grid12_all[str(m)] = float(t2[coh][t2[coh]["model"] == m].groupby(["dataset", "stream"])["exact_pauc_05"].mean().mean())
        t2_unified[coh] = {"exact_vs_grid12_models": mod_map, "apples_to_apples_grid12_ranking_05": sorted([{"model": m, "grid12_pauc_05": v} for m, v in grid12_all.items()], key=lambda r: r["grid12_pauc_05"], reverse=True)}

    r53_exist: dict[str, Any] = {}
    for ck, sub_n in (("Main-118", null_csv[(null_csv["cohort"] == "Main-118") & (null_csv["n_events"] > 0)]),
                      ("Tuning-Excluded-131", null_csv[(null_csv["cohort"] == "Tuning-Excluded-131") & (null_csv["n_events"] > 0)]),
                      ("Pooled-35", null_csv[(null_csv["is_pooled35"] == 1) & (null_csv["n_events"] > 0)])):
        idx_n, can_df = sub_n.set_index("stream"), t2["Main-118" if ck != "Tuning-Excluded-131" else "Tuning-Excluded-131"]
        blk: dict[str, Any] = {"n_valid_streams": int(len(idx_n)), "n_datasets": int(idx_n["dataset"].nunique()), "models": {}}
        for lbl, oc, cc in (("OnlineLOO_NLMS_csv_s42", "nlms_05", "nlms_circ_05"), ("NeuralBTSP_csv_s42", "v1_05", "v1_circ_05"), ("CA_NeuralBTSP_csv_s42", "ca_05", "ca_circ_05")):
            if idx_n[oc].notna().sum() >= 2:
                blk["models"][lbl] = {"vs_own_circ_null_05": _paired_vs_ref(idx_n[oc].to_numpy(float), idx_n[cc].to_numpy(float), idx_n["dataset"].to_numpy()),
                                      "vs_ana_rand_05": _paired_vs_ref(idx_n[oc].to_numpy(float), idx_n["ana_rand_05"].to_numpy(float), idx_n["dataset"].to_numpy())}
        for mod in ONLINE_5:
            sm = can_df[can_df["model"] == mod].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
            cm = sm.index.intersection(idx_n.index)
            ds_a, o5, o1 = idx_n.loc[cm, "dataset"].to_numpy(), sm.loc[cm, "exact_pauc_05"].to_numpy(float), sm.loc[cm, "exact_pauc_01"].to_numpy(float)
            ent = {"vs_nlms_circ_05": _paired_vs_ref(o5, idx_n.loc[cm, "nlms_circ_05"].to_numpy(float), ds_a), "vs_ana_rand_05": _paired_vs_ref(o5, idx_n.loc[cm, "ana_rand_05"].to_numpy(float), ds_a),
                   "vs_nlms_circ_01": _paired_vs_ref(o1, idx_n.loc[cm, "nlms_circ_01"].to_numpy(float), ds_a), "vs_ana_rand_01": _paired_vs_ref(o1, idx_n.loc[cm, "ana_rand_01"].to_numpy(float), ds_a)}
            if ck == "Pooled-35" and mod in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
                p = "ca" if mod == "CA_NeuralBTSP_V2" else "v1"
                ent["vs_own_circ_05"], ent["vs_own_circ_01"] = _paired_vs_ref(o5, idx_n.loc[cm, f"{p}_circ_05"].to_numpy(float), ds_a), _paired_vs_ref(o1, idx_n.loc[cm, f"{p}_circ_01"].to_numpy(float), ds_a)
            blk["models"][f"{mod}_3seed"] = ent
        r53_exist[ck] = blk

    r53_full = {
        coh: {
            str(mod): {
                "pauc05_vs_own_circ": _paired_vs_ref(g["exact_pauc_05"].to_numpy(float), g["circ_null_05"].to_numpy(float), g["dataset"].to_numpy()),
                "pauc05_vs_ana_rand": _paired_vs_ref(g["exact_pauc_05"].to_numpy(float), g["ana_rand_05"].to_numpy(float), g["dataset"].to_numpy()),
                "pauc01_vs_own_circ": _paired_vs_ref(g["exact_pauc_01"].to_numpy(float), g["circ_null_01"].to_numpy(float), g["dataset"].to_numpy()),
                "pauc01_vs_ana_rand": _paired_vs_ref(g["exact_pauc_01"].to_numpy(float), g["ana_rand_01"].to_numpy(float), g["dataset"].to_numpy()),
                "early64_vs_own_circ": _paired_vs_ref(g["early64_exact_05"].to_numpy(float), g["circ_null_e64"].to_numpy(float), g["dataset"].to_numpy()),
                "early64_vs_ana_rand": _paired_vs_ref(g["early64_exact_05"].to_numpy(float), g["ana_rand_e64"].to_numpy(float), g["dataset"].to_numpy()),
                "per_dataset": {str(ds): {"n": int(len(gd)), "obs_05": float(gd["exact_pauc_05"].mean()), "own_circ_05": float(gd["circ_null_05"].mean()),
                                          "ana_rand_05": float(gd["ana_rand_05"].mean()), "excess_own_circ_05": float(gd["excess_circ_05"].mean()),
                                          "obs_01": float(gd["exact_pauc_01"].mean()), "own_circ_01": float(gd["circ_null_01"].mean()), "ana_rand_01": float(gd["ana_rand_01"].mean())}
                                for ds, gd in g.groupby("dataset")},
            }
            for mod, g in df_new[(df_new["cohort"] == coh) & (df_new["section"].isin(["online_all249", "static_pca_all249"])) & (df_new["n_events"] > 0)].groupby("model")
        }
        for coh in ("Main-118", "Tuning-Excluded-131")
    }
    valid_rows = df_new[df_new["n_events"] > 0]
    core_cols = ["exact_pauc_05", "grid12_pauc_05", "exact_pauc_01", "grid12_pauc_01", "circ_null_05", "circ_null_01", "test_fpr", "hold_fpr"]
    return {
        "metadata": {"n_perm": N_PERM, "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "seeds_static_smap51": list(SEEDS_3), "seed_online_all249": 42,
                     "total_csv_rows": int(len(df_new)), "n_valid_event_rows": int(len(valid_rows)),
                     "n_nans_on_valid_event_rows": int(valid_rows[core_cols].isna().sum().sum()),
                     "zero_event_streams_excluded_from_pauc": sorted(df_new[df_new["n_events"] == 0]["stream"].unique().tolist()),
                     "csv_path": str(OUT_CSV.relative_to(ROOT)).replace("\\", "/"), "json_path": str(OUT_JSON.relative_to(ROOT)).replace("\\", "/")},
        "numba_circ_shift_verification": numba_chk, "causality_probe": caus, "score_dumps_and_r9_audit": sd_audit,
        "table6_smap_msl_unified": t6_out, "table2_unified_grid12_and_exact": t2_unified,
        "reviewer_5_3_existing_btsp_r3_audit": r53_exist, "reviewer_5_3_full249_model_specific_nulls": r53_full,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for fl in ("--self-test", "--skip-pca", "--skip-online", "--skip-smap-static", "--summarize-only"):
        ap.add_argument(fl, action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    numba_chk, caus = verify_numba_circ_shift_kernel(), run_causality_probe()
    print(f"[SELF-TEST PASS] numba_max_err={numba_chk['max_abs_err']:.3e} | causality_max_prefix={caus['max_prefix_diff']:.3e} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if args.self_test: return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd_audit = audit_score_dumps_and_r9()
    print(f"[AUDIT DONE] score_dumps={sd_audit['total_npz_files']} npz ({sd_audit['trailing_npz_files']} trailing) ({time.perf_counter()-t0:.1f}s)", flush=True)
    df_new = pd.read_csv(OUT_CSV) if args.summarize_only else _run_all_experiments(device, not args.skip_pca, not args.skip_smap_static, not args.skip_online, args.limit)
    summary = build_summary_json(df_new, sd_audit, caus, numba_chk)
    summary["metadata"]["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(summary, OUT_JSON)
    print(f"[ALL DONE] saved {OUT_CSV} ({len(df_new)} rows) & {OUT_JSON} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
