#!/usr/bin/env python3
"""Validate TwoPopNeuralBTSPModel Propositions 1-3 and evaluate synaptic-displacement readouts."""

from __future__ import annotations

import argparse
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

from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from src.models import TwoPopNeuralBTSPModel

ARMS = ("Somatic_d_eff", "SynapticDisp_W", "PlasticCorr_Norm", "Fusion_Som_W", "Fusion_Som_Dy")
CONTRAST_PAIRS = (
    ("SynapticDisp_W", "Somatic_d_eff"),
    ("PlasticCorr_Norm", "Somatic_d_eff"),
    ("Fusion_Som_W", "Somatic_d_eff"),
    ("Fusion_Som_Dy", "Somatic_d_eff"),
)


@njit(cache=True)
def _btsp_rollout_disp_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray, lam_d: np.ndarray,
    lam_p: float, lam_e: np.ndarray, eta: float, theta: float, rho: float, w_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Causal BTSP rollout returning somatic d_eff, V_d, d_pl, W/b displacement, and Delta y_pl."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
    vd, q, b_btsp = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
    d_eff_out = np.empty((n_steps, k_ch))
    vd_out = np.empty((n_steps, k_ch))
    d_pl_out = np.empty((n_steps, k_ch))
    dy_pl_out = np.empty((n_steps, k_ch))
    w_disp_out = np.empty(n_steps)
    max_w, plat_sum, plat_cnt = 0.0, 0.0, 0
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        d_st_row, d_pl_row = np.empty(k_ch), np.empty(k_ch)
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
        vd_sq = 0.0
        for k in range(k_ch):
            deff = (1.0 - mix_g) * d_st_row[k] + mix_g * d_pl_row[k]
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k], vd_sq = v, vd_sq + v * v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k] = deff, v, d_pl_row[k]
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if eta > 0.0 and t > 4:
            z_plat = 4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta)
            g_plat = 1.0 if z_plat > 40.0 else (0.0 if z_plat < -40.0 else 1.0 / (1.0 + np.exp(-z_plat)))
            plat_sum += g_plat
            plat_cnt += 1
            for k in range(k_ch):
                qk = lam_p * q[k] + one_m_p * (g_plat * d_pl_row[k])
                q[k] = qk
                esq = 1.0
                for d in range(d_ca3):
                    esq += e[k, d] * e[k, d]
                inv_esq = eta / esq
                for d in range(d_ca3):
                    drv = qk * e[k, d] * inv_esq
                    ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
                    am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
                    wdec = one_m_rho * w_pl[k, d]
                    wn = wdec + (w_max - wdec) * ap - (w_max + wdec) * am
                    w_pl[k, d] = wn
                    if abs(wn) > max_w:
                        max_w = abs(wn)
                drvb = qk * inv_esq
                apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
                amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
                bdec = one_m_rho * b_btsp[k]
                bn = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb
                b_btsp[k] = bn
                if abs(bn) > max_w:
                    max_w = abs(bn)
        w_sq, b_sq = 0.0, 0.0
        for k in range(k_ch):
            b_sq += b_btsp[k] * b_btsp[k]
            for d in range(d_ca3):
                w_sq += w_pl[k, d] * w_pl[k, d]
        w_disp_out[t] = np.sqrt(w_sq) + np.sqrt(b_sq)
    return d_eff_out, vd_out, d_pl_out, w_disp_out, dy_pl_out, max_w, (plat_sum / float(plat_cnt) if plat_cnt else 0.0)


def _mu_dot_crit(eta: float, theta: float, rho: float, lam_d: float, lam_p: float, w_max: float, horizon: int, g_eff: float) -> float:
    kap = w_max * eta * g_eff
    a_s = rho / (rho + kap) if (rho + kap) > 0.0 else 1.0
    denom = a_s * (horizon - 1.0 - lam_d / (1.0 - lam_d)) + (kap / max((rho + kap) ** 2, 1e-12)) * (1.0 + rho * lam_p / (1.0 - lam_p))
    return float(theta / max(denom, 1e-9))


def run_theory_validation() -> dict[str, Any]:
    """Validate Propositions 1-3 across shocks, Jacobians, and a 2D (mu_dot x eta) sweep."""
    torch.manual_seed(42)
    k_ch, d_ca3, horizon, w_max = 4, 8, 160, 2.5
    lam_d, lam_p, theta, rho, lam_e = np.full(k_ch, 0.90), 0.92, 0.40, 0.002, np.full(d_ca3, 0.80)

    m_multi = TwoPopNeuralBTSPModel(input_dim=k_ch, d_node=8, d_ca3=d_ca3, w_max=w_max).double()
    x_m = torch.randn(1, 10, k_ch, dtype=torch.float64, requires_grad=True)
    _, _, phi_m = m_multi.encode_ca3(x_m)
    max_self_jac = max(float(torch.autograd.grad(phi_m[0, 5, k].sum(), x_m, retain_graph=True)[0][0, :, k].abs().max().item()) for k in range(k_ch))
    m_uni = TwoPopNeuralBTSPModel(input_dim=1, d_node=8, d_ca3=d_ca3, w_max=w_max).double()
    x_u = torch.randn(1, 10, 1, dtype=torch.float64, requires_grad=True)
    _, _, phi_u = m_uni.encode_ca3(x_u)
    max_uni_fut = float(torch.autograd.grad(phi_u[0, 5, 0].sum(), x_u)[0][0, 5:, 0].abs().max().item())

    etas = [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.25]
    mu_dots = np.geomspace(1.0e-4, 5.0e-2, 16)
    phi_c = np.zeros((horizon, k_ch, d_ca3))
    phi_c[:, :, 0] = 0.5
    y_b_c, t_ax = np.zeros((horizon, k_ch)), np.arange(horizon, dtype=np.float64)[:, None]
    g_mid = 0.5 * (1.0 / (1.0 + np.exp(4.0 * theta)) + 0.5)
    lam_d0 = float(lam_d[0])
    one_m_lt = 1.0 - (lam_d0 ** horizon)
    c_k = w_max * (1.0 + float(np.sum(np.abs(phi_c[0, 0]))))
    mu_cap = float((theta + c_k * one_m_lt) / (horizon - (lam_d0 * one_m_lt) / (1.0 - lam_d0)))

    sweep_rows, boundary_rows = [], []
    max_cons_err, max_shock_w = 0.0, 0.0
    for eta in etas:
        mu_crit_lin = _mu_dot_crit(eta, theta, rho, lam_d[0], lam_p, w_max, horizon, g_mid)
        mu_crit_comb = min(mu_crit_lin, mu_cap)
        lo, hi = 1e-5, 0.2
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            _, vd, _, _, _, _, _ = _btsp_rollout_disp_numba(np.repeat(mid * t_ax, k_ch, axis=1), y_b_c, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max)
            if float(np.max(np.sqrt(np.mean(vd * vd, axis=1) + 1e-6))) >= theta:
                hi = mid
            else:
                lo = mid
        emp_crit = 0.5 * (lo + hi)
        boundary_rows.append({"eta": eta, "theo_crit": mu_crit_comb, "theo_lin": mu_crit_lin, "emp_crit": emp_crit})
        for mu_dot in mu_dots:
            y_e = np.repeat(float(mu_dot) * t_ax, k_ch, axis=1)
            de, vd, dp, w_disp, dy_pl, mw, mg = _btsp_rollout_disp_numba(y_e, y_b_c, phi_c, lam_d, lam_p, lam_e, eta, theta, rho, w_max)
            cons_err = float(np.max(np.abs((y_e - y_b_c) - (dp + dy_pl))))
            max_cons_err, max_shock_w = max(max_cons_err, cons_err), max(max_shock_w, mw)
            vd_rms = np.sqrt(np.mean(vd * vd, axis=1) + 1e-6)
            sweep_rows.append({
                "eta": float(eta), "mu_dot": float(mu_dot), "theo_crit": mu_crit_comb, "emp_crit": emp_crit,
                "ratio_to_crit": float(mu_dot / mu_crit_comb), "emp_max_deff": float(np.max(np.abs(de))),
                "emp_end_deff": float(np.mean(np.abs(de[-1]))), "emp_max_vd_rms": float(np.max(vd_rms)),
                "emp_end_w_disp": float(w_disp[-1]), "emp_end_dy_norm": float(np.linalg.norm(dy_pl[-1])),
                "emp_max_w": float(mw), "emp_mean_g_plat": float(mg), "conservation_err": cons_err,
                "emp_escaped": int(np.max(vd_rms) >= theta), "theo_escaped": int(mu_dot >= mu_crit_comb),
            })

    sw_df, bd_df = pd.DataFrame(sweep_rows), pd.DataFrame(boundary_rows)
    atomic_write_csv(sw_df, ROOT / "reports" / "nbtsp_theory_probe_ramp_sweep.csv")
    return {
        "prop1_max_abs_w": max_shock_w, "prop1_w_max": w_max,
        "prop2_multi_max_self_jac": max_self_jac, "prop2_uni_max_future_jac": max_uni_fut,
        "prop3_max_conservation_err": max_cons_err,
        "boundary_r": float(np.corrcoef(bd_df["theo_crit"], bd_df["emp_crit"])[0, 1]),
        "sweep_regime_agreement": float(np.mean(sw_df["emp_escaped"] == sw_df["theo_escaped"])),
        "boundary_curve": boundary_rows,
    }


def _make_wins(arr: np.ndarray, stride: int = 1) -> np.ndarray:
    idx = np.arange(0, len(arr) - W + 1, stride)
    return np.stack([arr[i : i + W] for i in idx], axis=0).astype(np.float32)


def _extract_readouts(model: TwoPopNeuralBTSPModel, blks: dict[str, np.ndarray], len_va: int, len_test: int) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, float]]:
    lam_d, lam_p, lam_e, eta, theta, rho = model._btsp_params_numpy()
    wh = model._whiten_pl
    assert wh is not None
    raw: dict[str, dict[str, np.ndarray]] = {"som": {}, "w_disp": {}, "dy_norm": {}}
    te_info = {"max_abs_w": 0.0, "mean_plat_gate": 0.0}
    for blk, bw in blks.items():
        if len(bw) == 0:
            for k in raw:
                raw[k][blk] = np.zeros(0, dtype=np.float32)
            continue
        ye, yb, ph = model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
        de, _, _, w_disp, dy_pl, mw, mg = _btsp_rollout_disp_numba(
            np.ascontiguousarray(ye, dtype=np.float64), np.ascontiguousarray(yb, dtype=np.float64),
            np.ascontiguousarray(ph, dtype=np.float64), lam_d, lam_p, lam_e, eta, theta, rho, model.w_max,
        )
        raw["som"][blk] = np.linalg.norm((de - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
        raw["w_disp"][blk] = w_disp.astype(np.float32)
        raw["dy_norm"][blk] = np.linalg.norm(dy_pl, axis=1).astype(np.float32)
        if blk == "te":
            te_info = {"max_abs_w": float(mw), "mean_plat_gate": float(mg)}
    return {k: _to_trailing_points(v["cal"], v["hold"], v["te"], len_va, len_test) for k, v in raw.items()}, te_info


def _eval_arm_series(
    suite: str, arm: str, cal_u: np.ndarray, hold_u: np.ndarray, te_u: np.ndarray,
    meta: dict[str, Any], y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, diag: dict[str, float],
) -> dict[str, Any]:
    th = float(_rate_threshold(cal_u, 0.005))
    pred = (te_u > th).astype(np.int8)
    pauc = exact_pauc_er(te_u, y_tl, segs, max_fprs=(0.05, 0.01))
    es = early_and_stratified_er(te_u, y_tl, segs, th_op=th)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    er, dl = _fast_event_stats(segs, pred)
    return {
        "suite": suite, **meta, "arm": arm, "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]), "event_recall": float(er), "f1": f1,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_u > th)) if len(hold_u) else float("nan"),
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"), **es, **diag,
    }


def _arm_tuples(pts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], diag: dict[str, float]) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]]:
    norms = {k: tuple(arr / max(float(_rate_threshold(cp, 0.005)), 1e-6) for arr in (cp, hp, tp)) for k, (cp, hp, tp) in pts.items()}
    cs, hs, ts = norms["som"]
    cw, hw, tw = norms["w_disp"]
    cd, hd, td = norms["dy_norm"]
    return [
        ("Somatic_d_eff", cs, hs, ts, diag), ("SynapticDisp_W", cw, hw, tw, diag), ("PlasticCorr_Norm", cd, hd, td, diag),
        ("Fusion_Som_W", np.maximum(cs, cw), np.maximum(hs, hw), np.maximum(ts, tw), diag),
        ("Fusion_Som_Dy", np.maximum(cs, cd), np.maximum(hs, hd), np.maximum(ts, td), diag),
    ]


def run_synthetic_probes(device: torch.device) -> list[dict[str, Any]]:
    """Evaluate displacement readouts on slow-ramp, regime-switch, and active-plasticity ramp probes."""
    rows: list[dict[str, Any]] = []
    rng, t_ax = np.random.default_rng(1), np.arange(10000, dtype=np.float64)
    u1 = 1.5 * np.sin(2 * np.pi * t_ax / 480.0) + 0.5 * np.sin(2 * np.pi * t_ax / 173.0)
    u2 = 1.2 * np.cos(2 * np.pi * t_ax / 370.0)
    x_nl = np.stack([u1, u2, u1**2 - 1.0, np.sin(u1 + u2), u1 * u2, 0.7 * u1 - 0.5 * u2, np.tanh(u1 - u2), 0.5 * (u1**2 + u2**2) - 1.2], axis=1) + 0.04 * rng.normal(size=(10000, 8))
    x_te1, ramp = x_nl[6500:].copy(), np.linspace(0.0, 0.9, 1200)
    x_te1[1200:2400, 2] += ramp
    x_te1[1200:2400, 4] -= 0.7 * ramp
    y1 = np.zeros(len(x_te1), dtype=np.int8)
    y1[1200:2400] = 1

    rng2 = np.random.default_rng(2)
    c = rng2.normal(0.0, 2.0, size=(6, 8))
    xs = np.zeros((10800, 8), dtype=np.float64)
    for st in range(0, 4400, 400):
        xs[st : st + 400] = c[(st // 400) % 3] + 0.12 * rng2.normal(size=(400, 8))
    xs[4400:5200], xs[5200:6000] = c[3] + 0.12 * rng2.normal(size=(800, 8)), c[0] + 0.12 * rng2.normal(size=(800, 8))
    xs[6000:7200], xs[7200:7800] = c[1] + 0.12 * rng2.normal(size=(1200, 8)), c[0] + 0.12 * rng2.normal(size=(600, 8))
    xs[7800:9800], xs[9800:] = c[4] + 0.12 * rng2.normal(size=(2000, 8)), c[1] + 0.12 * rng2.normal(size=(1000, 8))
    xs_ramp = xs[7000:].copy()
    xs_ramp[1200:2400, 0] += np.linspace(0.0, 1.8, 1200)
    xs_ramp[1200:2400, 3] -= np.linspace(0.0, 1.5, 1200)
    y3 = np.zeros(len(xs_ramp), dtype=np.int8)
    y3[1200:2400] = 1
    xs[8900:9060, 0] += 3.0
    xs[8900:9060, 3] -= 2.5
    y2 = np.zeros(len(xs) - 7000, dtype=np.int8)
    y2[1900:2060] = 1

    probes = [
        ("slow_ramp", x_nl[:4200], x_nl[3800:5400], x_nl[5000:6500], x_nl[5000:6500], x_te1, y1),
        ("regime_switch", xs[:4400], xs[4100:5500], xs[5200:6600], xs[5800:7000], xs[7000:], y2),
        ("regime_slow_ramp", xs[:4400], xs[4100:5500], xs[5200:6600], xs[5800:7000], xs_ramp, y3),
    ]
    for pname, xtr, xsel, xq, xva, xte, y_raw in probes:
        m = TwoPopNeuralBTSPModel(input_dim=8, d_node=12, d_ca3=16).to(device)
        tel = m.fit_two_phase(_make_wins(xtr, 16), _make_wins(xsel, 1), _make_wins(xq, 1), device, p1_epochs=20, p2_epochs=30, seed=42)
        va_w, te_w = _make_wins(xva, 1), _make_wins(xte, 1)
        half = len(va_w) // 2
        pts, te_inf = _extract_readouts(m, {"cal": va_w[:half], "hold": va_w[half:], "te": te_w}, len(xva), len(xte))
        y_tl = y_raw[W - 1 :]
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        diag = {"learned_eta": tel["learned_eta"], "learned_theta": tel["learned_theta"], "w_skill_r2": tel["w_skill_r2"], **te_inf}
        for arm, cu, hu, tu, dg in _arm_tuples(pts, diag):
            rows.append(_eval_arm_series("synth", arm, cu, hu, tu, {"stream": f"synth:{pname}", "dataset": "synth", "k_channels": 8, "seed": 42}, y_tl, segs, pos, nom, dg))
    atomic_write_csv(pd.DataFrame(rows), ROOT / "reports" / "nbtsp_theory_probe_synth_readout.csv")
    return rows


def run_suite(suite: str, seeds: list[int], device: torch.device, limit: int = 0) -> pd.DataFrame:
    """Evaluate frozen TwoPopNeuralBTSPModel displacement readouts on a benchmark suite."""
    out_csv = ROOT / "reports" / f"nbtsp_theory_probe_{suite}_real.csv"
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    streams = _resolve_unified_streams(suite, None)
    if limit > 0:
        streams = streams[:limit]
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done for sd in seeds for a in ARMS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        post_w, va_w, te_w = sp["post_w"], sp["va_w"], sp["te_w"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        for sd in seeds:
            if not any((s_key, sd, a) not in done for a in ARMS):
                continue
            m = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            tel = m.fit_two_phase(sp["tr_w"], sel_w, q_w, device, seed=sd)
            pts, te_inf = _extract_readouts(m, eval_blks, sp["len_va"], sp["len_test"])
            del m
            diag = {"learned_eta": tel["learned_eta"], "learned_theta": tel["learned_theta"], "w_skill_r2": tel["w_skill_r2"], **te_inf}
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            for arm, cu, hu, tu, dg in _arm_tuples(pts, diag):
                if (s_key, sd, arm) not in done:
                    rows.append(_eval_arm_series(suite, arm, cu, hu, tu, meta, y_tl, segs, pos, nom, dg))
                    done.add((s_key, sd, arm))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[{suite} {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def _summarize_suite(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"overall": [], "per_dataset": [], "contrasts": []}
    metrics = ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay", "early64_er_op", "early128_er_op", "dur_short_er_op", "dur_med_er_op", "dur_long_er_op"]
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in metrics}}
    contrasts = []
    for ca, ba in CONTRAST_PAIRS:
        cand, base = s_avg[s_avg["arm"] == ca].set_index("stream"), s_avg[s_avg["arm"] == ba].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        for col in ("exact_pauc_05", "exact_pauc_01", "event_recall", "test_fpr", "early64_er_op", "dur_long_er_op"):
            a, b, ds_v = cand.loc[common, col].to_numpy(float), base.loc[common, col].to_numpy(float), cand.loc[common, "dataset"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            a, b, ds_v = a[ok], b[ok], ds_v[ok]
            if len(a) < 2:
                continue
            diff = a - b
            pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            p_c, lo, hi = _clustered_inference(pd.Series(diff).groupby(ds_v).mean().to_numpy(float))
            contrasts.append({"comparison": f"{ca} vs {ba}", "metric": col, "n_streams": int(len(a)), "cand_mean": float(np.mean(a)), "base_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)), "p_wilcoxon": pval, "p_clustered": p_c, "ci95_lo": lo, "ci95_hi": hi})
    return {"overall": s_avg.groupby("arm", as_index=False).agg(**agg).to_dict("records"), "per_dataset": s_avg.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records"), "contrasts": contrasts}


def main() -> None:
    ap = argparse.ArgumentParser(description="Theory validation and synaptic-displacement readout probe.")
    ap.add_argument("--suites", nargs="+", default=["dev19", "ghl14", "act11"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-theory", action="store_true")
    ap.add_argument("--skip-synth", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary: dict[str, Any] = {}
    if not args.skip_theory:
        summary["theory"] = run_theory_validation()
        print(f"Theory validation: boundary_r={summary['theory']['boundary_r']:.4f}, agree={summary['theory']['sweep_regime_agreement']:.3f}", flush=True)
    if not args.skip_synth:
        synth_rows = run_synthetic_probes(device)
        summary["synthetic_probes"] = synth_rows
        print(f"Synthetic probes: {len(synth_rows)} rows written", flush=True)
    summary["suites"] = {s: _summarize_suite(run_suite(s, args.seeds, device, limit=args.limit)) for s in args.suites}
    atomic_write_json(summary, ROOT / "reports" / "nbtsp_theory_probe_summary.json")
    print("Saved reports/nbtsp_theory_probe_summary.json", flush=True)


if __name__ == "__main__":
    main()
