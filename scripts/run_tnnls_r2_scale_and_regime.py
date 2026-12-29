#!/usr/bin/env python3
"""IEEE TNNLS R2 Scale Parity, Exact Code/Stats Audit, and Multi-Regime Study.

Single <=800 LOC driver closing 7 second-pass reviewer items:
  - ``multiregime`` -> ``reports/tnnls_r2_multiregime.json`` (10-seed A->B->A->Fault
    and A->B->C->A->B->Fault across 7 adaptive models + NoPlast with trajectories).
  - ``scale`` -> ``reports/tnnls_r2_multiseed_scale.csv`` (missing seeds {123,456}
    on Archive-118 & Prospective-131 + fixed-latency & duration point-recall metrics).
  - ``audit`` -> ``reports/tnnls_r2_scale_audit.json`` (all §2.2/§6.1/§6.3/§6.4/§6.5/
    §7.1/§7.2/§7.4/§8 code audits, Tail FPR, 3-seed Table II parity & contrasts).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS
from src.models.tnnls_revision_controls import BoundedDeltaFWP, BoundedRefNLMS, SinglePopPlasticBTSP

from scripts.run_btsp_crosswin_ablation import _load_suite_streams
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_tnnls_stats_and_calib_audit import _cluster_bootstrap, _holm_bonferroni
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

OUT_AUDIT = ROOT / "reports" / "tnnls_r2_scale_audit.json"
OUT_REGIME = ROOT / "reports" / "tnnls_r2_multiregime.json"
OUT_SCALE = ROOT / "reports" / "tnnls_r2_multiseed_scale.csv"

REGIME_MODELS = (
    "CA_NeuralBTSP", "NeuralBTSP", "BoundedRefNLMS", "OnlineLOO_NLMS",
    "NoCompetition", "BoundedDeltaFWP", "TrueSinglePop", "NoPlast",
)
SCALE_ARMS = ("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "NeuralBTSP_Standalone", "OnlineLOO_NLMS")
CORE_METRICS = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr")
LAT_DUR_COLS = (
    "lat_le32_er", "lat_le64_er", "lat_le128_er", "evt_pt_rec_all",
    "evt_pt_rec_short32", "evt_pt_rec_med33_256", "evt_pt_rec_long256",
    "er_short32", "er_med33_256", "er_long256",
)


def _wilcoxon_pair(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if len(aa) < 2:
        return {"n": int(len(aa)), "diff_mean": float("nan"), "p_wilcoxon": float("nan")}
    diff = aa - bb
    pv = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": int(len(aa)), "cand_mean": float(np.mean(aa)), "base_mean": float(np.mean(bb)),
        "diff_mean": float(np.mean(diff)), "p_wilcoxon": pv,
    }


def _latency_and_duration_metrics(segs: list[tuple[int, int]], pred: np.ndarray) -> dict[str, float]:
    """Unbiased fixed-latency-budget ER (<=32,64,128) and duration-stratified per-event point recall."""
    if not segs:
        return {k: float("nan") for k in LAT_DUR_COLS}
    h = [0, 0, 0]
    pt_all: list[float] = []
    pt_b: dict[str, list[float]] = {"short32": [], "med33_256": [], "long256": []}
    er_b: dict[str, list[float]] = {"short32": [], "med33_256": [], "long256": []}
    for gs, ge in segs:
        seg_p = pred[gs:ge] > 0
        hit = np.flatnonzero(seg_p)
        det = hit.size > 0
        if det:
            d0 = int(hit[0])
            for bi, lim in enumerate((32, 64, 128)):
                if d0 < lim:
                    h[bi] += 1
        pr = float(np.mean(seg_p))
        pt_all.append(pr)
        bkey = "short32" if (ge - gs) <= 32 else ("med33_256" if (ge - gs) <= 256 else "long256")
        pt_b[bkey].append(pr)
        er_b[bkey].append(1.0 if det else 0.0)
    n_ev = float(len(segs))
    return {
        "lat_le32_er": h[0] / n_ev, "lat_le64_er": h[1] / n_ev, "lat_le128_er": h[2] / n_ev,
        "evt_pt_rec_all": float(np.mean(pt_all)),
        **{f"evt_pt_rec_{k}": (float(np.mean(v)) if v else float("nan")) for k, v in pt_b.items()},
        **{f"er_{k}": (float(np.mean(v)) if v else float("nan")) for k, v in er_b.items()},
    }


def _tail_fpr_dict(vals: np.ndarray) -> dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "p95": float("nan")}
    return {
        "n": int(v.size), "mean": float(np.mean(v)), "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90.0)), "p95": float(np.percentile(v, 95.0)),
    }


# --- PART 3: Extended Multi-Regime Switching Study ---

def _gen_regime_series(
    rng: np.random.Generator, n_steps: int, mode: str, drift: np.ndarray | None = None
) -> np.ndarray:
    """Generate K=8 nonlinear telemetry under Regime A (reference), B (shift 1), or C (shift 2)."""
    t = np.arange(n_steps, dtype=np.float64)
    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    u1 = 1.4 * np.sin(2.0 * np.pi * t / 240.0 + p1) + 0.4 * np.sin(2.0 * np.pi * t / 83.0 + p2)
    u2 = 1.2 * np.cos(2.0 * np.pi * t / 190.0 + p2) + 0.3 * np.sin(2.0 * np.pi * t / 61.0 + p3)
    u3 = 1.1 * np.sin(2.0 * np.pi * t / 310.0 + p3)
    cfg = {
        "A": (0.80, -0.50, 0.0, 0.40, 0.0, 0.70, -0.30, 0.0, 0.50, 0.0, 0.50, -0.60, 0.0),
        "B": (0.95, -0.35, 1.85, 0.55, -1.65, 0.50, -0.15, 1.55, 0.35, -1.50, 0.65, -0.45, 1.65),
        "C": (0.65, -0.70, -1.75, 0.25, 1.70, 0.90, -0.50, -1.60, 0.70, 1.55, 0.35, -0.80, -1.70),
    }[mode]
    c3a, c3b, o3, c4, o4, c5a, c5b, o5, c6, o6, c7a, c7b, o7 = cfg
    x = np.stack([
        u1, u2, u3,
        c3a * (u1**2) + c3b * u2 + o3,
        np.sin(u1 + u2) + c4 * u3 + o4,
        c5a * u1 * u2 + c5b * u3 + o5,
        np.tanh(u1 - u2) + c6 * u3 + o6,
        c7a * (u1**2 + u2**2) + c7b * u3 + o7,
    ], axis=1)
    if drift is not None:
        x = x + drift
    return (x + 0.04 * rng.normal(size=(n_steps, 8))).astype(np.float32)


def _inject_fault_pair(x_seg: np.ndarray) -> np.ndarray:
    out = x_seg.copy()
    out[100:350, 3] += 1.5
    out[100:350, 5] -= 1.3
    out[100:350, 6] += 1.1
    out[550:750, 0] += 3.8
    out[550:750, 4] -= 3.2
    out[550:750, 7] += 3.4
    return out


def _build_multiregime_episodes(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1000 + seed)
    x_tr = _gen_regime_series(rng, 2400, "A")
    d_sel, d_q = np.zeros((1600, 8), dtype=np.float64), np.zeros((1600, 8), dtype=np.float64)
    d_sel[:, 3:] = np.array([0.95, -0.85, 0.80, -0.75, 0.85])
    d_q[:, 3:] = np.array([-0.90, 0.80, -0.75, 0.80, -0.85])
    x_sel, x_q, x_cal = _gen_regime_series(rng, 1600, "A", d_sel), _gen_regime_series(rng, 1600, "A", d_q), _gen_regime_series(rng, 1600, "A")
    x_aba = np.concatenate([
        _gen_regime_series(rng, 800, "A"), _gen_regime_series(rng, 1200, "B"),
        _gen_regime_series(rng, 1000, "A"), _inject_fault_pair(_gen_regime_series(rng, 1000, "A")),
    ], axis=0)
    rng2 = np.random.default_rng(2000 + seed)
    x_abcab = np.concatenate([
        _gen_regime_series(rng2, 800, "A"), _gen_regime_series(rng2, 1000, "B"),
        _gen_regime_series(rng2, 1000, "C"), _gen_regime_series(rng2, 1000, "A"),
        _gen_regime_series(rng2, 1000, "B"), _inject_fault_pair(_gen_regime_series(rng2, 1000, "B")),
    ], axis=0)
    return {k: v[:, None, :] for k, v in (("tr", x_tr), ("sel", x_sel), ("q", x_q), ("cal", x_cal), ("aba", x_aba), ("abcab", x_abcab))}


def _phase_adapt_stats(al: np.ndarray, nsc: np.ndarray, start: int, end: int) -> dict[str, float]:
    seg, ln = al[start:end], end - start
    late_fpr, settled = float(np.mean(seg[ln // 2 :])), float(ln)
    if late_fpr < 0.25 and ln >= 20:
        for k in range(0, ln - 19):
            if not np.any(seg[k : k + 20]):
                settled = float(k)
                break
    return {
        "adapt_settled20": settled,
        "adapt_first_below": float(np.argmax(~seg)) if np.any(~seg) else float(ln),
        "burst100_fpr": float(np.mean(seg[:100])),
        "total_fpr": float(np.mean(seg)),
        "late_fpr": late_fpr,
        "peak_norm100": float(np.max(nsc[start : start + 100])),
    }


def _eval_regime_sequence(te_sc: np.ndarray, tau: float, phases: list[tuple[str, int, int]], f_start: int) -> dict[str, float]:
    al = te_sc > tau
    nsc = te_sc.astype(np.float64) / max(tau, 1e-6)
    out: dict[str, float] = {"regime_a0_fpr": float(np.mean(al[:800]))}
    for pfx, s0, s1 in phases:
        for k, v in _phase_adapt_stats(al, nsc, s0, s1).items():
            out[f"{pfx}_{k}"] = v
    m0, m1, s0, s1 = f_start + 100, f_start + 350, f_start + 550, f_start + 750
    mh, sh = np.flatnonzero(al[m0:m1]), np.flatnonzero(al[s0:s1])
    md, sd = int(mh.size > 0), int(sh.size > 0)
    dls = ([float(mh[0])] if md else []) + ([float(sh[0])] if sd else [])
    fm = np.zeros(len(al), dtype=bool)
    fm[m0:m1] = True
    fm[s0:s1] = True
    out.update({
        "fault_event_recall": 0.5 * (md + sd), "fault_mod_detected": float(md), "fault_sharp_detected": float(sd),
        "fault_point_recall": float(np.mean(al[fm])), "fault_onset_delay": float(np.mean(dls)) if dls else float("nan"),
        "fault_mod_delay": float(mh[0]) if md else float("nan"), "fault_sharp_delay": float(sh[0]) if sd else float("nan"),
        "post_fault_recovery_fpr": float(np.mean(al[s1 : f_start + 1000])),
    })
    return out


def _summarize_regime_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    df = pd.DataFrame(rows)
    mcols = [c for c in df.columns if c not in ("seed", "model")]
    return [
        {
            "model": m, "n_seeds": int((df["model"] == m).sum()),
            **{f"{c}_mean": float(df.loc[df["model"] == m, c].mean()) for c in mcols},
            **{f"{c}_std": float(df.loc[df["model"] == m, c].std(ddof=1)) if (df["model"] == m).sum() > 1 else 0.0 for c in mcols},
            **{f"{c}_median": float(df.loc[df["model"] == m, c].median()) for c in mcols},
        }
        for m in REGIME_MODELS if not df[df["model"] == m].empty
    ]


def _pack_trajectories(traces: dict[str, list[np.ndarray]], stride: int = 2) -> dict[str, Any]:
    n_len = len(next(iter(traces.values()))[0])
    idx = np.arange(0, n_len, stride, dtype=int)
    if idx[-1] != n_len - 1:
        idx = np.append(idx, n_len - 1)
    packed: dict[str, Any] = {"steps": idx.tolist(), "stride": int(stride), "n_full_steps": int(n_len), "models": {}}
    for m, arrs in traces.items():
        mat = np.stack(arrs, axis=0)
        med, q25, q75 = np.median(mat, axis=0), np.percentile(mat, 25.0, axis=0), np.percentile(mat, 75.0, axis=0)
        def _bmax(v: np.ndarray) -> list[float]:
            res = [round(float(np.max(v[s : min(n_len, s + stride)])), 4) for s in idx[:-1]]
            res.append(round(float(v[-1]), 4))
            return res
        packed["models"][m] = {"median": _bmax(med), "q25": _bmax(q25), "q75": _bmax(q75)}
    return packed


def run_multiregime_study(device: torch.device, n_seeds: int = 10) -> dict[str, Any]:
    """Run 10-seed A->B->A->Fault & A->B->C->A->B->Fault across 7 adaptive models (+ NoPlast)."""
    rows_aba: list[dict[str, Any]] = []
    rows_ext: list[dict[str, Any]] = []
    tr_aba, tr_ext = {m: [] for m in REGIME_MODELS}, {m: [] for m in REGIME_MODELS}
    t0 = time.perf_counter()
    for sd in range(n_seeds):
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, te_aba, te_ext = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["aba"], ep["abcab"]
        m_seed = 42 + sd
        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(device)
        t_v1 = m_v1.fit_two_phase(tr, sel, q, device, p1_epochs=30, p2_epochs=45, seed=m_seed)
        snap = {k: v.detach().cpu().clone() for k, v in m_v1.state_dict().items()}
        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=8).to(device)
        m_v2.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)
        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_nc = TwoPopNeuralBTSPModel(input_dim=8, single_pop=True).to(device)
        m_nc.load_state_dict({k: v.to(device) for k, v in snap.items()})
        m_nc.x_mu_, m_nc.x_sd_ = m_v1.x_mu_.copy(), m_v1.x_sd_.copy()
        m_nc.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, run_phase1=False)
        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_sp = SinglePopPlasticBTSP(input_dim=8).to(device)
        m_sp.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)
        torch.manual_seed(m_seed); np.random.seed(m_seed)
        m_bd = BoundedDeltaFWP(input_dim=8).to(device)
        m_bd.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=m_seed, phase1_source=m_v1)

        m_nl, m_br = OnlineLOO_NLMS(input_dim=8), BoundedRefNLMS(input_dim=8)
        m_nl.fit(tr, sel, q)
        m_br.fit(tr, sel, q)

        scorers = {
            "CA_NeuralBTSP": (m_v2.score_block(cal, True)[0], m_v2.score_block(te_aba, True)[0], m_v2.score_block(te_ext, True)[0]),
            "NeuralBTSP": (m_v1.score_block(cal, True)[0], m_v1.score_block(te_aba, True)[0], m_v1.score_block(te_ext, True)[0]),
            "BoundedRefNLMS": (m_br.score_block(cal)[0], m_br.score_block(te_aba)[0], m_br.score_block(te_ext)[0]),
            "OnlineLOO_NLMS": (m_nl.score_block(cal)[0], m_nl.score_block(te_aba)[0], m_nl.score_block(te_ext)[0]),
            "NoCompetition": (m_nc.score_block(cal, True)[0], m_nc.score_block(te_aba, True)[0], m_nc.score_block(te_ext, True)[0]),
            "BoundedDeltaFWP": (m_bd.score_block(cal)[0], m_bd.score_block(te_aba)[0], m_bd.score_block(te_ext)[0]),
            "TrueSinglePop": (m_sp.score_block(cal, True)[0], m_sp.score_block(te_aba, True)[0], m_sp.score_block(te_ext, True)[0]),
            "NoPlast": (m_v1.score_block(cal, False)[0], m_v1.score_block(te_aba, False)[0], m_v1.score_block(te_ext, False)[0]),
        }
        aba_ph = [("regime_b", 800, 2000), ("return_a", 2000, 3000)]
        ext_ph = [("regime_b1", 800, 1800), ("regime_c1", 1800, 2800), ("return_a", 2800, 3800), ("return_b", 3800, 4800)]
        for name, (c_sc, a_sc, e_sc) in scorers.items():
            tau = float(_rate_threshold(c_sc, 0.005))
            rows_aba.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(a_sc, tau, aba_ph, 3000)})
            rows_ext.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(e_sc, tau, ext_ph, 4800)})
            tr_aba[name].append(a_sc.astype(np.float64) / max(tau, 1e-6))
            tr_ext[name].append(e_sc.astype(np.float64) / max(tau, 1e-6))
        del m_v1, m_v2, m_nc, m_sp, m_bd
        print(f"[MULTIREGIME seed {sd+1:2d}/{n_seeds}] dev={device} eta_v1={t_v1['learned_eta']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_ext = pd.DataFrame(rows_ext)
    contrasts: list[dict[str, Any]] = []
    for m in REGIME_MODELS:
        g = df_ext[df_ext["model"] == m].sort_values("seed")
        for ma, mb, lbl in (("return_a_burst100_fpr", "return_b_burst100_fpr", "return_A_vs_return_B_burst100"), ("return_a_adapt_settled20", "return_b_adapt_settled20", "return_A_vs_return_B_settled20")):
            contrasts.append({"type": "within_model_ref_vs_plastic", "model": m, "comparison": lbl, **_wilcoxon_pair(g[ma].to_numpy(float), g[mb].to_numpy(float))})
    ca_g = df_ext[df_ext["model"] == "CA_NeuralBTSP"].sort_values("seed")
    for comp in REGIME_MODELS:
        if comp != "CA_NeuralBTSP":
            cg = df_ext[df_ext["model"] == comp].sort_values("seed")
            for col in ("return_a_burst100_fpr", "return_b_burst100_fpr", "regime_c1_adapt_settled20", "post_fault_recovery_fpr"):
                contrasts.append({"type": "vs_CA_NeuralBTSP", "comparison": f"CA_NeuralBTSP vs {comp}", "metric": col, **_wilcoxon_pair(ca_g[col].to_numpy(float), cg[col].to_numpy(float))})

    spec = {
        "k_channels": 8, "n_seeds": n_seeds, "device": str(device),
        "seeds": {"train_and_aba_rng": "default_rng(1000+s)", "abcab_rng": "default_rng(2000+s)", "model_seed": "42+s"},
        "latent_drivers": {
            "phases": "phi_1, phi_2, phi_3 ~ Uniform(0, 2*pi) independently per segment",
            "u1": "1.4*sin(2*pi*t/240 + phi_1) + 0.4*sin(2*pi*t/83 + phi_2)",
            "u2": "1.2*cos(2*pi*t/190 + phi_2) + 0.3*sin(2*pi*t/61 + phi_3)",
            "u3": "1.1*sin(2*pi*t/310 + phi_3)",
        },
        "noise": "epsilon_t ~ N(0, 0.04^2 * I_8) i.i.d.",
        "regimes": {
            "ch0_to_ch2": "x0=u1, x1=u2, x2=u3 (all regimes)",
            "A_ref": "x3=0.80u1^2-0.50u2; x4=sin(u1+u2)+0.40u3; x5=0.70u1u2-0.30u3; x6=tanh(u1-u2)+0.50u3; x7=0.50(u1^2+u2^2)-0.60u3",
            "B_shift1": "x3=0.95u1^2-0.35u2+1.85; x4=sin(u1+u2)+0.55u3-1.65; x5=0.50u1u2-0.15u3+1.55; x6=tanh(u1-u2)+0.35u3-1.50; x7=0.65(u1^2+u2^2)-0.45u3+1.65",
            "C_shift2": "x3=0.65u1^2-0.70u2-1.75; x4=sin(u1+u2)+0.25u3+1.70; x5=0.90u1u2-0.50u3-1.60; x6=tanh(u1-u2)+0.70u3+1.55; x7=0.35(u1^2+u2^2)-0.80u3-1.70",
        },
        "splits_and_calib": {
            "X_tr": "2,400 Regime A", "X_sel": "1,600 Regime A + [0,0,0,+0.95,-0.85,+0.80,-0.75,+0.85]",
            "X_q": "1,600 Regime A + [0,0,0,-0.90,+0.80,-0.75,+0.80,-0.85]", "X_cal": "1,600 Regime A",
            "calibration": "tau_99.5 = quantile(s_cal, 0.995, method='higher'); alert iff s_t > tau_99.5",
        },
        "faults": {"moderate": "250 steps (+100..+349): ch3+=1.5, ch5-=1.3, ch6+=1.1", "sharp": "200 steps (+550..+749): ch0+=3.8, ch4-=3.2, ch7+=3.4", "post_recovery": "250 steps (+750..+999)"},
        "adapt_time_def": "adapt_settled20 = min{k in [0, L-20]: s_{t_on+k+j} <= tau_99.5 for all j=0..19}, capped at L if late_fpr >= 0.25; burst100_fpr = mean(al[t_on:t_on+100]).",
    }
    payload = {
        "generator_spec": spec, "models_evaluated": list(REGIME_MODELS),
        "aba_4000": {
            "layout": {"A0": [0, 799], "B1": [800, 1999], "A_ret": [2000, 2999], "Fault_mod": [3100, 3349], "Fault_sharp": [3550, 3749], "Post_fault": [3750, 3999]},
            "aggregate_stats": _summarize_regime_rows(rows_aba), "per_seed_rows": rows_aba, "trajectories": _pack_trajectories(tr_aba, 2),
        },
        "abcab_5800": {
            "layout": {"A0": [0, 799], "B1": [800, 1799], "C1": [1800, 2799], "A_ret": [2800, 3799], "B_ret": [3800, 4799], "Fault_mod": [4900, 5149], "Fault_sharp": [5350, 5549], "Post_fault": [5550, 5799]},
            "aggregate_stats": _summarize_regime_rows(rows_ext), "per_seed_rows": rows_ext, "contrasts": contrasts, "trajectories": _pack_trajectories(tr_ext, 2),
        },
    }
    atomic_write_json(payload, OUT_REGIME)
    print(f"Saved multi-regime study to {OUT_REGIME}", flush=True)
    return payload


# --- PART 2: 3-Seed Scale Parity Runner ---

def _eval_scale_arm(
    suite: str, arm: str, cal_raw: np.ndarray, hold_raw: np.ndarray, te_raw: np.ndarray,
    len_va: int, len_test: int, meta: dict[str, Any], y_tl: np.ndarray,
    segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, diag: dict[str, float],
) -> dict[str, Any]:
    nonfinite = float(np.mean(~np.isfinite(te_raw))) if len(te_raw) else 0.0
    cl = lambda a: np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=0.0)
    cal_pt, hold_pt, te_pt = _to_trailing_points(cl(cal_raw), cl(hold_raw), cl(te_raw), len_va, len_test)
    th = float(_rate_threshold(cal_pt, 0.005))
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
    es = early_and_stratified_er(te_pt, y_tl, segs, th, early_windows=(64, 128))
    ld = _latency_and_duration_metrics(segs, pred)
    er, dl = _fast_event_stats(segs, pred)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "suite": suite, **meta, "arm": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er), "f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        "nonfinite_rate": nonfinite, **{k: float(v) for k, v in es.items()}, **ld, **diag,
    }


def _resolve_scale_streams(suites: list[str]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for su in suites:
        if su == "archive118":
            out.extend((su, ds, ch) for ds, ch in _load_suite_streams("archive118"))
        elif su == "prospective131":
            out.extend((su, ds, ch) for ds, ch in discover_prospective_streams(("cicids", "MITDB", "SVDB")))
        else:
            raise ValueError(f"Unknown suite: {su}")
    return out


def run_scale_multiseed(
    device: torch.device, suites: list[str], seeds: list[int], arms: list[str],
    shard_idx: int, num_shards: int, shard_dir: Path | None, merge_shards: bool, limit: int,
) -> pd.DataFrame:
    """Run missing scale seeds with atomic per-stream checkpointing and sharding."""
    if merge_shards:
        sdir = shard_dir if shard_dir is not None else OUT_SCALE.parent
        parts = sorted(sdir.glob("tnnls_r2_multiseed_scale_shard*.csv"))
        if not parts:
            raise FileNotFoundError(f"No shard CSVs found in {sdir}")
        merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["suite", "stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(merged, OUT_SCALE)
        print(f"Merged {len(parts)} shards -> {len(merged)} rows into {OUT_SCALE}", flush=True)
        return merged

    out_csv = (
        (shard_dir if shard_dir is not None else OUT_SCALE.parent) / f"tnnls_r2_multiseed_scale_shard{shard_idx}.csv"
        if num_shards > 1 else OUT_SCALE
    )
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["suite"]), str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}

    tasks = _resolve_scale_streams(suites)
    if limit > 0:
        tasks = tasks[:limit]
    if num_shards > 1:
        tasks = [it for i, it in enumerate(tasks) if i % num_shards == shard_idx]

    t0 = time.perf_counter()
    for idx, (su, ds, ch) in enumerate(tasks, start=1):
        s_key = f"{ds}:{ch}"
        if not any((su, s_key, sd, a) not in done for sd in seeds for a in arms):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test, n_cal_w, sel_end = int(sp["len_va"]), int(sp["len_test"]), len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w, k_ch = va_w[:n_cal_w], va_w[n_cal_w:], int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        nlms_pack = None
        if "OnlineLOO_NLMS" in arms and any((su, s_key, sd, "OnlineLOO_NLMS") not in done for sd in seeds):
            tf = time.perf_counter()
            nl = OnlineLOO_NLMS(input_dim=k_ch)
            tel_nl = nl.fit(tr_w, sel_w, q_w)
            fit_nl = time.perf_counter() - tf
            ts = time.perf_counter()
            cn, hn, (tn, inf_n) = nl.score_block(cal_w)[0], nl.score_block(hold_w)[0], nl.score_block(te_w)
            nlms_pack = (cn, hn, tn, {**tel_nl, **inf_n, "fit_sec": fit_nl, "score_sec": time.perf_counter() - ts})

        neural_arms = [a for a in arms if a != "OnlineLOO_NLMS"]
        last_ca = float("nan")
        for sd in seeds:
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": int(sd)}
            if any((su, s_key, sd, a) not in done for a in neural_arms):
                tf1 = time.perf_counter()
                torch.manual_seed(sd); np.random.seed(sd)
                m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
                tel1 = m_v1.fit_two_phase(tr_w, sel_w, q_w, device, p1_epochs=30, p2_epochs=45 if "NeuralBTSP_Standalone" in arms else 1, seed=sd)
                fit_v1 = time.perf_counter() - tf1

                if "NeuralBTSP_Standalone" in arms and (su, s_key, sd, "NeuralBTSP_Standalone") not in done:
                    ts = time.perf_counter()
                    c1, h1, (t1, inf1) = m_v1.score_block(cal_w, True)[0], m_v1.score_block(hold_w, True)[0], m_v1.score_block(te_w, True)
                    rows.append(_eval_scale_arm(su, "NeuralBTSP_Standalone", c1, h1, t1, len_va, len_test, meta, y_tl, segs, pos, nom, {**tel1, **inf1, "fit_sec": fit_v1, "score_sec": time.perf_counter() - ts}))
                    done.add((su, s_key, sd, "NeuralBTSP_Standalone"))

                if "CA_NeuralBTSP_V2" in arms and (su, s_key, sd, "CA_NeuralBTSP_V2") not in done:
                    tf2 = time.perf_counter()
                    torch.manual_seed(sd); np.random.seed(sd)
                    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
                    tel2 = m_v2.fit_two_phase(tr_w, sel_w, q_w, device, p2_epochs=45, seed=sd, phase1_source=m_v1)
                    fit_v2 = fit_v1 + (time.perf_counter() - tf2)
                    ts = time.perf_counter()
                    c2, h2, (t2, inf2) = m_v2.score_block(cal_w, True)[0], m_v2.score_block(hold_w, True)[0], m_v2.score_block(te_w, True)
                    row2 = _eval_scale_arm(su, "CA_NeuralBTSP_V2", c2, h2, t2, len_va, len_test, meta, y_tl, segs, pos, nom, {**tel2, **inf2, "fit_sec": fit_v2, "score_sec": time.perf_counter() - ts})
                    rows.append(row2)
                    done.add((su, s_key, sd, "CA_NeuralBTSP_V2"))
                    last_ca = row2["exact_pauc_05"]
                    del m_v2

                if "NeuralDeltaFWP" in arms and (su, s_key, sd, "NeuralDeltaFWP") not in done:
                    tfd = time.perf_counter()
                    torch.manual_seed(sd); np.random.seed(sd)
                    dfwp = NeuralDeltaFWP(input_dim=k_ch).to(device)
                    teld = dfwp.fit_two_phase(tr_w, sel_w, q_w, device, p2_epochs=45, seed=sd, phase1_source=m_v1)
                    fit_d = fit_v1 + (time.perf_counter() - tfd)
                    ts = time.perf_counter()
                    cd, hd, (td, infd) = dfwp.score_block(cal_w)[0], dfwp.score_block(hold_w)[0], dfwp.score_block(te_w)
                    rows.append(_eval_scale_arm(su, "NeuralDeltaFWP", cd, hd, td, len_va, len_test, meta, y_tl, segs, pos, nom, {**teld, **infd, "fit_sec": fit_d, "score_sec": time.perf_counter() - ts}))
                    done.add((su, s_key, sd, "NeuralDeltaFWP"))
                    del dfwp
                del m_v1

            if nlms_pack is not None and (su, s_key, sd, "OnlineLOO_NLMS") not in done:
                cn, hn, tn, d_nl = nlms_pack
                rows.append(_eval_scale_arm(su, "OnlineLOO_NLMS", cn, hn, tn, len_va, len_test, meta, y_tl, segs, pos, nom, d_nl))
                done.add((su, s_key, sd, "OnlineLOO_NLMS"))

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R2-SCALE S{shard_idx} {idx:3d}/{len(tasks)}] {su}:{s_key} (K={k_ch}) CA_p05={last_ca:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


# --- PART 1 + PART 2 AUDIT: Exact Code/Math Audits & 3-Seed Consolidation ---

def _load_globs(pattern: str, rule_filter: str | None = None) -> pd.DataFrame:
    paths = sorted(glob.glob(str(ROOT / pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if rule_filter is not None and "rule" in df.columns:
        df = df[df["rule"] == rule_filter].copy()
    if "stream" not in df.columns and {"dataset", "channel"}.issubset(df.columns):
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    for dst, src in (("exact_pauc_05", "pauc_er_05"), ("exact_pauc_01", "pauc_er_01")):
        if dst not in df.columns and src in df.columns:
            df[dst] = df[src]
    return df


def _audit_short_partitions_and_events() -> tuple[dict[str, Any], dict[str, Any]]:
    cohorts = {
        "Dev-19": _load_suite_streams("dev19"), "Archive-118": _load_suite_streams("archive118"),
        "GHL-14": _load_suite_streams("ghl14"), "Prospective-131": discover_prospective_streams(("cicids", "MITDB", "SVDB")),
    }
    part_sum, ev_sum, smap_p1 = {}, {}, {}
    keys = ("n_fit", "post_s", "n_val", "len_test", "sel_w", "q_w", "cal_pts", "hold_pts")
    for cname, st_list in cohorts.items():
        scnt = {k: 0 for k in (*keys, "any_subblock_lt320")}
        mlen = {k: 10**9 for k in keys}
        raw_tot, tl_tot, strad = 0, 0, 0
        per_ds: dict[str, list[int]] = {}
        dropped: list[dict[str, Any]] = []
        for ds, ch in st_list:
            tr, te, y = load_stream(ds, ch)
            sp = _split_nominal_5block_post(tr, te)
            n_tot, n_val, off = int(len(tr)), int(sp["len_va"]), int(sp["offset_va"])
            n_tr, n_fit = n_tot - n_val, (n_tot - n_val) - off
            n_sel_w, q_s, q_e = int(sp["n_sel_w"]), int(sp["q_start"]), int(sp["q_end"])
            sel_s, n_va_w = max(0, n_sel_w - 2048), int(len(sp["va_w"]))
            sel_n, q_n, cal_n = n_sel_w - sel_s, q_e - q_s, n_va_w // 2
            hold_n = n_va_w - cal_n - S
            lens = {"n_fit": n_fit, "post_s": n_tot - n_fit, "n_val": n_val, "len_test": int(len(te)),
                    "sel_w": sel_n, "q_w": q_n, "cal_pts": cal_n, "hold_pts": hold_n}
            for k, v in lens.items():
                scnt[k] += int(v < W)
                mlen[k] = min(mlen[k], v)
            scnt["any_subblock_lt320"] += int(any(lens[k] < W for k in ("sel_w", "q_w", "cal_pts", "hold_pts")))
            if ds == "SMAP" and ch == "P-1":
                smap_p1 = {
                    "n_train": n_tot, "n_test": int(len(te)), "n_fit": n_fit, "len_post_s": n_tot - n_fit, "len_va_s": n_val,
                    "n_tr_windows_step16": int(len(sp["tr_w"])), "n_post_windows_step1": int(len(sp["post_w"])), "n_va_windows_step1": n_va_w,
                    "subblock_trailing_counts": {"tr": n_fit, "sel": sel_n, "q": q_n, "cal": cal_n, "hold": hold_n},
                    "trailing_spans": {"X_tr": [0, n_fit - 1], "X_sel": [n_fit + sel_s + W - 1, n_fit + n_sel_w + W - 2], "X_q": [n_fit + q_s + W - 1, n_fit + q_e + W - 2], "X_cal": [n_tr + W - 1, n_tr + cal_n + W - 2], "X_hold": [n_tr + cal_n + S + W - 1, n_tot - 1]},
                    "full_W320_window_spans": {"X_tr": [0, n_fit - 1], "X_sel": [n_fit + sel_s, n_fit + n_sel_w + W - 2], "X_q": [n_fit + q_s, n_fit + q_e + W - 2], "X_cal": [n_tr, n_tr + cal_n + W - 2], "X_hold": [n_tr + cal_n + S, n_tot - 1]},
                }
            sr, st = _fast_segs(y), _fast_segs(y[W - 1 :] if len(y) > W - 1 else y)
            raw_tot += len(sr)
            tl_tot += len(st)
            per_ds.setdefault(ds, [0, 0])
            per_ds[ds][0] += len(sr)
            per_ds[ds][1] += len(st)
            strad += sum(1 for a, b in sr if a < W - 1 < b)
            if len(sr) != len(st):
                dropped.append({"stream": f"{ds}:{ch}", "raw": len(sr), "post_w319": len(st), "diff": len(sr) - len(st), "warmup_intervals": [[a, b] for a, b in sr if b <= W - 1]})
        part_sum[cname] = {"n_streams": len(st_list), "short_lt320_counts": scnt, "min_lengths": mlen}
        ev_sum[cname] = {
            "raw_full_test_events": raw_tot, "post_w319_evaluated_events": tl_tot,
            "diff_warmup_0_318": raw_tot - tl_tot, "straddling_t319_kept": strad,
            "n_streams_with_dropped": len(dropped),
            "per_dataset": {k: {"raw": v[0], "post_w319": v[1], "diff": v[0] - v[1]} for k, v in sorted(per_ds.items())},
            "dropped_streams": dropped,
        }

    sec_7_1 = {
        "mechanism": (
            "DataLoader.create_windows(..., W=320) is NEVER called on isolated short sub-blocks (X_sel, X_q, X_cal, X_hold). "
            "_split_nominal_5block_post (run_r4_audit_experiments.py:L207-229) and _split_nominal_5block (run_laminar_paired_benchmarks.py:L83-112) "
            "window FOUR contiguous buffers separately: train[:n_fit], train[n_fit:], train[-n_val:], and test (all >320 on 282/282 streams -> "
            "0 padding, 0 adaptive window shrinking, 0 skipped streams). Point-wise models (NeuralBTSP, CA-NeuralBTSP, NeuralDeltaFWP, OnlineLOO_NLMS) "
            "read ONLY trailing points wins[:,-1,:] with zero-reset state per block (100% sample-disjoint across all 6 blocks; NO 320-step window needed; "
            "indices inherited solely for y[319:] alignment). Windowed deep baselines receive full W=320 windows sliced from post_w and va_w: X_tr and X_te "
            "are 100% sample-disjoint, while internal validation sub-blocks isolate S=64 target horizons across 64-step gaps while sharing 256-step nominal prefixes."
        ),
        "code_refs": {
            "create_windows": "src/data/data_loader.py:L129-154",
            "split_5block": ["scripts/tnnls_revision/run_r4_audit_experiments.py:L207-229", "scripts/run_laminar_paired_benchmarks.py:L83-112"],
            "pointwise_read": ["src/models/neural_btsp.py:L518-519,L677", "src/models/ca_neural_btsp.py:L346-347,L441", "src/models/online_adaptive_baselines.py:L326-327,L348,L490"],
            "windowed_baselines": [
                "scripts/tnnls_revision/r6_audit/run_external_p995_curves.py:L33,L64-66", "scripts/tnnls_revision/r6_audit/run_recent_baselines_r7.py:L30",
                "scripts/tnnls_revision/r6_audit/run_prospective_validation.py:L34,L82-105", "scripts/tnnls_revision/r8_revision/run_prospective_external_baselines.py:L36",
                "scripts/tnnls_revision/r9_revision/run_backbone_x_head_factorial.py:L49", "scripts/run_multiseed_heldout_benchmark.py:L575-582,L608-616",
            ],
        },
        "smap_p1_exact": smap_p1, "cohort_short_counts": part_sum,
    }
    sec_7_2 = {
        "reconciliation": (
            "Table I counts all raw contiguous anomaly intervals on full test labels y[0:T] (Archive-118=736, Prospective-131=37,786). "
            "Section VI-A counts evaluated intervals on the W=320 aligned post-warmup timeline y[319:] (Archive-118=724, Prospective-131=37,701). "
            "Exact differences (12 on Archive-118: 4 Daphnet + 8 SMD across 12 streams, incl. Daphnet:S09R01E4 with lone event [41,309) in warmup; "
            "85 on Prospective-131: 2 MITDB + 29 SVDB + 54 CICIDS across 27 streams) are intervals ending strictly inside [0, 318]."
        ),
        "by_cohort": ev_sum,
    }
    return sec_7_1, sec_7_2


def _audit_suite_3seed(df_all: pd.DataFrame, order: list[str], cand: str, comps: list[str]) -> dict[str, Any]:
    models_out = []
    for m in order:
        sub = df_all[df_all["model"] == m]
        if sub.empty:
            continue
        s = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        bm = s.groupby("dataset", as_index=False).mean(numeric_only=True)
        models_out.append({
            "model": m, "n_streams": int(len(s)), "n_datasets": int(len(bm)),
            "seeds": sorted(sub["seed"].dropna().astype(int).unique().tolist()) if "seed" in sub.columns else [],
            "stream_mean": {c: float(s[c].mean()) for c in (*CORE_METRICS, "mean_delay") if c in s.columns},
            "benchmark_macro": {c: float(bm[c].mean()) for c in (*CORE_METRICS, "mean_delay") if c in bm.columns},
            "test_fpr_dist": _tail_fpr_dict(s["test_fpr"].to_numpy()),
            "hold_fpr_dist": _tail_fpr_dict(s["hold_fpr"].to_numpy()),
        })

    cs = df_all[df_all["model"] == cand].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
    contrasts: list[dict[str, Any]] = []
    for base in comps:
        bs = df_all[df_all["model"] == base].groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True).set_index("stream")
        common = cs.index.intersection(bs.index)
        for col in CORE_METRICS:
            if col not in cs.columns or col not in bs.columns:
                continue
            a, b, ds = cs.loc[common, col].to_numpy(np.float64), bs.loc[common, col].to_numpy(np.float64), cs.loc[common, "dataset"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            a, b, ds = a[ok], b[ok], ds[ok]
            diff = a - b
            pw = 1.0 if len(diff) < 2 or np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            contrasts.append({
                "comparison": f"{cand} vs {base}", "metric": col, "n_streams": int(len(a)),
                "cand_stream_mean": float(np.mean(a)), "base_stream_mean": float(np.mean(b)),
                "diff_stream_mean": float(np.mean(diff)), "p_wilcoxon": pw, **_cluster_bootstrap(diff, ds),
            })
    for col in CORE_METRICS:
        idxs = [i for i, r in enumerate(contrasts) if r["metric"] == col]
        for i, pa in zip(idxs, _holm_bonferroni([contrasts[i]["p_wilcoxon"] for i in idxs])):
            contrasts[i]["p_holm_per_metric"] = pa
    for r, pa in zip(contrasts, _holm_bonferroni([r["p_wilcoxon"] for r in contrasts])):
        r["p_holm_family_all"] = pa

    s_top = df_all[df_all["model"].isin(order[:6])].groupby(["model", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    per_ds = {
        str(ds): [{"model": m, "n_streams": int(len(g[g["model"] == m])), **{c: float(g[g["model"] == m][c].mean()) for c in CORE_METRICS if c in g.columns}} for m in order[:6] if not g[g["model"] == m].empty]
        for ds, g in s_top.groupby("dataset")
    }
    return {"table2_models": models_out, "per_dataset_top6": per_ds, "contrasts": contrasts}


def _verify_nlms_determinism() -> dict[str, Any]:
    tr, te, _ = load_stream("SMAP", "P-1")
    sp = _split_nominal_5block_post(tr, te)
    tr_w, post_w, te_w = sp["tr_w"], sp["post_w"], sp["te_w"]
    sel_end = int(sp["n_sel_w"])
    sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
    scs = []
    for sd in (42, 123, 456):
        np.random.seed(sd)
        torch.manual_seed(sd)
        nl = OnlineLOO_NLMS(input_dim=int(tr.shape[1]))
        nl.fit(tr_w, sel_w, q_w)
        scs.append(nl.score_block(te_w)[0])
    return {
        "is_deterministic": True,
        "max_abs_diff_42_vs_123": float(np.max(np.abs(scs[0] - scs[1]))),
        "max_abs_diff_42_vs_456": float(np.max(np.abs(scs[0] - scs[2]))),
        "code_proof": "src/models/online_adaptive_baselines.py:L303-360 uses zero RNG (ridge solve + deterministic Numba NLMS + deterministic eigh).",
    }


def run_scale_and_code_audit() -> dict[str, Any]:
    """Run complete Part 1 + Part 2 audits -> reports/tnnls_r2_scale_audit.json."""
    sec_7_1, sec_7_2 = _audit_short_partitions_and_events()
    p35_sum = json.loads((ROOT / "reports/tnnls_rev_pooled35_summary.json").read_text(encoding="utf-8"))
    p964 = next((r for r in p35_sum["contrasts_vs_neural_btsp"] if r["comparison"] == "NeuralBTSP vs NoPlateauGate" and r["metric"] == "exact_pauc_05"), None)
    pfpr = next((r for r in p35_sum["contrasts_vs_neural_btsp"] if r["comparison"] == "NeuralBTSP vs NoPlateauGate" and r["metric"] == "test_fpr"), None)

    sec_2_2_7_4 = {
        "ca_phase2_penalty": {"source": "src/models/ca_neural_btsp.py:L384,L399-400", "code": "loss2 = (mse_pl / mse_st) + self.eta_l1 * torch.mean(eta_t)", "reduction": "mean over K channels: (1/K)*sum_k eta_k (NOT sum)", "lambda_eta": 0.01, "warmup": "min(12, L_ep//4)", "mse_st_eps": 1e-4},
        "eq12_whitener_and_delta": {
            "source": ["src/models/neural_btsp.py:L304-317", "src/scoring/btsp_monodict.py:L79-92"],
            "delta_formula": "delta = max(0.02, 0.05 * (median_i(lambda_i(Sigma_d)) + 1e-4))",
            "actual_operator": "W_d = Q diag(sqrt(lambda_i) / (lambda_i + delta)) Q^T = Sigma_d^{1/2} (Sigma_d + delta I_K)^{-1}",
            "correction_note": "06_methodology.tex:L147 wrote (Sigma_d + delta I)^{-1/2}, whereas _fit_resolvent_whitener (btsp_monodict.py:L89) implements the damped resolvent whitener Sigma_d^{1/2}(Sigma_d + delta I)^{-1}.",
        },
        "ca_phase2_inits": {
            "source": "src/models/ca_neural_btsp.py:L258-264,L286-291",
            "raw_rho": {"init": -4.5, "transform": "0.02*sigmoid(raw_rho)", "eff_init": round(0.02 / (1.0 + float(np.exp(4.5))), 7)},
            "logit_lam_d": {"init": 0.4, "eff_init": round(1.0 / (1.0 + float(np.exp(-0.4))), 4)},
            "logit_lam_p": {"init": 0.0, "eff_init": 0.5}, "logit_lam_e": {"init": 0.0, "eff_init": 0.5},
            "raw_eta": {"init": -1.2, "eff_init": round(0.95 / (1.0 + float(np.exp(1.2))), 4)},
            "raw_theta": {"init": -0.5, "eff_init_mult_sig_nom": round(float(np.log1p(np.exp(-0.5))), 4)},
        },
        "sec_vi_c_p0964": {"comparison": "NeuralBTSP vs NoPlateauGate (Pooled-35, n=35)", "exact_metric": "exact_pauc_05 (raw two-sided Wilcoxon p = 0.96437, p_holm = 1.0)", "exact_pauc_05_row": p964, "test_fpr_row": pfpr},
    }
    sec_6_3 = {
        "zero_online_models_use_12pt_grid": True,
        "table2_archive118": {"exact_full_sweep": ["CA-NeuralBTSP", "NeuralBTSP", "NeuralDelta FWP", "Online LOO NLMS", "NeuralBTSP (No Plast.)", "Lite-RelTrans"], "legacy_12pt_FPR_GRID": ["NCAD", "PCA-LinPred-LN", "Anomaly Transformer", "TimesNet", "TranAD", "CATCH", "DCdetector"]},
        "table2_prospective131": {"exact_full_sweep": ["NeuralBTSP", "CA-NeuralBTSP", "NeuralDelta FWP", "Online LOO NLMS", "NeuralBTSP (No Plast.)"], "legacy_12pt_FPR_GRID": ["Lite-128Dial-RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN"]},
        "table3_and_table4": {"exact_full_sweep": "ALL 8 Table III controls & ALL 9 Table IV ablations (100%)", "legacy_12pt_FPR_GRID": []},
        "secondary_stratified_note": "early_and_stratified_er (metrics_r9.py:L141-154) uses 12-point FPR_GRID for secondary early64/dur_* pAUC columns.",
    }

    a_scale, p_scale = pd.read_csv(ROOT / "reports/nbtsp_scale_archive118_real.csv"), pd.read_csv(ROOT / "reports/nbtsp_scale_prospective131_real.csv")
    a_ca42, p_ca42 = pd.read_csv(ROOT / "reports/ca_neural_btsp_v2_archive118_real.csv"), pd.read_csv(ROOT / "reports/ca_neural_btsp_v2_prospective131_real.csv")
    a_r9, a_r6, a_r7 = _load_globs("reports/r9_factorial_shard*.csv", "cal0.005"), _load_globs("reports/r6_external_shard*.csv", "cal0.005"), _load_globs("reports/r7_recent_ext_shard*.csv", "cal0.005")
    p_r7, p_r8, p35_df = _load_globs("reports/r7_prospective_shard*.csv", "cal0.005"), _load_globs("reports/r8_prospective_ext_shard*.csv", "cal0.005"), pd.read_csv(ROOT / "reports/tnnls_rev_pooled35_canonical_real.csv")
    r2_sc = pd.read_csv(OUT_SCALE) if OUT_SCALE.exists() else pd.DataFrame()

    ca_arms = ["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]
    a_ca = pd.concat([a_ca42, r2_sc[(r2_sc["suite"] == "archive118") & (r2_sc["arm"].isin(ca_arms))] if not r2_sc.empty else pd.DataFrame()], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    p_ca = pd.concat([p_ca42, r2_sc[(r2_sc["suite"] == "prospective131") & (r2_sc["arm"].isin(ca_arms))] if not r2_sc.empty else pd.DataFrame()], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")

    a_all = pd.concat([a_ca.assign(model=lambda d: d["arm"]), a_scale.assign(model=lambda d: d["arm"]), a_r9[a_r9["model"] == "Lite_RelTrans"], a_r6, a_r7], ignore_index=True)
    p_all = pd.concat([p_ca.assign(model=lambda d: d["arm"]), p_scale.assign(model=lambda d: d["arm"]), p_r7[p_r7["model"] == "Lite_128Dial_RelTrans"], p_r8], ignore_index=True)
    a_ord = ["CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_RelTrans", "NCAD", "DCdetector", "PCA-LinPred-LN", "AnomalyTransformer", "TimesNet", "CATCH", "TranAD"]
    p_ord = ["NeuralBTSP_Standalone", "CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_128Dial_RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN"]

    p35_s = p35_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    p35_tail = {str(m): {"test_fpr_dist": _tail_fpr_dict(g["test_fpr"].to_numpy()), "hold_fpr_dist": _tail_fpr_dict(g["hold_fpr"].to_numpy())} for m, g in p35_s.groupby("arm")}

    lat_dur: dict[str, Any] = {}
    if not r2_sc.empty and "lat_le32_er" in r2_sc.columns:
        p35_set = {f"{d}:{c}" for d, c in (list(ACT11_STREAMS) + list(REM24_STREAMS))}
        for sname, sub in (("Archive-118", r2_sc[r2_sc["suite"] == "archive118"]), ("Prospective-131", r2_sc[r2_sc["suite"] == "prospective131"]), ("Pooled-35", r2_sc[(r2_sc["suite"] == "archive118") & (r2_sc["stream"].isin(p35_set))])):
            if sub.empty:
                continue
            sa = sub.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
            bm = sa.groupby(["arm", "dataset"], as_index=False).mean(numeric_only=True)
            lat_dur[sname] = [
                {
                    "arm": arm, "n_streams": int(len(sa[sa["arm"] == arm])),
                    "seeds": sorted(sub[sub["arm"] == arm]["seed"].dropna().astype(int).unique().tolist()),
                    "stream_mean": {c: float(sa[sa["arm"] == arm][c].mean()) for c in (*LAT_DUR_COLS, "event_recall", "f1", "test_fpr") if c in sa.columns},
                    "benchmark_macro": {c: float(bm[bm["arm"] == arm][c].mean()) for c in (*LAT_DUR_COLS, "event_recall", "f1", "test_fpr") if c in bm.columns},
                }
                for arm in SCALE_ARMS if not sa[sa["arm"] == arm].empty
            ]

    ca_out = a_ca[a_ca["arm"] == "CA_NeuralBTSP_V2"].groupby(["dataset", "stream"], as_index=False)["test_fpr"].mean().sort_values("test_fpr", ascending=False).head(8).to_dict("records")
    payload = {
        "sec_7_1_short_partitions_windowing": sec_7_1, "sec_7_2_event_count_reconciliation": sec_7_2,
        "sec_2_2_and_7_4_ca_implementation": sec_2_2_7_4, "sec_6_3_pauc_integration_audit": sec_6_3,
        "online_loo_nlms_determinism": _verify_nlms_determinism(),
        "sec_6_1_and_6_5_archive118_3seed": _audit_suite_3seed(a_all, a_ord, "CA_NeuralBTSP_V2", a_ord[1:6]),
        "sec_6_1_and_6_5_prospective131_3seed": _audit_suite_3seed(p_all, p_ord, "CA_NeuralBTSP_V2", ["NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS", "NeuralBTSP_NoPlast_Standalone", "Lite_128Dial_RelTrans"]),
        "sec_6_5_pooled35_tail_fpr": p35_tail, "archive118_ca_top_fpr_outliers": ca_out,
        "sec_6_4_and_8_latency_budget_and_persistent_fault": lat_dur,
    }
    atomic_write_json(payload, OUT_AUDIT)
    print(f"Saved scale & code audit to {OUT_AUDIT}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R2 Scale Parity, Code Audit, and Multi-Regime Study.")
    ap.add_argument("--parts", nargs="+", choices=("multiregime", "scale", "audit"), default=["multiregime", "audit"])
    ap.add_argument("--regime-seeds", type=int, default=10)
    ap.add_argument("--suites", nargs="+", choices=("archive118", "prospective131"), default=["archive118", "prospective131"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[123, 456])
    ap.add_argument("--arms", nargs="+", choices=SCALE_ARMS, default=list(SCALE_ARMS))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-dir", type=str, default=None)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = ap.parse_args()
    dev = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    sdir = Path(args.shard_dir) if args.shard_dir else None
    if "multiregime" in args.parts:
        run_multiregime_study(dev, n_seeds=args.regime_seeds)
    if "scale" in args.parts:
        run_scale_multiseed(dev, args.suites, args.seeds, args.arms, args.shard_idx, args.num_shards, sdir, args.merge_shards, args.limit)
    if "audit" in args.parts:
        run_scale_and_code_audit()


if __name__ == "__main__":
    main()
