#!/usr/bin/env python3
"""Second-Pass IEEE TNNLS Reviewer Audit Follow-Up Experiments.

Phases (run individually or together via ``--phases``):
  1. ``hsig_clip_casingle``: Combined ``Hsig_Clip`` simplification & matched
     ``CA_SinglePop`` control on Pooled-35 (35 streams x 3 seeds, shared Phase-1)
     and 10-seed multi-regime switching (A->B->A & A->B->C->A->B).
  2. ``adapt_z``: Threshold-normalized causal scores ``z_t = s_t / max(theta_{t-1}, 1e-6)``
     (exact pAUC@5%/1%) and contiguous alarm-episode counts / episode precision across
     Fixed_p995, Adaptive_Gated, and Adaptive_Ungated on Pooled-35 (5 models x 3 seeds).
  3. ``hai_diag``: HAI 22.04 peak online weights ``max|W|``, near-saturation telemetry,
     and contiguous alarm-episode counts / episode precision across all 6 arms.
  4. ``latency``: True single-step (``B = 1``, step-by-step) streaming inference latency
     (median, p95, p99 us/step) at K=25 (SMAP) and K=86 (HAI) for NeuralBTSP,
     CA-NeuralBTSP, Online LOO NLMS, and Online LOO RLS.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.btsp_audit_controls import (
    CASinglePopPlasticBTSP,
    alarm_episode_stats,
    step_ca_numba,
    step_nlms_numba,
    step_rls_numba,
    step_v1_numba,
)
from src.models.ca_clipped_delta import (
    fit_ca_clipped_delta_phase2,
    rollout_ca_clipped_delta_blocks,
    warmup_clipped_delta_kernels,
)
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS, OnlineLOO_RLS

from scripts.run_btsp_adaptive_thresholds import (
    MODELS as ADAPT_MODELS,
    RULES as ADAPT_RULES,
    _fit_score_lite_reltrans,
    causal_streaming_thresholds,
)
from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _to_trailing_1d,
    build_hai_5block_split,
)
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
    ARM_CONFIGS,
    ISO_CONTRAST_METRICS,
    ISO_SUMMARY_METRICS,
    _eval_scores_full,
    _fit_arm_phase2,
    _latency_budget_rates,
    _paired_wilcoxon_family,
    _point_f1,
    _rollout_blocks,
    _summarize_group_table,
    _warmup_kernels,
)
from scripts.run_tnnls_r2_scale_and_regime import _build_multiregime_episodes, _eval_regime_sequence
from scripts.run_tnnls_reviewer_controls import _dataset_clustered_bootstrap, _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
ISO_CSV = REP / "tnnls_r2_ca_isolation.csv"
SIG_CSV = REP / "btsp_variant_h_sigeta_pooled35.csv"


def _wilcoxon_pair(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    p = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return {"cand_mean": float(np.mean(a)), "base_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)), "p_wilcoxon": p}


# ===================== Phase 1: Hsig-Clip & CA Single-Pop =====================

def run_hsig_clip_casingle(seeds: list[int], limit: int = 0) -> None:
    """Run Hsig_Clip and CA_SinglePop on Pooled-35 (shared Phase-1) and 10-seed switching."""
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    warmup_clipped_delta_kernels()

    out_csv = REP / "btsp_r2_hsig_clip_casingle_pooled35.csv"
    out_json = REP / "btsp_r2_hsig_clip_casingle_pooled35.json"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if limit > 0:
        streams = streams[:limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo_seeds = [sd for sd in seeds if any((s_key, sd, a) not in done for a in ("Hsig_Clip", "CA_SinglePop"))]
        if not todo_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        for sd in todo_seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(p1_dev)
            t_p1 = time.perf_counter()
            p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev)
            p1_sec, p1_param_cnt = time.perf_counter() - t_p1, int(sum(p.numel() for p in _p1_parameters(p1_model)))
            enc_full = {
                bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))
            }
            ys, ybs, _ = enc_full["sel"]
            warm_s = min(16, max(0, len(ys) // 4))
            sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)

            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            p1_cpu.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()

            if (s_key, sd, "Hsig_Clip") not in done:
                params, tel = fit_ca_clipped_delta_phase2(
                    p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, enc_full, p1_val_mse, p2_dev, sd,
                    drive_scale=float(p1_cpu.w_max), per_ch_eta=False, per_ch_theta=False,
                )
                tw = time.perf_counter()
                ro, max_w, mean_g, sc_sec, te_sc_sec, clip_frac = rollout_ca_clipped_delta_blocks(params, enc_full)
                wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
                c_raw, h_raw, t_raw = _whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh)
                ev = _eval_scores_full(c_raw, h_raw, t_raw, len_va, len_test, y_tl, segs, pos, nom)
                c_pt, _, t_pt = _to_trailing_points(c_raw, h_raw, t_raw, len_va, len_test)
                ep_st = alarm_episode_stats((t_pt > float(_rate_threshold(c_pt, 0.005))).astype(np.int8), y_tl)
                rows.append({
                    **meta, "arm": "Hsig_Clip", **ev, **tel, **ep_st,
                    "rho": float(params["rho"]), "lam_p": float(params["lam_p"]),
                    "max_abs_w": max_w, "mean_plat_gate": mean_g, "te_clip_frac": clip_frac,
                    "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                    "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"])),
                })
                done.add((s_key, sd, "Hsig_Clip"))

            if (s_key, sd, "CA_SinglePop") not in done:
                tf = time.perf_counter()
                m_sp = CASinglePopPlasticBTSP(input_dim=k_ch).to(p2_dev)
                tel_sp = m_sp.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p2_epochs=45, seed=sd, phase1_source=p1_cpu)
                p2_sec = time.perf_counter() - tf
                ts = time.perf_counter()
                c_raw, _ = m_sp.score_block(cal_w, True)
                h_raw, _ = m_sp.score_block(hold_w, True)
                ts_te = time.perf_counter()
                t_raw, td = m_sp.score_block(te_w, True)
                te_sc_sec = time.perf_counter() - ts_te
                sc_sec = time.perf_counter() - ts
                ev = _eval_scores_full(c_raw, h_raw, t_raw, len_va, len_test, y_tl, segs, pos, nom)
                c_pt, _, t_pt = _to_trailing_points(c_raw, h_raw, t_raw, len_va, len_test)
                ep_st = alarm_episode_stats((t_pt > float(_rate_threshold(c_pt, 0.005))).astype(np.int8), y_tl)
                rows.append({
                    **meta, "arm": "CA_SinglePop", **ev, **ep_st,
                    "learned_eta": tel_sp["learned_eta"], "min_eta": tel_sp["min_eta"], "max_eta": tel_sp["max_eta"],
                    "pct_eta_zero": 100.0 if tel_sp["max_eta"] <= 1e-12 else 0.0,
                    "frac_ch_eta_zero": 0.0, "learned_theta": tel_sp["learned_theta"],
                    "p1_val_mse": float(p1_val_mse), "p2_meta_mse": tel_sp["p2_meta_mse"],
                    "p2_grad_steps": 45.0, "p2_n_episodes": float("nan"), "p2_ep_len": float("nan"),
                    "p2_total_ep_steps": float("nan"), "p2_sec": p2_sec, "p2_param_cnt": float(m_sp.param_count() - p1_param_cnt),
                    "rho": tel_sp["learned_rho"], "lam_p": float("nan"),
                    "max_abs_w": td["max_abs_w"], "mean_plat_gate": td["mean_plat_gate"], "te_clip_frac": 0.0,
                    "w_bound": tel_sp["w_bound"], "w_drift": td["w_drift"],
                    "fit_sec": p1_sec + p2_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                    "n_params": float(m_sp.param_count()),
                })
                done.add((s_key, sd, "CA_SinglePop"))
                del m_sp
            del p1_model, p1_cpu

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[HSIG-CLIP/CA-SP {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_new = pd.DataFrame(rows)
    if limit == 0 and ISO_CSV.exists():
        iso_df = pd.read_csv(ISO_CSV)
        sig_df = pd.read_csv(SIG_CSV) if SIG_CSV.exists() else pd.DataFrame()
        ref = iso_df[iso_df["arm"] == "CA_Full"][["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"])
        sub_p1 = df_new[["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"]).merge(ref, on=["stream", "seed"], suffixes=("_new", "_ref"))
        spread = float(np.max(np.abs(sub_p1["p1_val_mse_new"] - sub_p1["p1_val_mse_ref"]))) if len(sub_p1) else float("nan")
        parts = [iso_df[iso_df["arm"].isin(("V1_Base", "CA_Full"))], df_new]
        if not sig_df.empty:
            parts.append(sig_df)
        common_cols = sorted(set.intersection(*(set(p.columns) for p in parts)))
        merged = pd.concat([p[common_cols] for p in parts], ignore_index=True)
        order = ("V1_Base", "CA_Full", "V1_PerChanComp_RevisedP2_SigEta", "Hsig_Clip", "CA_SinglePop")
        order = tuple(a for a in order if a in set(merged["arm"]))
        s_avg = merged.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        st_tbl, mac_tbl = _summarize_group_table(s_avg, "arm", order, [m for m in ISO_SUMMARY_METRICS if m in common_cols])
        pairs = [("Hsig_Clip", "CA_Full"), ("Hsig_Clip", "V1_Base"), ("CA_SinglePop", "CA_Full"), ("CA_SinglePop", "V1_Base")]
        if "V1_PerChanComp_RevisedP2_SigEta" in order:
            pairs.append(("Hsig_Clip", "V1_PerChanComp_RevisedP2_SigEta"))
        ep_cols = ["n_alarm_ep", "n_tp_ep", "n_fp_ep", "fp_ep_per_10k_nom", "ep_precision"]
        ep_sum = df_new.groupby(["arm", "stream"], as_index=False)[ep_cols].mean().groupby("arm", as_index=False)[ep_cols].mean().to_dict("records")
        atomic_write_json({
            "n_rows": int(len(df_new)), "n_streams": int(df_new["stream"].nunique()), "n_seeds": int(df_new["seed"].nunique()),
            "phase1_max_abs_spread_vs_CA_Full": spread,
            "hsig_clip_telemetry": {
                "mean_clip_frac": float(df_new[df_new["arm"] == "Hsig_Clip"]["te_clip_frac"].mean()),
                "max_clip_frac": float(df_new[df_new["arm"] == "Hsig_Clip"]["te_clip_frac"].max()),
                "min_eta": float(df_new[df_new["arm"] == "Hsig_Clip"]["min_eta"].min()),
                "n_runs_eta_zero": int((df_new[df_new["arm"] == "Hsig_Clip"]["max_eta"] <= 1e-12).sum()),
            },
            "overall_stream_summary": st_tbl, "overall_benchmark_macro": mac_tbl,
            "episode_summary_new_arms": ep_sum,
            "paired_contrasts": _paired_wilcoxon_family(s_avg, "arm", pairs, ISO_CONTRAST_METRICS),
        }, out_json)
        print(f"[HSIG-CLIP/CA-SP] Saved Pooled-35 summary -> {out_json.name}", flush=True)

    # Multi-regime switching (10 seeds: A->B->A & A->B->C->A->B)
    if limit == 0:
        _run_hsig_clip_casingle_regime(n_seeds=10)


def _run_hsig_clip_casingle_regime(n_seeds: int = 10) -> None:
    """Evaluate CA_NeuralBTSP (parity), Hsig_Clip, and CA_SinglePop on 10-seed switching."""
    dev = torch.device("cpu")
    models = ("CA_NeuralBTSP", "Hsig_Clip", "CA_SinglePop")
    rows_aba, rows_ext = [], []
    aba_ph = [("regime_b", 800, 2000), ("return_a", 2000, 3000)]
    ext_ph = [("regime_b1", 800, 1800), ("regime_c1", 1800, 2800), ("return_a", 2800, 3800), ("return_b", 3800, 4800)]
    t0 = time.perf_counter()

    for sd in range(n_seeds):
        if sd == 0:
            torch.manual_seed(41)
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, aba, abcab = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["aba"], ep["abcab"]
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(dev)
        m_v1.fit_two_phase(tr, sel, q, dev, p1_epochs=30, p2_epochs=45, seed=42 + sd)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=8).to(dev)
        m_v2.fit_two_phase(tr, sel, q, dev, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        ca_sc = (m_v2.score_block(cal, True)[0], m_v2.score_block(aba, True)[0], m_v2.score_block(abcab, True)[0])

        empty_blk = (np.zeros((0, 8), np.float64), np.zeros((0, 8), np.float64), np.zeros((0, 8, m_v1.d_ca3), np.float64))
        enc_a = {bk: m_v1._encode_ca3_batched(bw[:, -1, :].astype(np.float32)) for bk, bw in (("sel", sel), ("q", q), ("cal", cal), ("te", aba))}
        enc_a["hold"] = empty_blk
        ys, ybs, _ = enc_a["sel"]
        sig_np = np.sqrt(np.mean((ys[min(16, len(ys) // 4) :] - ybs[min(16, len(ybs) // 4) :]) ** 2, axis=0) + 1e-4).astype(np.float32)
        hc_params, _ = fit_ca_clipped_delta_phase2(
            m_v1, 8, m_v1.d_ca3, sig_np, enc_a, float(m_v1.telemetry_["p1_val_mse"]), dev, 42 + sd,
            drive_scale=float(m_v1.w_max), per_ch_eta=False, per_ch_theta=False,
        )
        ro_a = rollout_ca_clipped_delta_blocks(hc_params, enc_a)[0]
        ro_e = rollout_ca_clipped_delta_blocks(hc_params, {**enc_a, "te": m_v1._encode_ca3_batched(abcab[:, -1, :].astype(np.float32))})[0]
        wh_hc = _build_whitener_from_residuals([ro_a["sel"]["d_eff"], ro_a["q"]["d_eff"]])
        hc_sc = (_whiten_norm(ro_a["cal"]["d_eff"], wh_hc), _whiten_norm(ro_a["te"]["d_eff"], wh_hc), _whiten_norm(ro_e["te"]["d_eff"], wh_hc))

        m_sp = CASinglePopPlasticBTSP(input_dim=8).to(dev)
        m_sp.fit_two_phase(tr, sel, q, dev, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)
        sp_sc = (m_sp.score_block(cal, True)[0], m_sp.score_block(aba, True)[0], m_sp.score_block(abcab, True)[0])

        for name, (cs, a_s, e_s) in (("CA_NeuralBTSP", ca_sc), ("Hsig_Clip", hc_sc), ("CA_SinglePop", sp_sc)):
            tau = float(_rate_threshold(cs, 0.005))
            rows_aba.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(a_s, tau, aba_ph, 3000)})
            rows_ext.append({"seed": sd, "model": name, "tau_995": tau, **_eval_regime_sequence(e_s, tau, ext_ph, 4800)})
        del m_v1, m_v2, m_sp
        print(f"[REGIME-R2 seed {sd+1:2d}/{n_seeds}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    def _agg(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c not in ("seed", "model")]
        return [{"model": m, "n_seeds": int((df["model"] == m).sum()),
                 **{f"{c}_mean": float(df.loc[df["model"] == m, c].mean()) for c in cols},
                 **{f"{c}_std": float(df.loc[df["model"] == m, c].std(ddof=1)) for c in cols}} for m in models]

    def _contr(rows: list[dict[str, Any]], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
        df, out = pd.DataFrame(rows), []
        ca_g = df[df["model"] == "CA_NeuralBTSP"].sort_values("seed")
        for comp in ("Hsig_Clip", "CA_SinglePop"):
            cg = df[df["model"] == comp].sort_values("seed")
            for col in metrics:
                out.append({"comparison": f"{comp} vs CA_NeuralBTSP", "metric": col, **_wilcoxon_pair(cg[col].to_numpy(float), ca_g[col].to_numpy(float))})
        return out

    out_path = REP / "btsp_r2_hsig_clip_casingle_regime.json"
    atomic_write_json({
        "n_seeds": n_seeds, "models": list(models),
        "aba_4000": {"aggregate_stats": _agg(rows_aba), "contrasts": _contr(rows_aba, ("regime_b_adapt_settled20", "return_a_burst100_fpr", "return_a_adapt_settled20", "post_fault_recovery_fpr")), "per_seed_rows": rows_aba},
        "abcab_5800": {"aggregate_stats": _agg(rows_ext), "contrasts": _contr(rows_ext, ("regime_b1_adapt_settled20", "return_a_burst100_fpr", "return_b_burst100_fpr", "post_fault_recovery_fpr")), "per_seed_rows": rows_ext},
    }, out_path)
    print(f"[REGIME-R2] Saved -> {out_path.name}", flush=True)


# ============== Phase 2: Threshold-Normalized z_t & Alarm Episodes ==============

def _eval_adapt_z_rules(
    model_name: str, cal_pt: np.ndarray, hold_pt: np.ndarray, te_pt: np.ndarray,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, meta: dict[str, Any],
) -> list[dict[str, Any]]:
    cal_c = np.nan_to_num(cal_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    hold_c = np.nan_to_num(hold_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    te_c = np.nan_to_num(te_pt, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float64)
    pauc_raw = exact_pauc_er(te_c.astype(np.float32), y_tl, segs, max_fprs=(0.05, 0.01))
    th_fixed = float(_rate_threshold(cal_c, 0.005))

    rows: list[dict[str, Any]] = []
    for rule in ADAPT_RULES:
        if rule == "Fixed_p995":
            thr_h = np.full(len(hold_c), th_fixed, dtype=np.float64)
            thr_t = np.full(len(te_c), th_fixed, dtype=np.float64)
        elif rule == "Adaptive_Gated":
            thr_h, _ = causal_streaming_thresholds(cal_c, hold_c, gated=True)
            thr_t, _ = causal_streaming_thresholds(cal_c, te_c, gated=True)
        else:
            thr_h, _ = causal_streaming_thresholds(cal_c, hold_c, gated=False)
            thr_t, _ = causal_streaming_thresholds(cal_c, te_c, gated=False)

        z_te = te_c / np.maximum(thr_t, 1e-6)
        pauc_z = exact_pauc_er(z_te.astype(np.float64), y_tl, segs, max_fprs=(0.05, 0.01))
        pred = (te_c > thr_t).astype(np.int8)
        er, mean_delay = _fast_event_stats(segs, pred)
        lat = _latency_budget_rates(segs, pred)
        ep_st = alarm_episode_stats(pred, y_tl)
        rows.append({
            **meta, "model": model_name, "rule": rule,
            "exact_pauc_05_raw": float(pauc_raw["exact_pauc_05"]),
            "exact_pauc_01_raw": float(pauc_raw["exact_pauc_01"]),
            "exact_pauc_05_z": float(pauc_z["exact_pauc_05"]),
            "exact_pauc_01_z": float(pauc_z["exact_pauc_01"]),
            "event_recall": float(er), "f1": _point_f1(pred, pos, nom),
            "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
            "hold_fpr": float(np.mean(hold_c > thr_h)) if len(hold_c) else float("nan"),
            "det_le64": lat["det_le64"], "mean_delay": float(mean_delay) if np.isfinite(mean_delay) else float("nan"),
            **ep_st,
        })
    return rows


def run_adapt_z(seeds: list[int], limit: int = 0) -> None:
    """Compute threshold-normalized z_t pAUC and alarm-episode metrics on Pooled-35."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    _warmup_kernels()
    cfg_v1 = next(c for c in ARM_CONFIGS if c.name == "V1_Base")
    cfg_ca = next(c for c in ARM_CONFIGS if c.name == "CA_Full")
    out_csv = REP / "btsp_r2_adapt_z_and_episodes_pooled35.csv"
    out_json = REP / "btsp_r2_adapt_z_and_episodes_pooled35.json"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "Fixed_p995"}
    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if limit > 0:
        streams = streams[:limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, m) not in done for sd in seeds for m in ADAPT_MODELS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)

        nlms_pts = None
        if any((s_key, sd, "OnlineLOO_NLMS") not in done for sd in seeds):
            nlms = OnlineLOO_NLMS(input_dim=k_ch)
            nlms.fit(tr_w, sel_w, q_w)
            nlms_pts = _to_trailing_points(nlms.score_block(cal_w)[0], nlms.score_block(hold_w)[0], nlms.score_block(te_w)[0], len_va, len_test)

        for sd in seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            if nlms_pts is not None and (s_key, sd, "OnlineLOO_NLMS") not in done:
                rows.extend(_eval_adapt_z_rules("OnlineLOO_NLMS", *nlms_pts, y_tl, segs, pos, nom, meta))
                done.add((s_key, sd, "OnlineLOO_NLMS"))
            if (s_key, sd, "Lite_RelTrans") not in done:
                cal_lt, hold_lt, te_lt = _fit_score_lite_reltrans(sp, k_ch, sd, device)
                rows.extend(_eval_adapt_z_rules("Lite_RelTrans", cal_lt, hold_lt, te_lt, y_tl, segs, pos, nom, meta))
                done.add((s_key, sd, "Lite_RelTrans"))
            need_btsp = [m for m in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2", "Frozen_NeuralBTSP") if (s_key, sd, m) not in done]
            if need_btsp:
                torch.manual_seed(sd); np.random.seed(sd)
                p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
                p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, device, p1_epochs=30, seed=sd)
                enc_full = {
                    bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                    for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))
                }
                ys, ybs, _ = enc_full["sel"]
                warm_s = min(16, max(0, len(ys) // 4))
                sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
                p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
                p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
                p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
                for p in p1_cpu.parameters():
                    p.requires_grad_(False)
                p1_cpu.eval()

                if "Frozen_NeuralBTSP" in need_btsp:
                    d_st = {bk: enc_full[bk][0] - enc_full[bk][1] for bk in ("sel", "q", "cal", "hold", "te")}
                    wh_f = _build_whitener_from_residuals([d_st["sel"], d_st["q"]])
                    pts = _to_trailing_points(_whiten_norm(d_st["cal"], wh_f), _whiten_norm(d_st["hold"], wh_f), _whiten_norm(d_st["te"], wh_f), len_va, len_test)
                    rows.extend(_eval_adapt_z_rules("Frozen_NeuralBTSP", *pts, y_tl, segs, pos, nom, meta))
                    done.add((s_key, sd, "Frozen_NeuralBTSP"))
                for mname, cfg in (("NeuralBTSP_V1", cfg_v1), ("CA_NeuralBTSP_V2", cfg_ca)):
                    if mname not in need_btsp:
                        continue
                    params, _ = _fit_arm_phase2(cfg, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd)
                    ro = _rollout_blocks(cfg, params, enc_full)[0]
                    wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                    pts = _to_trailing_points(_whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh), len_va, len_test)
                    rows.extend(_eval_adapt_z_rules(mname, *pts, y_tl, segs, pos, nom, meta))
                    done.add((s_key, sd, mname))
                del p1_model, p1_cpu

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[ADAPT-Z {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    mcols = ["exact_pauc_05_raw", "exact_pauc_01_raw", "exact_pauc_05_z", "exact_pauc_01_z", "event_recall", "f1",
             "test_fpr", "hold_fpr", "det_le64", "n_alarm_ep", "n_tp_ep", "n_fp_ep", "fp_ep_per_10k_nom", "ep_precision", "mean_fp_ep_len"]
    s_avg = df.groupby(["model", "rule", "dataset", "stream"], as_index=False)[mcols].mean(numeric_only=True)
    summary_rows, contrasts = [], []
    for (m, r), g in s_avg.groupby(["model", "rule"]):
        rec = {"model": m, "rule": r, "n_streams": int(len(g)), **{c: float(g[c].mean()) for c in mcols}}
        raw_g = df[(df["model"] == m) & (df["rule"] == r)]
        tp_sum, ep_sum = float(raw_g["n_tp_ep"].sum()), float(raw_g["n_alarm_ep"].sum())
        rec["pooled_ep_precision"] = float(tp_sum / ep_sum) if ep_sum > 0 else float("nan")
        summary_rows.append(rec)
    for m in ADAPT_MODELS:
        for ar in ("Adaptive_Gated", "Adaptive_Ungated"):
            a = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == ar)].set_index("stream")
            b = s_avg[(s_avg["model"] == m) & (s_avg["rule"] == "Fixed_p995")].set_index("stream")
            common = a.index.intersection(b.index)
            if len(common) < 2:
                continue
            ds_v = a.loc[common, "dataset"].astype(str).to_numpy()
            for col in ("exact_pauc_05_z", "exact_pauc_01_z", "fp_ep_per_10k_nom", "ep_precision"):
                va, vb = a.loc[common, col].to_numpy(float), b.loc[common, col].to_numpy(float)
                ok = np.isfinite(va) & np.isfinite(vb)
                if np.sum(ok) < 2:
                    continue
                diff = va[ok] - vb[ok]
                p_w = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi, _, _, _ = _dataset_clustered_bootstrap(diff, ds_v[ok], n_boot=2000, seed=42)
                contrasts.append({"comparison": f"{m}: {ar} - Fixed_p995", "metric": col, "n_streams": int(np.sum(ok)),
                                  "cand_mean": float(np.mean(va[ok])), "base_mean": float(np.mean(vb[ok])),
                                  "diff_mean": float(np.mean(diff)), "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p_w})
    atomic_write_json({"n_streams": int(s_avg["stream"].nunique()), "n_seeds": int(df["seed"].nunique()), "summary": summary_rows, "contrasts": contrasts}, out_json)
    print(f"[ADAPT-Z] Saved -> {out_json.name}", flush=True)


# ============== Phase 3: HAI 22.04 Peak Weights & Alarm Episodes ==============

def run_hai_diag(include_rls: bool = True) -> None:
    """Capture HAI 22.04 peak online weights max|W| and alarm-episode precision across arms."""
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(HAI_DATA_DIR, cfg)
    k_ch, md = split["k_channels"], cfg["model_defaults"]
    gain_floor, run_seeds = float(md["gain_floor"]), list(md["seeds"])
    out_csv, out_json = REP / "btsp_r2_hai2204_diag.csv", REP / "btsp_r2_hai2204_diag.json"
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(int(r["seed"]), str(r["arm"])) for r in rows if r.get("scope") == "pooled_58"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wc, ws = int(split["win_c"]), int(split["win_s"])

    def _record_arm(arm: str, seed: int, cal_r: np.ndarray, te_scores: dict[str, np.ndarray], te_maxw: dict[str, float]) -> None:
        cal_pt = _to_trailing_1d(cal_r, split["len_cal"], wc, ws)
        th = float(_rate_threshold(cal_pt, 0.005))
        pooled_pred, pooled_y = [], []
        for td in split["tests"]:
            tn = td["name"]
            te_pt = _to_trailing_1d(te_scores[tn], td["len_test"], wc, ws)
            pred = (te_pt > th).astype(np.int8)
            y_tl = td["y_tl"]
            ep_st = alarm_episode_stats(pred, y_tl)
            rows.append({
                "scope": "per_file", "test_file": tn, "seed": int(seed), "arm": arm,
                "max_abs_w": float(te_maxw[tn]), "w_sat_ratio_2p5": float(te_maxw[tn] / 2.5),
                "test_fpr": float(np.mean(pred[y_tl <= 0.5])), **ep_st,
            })
            pooled_pred.append(pred); pooled_y.append(y_tl)
        p_all, y_all = np.concatenate(pooled_pred), np.concatenate(pooled_y)
        ep_all = alarm_episode_stats(p_all, y_all)
        mx = float(max(te_maxw.values()))
        rows.append({
            "scope": "pooled_58", "test_file": "pooled_58", "seed": int(seed), "arm": arm,
            "max_abs_w": mx, "w_sat_ratio_2p5": float(mx / 2.5),
            "test_fpr": float(np.mean(p_all[y_all <= 0.5])), **ep_all,
        })

    cl_arms = [("OnlineLOO_NLMS", OnlineLOO_NLMS)] + ([("OnlineLOO_RLS", OnlineLOO_RLS)] if include_rls else [])
    for arm_name, cls in cl_arms:
        if all((sd, arm_name) in done for sd in run_seeds):
            continue
        t0 = time.perf_counter()
        obj = cls(input_dim=k_ch, gain_floor=gain_floor)
        obj.fit(split["tr_w"], split["sel_w"], split["q_w"])
        cal_r, _ = obj.score_block(split["cal_w"])
        te_sc, te_mw = {}, {}
        for td in split["tests"]:
            sc, tel = obj.score_block(td["te_w"])
            te_sc[td["name"]], te_mw[td["name"]] = sc, float(tel.get("max_abs_w", 0.0))
        for sd in run_seeds:
            if (sd, arm_name) not in done:
                _record_arm(arm_name, sd, cal_r, te_sc, te_mw)
                done.add((sd, arm_name))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[HAI-DIAG] {arm_name:22s} max|W|={max(te_mw.values()):.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del obj; gc.collect()

    n_arms = ("NeuralBTSP_V1", "CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast", "NeuralDeltaFWP")
    for sd in run_seeds:
        if all((sd, a) in done for a in n_arms):
            continue
        t0 = time.perf_counter()
        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
        m_v1.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p1_epochs=30, p2_epochs=45, seed=sd)
        if (sd, "NeuralBTSP_V1") not in done:
            cal_r, _ = m_v1.score_block(split["cal_w"], True)
            te_sc, te_mw = {}, {}
            for td in split["tests"]:
                sc, tel = m_v1.score_block(td["te_w"], True)
                te_sc[td["name"]], te_mw[td["name"]] = sc, float(tel.get("max_abs_w", 0.0))
            _record_arm("NeuralBTSP_V1", sd, cal_r, te_sc, te_mw); done.add((sd, "NeuralBTSP_V1"))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[HAI-DIAG] seed={sd} NeuralBTSP_V1 max|W|={max(te_mw.values()):.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        if any((sd, a) not in done for a in ("CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast")):
            m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
            m_v2.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=45, seed=sd, phase1_source=m_v1)
            for arm, pl in (("CA_NeuralBTSP_V2", True), ("CA_NeuralBTSP_V2_NoPlast", False)):
                if (sd, arm) in done:
                    continue
                cal_r, _ = m_v2.score_block(split["cal_w"], pl)
                te_sc, te_mw = {}, {}
                for td in split["tests"]:
                    sc, tel = m_v2.score_block(td["te_w"], pl)
                    te_sc[td["name"]], te_mw[td["name"]] = sc, float(tel.get("max_abs_w", 0.0))
                _record_arm(arm, sd, cal_r, te_sc, te_mw); done.add((sd, arm))
                atomic_write_csv(pd.DataFrame(rows), out_csv)
                print(f"[HAI-DIAG] seed={sd} {arm:24s} max|W|={max(te_mw.values()):.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del m_v2

        if (sd, "NeuralDeltaFWP") not in done:
            dfwp = NeuralDeltaFWP(input_dim=k_ch, gain_floor=gain_floor).to(device)
            dfwp.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=45, seed=sd, phase1_source=m_v1)
            cal_r, _ = dfwp.score_block(split["cal_w"])
            te_sc, te_mw = {}, {}
            for td in split["tests"]:
                sc, tel = dfwp.score_block(td["te_w"])
                te_sc[td["name"]], te_mw[td["name"]] = sc, float(tel.get("max_abs_w", 0.0))
            _record_arm("NeuralDeltaFWP", sd, cal_r, te_sc, te_mw); done.add((sd, "NeuralDeltaFWP"))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[HAI-DIAG] seed={sd} NeuralDeltaFWP max|W|={max(te_mw.values()):.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del dfwp
        del m_v1; gc.collect()

    df = pd.DataFrame(rows)
    cols = ["max_abs_w", "w_sat_ratio_2p5", "test_fpr", "n_alarm_ep", "n_tp_ep", "n_fp_ep", "fp_ep_per_10k_nom", "ep_precision", "mean_fp_ep_len"]
    pooled = df[df["scope"] == "pooled_58"].groupby("arm", as_index=False)[cols].mean(numeric_only=True)
    pooled_max = df[df["scope"] == "pooled_58"].groupby("arm")["max_abs_w"].max().to_dict()
    for i, r in pooled.iterrows():
        pooled.loc[i, "max_abs_w_overall_max"] = float(pooled_max[r["arm"]])
    per_f = df[df["scope"] == "per_file"].groupby(["test_file", "arm"], as_index=False)[cols].mean(numeric_only=True)
    atomic_write_json({"pooled_58": pooled.to_dict("records"), "per_file": per_f.to_dict("records")}, out_json)
    print(f"[HAI-DIAG] Saved -> {out_json.name}", flush=True)


# ============== Phase 4: True Single-Step (B = 1) Latency ==============


def run_latency_bench(n_warmup: int = 200, n_steps: int = 2000) -> None:
    """Measure true single-step (B=1) CPU streaming latency at K=25 (SMAP) and K=86 (HAI)."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    results: list[dict[str, Any]] = []
    for k_ch, tag in ((25, "SMAP_K25"), (86, "HAI_K86")):
        x_seq = rng.normal(size=(n_warmup + n_steps, k_ch)).astype(np.float32)
        mu, sd = np.zeros(k_ch, np.float32), np.ones(k_ch, np.float32)
        mu_d, w_d = np.zeros(k_ch, np.float64), np.eye(k_ch, dtype=np.float64)
        m = TwoPopNeuralBTSPModel(input_dim=k_ch).eval()
        m.x_mu_, m.x_sd_ = mu, sd
        d_ca3 = m.d_ca3
        lam_d, lam_e = np.full(k_ch, 0.8), np.full(d_ca3, 0.7)
        eta_v, th_v = np.full(k_ch, 0.2), np.full(k_ch, 0.3)

        def _bench(fn) -> dict[str, float]:
            times = np.empty(n_steps, dtype=np.float64)
            for i in range(n_warmup + n_steps):
                t0 = time.perf_counter_ns()
                fn(i)
                dt = (time.perf_counter_ns() - t0) / 1e3  # microseconds
                if i >= n_warmup:
                    times[i - n_warmup] = dt
            return {
                "median_us": float(np.median(times)), "mean_us": float(np.mean(times)),
                "p95_us": float(np.percentile(times, 95.0)), "p99_us": float(np.percentile(times, 99.0)),
                "hz_from_median": float(1e6 / np.median(times)),
            }

        e1, vd1, q1, w1, b1 = np.zeros((k_ch, d_ca3)), np.zeros(k_ch), np.zeros(k_ch), np.zeros((k_ch, d_ca3)), np.zeros(k_ch)
        with torch.inference_mode():
            def _run_v1(i: int) -> float:
                xt = torch.from_numpy((x_seq[i] - mu) / sd).view(1, 1, k_ch)
                ye, yb, ph = m.encode_ca3(xt)
                return step_v1_numba(
                    ye[0, 0].numpy().astype(np.float64), yb[0, 0].numpy().astype(np.float64), ph[0, 0].numpy().astype(np.float64),
                    e1, vd1, q1, w1, b1, lam_d, 0.8, lam_e, 0.2, 0.3, 0.002, 2.5, mu_d, w_d,
                )
            results.append({"setting": tag, "K": k_ch, "model": "NeuralBTSP", **_bench(_run_v1)})

            e2, vd2, q2, w2, b2 = np.zeros((k_ch, d_ca3)), np.zeros(k_ch), np.zeros(k_ch), np.zeros((k_ch, d_ca3)), np.zeros(k_ch)
            def _run_ca(i: int) -> float:
                xt = torch.from_numpy((x_seq[i] - mu) / sd).view(1, 1, k_ch)
                ye, yb, ph = m.encode_ca3(xt)
                return step_ca_numba(
                    ye[0, 0].numpy().astype(np.float64), yb[0, 0].numpy().astype(np.float64), ph[0, 0].numpy().astype(np.float64),
                    e2, vd2, q2, w2, b2, lam_d, 0.8, lam_e, eta_v, th_v, 0.002, 2.5, mu_d, w_d,
                )
            results.append({"setting": tag, "K": k_ch, "model": "CA_NeuralBTSP", **_bench(_run_ca)})

        w_nl, b_nl = np.zeros((k_ch, k_ch)), np.zeros(k_ch)
        def _run_nlms(i: int) -> float:
            yt = np.arcsinh(((x_seq[i] - mu) / sd).astype(np.float64))
            return step_nlms_numba(yt, w_nl, b_nl, 0.15, mu_d, w_d)
        results.append({"setting": tag, "K": k_ch, "model": "OnlineLOO_NLMS", **_bench(_run_nlms)})

        w_rl, p_rl = np.zeros((k_ch, k_ch)), np.broadcast_to(np.eye(k_ch), (k_ch, k_ch, k_ch)).copy()
        def _run_rls(i: int) -> float:
            yt = np.arcsinh(((x_seq[i] - mu) / sd).astype(np.float64))
            return step_rls_numba(yt, w_rl, p_rl, 0.995, mu_d, w_d)
        results.append({"setting": tag, "K": k_ch, "model": "OnlineLOO_RLS", **_bench(_run_rls)})

    out_path = REP / "btsp_r2_single_step_latency.json"
    atomic_write_json({"n_warmup": n_warmup, "n_steps": n_steps, "torch_threads": 1, "device": "cpu", "results": results}, out_path)
    for r in results:
        print(f"[LATENCY] {r['setting']:8s} {r['model']:16s} median={r['median_us']:7.1f} us  p95={r['p95_us']:7.1f} us  p99={r['p99_us']:7.1f} us", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Second-Pass IEEE TNNLS Audit Follow-Up Experiments.")
    ap.add_argument("--phases", nargs="+", choices=("hsig_clip_casingle", "adapt_z", "hai_diag", "latency"), default=["latency", "hsig_clip_casingle"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-rls", action="store_true")
    args = ap.parse_args(argv)

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        numba.set_num_threads(min(args.threads, int(numba.config.NUMBA_NUM_THREADS)))
    for ph in args.phases:
        if ph == "latency":
            run_latency_bench()
        elif ph == "hsig_clip_casingle":
            run_hsig_clip_casingle(args.seeds, limit=args.limit)
        elif ph == "adapt_z":
            run_adapt_z(args.seeds, limit=args.limit)
        elif ph == "hai_diag":
            run_hai_diag(include_rls=not args.skip_rls)


if __name__ == "__main__":
    main()
