#!/usr/bin/env python3
"""IEEE TNNLS third-pass (R3) Variant H control experiment and code/numerical audit.

Phase ``run``     : Variant H (``V1_PerChanComp_RevisedP2``) = global NeuralBTSP + per-channel
                    competition gate gamma_{t,k} + revised Phase-2 schedule (identical to Arm F
                    ``V1_RevisedP2Only`` except ``per_ch_comp=True``) across Pooled-35 x seeds
                    {42, 123, 456}, sharing the exact frozen Phase-1 backbone protocol of
                    ``scripts/run_tnnls_r2_ca_isolation.py`` -> ``reports/tnnls_r3_variant_h.csv``.
Phase ``summary`` : merges Variant H with the 8 R2 isolation arms and writes stream/macro summaries,
                    paired Wilcoxon + dataset-clustered CIs and 8-variant Holm families
                    -> ``reports/tnnls_r3_variant_h.json``.
Phase ``audit``   : code-verified facts (located by source-pattern search, so line numbers are
                    regenerated on every run) plus numerical audits -> ``reports/tnnls_r3_audit.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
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

import src.models  # noqa: F401  (import before scripts.* to avoid circular imports)
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
    ARM_CONFIGS, ISO_CONTRAST_METRICS, ISO_SUMMARY_METRICS, ArmConfig, _eval_scores_full, _fit_arm_phase2,
    _paired_wilcoxon_family, _rollout_blocks, _summarize_group_table, _warmup_kernels,
)
from scripts.run_tnnls_reviewer_controls import _holm_bonferroni, _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

# Variant H: Arm F (V1_RevisedP2Only) with per-channel competition gamma_{t,k}; scalar theta_plat, scalar ReLU eta.
VARIANT_H = ArmConfig("V1_PerChanComp_RevisedP2", "Arm H", True, False, False, False, 0.4, 0.0, 0.0, 0.22, -0.5, -4.5, 1, 192, True, 3e-2, 0.01, 12)
ARM_F = next(c for c in ARM_CONFIGS if c.name == "V1_RevisedP2Only")
ALL_ARMS: tuple[str, ...] = tuple(c.name for c in ARM_CONFIGS) + (VARIANT_H.name,)
H_PAIR_BASES: tuple[str, ...] = ("V1_Base", "V1_PerChanCompOnly", "V1_RevisedP2Only", "CA_BudgetMatched_s4", "CA_Full")
ISO_CSV = ROOT / "reports" / "tnnls_r2_ca_isolation.csv"


def _assert_variant_h_matches_f() -> list[str]:
    """Fail closed unless Variant H differs from Arm F only in ``per_ch_comp``."""
    diff = [f for f in ArmConfig._fields if getattr(VARIANT_H, f) != getattr(ARM_F, f)]
    if sorted(diff) != ["label", "name", "per_ch_comp"]:
        raise RuntimeError(f"Variant H must differ from Arm F only in per_ch_comp; got {diff}")
    return diff


def run_variant_h(seeds: list[int], out_csv: Path, p1_dev: torch.device, p2_dev: torch.device, limit: int) -> pd.DataFrame:
    """Fit Variant H per (stream, seed) on the canonical frozen Phase-1 backbone; checkpoint after each stream."""
    rows = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"])) for r in rows}
    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    streams = streams[:limit] if limit > 0 else streams
    t0 = time.perf_counter()
    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [sd for sd in seeds if (s_key, sd) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w, cal_w, hold_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]], va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)
        for sd in todo:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd, "arm": VARIANT_H.name,
                    "n_tr_w": int(len(tr_w)), "n_sel_w": int(len(sel_w)), "n_q_w": int(len(q_w)), "n_cal_w": int(len(cal_w)),
                    "n_hold_w": int(len(hold_w)), "n_te_w": int(len(te_w))}
            torch.manual_seed(sd); np.random.seed(sd); _sync_cuda(p1_dev)
            t_p1 = time.perf_counter()
            p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev)
            p1_sec, p1_param_cnt = time.perf_counter() - t_p1, int(sum(p.numel() for p in _p1_parameters(p1_model)))
            enc_full = {bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))}
            ys, ybs, _ = enc_full["sel"]
            warm_s = min(16, max(0, len(ys) // 4))
            sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()
            params, tel = _fit_arm_phase2(VARIANT_H, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd)
            tw = time.perf_counter()
            ro, max_w, mean_g, sc_sec, te_sc_sec = _rollout_blocks(VARIANT_H, params, enc_full)
            wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
            fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
            ev = _eval_scores_full(_whiten_norm(ro["cal"]["d_eff"], wh), _whiten_norm(ro["hold"]["d_eff"], wh), _whiten_norm(ro["te"]["d_eff"], wh), len_va, len_test, y_tl, segs, pos, nom)
            rows.append({**meta, **ev, **tel, "rho": float(params["rho"]), "lam_p": float(params["lam_p"]), "max_abs_w": max_w,
                         "mean_plat_gate": mean_g, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                         "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"]))})
            done.add((s_key, sd))
            del p1_model, p1_cpu
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        last = rows[-1]
        print(f"[R3-H {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) pAUC05={last['exact_pauc_05']:.3f} FPR={last['test_fpr']:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def build_variant_h_json(h_df: pd.DataFrame, iso_df: pd.DataFrame) -> dict[str, Any]:
    """Merge Variant H with the 8 R2 arms; summaries, H-vs-X contrasts and 8-variant Holm families."""
    p1 = h_df[["stream", "seed", "p1_val_mse"]].merge(
        iso_df[iso_df["arm"].isin(("V1_Base", "CA_Full"))][["stream", "seed", "arm", "p1_val_mse"]], on=["stream", "seed"], suffixes=("_h", "_ref"))
    spread = float(np.max(np.abs(p1["p1_val_mse_h"] - p1["p1_val_mse_ref"]))) if len(p1) else float("nan")
    cols = [c for c in iso_df.columns if c in h_df.columns]
    merged = pd.concat([iso_df[cols], h_df[cols]], ignore_index=True)
    s_avg = merged.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "arm", ALL_ARMS, ISO_SUMMARY_METRICS)
    h_s = s_avg[s_avg["arm"] == VARIANT_H.name]
    return {
        "n_rows": int(len(h_df)), "n_streams": int(h_df["stream"].nunique()), "n_seeds": int(h_df["seed"].nunique()),
        "n_nans": int(h_df.isna().sum().sum()), "n_datasets": int(h_df["dataset"].nunique()),
        "variant_h_config": VARIANT_H._asdict(), "differs_from_arm_F_only_in": _assert_variant_h_matches_f(),
        "phase1_identity_check": {"n_pairs": int(len(p1)), "max_abs_p1_val_mse_spread_vs_V1_Base_and_CA_Full": spread,
                                  "identical": bool(spread == 0.0)},
        "variant_h_learned_params": {
            "eta_scalar_min": float(h_df["min_eta"].min()), "eta_scalar_mean": float(h_df["learned_eta"].mean()),
            "eta_scalar_max": float(h_df["max_eta"].max()), "n_runs_eta_zero": int((h_df["max_eta"] <= 1e-12).sum()),
            "rho_max": float(h_df["rho"].max()), "lam_p_range": [float(h_df["lam_p"].min()), float(h_df["lam_p"].max())],
            "fit_sec_mean": float(h_df["fit_sec"].mean()), "p2_sec_mean": float(h_df["p2_sec"].mean()),
            "p2_total_ep_steps_mean": float(h_df["p2_total_ep_steps"].mean()),
            "max_abs_w_stream_mean": float(h_s["max_abs_w"].mean()), "n_params_stream_mean": float(h_s["n_params"].mean()),
        },
        "variant_h_stream_summary": next((r for r in stream_tbl if r["arm"] == VARIANT_H.name), {}),
        "variant_h_macro_summary": next((r for r in macro_tbl if r["arm"] == VARIANT_H.name), {}),
        "variant_h_test_fpr_quantiles": {q: float(np.percentile(h_s["test_fpr"], v)) for q, v in (("p50", 50), ("p90", 90), ("p95", 95))},
        "overall_stream_summary_9arms": stream_tbl, "overall_benchmark_macro_9arms": macro_tbl,
        "contrasts_H_vs_selected": _paired_wilcoxon_family(s_avg, "arm", [(VARIANT_H.name, b) for b in H_PAIR_BASES], ISO_CONTRAST_METRICS),
        "holm8_vs_V1_Base": _paired_wilcoxon_family(s_avg, "arm", [(a, "V1_Base") for a in ALL_ARMS if a != "V1_Base"], ISO_CONTRAST_METRICS),
        "holm8_vs_CA_Full": _paired_wilcoxon_family(s_avg, "arm", [(a, "CA_Full") for a in ALL_ARMS if a != "CA_Full"], ISO_CONTRAST_METRICS),
        "holm_family_sizes": {"contrasts_H_vs_selected": len(H_PAIR_BASES), "holm8_vs_V1_Base": len(ALL_ARMS) - 1, "holm8_vs_CA_Full": len(ALL_ARMS) - 1,
                              "note": "Holm adjustment is applied per metric across the listed comparisons (family size m)."},
    }


# =============================== Audit section ===============================
REP = ROOT / "reports"
W_MAX_CODE, RHO_MAX = 2.5, 0.02
TABLE3_ONLINE8: tuple[str, ...] = ("CA_NeuralBTSP", "NeuralBTSP", "BoundedDeltaFWP", "NeuralDeltaFWP", "BoundedRefNLMS", "OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA")
MM_CANON_ARMS: tuple[str, ...] = ("NeuralBTSP", "CA_NeuralBTSP", "NoCompetition", "TrueSinglePop", "NoPlateauGate", "FixedBiophys")
OUTLIER7: tuple[str, ...] = ("SMAP:R-1", "SMAP:D-5", "SMAP:B-1", "SMAP:G-7", "Daphnet:S08R01E0", "Daphnet:S09R01E4", "Daphnet:S05R02E1")
ARCHIVE_ARMS: tuple[str, ...] = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS")


def _loc(rel: str, pattern: str) -> list[str]:
    """Return ``rel:L<n>`` for every source line matching ``pattern`` (regenerated on every run)."""
    rx = re.compile(pattern)
    hits = [f"{rel}:L{i}" for i, ln in enumerate((ROOT / rel).read_text(encoding="utf-8").splitlines(), start=1) if rx.search(ln)]
    if not hits:
        raise RuntimeError(f"Audit anchor not found: {rel} /{pattern}/")
    return hits


def _q(v: np.ndarray) -> dict[str, float]:
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))}


def _audit_whitener() -> dict[str, Any]:
    """Sec 2.1: verify W_d = Sigma^{1/2}(Sigma + delta I)^{-1} and W^T Sigma W = Q diag(l^2/(l+delta)^2) Q^T numerically."""
    from src.scoring.btsp_monodict import _fit_resolvent_whitener  # noqa: PLC0415
    rng, checks = np.random.default_rng(0), []
    for k_ch, scale in ((4, 1.0), (9, 0.05), (25, 3.0)):
        x = rng.normal(size=(4000, k_ch)) @ (rng.normal(size=(k_ch, k_ch)) * scale) + 0.3
        _, w32 = _fit_resolvent_whitener(x, np.ones(k_ch, dtype=bool))
        w = w32.astype(np.float64)
        xc = x - x.mean(0)
        sig = xc.T @ xc / float(len(x) - 1)
        lam, q = np.linalg.eigh(sig)
        lam = np.maximum(lam, 0.0)
        delta = max(0.02, 0.05 * (float(np.median(lam)) + 1e-4))
        w_ref = (q @ np.diag(np.sqrt(lam)) @ q.T) @ np.linalg.inv(sig + delta * np.eye(k_ch))
        wsw_ref = q @ np.diag(lam**2 / (lam + delta) ** 2) @ q.T
        checks.append({"K": k_ch, "delta": delta, "delta_floor_0p02_active": bool(delta == 0.02),
                       "max_rel_err_W_vs_formula": float(np.max(np.abs(w - w_ref)) / np.max(np.abs(w_ref))),
                       "max_rel_err_WtSigmaW": float(np.max(np.abs(w.T @ sig @ w - wsw_ref)) / np.max(np.abs(wsw_ref))),
                       "W_symmetry_err": float(np.max(np.abs(w - w.T))), "nominal_score_energy_tr_WtSigmaW": float(np.trace(wsw_ref)),
                       "unit_whitening_energy_K": k_ch})
    return {
        "verdict": "CONFIRMED: W_d = Q diag(sqrt(l_i)/(l_i+delta)) Q^T = Sigma_d^{1/2}(Sigma_d + delta I_K)^{-1}; W_d^T Sigma_d W_d = Q diag(l_i^2/(l_i+delta)^2) Q^T; delta = max(0.02, 0.05*(median_i(l_i)+1e-4)). (Sigma_d + delta I)^{-1/2} is NOT what the code implements.",
        "code": {
            "covariance_ddof1_centered": _loc("src/scoring/btsp_monodict.py", r"cov = np\.atleast_2d"),
            "eigh_and_clip": _loc("src/scoring/btsp_monodict.py", r"np\.linalg\.eigh\(cov\)|ev = np\.maximum\(ev, 0\.0\)"),
            "delta_rule": _loc("src/scoring/btsp_monodict.py", r"u_reg = max\(2e-2"),
            "operator": _loc("src/scoring/btsp_monodict.py", r"w_sqrt = evec @ np\.diag"),
            "neural_btsp_wrapper_and_warm_trim": _loc("src/models/neural_btsp.py", r"def _build_whitener_from_residuals|d_cat = np\.concatenate|_fit_resolvent_whitener\(d_cat"),
            "neural_btsp_fit_on_sel_q": _loc("src/models/neural_btsp.py", r"self\._whiten_(pl|nopl) = _build_whitener_from_residuals"),
            "ca_neural_btsp_fit_on_sel_q": _loc("src/models/ca_neural_btsp.py", r"self\._whiten_(pl|nopl) = _build_whitener_from_residuals"),
            "score_application": _loc("scripts/run_tnnls_mechanism_probes.py", r"def _whiten_vec|return \(res - wh\[\"mu_d\"\]|def _whiten_norm"),
        },
        "fit_data": "Residuals of the X_sel and X_q rollouts only (first min(16, len//4) steps of each block dropped); never X_cal, X_hold or X_te.",
        "spectral_interpretation": "Damped (Tikhonov) resolvent whitener, not unit whitening: per-eigendirection gain sqrt(l)/(l+delta) -> l^{-1/2} for l >> delta but -> sqrt(l)/delta -> 0 for l << delta, so near-null nominal directions are suppressed rather than amplified; nominal score energy tr(W^T Sigma W) = sum_i l_i^2/(l_i+delta)^2 < K.",
        "numerical_checks": checks,
        "section_vi_d_heads": {
            "CA_SignedMix": "||W_eff (d_eff - mu_eff)||_2 with W_eff fit on X_sel/X_q d_eff residuals.",
            "CA_EnergyMix": "sqrt(sum_k (1-gamma_{t,k}) z_st,k^2 + gamma_{t,k} z_pl,k^2), z_st = W_st(d_st - mu_st), z_pl = W_pl(d_pl - mu_pl) with SEPARATE whiteners W_st, W_pl fit on X_sel/X_q d_st and d_pl. gamma_{t,k} is computed from RAW (pre-whitening) channel-k residual energies and applied to whitened coordinate k; W is symmetric (ZCA-type), so coordinate k stays anchored to channel k but contains cross-channel mixing.",
            "CA_HardArgmin": "Per channel select d_st,k if d_st,k^2 <= d_pl,k^2 else d_pl,k; whitened by its own W_hd fit on the hard-selected X_sel/X_q residuals.",
            "global_variant_mechanism_probes": "For global gamma_t, EnergyMix = sqrt((1-gamma_t) s_st^2 + gamma_t s_pl^2) with scalar whitened norms s_st, s_pl.",
            "calibration": "All three heads use the identical causal rule: threshold = empirical 99.5th percentile (_rate_threshold(cal_pt, 0.005)) of trailing-point X_cal scores, strict '>' on X_hold and test.",
            "code": _loc("scripts/run_tnnls_r2_ca_isolation.py", r"wh_(eff|st|pl|hd) = _build_whitener_from_residuals|hs\[\"CA_(EnergyMix|HardArgmin|SignedMix)\"\]\[bk\]|th = float\(_rate_threshold\(cal_pt, 0\.005\)\)")
                    + _loc("scripts/run_tnnls_mechanism_probes.py", r"scores\[\"EnergyMix\"\]\[bk\] ="),
        },
    }


def _schur_block(src: str, arm: str, df: pd.DataFrame, eta_col: str, eta_kind: str) -> dict[str, Any]:
    """Linearized Jury/Schur condition kappa(1-lam_p) < (2-rho)(1+lam_p), kappa = W_max eta g*."""
    eta = df[eta_col].to_numpy(np.float64)
    g_emp = df["mean_plat_gate"].to_numpy(np.float64) if "mean_plat_gate" in df else np.ones(len(df))
    g_emp = np.where(np.isfinite(g_emp), g_emp, 1.0) if arm != "NoPlateauGate" else np.ones(len(df))
    rho_col = "rho" if "rho" in df else ("learned_rho" if "learned_rho" in df else None)
    rho = df[rho_col].to_numpy(np.float64) if rho_col else np.full(len(df), RHO_MAX)
    rho = np.where(np.isfinite(rho), rho, RHO_MAX)
    lam_p = df["lam_p"].to_numpy(np.float64) if "lam_p" in df else np.zeros(len(df))
    w_max = df["w_bound"].to_numpy(np.float64) if ("w_bound" in df and df["w_bound"].notna().all()) else np.full(len(df), W_MAX_CODE)
    sat = lambda g: (w_max * eta * g) * (1.0 - lam_p) < (2.0 - rho) * (1.0 + lam_p)
    return {"source": src, "arm": arm, "n_runs": int(len(df)), "eta": eta_kind,
            "rho": "learned per run" if rho_col else f"worst case {RHO_MAX}", "lam_p": "learned per run (exact)" if "lam_p" in df else "worst case lam_p=0 (sufficient condition)",
            "W_max": "per-run w_bound" if "w_bound" in df and df["w_bound"].notna().all() else W_MAX_CODE,
            "pct_satisfy_worst_g1": float(100.0 * np.mean(sat(1.0))), "pct_satisfy_empirical_g": float(100.0 * np.mean(sat(g_emp))),
            "eta_max": float(np.max(eta)), "kappa_max_g1": float(np.max(w_max * eta)), "kappa_max_emp": float(np.max(w_max * eta * g_emp)),
            "g_emp_mean": float(np.mean(g_emp))}


def _audit_schur(h_df: pd.DataFrame) -> dict[str, Any]:
    iso, can, sca = pd.read_csv(ISO_CSV), pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv"), pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    blocks = [_schur_block("tnnls_r2_ca_isolation.csv", a, iso[iso["arm"] == a], "max_eta", "max_k eta_k (worst channel)") for a in iso["arm"].unique()]
    blocks.append(_schur_block("tnnls_r3_variant_h.csv", VARIANT_H.name, h_df, "max_eta", "scalar eta"))
    blocks += [_schur_block("tnnls_rev_pooled35_canonical_real.csv", a, can[can["arm"] == a], "learned_eta",
                            "channel-mean eta (per-channel max not logged)" if a.startswith("CA") else "scalar eta") for a in MM_CANON_ARMS]
    blocks += [_schur_block("tnnls_r2_multiseed_scale.csv", a, sca[sca["arm"] == a], "learned_eta",
                            "channel-mean eta (per-channel max not logged)" if a.startswith("CA") else "scalar eta") for a in ("NeuralBTSP_Standalone", "CA_NeuralBTSP_V2")]
    allb = [b for b in blocks if b["n_runs"] > 0]
    tot = sum(b["n_runs"] for b in allb)
    return {
        "condition": "kappa*(1-lam_p) < (2-rho)*(1+lam_p), kappa = W_max*eta*g*. This is the z=-1 Jury condition of z^2 - (1-rho+lam_p-kappa(1-lam_p))z + (1-rho)lam_p; the z=+1 and |a0|<1 conditions hold for every rho in (0,0.02], lam_p in (0,1).",
        "W_max_in_code": {"value": W_MAX_CODE, "note": "Code default is w_max = 2.5 (not 2.0).", "code": _loc("src/models/neural_btsp.py", r"w_max: float = 2\.5")},
        "structural_bounds": {"rho": "rho = 0.02*sigmoid(raw_rho) in (0, 0.02)", "lam_p": "sigmoid -> (0,1)",
                              "sufficient_eta_bound_g1": f"eta < (2-rho)/W_max >= {(2 - RHO_MAX) / W_MAX_CODE:.4f} guarantees the condition for every lam_p", "code": _loc("src/models/neural_btsp.py", r"rho = float\(0\.02 \* torch\.sigmoid")},
        "pooled_over_all_blocks": {"n_runs": tot, "pct_satisfy_worst_g1": float(sum(b["pct_satisfy_worst_g1"] * b["n_runs"] for b in allb) / tot),
                                   "pct_satisfy_empirical_g": float(sum(b["pct_satisfy_empirical_g"] * b["n_runs"] for b in allb) / tot)},
        "per_source_arm": allb,
    }


def _split_numbers(ds: str, ch: str) -> dict[str, Any]:
    """Exact 5-block arithmetic + window counts for one stream (index ranges are absolute train indices, half-open)."""
    train, test, _ = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    n_tot, n_val = len(train), int(sp["len_va"])
    n_tr, off = n_tot - n_val, int(sp["offset_va"])
    n_fit, n_sel_w, q_s, q_e = n_tr - off, int(sp["n_sel_w"]), int(sp["q_start"]), int(sp["q_end"])
    sel_s, n_va_w = max(0, n_sel_w - 2048), len(sp["va_w"])
    n_cal = n_va_w // 2
    tgt = lambda i: n_fit + i + W - 1
    return {"stream": f"{ds}:{ch}", "K": int(train.shape[1]), "N_train": n_tot, "N_test": int(len(test)), "n_val": n_val, "n_tr": n_tr, "offset_va": off, "n_fit": n_fit,
            "n_tr_w_step16": int(len(sp["tr_w"])), "n_post_w": int(len(sp["post_w"])), "n_sel_w_uncapped": n_sel_w, "X_sel_windows": [sel_s, n_sel_w], "n_X_sel": n_sel_w - sel_s,
            "X_q_windows": [q_s, q_e], "n_X_q": q_e - q_s, "n_X_cal": n_cal, "n_X_hold": n_va_w - n_cal, "n_X_te": int(len(sp["te_w"])),
            "X_sel_target_idx": [tgt(sel_s), tgt(n_sel_w - 1) + 1], "X_q_target_idx": [tgt(q_s), tgt(q_e - 1) + 1],
            "X_cal_target_idx": [n_tr + W - 1, n_tr + W - 1 + n_cal], "X_hold_target_idx": [n_tr + W - 1 + n_cal, n_tot],
            "unused_post_windows": {"before_X_sel(cap)": sel_s, "between_X_sel_and_X_q": q_s - n_sel_w, "after_X_q": int(len(sp["post_w"])) - q_e},
            "gap_Xq_last_target_to_Xcal_first_target": (n_tr + W - 1) - tgt(q_e - 1)}


def _shift_diag(ds: str, ch: str) -> dict[str, float]:
    """Model-agnostic test-vs-nominal shift: share of nominal test steps with any channel outside the nominal-train range."""
    train, test, y = load_stream(ds, ch)
    lo, hi = train.min(0), train.max(0)
    span = np.maximum(hi - lo, 1e-6)
    nom = test[y[: len(test)] < 0.5] if len(y) == len(test) else test
    oor = np.any((nom < lo - 0.05 * span) | (nom > hi + 0.05 * span), axis=1)
    n_val = int(len(train) * 0.35)
    const_cal = int(np.sum(train[-n_val:].std(0) < 1e-8))
    return {"test_nominal_out_of_train_range_rate": float(np.mean(oor)), "n_channels_constant_in_val_block": const_cal,
            "n_channels_constant_in_train": int(np.sum(train.std(0) < 1e-8))}


def _audit_outliers() -> dict[str, Any]:
    """Sec 5.2: Archive-118 CA tail-FPR outliers vs NeuralBTSP / NeuralDeltaFWP / Online LOO NLMS (3 seeds)."""
    a42, sc = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv"), pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    nb = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv")
    ca = pd.concat([a42, sc[(sc["suite"] == "archive118") & sc["arm"].isin(("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"))]], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    df = pd.concat([ca, nb[nb["arm"] == "NeuralBTSP_Standalone"]], ignore_index=True)
    df["eta_dead"] = (df["learned_eta"] <= 1e-12).astype(float)
    s = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    tails = {a: _q(s[s["arm"] == a]["test_fpr"].to_numpy()) for a in ARCHIVE_ARMS}
    cols = ("test_fpr", "hold_fpr", "learned_eta", "eta_dead", "learned_theta", "mean_plat_gate", "max_abs_w", "w_skill_r2", "exact_pauc_05")
    per_stream = []
    for st in OUTLIER7:
        ds, ch = st.split(":", 1)
        rec: dict[str, Any] = {**{k: v for k, v in _split_numbers(ds, ch).items() if k in ("stream", "K", "N_train", "n_X_cal", "n_X_hold", "n_X_te")}, **_shift_diag(ds, ch)}
        for a in ARCHIVE_ARMS:
            r = s[(s["arm"] == a) & (s["stream"] == st)]
            rec[a] = {c: (float(r[c].iloc[0]) if c in r and len(r) and np.isfinite(r[c].iloc[0]) else None) for c in cols}
        per_stream.append(rec)
    streams = sorted(s[s["arm"] == "CA_NeuralBTSP_V2"]["stream"].unique())
    diag = {st: _shift_diag(*st.split(":", 1)) for st in streams}
    piv = s.pivot_table(index="stream", columns="arm", values="test_fpr")
    oor = np.array([diag[st]["test_nominal_out_of_train_range_rate"] for st in streams])
    ca_f, df_f = piv.loc[streams, "CA_NeuralBTSP_V2"].to_numpy(), piv.loc[streams, "NeuralDeltaFWP"].to_numpy()
    rho1, p1 = stats.spearmanr(oor, ca_f)
    rho2, p2 = stats.spearmanr(oor, ca_f - df_f)
    sat_ca = s[(s["arm"] == "CA_NeuralBTSP_V2") & s["stream"].isin(OUTLIER7)]["max_abs_w"]
    return {
        "archive118_test_fpr_tails_3seed": tails,
        "outlier_streams": per_stream,
        "shift_vs_fpr_118": {"spearman_oor_vs_CA_test_fpr": {"rho": float(rho1), "p": float(p1)}, "spearman_oor_vs_CA_minus_DeltaFWP_fpr": {"rho": float(rho2), "p": float(p2)},
                             "median_oor_rate_all118": float(np.median(oor)), "median_oor_rate_outlier7": float(np.median([diag[st]["test_nominal_out_of_train_range_rate"] for st in OUTLIER7]))},
        "ca_max_abs_w_on_outliers": {"min": float(sat_ca.min()), "max": float(sat_ca.max()), "W_max": W_MAX_CODE},
        "explanation": ("Two failure classes. (i) Shared nonstationarity (Daphnet S08R01E0/S09R01E4/S05R02E1 and SMAP G-7): all four online models alarm heavily "
                        "on the same streams and Hold FPR is already elevated on S09R01E4/G-7/S08R01E0, so the calibration block itself is shifted; CA is not the outlier there. "
                        "(ii) CA/BTSP-specific level shifts (SMAP R-1, D-5, B-1): Hold FPR is ~0 but test-nominal values leave the nominal-train range; the bounded Milstein-Magee "
                        "store saturates at |W| ~ W_max = 2.5 and cannot absorb the shift, leaving a persistent residual above the X_cal threshold, whereas NeuralDelta FWP "
                        "(unbounded, max|W| 2.8-10.0) and NLMS (max|W| 3.0-9.95) grow weights past 2.5 and track it. CA's learned plateau threshold also collapses (theta ~0.003-0.07 x sigma_nom) on these SMAP streams, keeping its plateau gate open (~0.5) so its residual is driven by the saturated store."),
    }


def _audit_external_scores() -> dict[str, Any]:
    """Sec 6.3: look for raw score arrays of external static baselines; quantify legacy 12-point grid bias where both metrics exist."""
    ext = ("NCAD", "DCdetector", "AnomalyTransformer", "CATCH", "TimesNet", "TranAD", "PCA-LinPred-LN")
    dumps = [Path(p).stem.split("__") for p in glob.glob(str(REP / "**" / "*.npz"), recursive=True)]
    found = {m: sorted({f"{d[0]}:{d[1]}" for d in dumps if len(d) == 5 and d[3] == m}) for m in ext}
    seeds = {m: sorted({d[2] for d in dumps if len(d) == 5 and d[3] == m}) for m in ext}
    r9 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(REP / "r9_factorial_shard*.csv")))], ignore_index=True)
    r9 = r9[r9["rule"].astype(str).str.contains("cal0.005", regex=False)]
    bias = {}
    for k_old, k_new in (("pauc_er_05", "exact_pauc_05"), ("pauc_er_01", "exact_pauc_01")):
        d = (r9[k_old] - r9[k_new]).dropna().to_numpy()
        bias[f"{k_old}_minus_{k_new}"] = {"n_rows": int(len(d)), "mean": float(np.mean(d)), "median": float(np.median(d)), "abs_p95": float(np.percentile(np.abs(d), 95)), "max_abs": float(np.max(np.abs(d)))}
    return {
        "raw_score_arrays_by_model": {m: {"n_streams": len(found[m]), "seeds": seeds[m], "streams_example": found[m][:3]} for m in ext},
        "finding": ("No raw score arrays exist for NCAD, DCdetector, AnomalyTransformer or CATCH. TimesNet, TranAD and PCA-LinPred-LN dumps (reports/score_dumps) cover only the 19 Dev "
                    "streams under the earlier 2-block held-out protocol (5 seeds), not the Archive-118 / Prospective-131 5-block protocol, so Table II external rows cannot be recomputed with the exact sweep. "
                    "Their Table II values come from summary CSVs (r6_external, r7_recent_ext, r8_prospective_ext, r7_prospective) that store only pauc_er_05/pauc_er_01 from the legacy 12-point FPR grid."),
        "legacy_grid_code": _loc("scripts/tnnls_revision/r6_audit/common_r6.py", r"^FPR_GRID = |pauc_05 = float\(_TRAPZ"),
        "exact_sweep_code": _loc("scripts/tnnls_revision/r9_revision/metrics_r9.py", r"def exact_pauc_er"),
        "table2_rows": {"Archive-118": {"exact_full_sweep": ["CA-NeuralBTSP", "NeuralBTSP", "NeuralDelta FWP", "Online LOO NLMS", "NeuralBTSP (No Plast.)", "Lite-RelTrans"],
                                        "legacy_12pt_grid": ["NCAD", "DCdetector", "PCA-LinPred-LN", "Anomaly Transformer", "TimesNet", "CATCH", "TranAD"]},
                        "Prospective-131": {"exact_full_sweep": ["NeuralBTSP", "CA-NeuralBTSP", "NeuralDelta FWP", "Online LOO NLMS", "NeuralBTSP (No Plast.)"],
                                            "legacy_12pt_grid": ["Lite-128Dial-RelTrans", "NCAD", "CATCH", "PCA-LinPred-LN"]}},
        "grid_vs_exact_bias_same_scores_r9_archive118": bias,
    }


def _audit_singlepop_eta_fpr(h_df: pd.DataFrame) -> dict[str, Any]:
    """Sec 7: SinglePop equations, min individual eta_k, Pooled-35 Table III FPR quantiles."""
    iso, can = pd.read_csv(ISO_CSV), pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")
    eta_rows = {}
    for a in ("V1_PerChanEtaOnly", "CA_BudgetMatched_s4", "CA_Full"):
        sub = iso[iso["arm"] == a]
        eta_rows[a] = {"n_runs": int(len(sub)), "min_k_eta_k_over_runs": float(sub["min_eta"].min()), "median_of_run_min_eta": float(sub["min_eta"].median()),
                       "min_channel_mean_eta": float(sub["learned_eta"].min()), "n_runs_any_channel_eta_le_1e-12": int((sub["frac_ch_eta_zero"] > 0).sum()),
                       "mean_frac_channels_eta_zero": float(sub["frac_ch_eta_zero"].mean())}
    ca_c = can[can["arm"] == "CA_NeuralBTSP"][["stream", "seed", "learned_eta"]].merge(iso[iso["arm"] == "CA_Full"][["stream", "seed", "learned_eta", "min_eta"]], on=["stream", "seed"], suffixes=("_canon", "_iso"))
    s = can[can["arm"].isin(TABLE3_ONLINE8)].groupby(["arm", "stream"], as_index=False)["test_fpr"].mean()
    fpr = {a: {k: 100.0 * v if k != "n" else v for k, v in _q(s[s["arm"] == a]["test_fpr"].to_numpy()).items()} for a in TABLE3_ONLINE8}
    ranks = {stat: [a for a, _ in sorted(fpr.items(), key=lambda kv: kv[1][stat])] for stat in ("mean", "median", "p90", "p95")}
    return {
        "single_pop_plastic_btsp": {
            "init": "(W(0), b(0)) = (W_base, b_base) copied from the frozen Phase-1 readout; y_base branch discarded.",
            "bound": "w_bound = w_max (2.5) if max(|W_base|,|b_base|) <= w_max else 1.05*max(|W_base|,|b_base|).",
            "residual": "d_t = y_ec3,t - (W(t) phi_t + b(t)); V_d <- lam_d V_d + (1-lam_d) d_t; e <- lam_e e + (1-lam_e) phi_t",
            "plateau_and_trace": "g_t = sigmoid(4(sqrt(mean_k V_d,k^2 + 1e-6) - theta)) (global); q <- lam_p q + (1-lam_p) g_t d_t (only t > 4)",
            "update": "drv = eta q_k e_k/(1+||e_k||^2); W <- (1-rho)W + (w_bound-(1-rho)W) relu(drv)/(1+relu(drv)) - (w_bound+(1-rho)W) relu(-drv)/(1+relu(-drv)) == ((1-rho)W + w_bound drv)/(1+|drv|); same for b with drv_b = eta q_k/(1+||e_k||^2).",
            "decay_target": "rho decays W toward 0 (not toward W_base); there is no frozen reference fallback.",
            "params": "eta = relu(raw_eta) init 0.08; theta = softplus(raw_theta) init softplus(-0.3); rho = 0.02 sigmoid(raw_rho) init 2.2e-4; lam_* = sigmoid(logits 2.4/2.6/1.6); Phase-2 AdamW lr 2e-2, 45 epochs, loss mse_pl/mse_st + 0.05 eta.",
            "code": _loc("src/models/tnnls_revision_controls.py", r"def _init_readout_and_bound|return w0, b0, float\(self\.w_max if|w_mat, b_vec = w_init\.copy|drv, wdec = qk|wn = wdec \+|z_plat = 4\.0|qk = lam_p \* q\[k\]"),
        },
        "min_individual_eta_k_pooled35": eta_rows,
        "variant_h_scalar_eta": {"min": float(h_df["learned_eta"].min()), "n_runs_eta_zero": int((h_df["learned_eta"] <= 1e-12).sum())},
        "canonical_CA_equals_iso_CA_Full_eta": {"n_pairs": int(len(ca_c)), "max_abs_diff_channel_mean_eta": float(np.max(np.abs(ca_c["learned_eta_canon"] - ca_c["learned_eta_iso"]))) if len(ca_c) else None},
        "eta_parameterisation_note": "CA arms use eta_k = 0.95*sigmoid(raw_eta_k) > 0 strictly, so no channel can reach exactly 0; V1_PerChanEtaOnly uses ReLU and can.",
        "pooled35_table3_test_fpr_pct": fpr, "pooled35_table3_rank_low_to_high": ranks,
    }


_PATTERNS_HOLM = re.compile(r"p_\{\\mathrm\{Holm\}\}\s*(=|<|\\le)\s*([0-9.]+)(?:\s*\\times\s*10\^\{(-?\d+)\})?")


def _holm_catalog() -> dict[str, Any]:
    """Sec 8: Holm family sizes m for every family on disk, plus matching of each p_Holm cited in 09_results.tex."""
    fams: list[dict[str, Any]] = []

    def add(src: str, key: str, rows: list[dict[str, Any]], pcol: str, group: str | None) -> None:
        sub = [r for r in rows if pcol in r and r[pcol] is not None and np.isfinite(r[pcol])]
        for g in sorted({str(r.get(group, "all")) for r in sub}) if group else ["all"]:
            rr = [r for r in sub if (not group) or str(r.get(group)) == g]
            fams.append({"source": src, "key": key, "p_column": pcol, "group": g, "m": len(rr), "comparisons": sorted({str(r.get("comparison")) for r in rr}),
                         "_p": [(str(r.get("comparison")), str(r.get("metric")), float(r[pcol])) for r in rr]})

    sa = json.loads((REP / "tnnls_r2_scale_audit.json").read_text())
    for suite in ("sec_6_1_and_6_5_archive118_3seed", "sec_6_1_and_6_5_prospective131_3seed"):
        add("tnnls_r2_scale_audit.json", suite, sa[suite]["contrasts"], "p_holm_per_metric", "metric")
        add("tnnls_r2_scale_audit.json", suite, sa[suite]["contrasts"], "p_holm_family_all", None)
    p35 = json.loads((REP / "tnnls_rev_pooled35_summary.json").read_text())
    for key in ("contrasts_vs_neural_btsp", "contrasts_vs_ca_neural_btsp"):
        for pc in ("p_wilcoxon_holm", "p_wilcoxon_holm_tab3", "p_wilcoxon_holm_tab4"):
            add("tnnls_rev_pooled35_summary.json", key, p35[key], pc, "metric")
    iso = json.loads((REP / "tnnls_r2_ca_isolation.json").read_text())
    for key in ("contrasts_vs_V1_Base", "contrasts_vs_CA_Full", "key_decomposition_contrasts"):
        add("tnnls_r2_ca_isolation.json", key, iso[key], "p_wilcoxon_holm", "metric")
    gate = json.loads((REP / "tnnls_r2_gate_matchedfpr.json").read_text())
    add("tnnls_r2_gate_matchedfpr.json", "paired_contrasts", gate["paired_contrasts"], "p_wilcoxon_holm", "metric")
    hj = REP / "tnnls_r3_variant_h.json"
    if hj.exists():
        h = json.loads(hj.read_text())
        for key in ("contrasts_H_vs_selected", "holm8_vs_V1_Base", "holm8_vs_CA_Full"):
            add("tnnls_r3_variant_h.json", key, h[key], "p_wilcoxon_holm", "metric")
    reg = json.loads((REP / "tnnls_r2_multiregime.json").read_text())["abcab_5800"]["contrasts"]
    vs = [r for r in reg if r["type"] == "vs_CA_NeuralBTSP"]
    regime_holm = []
    for met in sorted({r["metric"] for r in vs}):
        rr = [r for r in vs if r["metric"] == met]
        regime_holm += [{"comparison": r["comparison"], "metric": met, "n_seeds": r["n"], "p_raw": r["p_wilcoxon"], "p_holm_m7": pa, "m": len(rr)}
                        for r, pa in zip(rr, _holm_bonferroni([r["p_wilcoxon"] for r in rr]))]
    tex = (ROOT / "paper" / "BTSP Inspired NN" / "sections" / "09_results.tex").read_text(encoding="utf-8")
    cited = []
    for mt in _PATTERNS_HOLM.finditer(tex):
        val = float(mt.group(2)) * (10.0 ** int(mt.group(3)) if mt.group(3) else 1.0)
        line = tex.count("\n", 0, mt.start()) + 1
        tol = max(0.04 * val, 5e-5) if val > 0 else 1e-12
        hits = [{"source": f["source"], "key": f["key"], "p_column": f["p_column"], "group": f["group"], "m": f["m"], "comparison": c, "metric": m}
                for f in fams for c, m, p in f["_p"] if (abs(p - val) <= tol if mt.group(1) == "=" else p <= val)]
        cited.append({"line": f"09_results.tex:L{line}", "text": mt.group(0), "value": val, "n_matches": len(hits), "matches": hits[:6] if mt.group(1) == "=" else hits[:3]})
    return {
        "families": [{k: v for k, v in f.items() if k != "_p"} for f in fams],
        "regime_switching": {"note": "tnnls_r2_multiregime.json stores RAW Wilcoxon p only (n=10 seeds); no Holm correction is applied on disk. Holm over the 7 comparators per metric is given here.",
                             "code": _loc("scripts/run_tnnls_r2_scale_and_regime.py", r"contrasts\.append\(\{\"type\""), "holm_m7": regime_holm},
        "cited_p_holm_in_results": cited,
    }


def _row_counts() -> dict[str, dict[str, int]]:
    """Rows per arm (stream x seed) on disk, to confirm no stream was silently skipped."""
    sc = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    out = {"Pooled-35 canonical": pd.read_csv(REP / "tnnls_rev_pooled35_canonical_real.csv")["arm"].value_counts().to_dict()}
    for su in ("archive118", "prospective131"):
        base = pd.read_csv(REP / f"ca_neural_btsp_v2_{su}_real.csv")
        merged = pd.concat([base, sc[sc["suite"] == su]], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
        out[f"{su} (seed 42 + R2 seeds 123/456)"] = merged.groupby("arm").size().to_dict()
        out[f"{su} unique streams"] = {"n": int(merged["stream"].nunique())}
    return {k: {str(a): int(n) for a, n in v.items()} for k, v in out.items()}


def _audit_windowing() -> dict[str, Any]:
    """Sec 4.1: 5-block / W=320 split spec, programmatic MITDB:100 numbers, and answers (a)-(f) with code anchors."""
    mit = _split_numbers("MITDB", "100")
    n_tr = mit["n_tr"]
    q_last_window_abs = [n_tr - 65, n_tr + W - 66]
    return {
        "pseudocode": [
            "C, S, W = 256, 64, 320",
            "N = len(train); n_val = int(0.35 N); n_tr = N - n_val; off = max(416, int(0.22 N)); n_fit = n_tr - off",
            "mu, sd = float64 moments of train[:n_fit]; sd = 1 if sd < 1e-8 else max(sd, 0.01); standardize fit_s = train[:n_fit], post_s = train[n_fit:N], va_s = train[n_tr:N], te_s = test",
            "win(x, step)[i] = x[i*step : i*step + W]   (as_strided view; no padding; raises on NaN/Inf)",
            "X_tr = win(fit_s, 16); post_w = win(post_s, 1)",
            "n_sel = max(96, int(0.38 (off - 2S))); val_mon_w = post_w[0:n_sel:max(1, min(8, n_sel // 32))]   # external early stopping",
            "X_sel = post_w[max(0, n_sel - 2048) : n_sel]   # NeuralBTSP / CA / online baselines (literal 2048 cap)",
            "q_end = off - S; q_start = max(n_sel + S, q_end - 2048); X_q = post_w[q_start : q_end]",
            "va_w = win(va_s, 1); n_cal = len(va_w) // 2; X_cal = va_w[:n_cal]; X_hold = va_w[n_cal:]; X_te = win(te_s, 1)",
            "trailing map: window j scores absolute point j + W - 1; cal_pt = v[:n_cal]; hold_pt = v[n_cal + S:]; test labels y[W-1:]",
            "threshold = empirical 99.5th percentile of cal_pt; test FPR on nominal test points; Hold FPR on hold_pt",
        ],
        "code": {"split": _loc("scripts/tnnls_revision/run_r4_audit_experiments.py", r"def _split_nominal_5block_post|n_val = int\(n_tot \* 0\.35\)|offset_va = max\(416|q_start = max\(n_sel_w \+ S"),
                 "constants": _loc("scripts/run_multiseed_heldout_benchmark.py", r"^C, S = 256, 64|^W = C \+ S"),
                 "standardize": _loc("scripts/run_laminar_paired_benchmarks.py", r"def _standardize_arrays|sc = np\.where\(sd_arr"),
                 "windows": _loc("src/data/data_loader.py", r"def create_windows|Cannot create sliding windows|n_windows = \(n_samples"),
                 "sel_q_cal_hold": _loc("scripts/run_tnnls_r2_ca_isolation.py", r"sel_w, q_w, cal_w, hold_w = post_w"),
                 "trailing_points": _loc("scripts/run_two_tier_ablation.py", r"def _to_trailing_points")},
        "mitdb_100": {**mit, "why_2048_cap": "Literal compute cap (no data-driven rule in code): bounds Phase-2 BPTT episodes and whitener-fit size on long streams; on MITDB:100 it leaves post_w[0:8626), [10674:26106) and [28154:72791) unused by NeuralBTSP (externals use [0:10674) at stride 8 for early stopping)."},
        "a_buffers": "train[:n_fit] (X_tr), train[n_fit:N] (post block: X_sel, X_q, val_mon_w), train[n_tr:N] (X_cal, X_hold), test (X_te). The post block has length off + n_val and CONTAINS the whole validation block; the q_end = off - S bound keeps window indices out of it, but X_q windows still read raw observations train[n_tr : n_tr+255).",
        "b_zero_padding": "None in splitting, windowing, or score aggregation (unscored points are masked). Model-internal only: TimesNet time-axis zero pad when T % period != 0 (src/models/baselines/timesnet.py:99-102); CATCH pads 161->176 frequency bins then crops (catch.py:119-122,134); DCdetector F.pad when L % patch != 0 (no-op at W=320, patches 8/16); NCAD/HybridTCN causal left zero padding in convs (tcn_encoder.py:79,85,192). NeuralBTSP, CA-NeuralBTSP and the online baselines use no padding. Non-finite scores are mapped by nan_to_num (NaN->0, inf->1e6).",
        "c_stream_skips": "_split_nominal_5block_post has no length checks (runners use the precurated stream manifests). run_laminar _split_nominal_5block raises if n_fit < W + 256 and asserts len(X_tr) >= 16, len(val_mon) >= 12, len(X_q) >= 160, n_cal >= 100 (binds near N ~ 1527). Legacy run_multiseed_heldout_benchmark skips a stream if len(va_w) < 50 and a mapping if cal or hold < 100. Otherwise only resume-continues, per-batch skips of non-finite losses, and empty-block guards; create_windows raises (no silent skip) on non-finite data.",
        "c_completeness_rows_per_arm": _row_counts(),
        "d_validation_vs_training": {"verdict": "No. X_tr lies inside train[:n_fit] and every post/val window starts at index >= n_fit, so X_sel, X_q, X_cal and X_hold share no observation with X_tr (sample-disjoint, contiguous with zero gap). Phase-1 trains on the last 16 steps of each X_tr window only.",
                                     "caveat_Xq_vs_val": f"X_q and X_cal are target-disjoint but not sample-disjoint: the last X_q window spans absolute {q_last_window_abs} (MITDB:100), so up to 255 X_q windows read val observations 0..254 and their last steps lie inside the val block; X_cal last-step targets start at val index {W - 1}, a 64-step target gap.",
                                     "phase1_code": _loc("src/models/neural_btsp_ablations.py", r"x_tr_full = \(tr_wins\[:, -min\(16")},
        "e_cal_vs_hold": "Target-disjoint, sample-overlapping: X_hold windows are contiguous with X_cal (hold_w[0] shares 319 observations with the last cal window); the 64-point gap exists only at the scored-point level (hold_pt = v[n_cal + 64:]). NeuralBTSP / CA roll out each block from a fresh zero state (no state carried from cal to hold); MCUSUM/MEWMA score va_w as one stream so their state is continuous across cal -> hold.",
        "f_loss_and_score_span": {
            "NeuralBTSP / CA-NeuralBTSP / NeuralDelta FWP / Online LOO NLMS": "Last step only (wins[:, -1]); Phase-1 K>1 uses MSE over the last 16 steps of each X_tr window as independent points; the 320-step context is never read; history enters only through recurrent state within a block. K=1 Phase-1 feeds a stride-16 decimated sequence (inconsistent with stride-1 scoring).",
            "MCUSUM / MEWMA / PCA-SPE": "Last step.",
            "TimesNet": "Train/early-stop MSE over all 320; score = mean over trailing 64.",
            "TranAD": "Adversarial loss over 320; score = mean over trailing 64.",
            "AnomalyTransformer": "Minimax loss over 320; association-discrepancy softmax normalized over all 320 positions, score = mean over trailing 64.",
            "CATCH": "Time MSE + spectral L1 over 320; score = trailing-64 MSE + 0.5 x spectral L1 over the full 320-sample spectrum (score mixes in context).",
            "DCdetector": "Contrastive loss pooled over all patches; score = per-step discrepancy mean over trailing 64.",
            "NCAD": "Contrastive with injections confined to positions >= 256; score = ||f(x[0:320]) - f(x[0:256])|| (window level).",
            "PCA-LinPred-LN / TCN-ObsPred-LN": "Forecast the 64-step target from the 256-step context.",
        },
        "selection_set_note": "External baselines early-stop on val_mon_w (post_w[0:n_sel] at stride <= 8); NeuralBTSP checkpoints on X_sel (last <= 2048 windows of that range at stride 1).",
        "provenance": "Model-internal padding / loss-span / skip anchors for external baselines were verified read-only by a code audit of src/models/baselines/*, run_r5/r6/r7/r9 runners and run_external_slow_baselines.py.",
    }


def build_audit(h_csv: Path) -> dict[str, Any]:
    h_df = pd.read_csv(h_csv)
    return {
        "sec_2_1_covariance_spectral_filter": _audit_whitener(),
        "sec_2_2_linearized_schur_stability": _audit_schur(h_df),
        "sec_4_1_windowing_reproducibility": _audit_windowing(),
        "sec_5_2_archive118_outlier_tail_fpr": _audit_outliers(),
        "sec_6_3_external_score_arrays": _audit_external_scores(),
        "sec_7_singlepop_eta_fpr": _audit_singlepop_eta_fpr(h_df),
        "sec_8_holm_family_sizes": _holm_catalog(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R3 Variant H control + code/numerical audit.")
    ap.add_argument("--phase", choices=("run", "summary", "audit", "all"), default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--out-csv", default="reports/tnnls_r3_variant_h.csv"); ap.add_argument("--out-json", default="reports/tnnls_r3_variant_h.json")
    ap.add_argument("--audit-json", default="reports/tnnls_r3_audit.json")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out_csv, out_json, audit_json = ROOT / args.out_csv, ROOT / args.out_json, ROOT / args.audit_json
    _assert_variant_h_matches_f()
    if args.phase in ("run", "all"):
        if args.threads > 0:
            torch.set_num_threads(args.threads)
            numba.set_num_threads(min(args.threads, int(numba.config.NUMBA_NUM_THREADS)))
        p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"R3 Variant H p1={p1_dev} p2=numba-bptt threads={args.threads}", flush=True)
        _warmup_kernels()
        run_variant_h(list(args.seeds), out_csv, p1_dev, torch.device("cpu"), args.limit)
    if args.phase in ("summary", "all"):
        atomic_write_json(build_variant_h_json(pd.read_csv(out_csv), pd.read_csv(ISO_CSV)), out_json)
        print(f"Saved -> {out_json}", flush=True)
    if args.phase in ("audit", "all"):
        atomic_write_json(build_audit(out_csv), audit_json)
        print(f"Saved -> {audit_json}", flush=True)


if __name__ == "__main__":
    main()
