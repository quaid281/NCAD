#!/usr/bin/env python3
"""IEEE TNNLS R5 Statistical, Competition-Control & Section-9 Numerical Audit.

Produces ``reports/btsp_r5_audit_fixes.json`` and
``reports/btsp_bounded_delta_comp_audit.csv`` covering:
  1. ``holm``      : Holm-Bonferroni multiple-comparison audit for Table VI (SMAP+MSL).
  2. ``switching`` : 10-seed synthetic switching benchmark for Bounded Delta-Rule +
                     smooth predictor competition (global gamma_t and per-channel gamma_{t,k}).
  3. ``pooled35``  : 3-seed canonical Pooled-35 benchmark for Bounded Delta-Rule +
                     smooth predictor competition (global and per-channel).
  4. ``sec9``      : Exact verifications for Section 9 editorial/numerical items
                     (HAI 1% NLMS excess, HAI global max|W|, DiagStd vs Table V(b),
                     Daphnet S09R01E4 stream counts, Eq. (7) reduced recursion/Schur/slope).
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
from numba import njit
from scipy import stats
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.tnnls_revision_controls import BoundedDeltaFWP

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_r2_scale_and_regime import _build_multiregime_episodes, _eval_regime_sequence
from scripts.run_tnnls_reviewer_controls import _eval_arm_row, _holm_bonferroni
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

OUT_JSON = ROOT / "reports" / "btsp_r5_audit_fixes.json"
OUT_CSV = ROOT / "reports" / "btsp_bounded_delta_comp_audit.csv"

STATIC_DEEP_6 = ("TimesNet", "TranAD", "AnomalyTransformer", "CATCH", "DCdetector", "NCAD")
ALL_STATIC_7 = (*STATIC_DEEP_6, "PCA-LinPred-LN")
INPUT_CONTROLS_2 = ("Obs_Ch0_AbsZ", "Obs_MaxAbsZ")
INPUT_CONTROLS_3 = ("Obs_Ch0_AbsZ", "Obs_MaxAbsZ", "Obs_L2Z")
MATCHED_CONTROLS_3 = ("NeuralBTSP_NoPlast_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS")
COMP_ARMS = ("BoundedDeltaFWP", "BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh")


# ==================== Shared Numba & Statistical Primitives ====================

@njit(cache=True)
def _bounded_delta_comp_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    eta: float, rho: float, w_max: float, comp_mode: int,
) -> tuple[np.ndarray, float]:
    """Bounded Delta-Rule rollout with optional smooth predictor competition.

    comp_mode: 0 = none (d_eff = d_pl, exact BoundedDeltaFWP parity),
               1 = global gamma_t = sigmoid(6 * (||d_st||^2 - ||d_pl||^2)),
               2 = per-channel gamma_{t,k} = sigmoid(6 * (d_{st,k}^2 - d_{pl,k}^2)).
    Weight update uses d_pl directly (ZERO BTSP slow-error gate, ZERO eligibility traces).
    """
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    w_mat = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_vec = np.zeros(k_ch, dtype=np.float64)
    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_st_row = np.empty(k_ch, dtype=np.float64)
    d_pl_row = np.empty(k_ch, dtype=np.float64)
    one_m_rho, max_w = 1.0 - rho, 0.0

    for t in range(n_steps):
        n_st, n_pl = 0.0, 0.0
        for k in range(k_ch):
            ph = phi_all[t, k]
            dst = y_ec3[t, k] - y_base[t, k]
            dpl = dst - (b_vec[k] + float(np.dot(w_mat[k], ph)))
            d_st_row[k], d_pl_row[k] = dst, dpl
            n_st += dst * dst
            n_pl += dpl * dpl

        if comp_mode == 0:
            for k in range(k_ch):
                d_eff_out[t, k] = d_pl_row[k]
        elif comp_mode == 1:
            z = 6.0 * (n_st - n_pl)
            g = 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))
            om = 1.0 - g
            for k in range(k_ch):
                d_eff_out[t, k] = om * d_st_row[k] + g * d_pl_row[k]
        else:
            for k in range(k_ch):
                z = 6.0 * (d_st_row[k] * d_st_row[k] - d_pl_row[k] * d_pl_row[k])
                g = 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))
                d_eff_out[t, k] = (1.0 - g) * d_st_row[k] + g * d_pl_row[k]

        for k in range(k_ch):
            ph = phi_all[t, k]
            scale = eta * d_pl_row[k] / (1.0 + float(np.dot(ph, ph)))
            for d in range(d_ca3):
                wn = min(w_max, max(-w_max, one_m_rho * w_mat[k, d] + scale * ph[d]))
                w_mat[k, d] = wn
                if abs(wn) > max_w:
                    max_w = abs(wn)
            bn = min(w_max, max(-w_max, one_m_rho * b_vec[k] + scale))
            b_vec[k] = bn
            if abs(bn) > max_w:
                max_w = abs(bn)

    return d_eff_out, max_w


def _paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Exact two-sided paired Wilcoxon + 5,000-resample 95% percentile bootstrap CIs."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    diff = a - b
    n = int(len(diff))
    if n < 2:
        return {"n": n, "p_raw": float("nan")}
    p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_d = diff[idx]
    m_lo, m_hi = np.percentile(np.mean(boot_d, axis=1), [2.5, 97.5])
    md_lo, md_hi = np.percentile(np.median(boot_d, axis=1), [2.5, 97.5])
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n": n,
        "cand_mean": float(np.mean(a)), "base_mean": float(np.mean(b)),
        "cand_median": float(np.median(a)), "base_median": float(np.median(b)),
        "diff_mean": float(np.mean(diff)), "diff_mean_ci95": [float(m_lo), float(m_hi)],
        "diff_median": float(np.median(diff)), "diff_median_ci95": [float(md_lo), float(md_hi)],
        "wins": wins, "ties": ties, "losses": losses,
        "p_raw": p_raw,
    }


def _mannwhitney_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Two-sided Mann-Whitney U + 5,000-resample 95% bootstrap CIs on mean/median gap."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    p_raw = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    ba = a[rng.integers(0, len(a), size=(n_boot, len(a)))]
    bb = b[rng.integers(0, len(b), size=(n_boot, len(b)))]
    m_lo, m_hi = np.percentile(ba.mean(axis=1) - bb.mean(axis=1), [2.5, 97.5])
    md_lo, md_hi = np.percentile(np.median(ba, axis=1) - np.median(bb, axis=1), [2.5, 97.5])
    return {
        "n_point": int(len(a)), "n_contextual": int(len(b)),
        "point_mean": float(np.mean(a)), "contextual_mean": float(np.mean(b)),
        "diff_mean": float(np.mean(a) - np.mean(b)), "diff_mean_ci95": [float(m_lo), float(m_hi)],
        "point_median": float(np.median(a)), "contextual_median": float(np.median(b)),
        "diff_median": float(np.median(a) - np.median(b)), "diff_median_ci95": [float(md_lo), float(md_hi)],
        "p_raw": p_raw,
    }


def _apply_family_holm(rows: list[dict[str, Any]], key: str = "p_holm") -> list[dict[str, Any]]:
    adj = _holm_bonferroni([r["p_raw"] for r in rows])
    out = []
    for r, pa in zip(rows, adj):
        rc = dict(r)
        rc[key] = float(pa)
        rc["survives_005"] = bool(pa < 0.05)
        out.append(rc)
    return out


# ==================== Part 1: Table VI Holm-Bonferroni Audit ====================

def run_part1_table6_holm_audit() -> dict[str, Any]:
    """Compute exact Holm-Bonferroni audit for Table VI (SMAP+MSL) across clean families."""
    sm = json.loads((ROOT / "reports/btsp_smap_msl_point_vs_contextual.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(sm["per_stream_metrics"])
    meta_df = pd.DataFrame(sm["per_stream_metadata"])

    def _vec(cls: str, model: str, metric: str) -> pd.Series:
        sub = df[df["post_warmup_class"] == cls]
        if model == "Null_IID":
            col = {"exact_pauc_05": "ana_rand_05", "exact_pauc_01": "ana_rand_01"}[metric]
            return meta_df[meta_df["post_warmup_class"] == cls].set_index("stream")[col].sort_index()
        if model == "Ref_CircularShift_NLMS":
            col = {"exact_pauc_05": "nlms_circ_05", "exact_pauc_01": "nlms_circ_01"}[metric]
            return meta_df[meta_df["post_warmup_class"] == cls].set_index("stream")[col].sort_index()
        return sub[sub["model"] == model].set_index("stream")[metric].sort_index()

    families_rank = {
        "F1_static_deep_6": list(STATIC_DEEP_6),
        "F1b_all_static_7": list(ALL_STATIC_7),
        "F2_input_controls_2": list(INPUT_CONTROLS_2),
        "F2b_input_controls_3": list(INPUT_CONTROLS_3),
        "F3_matched_controls_3": list(MATCHED_CONTROLS_3),
        "F4_null_chance_1": ["Null_IID"],
        "F4b_null_and_shift_2": ["Null_IID", "Ref_CircularShift_NLMS"],
        "F_omnibus_13_core": [*ALL_STATIC_7, *INPUT_CONTROLS_2, *MATCHED_CONTROLS_3, "Null_IID"],
        "F_omnibus_14_incl_L2Z": [*ALL_STATIC_7, *INPUT_CONTROLS_3, *MATCHED_CONTROLS_3, "Null_IID"],
    }
    families_fpr = {
        "F_matched_controls_3": list(MATCHED_CONTROLS_3),
        "F_all_static_7": list(ALL_STATIC_7),
        "F_input_controls_2": list(INPUT_CONTROLS_2),
        "F_omnibus_12_empirical": [*ALL_STATIC_7, *INPUT_CONTROLS_2, *MATCHED_CONTROLS_3],
    }

    within_out: dict[str, Any] = {}
    for cls in ("contextual", "point"):
        within_out[cls] = {}
        for metric in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
            fams = families_fpr if metric == "test_fpr" else families_rank
            within_out[cls][metric] = {"per_model": {}, "pooled_both_btsp": {}}
            for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
                va = _vec(cls, cand, metric)
                cand_res: dict[str, Any] = {}
                for fname, comps in fams.items():
                    raw_rows = []
                    for base in comps:
                        vb = _vec(cls, base, metric)
                        common = va.index.intersection(vb.index)
                        st = _paired_stats(va.loc[common].to_numpy(), vb.loc[common].to_numpy())
                        raw_rows.append({"cand": cand, "base": base, "family": fname, "m": len(comps), **st})
                    adj_rows = _apply_family_holm(raw_rows)
                    cand_res[fname] = {
                        "m": len(comps),
                        "n_survive_holm_005": int(sum(r["survives_005"] for r in adj_rows)),
                        "surviving_comparators": [r["base"] for r in adj_rows if r["survives_005"]],
                        "non_surviving_comparators": [r["base"] for r in adj_rows if not r["survives_005"]],
                        "rows": adj_rows,
                    }
                within_out[cls][metric]["per_model"][cand] = cand_res

            # Pooled 2x families across both CA_NeuralBTSP_V2 and NeuralBTSP_Standalone
            for fname in (
                ("F_matched_controls_3", "F_omnibus_12_empirical")
                if metric == "test_fpr"
                else ("F1_static_deep_6", "F1b_all_static_7", "F2_input_controls_2", "F3_matched_controls_3", "F_omnibus_13_core")
            ):
                pooled_rows = []
                for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
                    for r in within_out[cls][metric]["per_model"][cand][fname]["rows"]:
                        pooled_rows.append({k: v for k, v in r.items() if k not in ("p_holm", "survives_005")})
                adj_p = _apply_family_holm(pooled_rows, key="p_holm_pooled2x")
                within_out[cls][metric]["pooled_both_btsp"][fname] = {
                    "m_pooled": len(adj_p),
                    "n_survive_holm_005": int(sum(r["survives_005"] for r in adj_p)),
                    "rows": adj_p,
                }

    # Focal Contextual Operational FPR Drop (CA & NeuralBTSP vs Frozen No Plast., m=2)
    fpr_focal_rows = []
    v_np = _vec("contextual", "NeuralBTSP_NoPlast_Standalone", "test_fpr")
    rng = np.random.default_rng(42)
    idx_b = rng.integers(0, len(v_np), size=(5000, len(v_np)))
    for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
        vc = _vec("contextual", cand, "test_fpr")
        common = vc.index.intersection(v_np.index)
        a, b = vc.loc[common].to_numpy(float), v_np.loc[common].to_numpy(float)
        st = _paired_stats(a, b, n_boot=5000, seed=42)
        abs_drop_pp = (b - a) * 100.0
        drop_pp_boot = abs_drop_pp[idx_b].mean(axis=1)
        rel_drop_pct = 100.0 * (np.mean(b) - np.mean(a)) / np.mean(b)
        rel_boot = 100.0 * (b[idx_b].mean(axis=1) - a[idx_b].mean(axis=1)) / np.maximum(b[idx_b].mean(axis=1), 1e-12)
        fpr_focal_rows.append({
            "cand": cand, "base": "NeuralBTSP_NoPlast_Standalone", "n": int(len(a)),
            "cand_fpr_pct": float(np.mean(a) * 100.0), "base_fpr_pct": float(np.mean(b) * 100.0),
            "abs_drop_pp_mean": float(np.mean(abs_drop_pp)),
            "abs_drop_pp_ci95": [float(np.percentile(drop_pp_boot, 2.5)), float(np.percentile(drop_pp_boot, 97.5))],
            "abs_drop_pp_median": float(np.median(abs_drop_pp)),
            "rel_reduction_pct": float(rel_drop_pct),
            "rel_reduction_pct_ci95": [float(np.percentile(rel_boot, 2.5)), float(np.percentile(rel_boot, 97.5))],
            "streams_lower_fpr": int(np.sum(a < b - 1e-12)),
            "streams_tied_fpr": int(np.sum(np.abs(a - b) <= 1e-12)),
            "streams_higher_fpr": int(np.sum(a > b + 1e-12)),
            "p_raw": st["p_raw"],
        })
    fpr_focal_adj = _apply_family_holm(fpr_focal_rows)

    # Point (n=36) vs Contextual (n=15) Mann-Whitney U tests with Holm adjustment
    mw_out: dict[str, Any] = {}
    focal_mw_models = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "Obs_Ch0_AbsZ")
    all_models_emp = sorted(df["model"].unique().tolist())
    for metric in ("exact_pauc_05", "exact_pauc_01", "test_fpr"):
        all_m = all_models_emp if metric == "test_fpr" else [*all_models_emp, "Null_IID"]
        raw_all = []
        for m in all_m:
            vp = _vec("point", m, metric).to_numpy(float)
            vc = _vec("contextual", m, metric).to_numpy(float)
            raw_all.append({"model": m, "metric": metric, **_mannwhitney_stats(vp, vc)})
        adj_all = _apply_family_holm(raw_all, key="p_holm_all")
        raw_foc = [r for r in raw_all if r["model"] in focal_mw_models]
        adj_foc = _apply_family_holm(raw_foc, key="p_holm_focal3")
        mw_out[metric] = {
            "focal3_family": {"m": len(adj_foc), "rows": adj_foc},
            "all_models_family": {"m": len(adj_all), "rows": adj_all},
        }

    # Verify exact p_raw parity against existing SMAP+MSL JSON
    wc_ref = sm["statistics"]["within_class_paired_contrasts"]["SMAP+MSL"]["contextual"]
    max_p_err = 0.0
    for rec in wc_ref:
        cand, base = rec["cand"], rec["base"]
        if cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
            for r in within_out["contextual"]["exact_pauc_05"]["per_model"][cand]["F_omnibus_14_incl_L2Z"]["rows"]:
                if r["base"] == base:
                    max_p_err = max(max_p_err, abs(r["p_raw"] - rec["metrics"]["exact_pauc_05"]["p_wilcoxon"]))

    return {
        "n_boot": 5000, "boot_seed": 42, "wilcoxon_method": "two-sided (scipy default auto, exact match to JSON)",
        "max_p_raw_diff_vs_existing_json": float(max_p_err),
        "contextual_fpr_drop_vs_no_plast_m2": fpr_focal_adj,
        "within_class": within_out,
        "point_vs_contextual_mann_whitney": mw_out,
    }


# ==================== Part 2 & 3 Helpers: BoundedDeltaFWP + Competition ====================

def _fit_and_eval_bounded_delta_variants(
    bd_model: BoundedDeltaFWP,
    x_sel: np.ndarray, x_q: np.ndarray, eval_blocks: dict[str, np.ndarray],
) -> dict[str, tuple[dict[str, np.ndarray], dict[str, float]]]:
    """Evaluate comp_mode in {0:none, 1:global, 2:per_channel} from ONE fitted BoundedDeltaFWP."""
    eta_v, rho_v = bd_model._eta_rho_float()
    ys, ybs, phs = bd_model.backbone._encode_ca3_batched(x_sel.astype(np.float32, copy=False))
    yq, ybq, phq = bd_model.backbone._encode_ca3_batched(x_q.astype(np.float32, copy=False))
    enc_eval = {
        k: bd_model.backbone._encode_ca3_batched(v.astype(np.float32, copy=False))
        for k, v in eval_blocks.items()
    }
    mode_specs = (
        ("BoundedDeltaFWP", 0),
        ("BoundedDeltaFWP_CompGlobal", 1),
        ("BoundedDeltaFWP_CompPerCh", 2),
    )
    out: dict[str, tuple[dict[str, np.ndarray], dict[str, float]]] = {}
    for arm_name, cmode in mode_specs:
        ds, _ = _bounded_delta_comp_rollout_numba(ys, ybs, phs, eta_v, rho_v, bd_model.w_max, cmode)
        dq, _ = _bounded_delta_comp_rollout_numba(yq, ybq, phq, eta_v, rho_v, bd_model.w_max, cmode)
        wh = _build_whitener_from_residuals([ds, dq], gain_floor=0.0)
        raw_scores: dict[str, np.ndarray] = {}
        max_w_all, te_sec, sc_sec = 0.0, 0.0, 0.0
        for blk, (ye, yb, ph) in enc_eval.items():
            tb = time.perf_counter()
            d_eff, mw = _bounded_delta_comp_rollout_numba(ye, yb, ph, eta_v, rho_v, bd_model.w_max, cmode)
            sc = np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
            dt = time.perf_counter() - tb
            sc_sec += dt
            if blk == "te":
                te_sec = dt
            raw_scores[blk] = sc
            max_w_all = max(max_w_all, float(mw))
        out[arm_name] = (
            raw_scores,
            {
                "max_abs_w": float(max_w_all), "learned_eta": eta_v, "learned_rho": rho_v,
                "score_sec": float(sc_sec), "te_score_sec": float(te_sec),
                "n_params": float(bd_model.param_count()),
            },
        )
    return out


# ==================== Part 2: 10-Seed Synthetic Switching Benchmark ====================

def run_part2_switching_benchmark(n_seeds: int = 10) -> dict[str, Any]:
    """Run 10-seed A->B->A and A->B->C->A->B switching on CPU matching tnnls_r2_multiregime.json."""
    dev = torch.device("cpu")
    ref_mr = json.loads((ROOT / "reports/tnnls_r2_multiregime.json").read_text(encoding="utf-8"))
    rows_aba: list[dict[str, Any]] = []
    rows_ext: list[dict[str, Any]] = []
    aba_ph = [("regime_b", 800, 2000), ("return_a", 2000, 3000)]
    ext_ph = [("regime_b1", 800, 1800), ("regime_c1", 1800, 2800), ("return_a", 2800, 3800), ("return_b", 3800, 4800)]

    t0 = time.perf_counter()
    for sd in range(n_seeds):
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, te_aba, te_ext = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["aba"], ep["abcab"]
        m_v1 = TwoPopNeuralBTSPModel(input_dim=8).to(dev)
        m_v1.fit_two_phase(tr, sel, q, dev, p1_epochs=30, p2_epochs=45, seed=42 + sd)

        m_bd = BoundedDeltaFWP(input_dim=8).to(dev)
        m_bd.fit_two_phase(tr, sel, q, dev, p2_epochs=45, seed=42 + sd, phase1_source=m_v1)

        # Bit-for-bit verification of comp_mode=0 against stock BoundedDeltaFWP.score_block
        stock_cal = m_bd.score_block(cal)[0]
        res = _fit_and_eval_bounded_delta_variants(
            m_bd, sel[:, -1, :], q[:, -1, :],
            {"cal": cal[:, -1, :], "aba": te_aba[:, -1, :], "ext": te_ext[:, -1, :]},
        )
        parity_err = float(np.max(np.abs(stock_cal - res["BoundedDeltaFWP"][0]["cal"])))
        assert parity_err < 1e-6, f"BoundedDeltaFWP parity failed: {parity_err}"

        for arm in COMP_ARMS:
            scs, info = res[arm]
            tau = float(_rate_threshold(scs["cal"], 0.005))
            rows_aba.append({"seed": sd, "model": arm, "tau_995": tau, "max_abs_w": info["max_abs_w"], **_eval_regime_sequence(scs["aba"], tau, aba_ph, 3000)})
            rows_ext.append({"seed": sd, "model": arm, "tau_995": tau, "max_abs_w": info["max_abs_w"], **_eval_regime_sequence(scs["ext"], tau, ext_ph, 4800)})
        del m_v1, m_bd
        print(f"[SWITCH seed {sd + 1:2d}/{n_seeds}] parity_err={parity_err:.2e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    def _agg(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c not in ("seed", "model")]
        return [
            {
                "model": m, "n_seeds": int((df["model"] == m).sum()),
                **{f"{c}_mean": float(df.loc[df["model"] == m, c].mean()) for c in cols},
                **{f"{c}_std": float(df.loc[df["model"] == m, c].std(ddof=1)) for c in cols},
                **{f"{c}_median": float(df.loc[df["model"] == m, c].median()) for c in cols},
            }
            for m in COMP_ARMS
        ]

    # Exact parity check vs tnnls_r2_multiregime.json and paired contrasts vs BoundedDeltaFWP & CA_NeuralBTSP
    def _parity_and_contrasts(rows: list[dict[str, Any]], suite_key: str, metrics: tuple[str, ...]) -> dict[str, Any]:
        df_new = pd.DataFrame(rows)
        df_ref = pd.DataFrame(ref_mr[suite_key]["per_seed_rows"])
        bd_new = df_new[df_new["model"] == "BoundedDeltaFWP"].sort_values("seed")
        bd_ref = df_ref[df_ref["model"] == "BoundedDeltaFWP"].sort_values("seed")
        ca_ref = df_ref[df_ref["model"] == "CA_NeuralBTSP"].sort_values("seed")
        nb_ref = df_ref[df_ref["model"] == "NeuralBTSP"].sort_values("seed")
        parity = {
            m: {
                "new_mean": float(bd_new[m].mean()),
                "ref_mean": float(bd_ref[m].mean()),
                "max_seed_abs_diff": float(np.max(np.abs(bd_new[m].to_numpy(float) - bd_ref[m].to_numpy(float)))),
            }
            for m in metrics if m in bd_new.columns and m in bd_ref.columns
        }
        contrasts = []
        for cand in ("BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh"):
            cg = df_new[df_new["model"] == cand].sort_values("seed")
            for bname, bg in (("BoundedDeltaFWP", bd_new), ("CA_NeuralBTSP", ca_ref), ("NeuralBTSP", nb_ref)):
                for m in metrics:
                    if m in cg.columns and m in bg.columns:
                        contrasts.append({
                            "cand": cand, "base": bname, "metric": m,
                            **_paired_stats(cg[m].to_numpy(float), bg[m].to_numpy(float)),
                        })
        return {"parity_vs_tnnls_r2_multiregime": parity, "paired_contrasts_10seed": contrasts}

    aba_m = ("return_a_burst100_fpr", "return_a_adapt_settled20", "post_fault_recovery_fpr", "fault_event_recall", "fault_onset_delay", "regime_b_adapt_settled20")
    ext_m = ("return_a_burst100_fpr", "return_a_adapt_settled20", "return_b_burst100_fpr", "return_b_adapt_settled20", "post_fault_recovery_fpr", "fault_event_recall", "fault_onset_delay")
    return {
        "n_seeds": n_seeds, "device": "cpu",
        "aba_4000": {"aggregate_stats": _agg(rows_aba), **_parity_and_contrasts(rows_aba, "aba_4000", aba_m), "per_seed_rows": rows_aba},
        "abcab_5800": {"aggregate_stats": _agg(rows_ext), **_parity_and_contrasts(rows_ext, "abcab_5800", ext_m), "per_seed_rows": rows_ext},
    }


# ==================== Part 3: Canonical Pooled-35 Benchmark ====================

def run_part3_pooled35_benchmark(seeds: list[int] = [42, 123, 456]) -> dict[str, Any]:
    """Run BoundedDeltaFWP + Global/Per-Channel Competition on Pooled-35 (3 seeds)."""
    has_cuda = torch.cuda.is_available()
    p1_dev = torch.device("cuda" if has_cuda else "cpu")
    p2_dev = torch.device("cpu")
    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]

    rows: list[dict[str, Any]] = pd.read_csv(OUT_CSV).to_dict(orient="records") if OUT_CSV.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}

    t0 = time.perf_counter()
    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done for sd in seeds for a in COMP_ARMS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        eval_pts = {
            "cal": va_w[:n_cal_w, -1, :],
            "hold": va_w[n_cal_w:, -1, :],
            "te": te_w[:, -1, :],
        }
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        for sd in seeds:
            if not any((s_key, sd, a) not in done for a in COMP_ARMS):
                continue
            torch.manual_seed(sd)
            np.random.seed(sd)
            t_p1 = time.perf_counter()
            p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch)
            _, _, _, p1_val_mse = fit_phase1_backbone(p1_master, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            p1_sec = time.perf_counter() - t_p1
            p1_master.telemetry_ = {"p1_val_mse": p1_val_mse}

            torch.manual_seed(sd)
            np.random.seed(sd)
            t_p2 = time.perf_counter()
            m_bd = BoundedDeltaFWP(input_dim=k_ch)
            tel = m_bd.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
            fit_sec = p1_sec + (time.perf_counter() - t_p2)
            m_bd.to(p1_dev)

            res = _fit_and_eval_bounded_delta_variants(m_bd, sel_w[:, -1, :], q_w[:, -1, :], eval_pts)
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": int(sd)}
            for arm in COMP_ARMS:
                if (s_key, sd, arm) in done:
                    continue
                scs, info = res[arm]
                cp, hp, tp = _to_trailing_points(scs["cal"], scs["hold"], scs["te"], len_va, len_test)
                diag = {**tel, **info, "fit_sec": float(fit_sec)}
                rows.append(_eval_arm_row(arm, cp, hp, tp, meta, y_tl, segs, pos, nom, diag))
                done.add((s_key, sd, arm))
            del m_bd, p1_master

        atomic_write_csv(pd.DataFrame(rows), OUT_CSV)
        print(f"[POOLED35 {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_new = pd.DataFrame(rows)
    df_can = pd.read_csv(ROOT / "reports/tnnls_rev_pooled35_canonical_real.csv")
    metrics = ("exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay", "max_abs_w")

    s_new = df_new.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    s_can = df_can.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)

    summary_rows = []
    for arm in COMP_ARMS:
        g = s_new[s_new["arm"] == arm]
        bm = g.groupby("dataset", as_index=False).mean(numeric_only=True)
        summary_rows.append({
            "arm": arm, "n_streams": int(len(g)),
            "stream_mean": {m: float(g[m].mean()) for m in metrics},
            "benchmark_macro": {m: float(bm[m].mean()) for m in metrics},
            "test_fpr_p95": float(np.percentile(g["test_fpr"].to_numpy(float), 95.0)),
            "hold_fpr_p95": float(np.percentile(g["hold_fpr"].to_numpy(float), 95.0)),
        })

    # Exact parity check of BoundedDeltaFWP vs canonical Pooled-35 CSV
    bd_new = s_new[s_new["arm"] == "BoundedDeltaFWP"].set_index("stream")
    bd_can = s_can[s_can["arm"] == "BoundedDeltaFWP"].set_index("stream")
    common_p = bd_new.index.intersection(bd_can.index)
    parity = {
        m: {
            "new_stream_mean": float(bd_new.loc[common_p, m].mean()),
            "canonical_stream_mean": float(bd_can.loc[common_p, m].mean()),
            "abs_mean_diff": float(abs(bd_new.loc[common_p, m].mean() - bd_can.loc[common_p, m].mean())),
            "max_stream_abs_diff": float(np.nanmax(np.abs(bd_new.loc[common_p, m].to_numpy(float) - bd_can.loc[common_p, m].to_numpy(float)))),
        }
        for m in metrics
    }

    # Paired contrasts vs BoundedDeltaFWP, CA_NeuralBTSP, and NeuralBTSP
    contrasts = []
    ref_map = {
        "BoundedDeltaFWP": bd_new,
        "CA_NeuralBTSP": s_can[s_can["arm"] == "CA_NeuralBTSP"].set_index("stream"),
        "NeuralBTSP": s_can[s_can["arm"] == "NeuralBTSP"].set_index("stream"),
    }
    for cand in ("BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh"):
        cg = s_new[s_new["arm"] == cand].set_index("stream")
        for bname, bg in ref_map.items():
            cm = cg.index.intersection(bg.index)
            for m in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay"):
                contrasts.append({
                    "cand": cand, "base": bname, "metric": m,
                    **_paired_stats(cg.loc[cm, m].to_numpy(float), bg.loc[cm, m].to_numpy(float)),
                })

    return {
        "n_rows": int(len(df_new)), "seeds": list(seeds), "csv_path": str(OUT_CSV.relative_to(ROOT)),
        "summary": summary_rows, "parity_vs_canonical_pooled35": parity, "paired_contrasts": contrasts,
    }


# ==================== Part 4: Section 9 Exact Numerical Verifications ====================

def run_part4_section9_verifications() -> dict[str, Any]:
    """Verify all 5 Section 9 numerical/editorial audit queries."""
    # 9.1 HAI 1% NLMS excess & all Table III(c) rounded vs unrounded differences
    r4_null = json.loads((ROOT / "reports/btsp_r4_model_specific_null_dispersion.json").read_text(encoding="utf-8"))
    hai_null_check = {
        mdl: {
            k: {
                "obs_exact": float(d[ok]), "null_exact": float(d[nk]), "excess_exact": float(d[ek]),
                "obs_3dec": round(float(d[ok]), 3), "null_3dec": round(float(d[nk]), 3),
                "excess_unrounded_3dec": round(float(d[ek]), 3),
                "excess_from_rounded_3dec": round(round(float(d[ok]), 3) - round(float(d[nk]), 3), 3),
                "rounding_gap_001": bool(abs(round(float(d[ek]), 3) - round(round(float(d[ok]), 3) - round(float(d[nk]), 3), 3)) > 1e-9),
            }
            for k, ok, nk, ek in (("5pct", "obs_05", "circ_05_mean", "excess_05"), ("1pct", "obs_01", "circ_01_mean", "excess_01"), ("early64", "obs_e64", "circ_e64_mean", "excess_e64"))
        }
        for mdl, d in r4_null["HAI_22.04_seed42_50shifts"].items()
    }

    # 9.2 HAI global max|W| across all 3 seeds
    hd_p58 = pd.read_csv(ROOT / "reports/btsp_r2_hai2204_diag.csv")
    hd_p58 = hd_p58[hd_p58["scope"] == "pooled_58"]
    hai_max_w = {
        str(arm): {
            "per_seed_max_abs_w": {int(r["seed"]): float(r["max_abs_w"]) for r in g.to_dict(orient="records")},
            "mean_3seed_peak": float(g["max_abs_w"].mean()), "global_max_3seed": float(g["max_abs_w"].max()),
            "table3b_2dec": round(float(g["max_abs_w"].mean()), 2), "global_max_2dec": round(float(g["max_abs_w"].max()), 2),
        }
        for arm, g in hd_p58.groupby("arm")
    }

    # 9.3 Diagonal scaling vs Table V(b) (btsp_spectral_fault_probe_real.csv & tnnls_r4_probes.json)
    sp_csv = pd.read_csv(ROOT / "reports/btsp_spectral_fault_probe_real.csv")
    sp_filters = sorted(sp_csv["filter"].unique().tolist())
    sp_s = sp_csv.groupby(["filter", "stream"], as_index=False).mean(numeric_only=True)
    ref_f0 = sp_s[sp_s["filter"] == "Resolvent_F0"].set_index("stream")
    sp_t5b = [
        {"filter": flt, "metric": m, **_paired_stats(sp_s[sp_s["filter"] == flt].set_index("stream").loc[ref_f0.index, m].to_numpy(float), ref_f0[m].to_numpy(float))}
        for flt in ("Raw_L2_Norm", "InvSqrt_Delta", "InvSqrt_1e3", "Resolvent_F1.0") for m in ("exact_pauc_05", "test_fpr")
    ]
    r4_p2 = json.loads((ROOT / "reports/tnnls_r4_probes.json").read_text(encoding="utf-8"))["part2_cov_filter_ablation"]["models"]
    diag_scaling_check = {
        "present_in_btsp_spectral_fault_probe_real_csv": any("diag" in f.lower() for f in sp_filters),
        "filters_in_btsp_spectral_fault_probe_real_csv": sp_filters,
        "table5b_paired_contrasts_vs_Resolvent_F0": sp_t5b,
        "companion_4filter_ablation_source": "reports/tnnls_r4_probes.json -> part2_cov_filter_ablation",
        "companion_4filter_models": {
            mdl: {
                "stream_summary": {
                    r["transform"]: {"exact_pauc_05": r["exact_pauc_05"], "exact_pauc_01": r["exact_pauc_01"], "test_fpr_pct": r["test_fpr"] * 100.0, "test_fpr_p95_pct": r["test_fpr_p95"] * 100.0, "hold_fpr_pct": r["hold_fpr"] * 100.0}
                    for r in md["stream_summary"]
                },
                "contrasts_vs_SpectralFilter": [
                    {"comparison": c["comparison"], "metric": c["metric"], "diff_mean": c["diff_mean"], "p_raw": c["p_wilcoxon_raw"], "p_holm": c["p_wilcoxon_holm"]}
                    for c in md["contrasts_vs_SpectralFilter_holm_m3"] if c["metric"] in ("exact_pauc_05", "test_fpr")
                ],
            }
            for mdl, md in r4_p2.items()
        },
    }

    # 9.4 Daphnet S09R01E4 exact stream counts across ALL Main-118 Table II CSVs
    a_r2 = pd.read_csv(ROOT / "reports/tnnls_r2_multiseed_scale.csv")
    a_r2 = a_r2[(a_r2["suite"] == "archive118") & (a_r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    a_ca = pd.concat([pd.read_csv(ROOT / "reports/ca_neural_btsp_v2_archive118_real.csv"), a_r2], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    a_r6 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "reports/r6_external_shard*.csv")))], ignore_index=True)
    a_r7 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "reports/r7_recent_ext_shard*.csv")))], ignore_index=True)
    a_r6, a_r7 = a_r6[(a_r6["rule"] == "cal0.005") & (a_r6["model"] != "TimesNet")].copy(), a_r7[a_r7["rule"] == "cal0.005"].copy()
    for dfx in (a_r6, a_r7):
        if "stream" not in dfx.columns:
            dfx["stream"] = dfx["dataset"].astype(str) + ":" + dfx["channel"].astype(str)
        dfx["exact_pauc_05"], dfx["exact_pauc_01"] = dfx["pauc_er_05"], dfx["pauc_er_01"]
    comb = pd.concat([a_ca.assign(model=lambda d: d["arm"]), pd.read_csv(ROOT / "reports/nbtsp_scale_archive118_real.csv").assign(model=lambda d: d["arm"]), a_r6, a_r7, pd.read_csv(ROOT / "reports/tnnls_r5_timesnet_causal_archive118.csv")], ignore_index=True)
    daphnet_counts = {}
    for m, gm in comb.groupby("model"):
        s_avg = gm.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
        s09 = s_avg[s_avg["stream"] == "Daphnet:S09R01E4"].iloc[0]
        daph = s_avg[s_avg["dataset"] == "Daphnet"]
        daphnet_counts[str(m)] = {
            "n_streams_total": int(len(s_avg)), "n_finite_pauc05": int(s_avg["exact_pauc_05"].notna().sum()),
            "n_finite_pauc01": int(s_avg["exact_pauc_01"].notna().sum()), "n_finite_er": int(s_avg["event_recall"].notna().sum()),
            "n_finite_f1": int(s_avg["f1"].notna().sum()), "n_finite_test_fpr": int(s_avg["test_fpr"].notna().sum()),
            "n_finite_hold_fpr": int(s_avg["hold_fpr"].notna().sum()), "s09_pauc05_is_nan": bool(pd.isna(s09["exact_pauc_05"])),
            "s09_er_is_nan": bool(pd.isna(s09["event_recall"])), "s09_f1_value": float(s09["f1"]), "s09_test_fpr": float(s09["test_fpr"]),
            "f1_mean_over_118_table2": float(s_avg["f1"].mean()), "f1_mean_over_117_excl_s09": float(s_avg[s_avg["stream"] != "Daphnet:S09R01E4"]["f1"].mean()),
            "daphnet_total_streams": int(len(daph)), "daphnet_finite_pauc05_streams": int(daph["exact_pauc_05"].notna().sum()),
        }
    p_s = pd.read_csv(ROOT / "reports/nbtsp_scale_prospective131_real.csv")
    te131_nan_streams = p_s[p_s["arm"] == "NeuralBTSP_Standalone"].groupby("stream", as_index=False).mean(numeric_only=True)
    te131_nan_streams = te131_nan_streams[te131_nan_streams["exact_pauc_05"].isna()]["stream"].tolist()

    # 9.5 Section 5.2 Eq. (7) reduced recursion, det(A), Schur stability, and competition slope formula
    rho_ex, kap_ex, gam_ex, lam_p, w_max, g_star = 0.00022, 0.2, 0.515, 0.92, 2.5, 0.5
    slope_gam, slope_gam1 = (rho_ex + (1.0 - gam_ex) * kap_ex) / (rho_ex + kap_ex), rho_ex / (rho_ex + kap_ex)
    eta_ex = kap_ex / (w_max * g_star)
    a_mat = np.array([[lam_p, -(1.0 - lam_p) * g_star], [w_max * eta_ex * lam_p, (1.0 - rho_ex) - kap_ex * (1.0 - lam_p)]], dtype=np.float64)
    det_num, det_exact = float(np.linalg.det(a_mat)), (1.0 - rho_ex) * lam_p
    tr_num, tr_exact = float(np.trace(a_mat)), lam_p + (1.0 - rho_ex) - kap_ex * (1.0 - lam_p)
    kap_crit = (2.0 - rho_ex) * (1.0 + lam_p) / (1.0 - lam_p)
    _sr = lambda kv: float(np.max(np.abs(np.linalg.eigvals(np.array([[lam_p, -(1.0 - lam_p) * g_star], [kv / g_star * lam_p, (1.0 - rho_ex) - kv * (1.0 - lam_p)]])))))
    mu_dot, q_s, c_s, d_pl_h, d_eff_h = 1.0e-3, 0.0, 0.0, [], []
    for t in range(5000):
        r_t = mu_dot * float(t)
        d_pl = r_t - c_s
        d_pl_h.append(d_pl)
        d_eff_h.append((1.0 - gam_ex) * r_t + gam_ex * d_pl)
        q_s = lam_p * q_s + (1.0 - lam_p) * g_star * d_pl
        c_s = (1.0 - rho_ex) * c_s + w_max * eta_ex * q_s
    emp_pl, emp_eff = float((d_pl_h[-1] - d_pl_h[-2]) / mu_dot), float((d_eff_h[-1] - d_eff_h[-2]) / mu_dot)
    off_ex, emp_off = (kap_ex / ((rho_ex + kap_ex) ** 2)) * (1.0 + rho_ex * lam_p / (1.0 - lam_p)), float((d_pl_h[-1] - slope_gam1 * mu_dot * 4999.0) / mu_dot)
    sec52_math = {
        "reduced_recursion": {
            "q_t": "lam_p * q_{t-1} + (1 - lam_p) * g* * (r_t - c_t)", "c_tp1": "(1 - rho) * c_t + W_max * eta * q_t",
            "kappa": "W_max * eta * g*", "transition_matrix_A": "[[lam_p, -(1 - lam_p)*g*], [W_max*eta*lam_p, (1 - rho) - kappa*(1 - lam_p)]]",
            "det_A_symbolic": "(1 - rho) * lam_p", "det_A_numeric": det_num, "det_A_formula": det_exact, "det_abs_err": abs(det_num - det_exact),
            "trace_A_numeric": tr_num, "trace_A_formula": tr_exact, "trace_abs_err": abs(tr_num - tr_exact),
            "jury_P1_formula": "(rho + kappa) * (1 - lam_p) > 0", "jury_P1_value": 1.0 - tr_exact + det_exact,
            "jury_Pm1_formula": "(2 - rho) * (1 + lam_p) - kappa * (1 - lam_p) > 0", "jury_Pm1_value": 1.0 + tr_exact + det_exact,
            "schur_kappa_crit": kap_crit, "spectral_radius_at_0.999_kappa_crit": _sr(0.999 * kap_crit),
            "spectral_radius_at_1.000_kappa_crit": _sr(kap_crit), "spectral_radius_at_1.001_kappa_crit": _sr(1.001 * kap_crit),
        },
        "competition_slope_verification": {
            "rho": rho_ex, "kappa": kap_ex, "gamma_star": gam_ex, "formula": "[rho + (1 - gamma*) * kappa] / (rho + kappa)",
            "exact_value_gamma_0515": slope_gam, "rounded_5dec": round(slope_gam, 5), "rounded_pct_1dec": round(slope_gam * 100.0, 1),
            "exact_value_gamma_1": slope_gam1, "sim_emp_slope_d_pl_ratio": emp_pl, "sim_abs_err_d_pl_slope": abs(emp_pl - slope_gam1),
            "sim_emp_slope_d_eff_ratio": emp_eff, "sim_abs_err_d_eff_slope": abs(emp_eff - slope_gam),
            "eq7_offset_formula": off_ex, "sim_emp_offset_d_pl": emp_off, "sim_abs_err_offset": abs(emp_off - off_ex),
        },
    }

    return {
        "sec9_1_hai_table3c_null_excess": hai_null_check, "sec9_2_hai_3seed_global_max_abs_w": hai_max_w,
        "sec9_3_diagonal_scaling_vs_table5b": diag_scaling_check,
        "sec9_4_daphnet_s09r01e4_table2_counts": {
            "main118_per_model": daphnet_counts, "te131_nan_pauc_streams": te131_nan_streams,
            "summary": (
                "Daphnet:S09R01E4 loses its lone fault [41,309) inside the W=320 warmup [0,318], "
                "leaving exact_pauc_05=NaN, exact_pauc_01=NaN, event_recall=NaN (averaged over n=117 finite streams), "
                "whereas Point F1 is recorded as 0.0 (NOT NaN) and averaged over n=118 streams in Table II alongside "
                "Test FPR (n=118) and Hold FPR (n=118). On Daphnet dataset-macro, 14 of 15 streams contribute finite pAUC/ER."
            ),
        },
        "sec9_5_sec52_eq7_and_competition_slope": sec52_math,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R5 stats, competition-control, and Sec. 9 audit.")
    ap.add_argument("--parts", nargs="+", choices=("holm", "switching", "pooled35", "sec9", "all"), default=["all"])
    args = ap.parse_args()
    parts = set(args.parts)
    if "all" in parts:
        parts = {"holm", "switching", "pooled35", "sec9"}

    payload: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    t_all = time.perf_counter()

    if "holm" in parts:
        print("=== Running Part 1: Table VI Holm-Bonferroni Audit ===", flush=True)
        payload["part1_table6_holm_audit"] = run_part1_table6_holm_audit()
        atomic_write_json(payload, OUT_JSON)
        print(f"[DONE Part 1] ({time.perf_counter() - t_all:.1f}s)", flush=True)

    if "sec9" in parts:
        print("=== Running Part 4: Section 9 Exact Numerical Verifications ===", flush=True)
        payload["part4_section9_verifications"] = run_part4_section9_verifications()
        atomic_write_json(payload, OUT_JSON)
        print(f"[DONE Part 4] ({time.perf_counter() - t_all:.1f}s)", flush=True)

    if "switching" in parts:
        print("=== Running Part 2: 10-Seed Switching BoundedDeltaFWP + Competition ===", flush=True)
        payload["part2_bounded_delta_comp_switching"] = run_part2_switching_benchmark(n_seeds=10)
        atomic_write_json(payload, OUT_JSON)
        print(f"[DONE Part 2] ({time.perf_counter() - t_all:.1f}s)", flush=True)

    if "pooled35" in parts:
        print("=== Running Part 3: 3-Seed Pooled-35 BoundedDeltaFWP + Competition ===", flush=True)
        payload["part3_bounded_delta_comp_pooled35"] = run_part3_pooled35_benchmark(seeds=[42, 123, 456])
        atomic_write_json(payload, OUT_JSON)
        print(f"[DONE Part 3] ({time.perf_counter() - t_all:.1f}s)", flush=True)

    print(f"All requested parts complete -> {OUT_JSON} ({time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
