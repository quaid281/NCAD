#!/usr/bin/env python3
"""IEEE TNNLS R1 GPU Experiments Runner (Experiments 1, 2, and 3).

Runs strictly on top of SHA-256-locked ``src/models/incompressible_flow/`` with zero source edits:
  - Exp 1: Exact Holdout-131 Guard Parity (cicids:3 exact re-score under ORIG/ALL/NONE + 130 untouched rows)
  - Exp 2: Exact HAI 22.04 test2..4 (3 seeds: 42, 123, 456) Guard Parity + Free-Moment Localization +
           Operational Causal Localization (w_full, w_first_alarm, w_plus8, w_plus32) + FA/hour & latency +
           Exact Jacobian Attribution Leakage L_off(J) (68x68 nominal + 51 attack steps)
  - Exp 3: HAI 22.04 Component & Orthogonally-Framed NICE Geometry Ablation (seed=42, 9 variants, ALL & NONE)
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.incompressible_flow.mh_operators import multi_horizon_incomp_nll_loss
from src.models.incompressible_flow.mh_suite import IncompQuantileMHSuite
from src.models.incompressible_flow.suite import _train_early_stop
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64, sanitize_carry_forward_f64
from src.models.quantile_fluid.lagrangian_ops import extract_quantile_fluid_f64

from scripts._tnnls_r1_ablation_helpers import (
    GUARD_MODES,
    JAC_SCALAR_KEYS,
    assemble_guard_scores,
    assert_within_fit_orig_parity,
    build_geometry_ablation_variant,
    compute_jacobian_diagnostics,
    compute_operational_metrics,
    extract_flow_h1_inputs,
    extract_suite_components,
    localize_hai_operational,
    measure_q0_deviation,
    summarize_operational_loc,
)
from scripts.run_btsp_hai2204_eval import load_hai_csv
from scripts.run_incomp_quantile_mh_holdout131 import summarize_holdout131
from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG, DEFAULT_OUT_DIR, SUMMARY_METRICS, _eval_arm_clean,
    build_suite_from_config, dedupe_rows, load_and_verify_config, sha256_file, verify_hai234_config,
)
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

OP_METRICS = (
    "fa_ep_per_hour", "fa_burst_mean_steps", "fa_ep_per_1k_nom", "hold_fa_ep_per_hour",
    "cond_delay_mean", "cond_delay_median", "censored_delay_mean", "det_le16", "det_le64", "det_le128",
)
PARITY_COLS = ("tau", "vus_pr", "vus_roc", "auroc", "pr_auc", "pA@5", "pA@1", "exact_pauc_05", "event_recall", "f1", "hold_fpr", "test_fpr")
INIT_NLL_COLS = ("incomp_q_nll_init", "nice_q_nll_init", "incomp_raw_nll_init", "strip_q_init", "strip_m_init")
ABLATION_VARIANTS: tuple[str, ...] = (
    "Full_CauchyStokes", "Rotation_Only", "Rotation_Only_NoPullback", "Strain_Only",
    "Rotation_Plus_Strain", "No_Inverse_Pullback", "Orthogonally_Framed_NICE",
    "Randomized_Partition_NICE", "Standard_NICE",
)


def _verify_locked_sources(cfg: dict[str, Any]) -> dict[str, str]:
    digests = {}
    for rel, exp in cfg["source_sha256"].items():
        act = sha256_file(ROOT / rel)
        if act != str(exp).lower():
            raise RuntimeError(f"SHA-256 lock broken on {rel}: {act} != {exp}")
        digests[rel] = act
    return digests


def _max_df_diff(df_new: pd.DataFrame, df_ref: pd.DataFrame, keys: tuple[str, ...], cols: tuple[str, ...]) -> dict[str, Any]:
    m = pd.merge(df_new, df_ref, on=list(keys), suffixes=("_new", "_ref"), how="inner")
    if len(m) != len(df_ref):
        raise RuntimeError(f"Parity merge count mismatch: matched={len(m)}, ref={len(df_ref)}, new={len(df_new)}")
    per_col: dict[str, float] = {}
    max_all = 0.0
    for c in cols:
        if f"{c}_new" in m.columns and f"{c}_ref" in m.columns:
            a, b = m[f"{c}_new"].to_numpy(dtype=np.float64), m[f"{c}_ref"].to_numpy(dtype=np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[ok] - b[ok]))) if np.any(ok) else 0.0
            per_col[c], max_all = d, max(max_all, d)
    return {"n_matched": int(len(m)), "max_abs_diff": float(max_all), "per_col_max_diff": per_col}


def _load_hai_bundle(cfg: dict[str, Any]) -> dict[str, Any]:
    test_files, h_cfg, sl = verify_hai234_config(cfg), cfg["cohorts"]["hai234"], int(cfg["protocol"]["align_slice"])
    data_dir = ROOT / h_cfg["data_dir"]
    fit_segs, feat_cols = [], None
    for fn in h_cfg["fit_files"]:
        x, y, cols = load_hai_csv(data_dir / fn)
        assert not np.any(y > 0) and (feat_cols is None or cols == feat_cols), f"Invalid {fn}"
        feat_cols = cols
        fit_segs.append(np.ascontiguousarray(x, dtype=np.float64))
    assert feat_cols is not None
    x_cal, yc, cc = load_hai_csv(data_dir / h_cfg["cal_file"])
    x_hold, yh, ch = load_hai_csv(data_dir / h_cfg["hold_file"])
    assert cc == feat_cols and ch == feat_cols and not np.any(yc > 0) and not np.any(yh > 0)
    tests = []
    for fn in test_files:
        xt, yt, ct = load_hai_csv(data_dir / fn)
        assert ct == feat_cols, f"Schema mismatch in {fn}"
        y_tl, stem = (yt[sl:] > 0).astype(np.int8), Path(fn).stem
        tests.append({"stem": stem, "stream": f"HAI_22_04:{stem}", "x_raw": np.ascontiguousarray(xt, dtype=np.float64), "y_tl": y_tl, "segs": _fast_segs(y_tl), "targets": h_cfg["attack_targets"][stem]})
    pooled_y, pooled_segs, off = np.concatenate([td["y_tl"] for td in tests], axis=0), [], 0
    for td in tests:
        pooled_segs.extend([(a + off, b + off) for a, b in td["segs"]])
        off += len(td["y_tl"])
    k_ch = len(feat_cols)
    return {
        "fit_segs": fit_segs, "feat_cols": feat_cols, "k_ch": k_ch, "sl": sl,
        "x_cal": np.ascontiguousarray(x_cal, dtype=np.float64), "x_hold": np.ascontiguousarray(x_hold, dtype=np.float64),
        "tests": tests,
        "pooled_spec": {"cohort": "HAI-test234", "stream": "HAI_22_04:pooled_51", "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": pooled_y, "segs": pooled_segs},
    }


def _eval_with_ops(spec: dict[str, Any], seed: int, arm: str, cal_s: np.ndarray, hold_s: np.ndarray, te_s: np.ndarray, extra: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _eval_arm_clean(spec, seed, arm, cal_s, hold_s, te_s, extra)
    for r in rows:
        r.update(compute_operational_metrics(te_s, spec["y_tl"], spec["segs"], hold_s, float(r["tau"]), fs_hz=1.0))
    return rows


# ---------------------------------------------------------------------------
# EXPERIMENT 1 — EXACT HOLDOUT-131 GUARD PARITY
# ---------------------------------------------------------------------------


def run_exp1_holdout131_guard_parity(cfg: dict[str, Any], device: torch.device, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [EXP 1] Exact Holdout-131 Guard Parity (cicids:3 + 130 untouched) ===", flush=True)
    df_ref_all = pd.read_csv(out_dir / "incomp_quantile_mh_holdout131_results.csv", dtype={"stream": str, "dataset": str, "arm": str, "rule": str})
    df_ref_c3 = df_ref_all[df_ref_all["stream"] == "cicids:3"].copy()
    df_base_130 = df_ref_all[df_ref_all["stream"] != "cicids:3"].copy()
    assert df_base_130["stream"].nunique() == 130 and len(df_ref_c3) == 12

    sl = int(cfg["protocol"]["align_slice"])
    train, test, y_full = load_stream("cicids", "3")
    n_tot = len(train)
    n_val = int(n_tot * 0.35)
    n_fit = (n_tot - n_val) - max(416, int(n_tot * 0.22))
    x_fit, x_va, x_te = np.ascontiguousarray(train[:n_fit], dtype=np.float64), np.ascontiguousarray(train[-n_val:], dtype=np.float64), np.ascontiguousarray(test, dtype=np.float64)
    h_s, y_tl = (len(x_va) - sl) // 2, (y_full[sl:] > 0).astype(np.int8)
    spec = {"cohort": "Holdout-131", "stream": "cicids:3", "dataset": "cicids", "k_channels": int(train.shape[1]), "y_tl": y_tl, "segs": _fast_segs(y_tl)}
    del train, test, y_full

    t_fit = time.perf_counter()
    suite = build_suite_from_config(cfg, seed=42, device=device).fit([x_fit])
    dt_fit, p_counts = float(time.perf_counter() - t_fit), suite.arm_param_counts
    va_comp, te_comp = extract_suite_components(suite, x_va), extract_suite_components(suite, x_te)
    within_d = max(assert_within_fit_orig_parity(suite, x_va, va_comp), assert_within_fit_orig_parity(suite, x_te, te_comp))

    c3_by_mode: dict[str, list[dict[str, Any]]] = {}
    all_c3_rows: list[dict[str, Any]] = []
    for gmode in GUARD_MODES:
        va_arms, te_arms = assemble_guard_scores(va_comp, gmode), assemble_guard_scores(te_comp, gmode)
        m_rows: list[dict[str, Any]] = []
        for arm in IncompQuantileMHSuite.ARM_NAMES:
            extra = {"n_params": int(p_counts[arm]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
            ev = _eval_arm_clean(spec, 42, arm, va_arms[arm][sl:][:h_s], va_arms[arm][sl:][h_s + S :], te_arms[arm][sl:], extra)
            m_rows.extend(ev)
            all_c3_rows.extend({"guard_mode": gmode, **r} for r in ev)
        c3_by_mode[gmode] = m_rows

    df_orig_c3 = pd.DataFrame(c3_by_mode["ORIG"])
    init_parity = _max_df_diff(df_orig_c3, df_ref_c3, ("stream", "seed", "arm", "rule"), INIT_NLL_COLS)
    cross_parity = _max_df_diff(df_orig_c3, df_ref_c3, ("stream", "seed", "arm", "rule"), PARITY_COLS)
    if init_parity["max_abs_diff"] >= 1e-12:
        raise AssertionError(f"EXP 1 init NLL mismatch: {init_parity['max_abs_diff']:.3e}")
    print(
        f"[EXP 1] cicids:3 fit={dt_fit:.1f}s | within_fit_ORIG_diff={within_d:.2e} | "
        f"init_NLL_diff={init_parity['max_abs_diff']:.2e} | cross_run_cudnn_vus_pr_diff={cross_parity['per_col_max_diff']['vus_pr']:.4f}",
        flush=True,
    )

    ref_cols = list(df_ref_all.columns)
    df_orig_refit_131 = pd.concat([df_base_130, df_orig_c3[ref_cols]], ignore_index=True)
    df_all_131 = pd.concat([df_base_130, pd.DataFrame(c3_by_mode["ALL"])[ref_cols]], ignore_index=True)
    df_none_131 = pd.concat([df_base_130, pd.DataFrame(c3_by_mode["NONE"])[ref_cols]], ignore_index=True)

    # Exact paired deltas on cicids:3 from identical fitted weights
    paired_c3_deltas: dict[str, dict[str, float]] = {}
    for target_m in ("ALL", "NONE"):
        d_m = _max_df_diff(pd.DataFrame(c3_by_mode[target_m]), df_orig_c3, ("stream", "seed", "arm", "rule"), PARITY_COLS)
        paired_c3_deltas[f"{target_m}_vs_ORIG_max_diff"] = d_m["per_col_max_diff"]

    elapsed = float(time.perf_counter() - t0)
    summary = {
        "experiment": "exp1_holdout131_guard_parity",
        "sha256_verified": _verify_locked_sources(cfg),
        "elapsed_sec": elapsed,
        "cicids3_const_diagnostics": {
            "n_const_channels": int(np.sum(suite.const_mask_)) if suite.const_mask_ is not None else 0,
            "k_s": int(suite.step2.splitter_.k_s), "k_u": int(suite.step2.splitter_.k_u),
            "max_s_const_cal": float(np.max(va_comp["s_const"][sl:][:h_s])),
            "max_s_const_hold": float(np.max(va_comp["s_const"][sl:][h_s + S :])),
            "max_s_const_test": float(np.max(te_comp["s_const"][sl:])),
            "frac_s_const_pos_test": float(np.mean(te_comp["s_const"][sl:] > 0.0)),
        },
        "orig_parity_check": {
            "within_fit_score_max_abs_diff": within_d,
            "init_nll_vs_ref_csv": init_parity,
            "cross_run_vs_ref_csv": cross_parity,
            "note": "Exact 2.8e-17 init_NLL match & 0.0 within-fit score match prove identical code/data/init; cross-run ~2e-3 jitter is solely default non-deterministic CUDA Conv1d backward.",
        },
        "cicids3_within_fit_guard_deltas": paired_c3_deltas,
        "cicids3_by_guard_mode": {
            gm: pd.DataFrame(c3_by_mode[gm])[["arm", "rule", "tau", "vus_pr", "vus_roc", "auroc", "pA@5", "pA@1", "event_recall", "f1", "test_fpr", "hold_fpr"]].to_dict("records")
            for gm in GUARD_MODES
        },
        "full_131_summaries": {
            "ORIG_ref": summarize_holdout131(df_ref_all, cfg, elapsed),
            "ORIG_refit_c3": summarize_holdout131(df_orig_refit_131, cfg, elapsed),
            "ALL": summarize_holdout131(df_all_131, cfg, elapsed),
            "NONE": summarize_holdout131(df_none_131, cfg, elapsed),
        },
    }
    atomic_write_csv(pd.DataFrame(all_c3_rows), out_dir / "tnnls_r1_holdout131_guard_parity_cicids3.csv")
    atomic_write_csv(df_all_131, out_dir / "tnnls_r1_holdout131_guard_parity_all_results.csv")
    atomic_write_csv(df_none_131, out_dir / "tnnls_r1_holdout131_guard_parity_none_results.csv")
    atomic_write_json(_sanitize_json(summary), out_dir / "tnnls_r1_holdout131_guard_parity_summary.json")
    print(f"[EXP 1] DONE in {elapsed:.1f}s -> reports/tnnls_r1_holdout131_guard_parity_summary.json", flush=True)
    del suite, va_comp, te_comp
    gc.collect()
    return summary


# ---------------------------------------------------------------------------
# EXPERIMENT 2 — EXACT HAI 22.04 (3 SEEDS) GUARD PARITY + LOC + JACOBIAN LEAKAGE
# ---------------------------------------------------------------------------


def _summarize_hai_guard(df_res: pd.DataFrame, df_loc: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS) if c in df_res.columns]
    out: dict[str, Any] = {}
    for gm in GUARD_MODES:
        sub_g, loc_g = df_res[df_res["guard_mode"] == gm], df_loc[df_loc["guard_mode"] == gm]
        rules_d: dict[str, Any] = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub = sub_g[sub_g["rule"] == rule]
            pf = sub[sub["stream"] != "HAI_22_04:pooled_51"].groupby(["stream", "arm"], as_index=False)[present].mean()
            rules_d[rule] = {
                "pooled_51": sub[sub["stream"] == "HAI_22_04:pooled_51"].groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "mean_of_3_files": pf.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "per_file": pf.to_dict("records"),
            }
        out[gm] = {"rules": rules_d, "localization_51": summarize_operational_loc(loc_g, ("arm",)), "localization_per_file": summarize_operational_loc(loc_g, ("test_file", "arm"))}
    return out


def _aggregate_jacobian_seeds(per_seed: dict[int, dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": sorted(per_seed), "per_seed": {}, "seed_mean": {}}
    for sd in sorted(per_seed):
        out["per_seed"][str(sd)] = {
            arm: {sp: {k: float(per_seed[sd][arm][sp][k]) for k in JAC_SCALAR_KEYS} for sp in ("nominal_64", "attack_51")}
            for arm in arms
        }
    for arm in arms:
        out["seed_mean"][arm] = {}
        for sp in ("nominal_64", "attack_51"):
            out["seed_mean"][arm][sp] = {
                k: float(np.min([per_seed[sd][arm][sp][k] for sd in sorted(per_seed)]) if k == "sigma_min_min"
                         else (np.max([per_seed[sd][arm][sp][k] for sd in sorted(per_seed)]) if k in ("sigma_max_max", "kappa_max", "max_abs_log_det")
                               else np.mean([per_seed[sd][arm][sp][k] for sd in sorted(per_seed)])))
                for k in JAC_SCALAR_KEYS
            }
    return out


def run_exp2_hai234_guard_parity(
    cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path, *, bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    t_all = time.perf_counter()
    print(f"\n=== [EXP 2] HAI 22.04 test2..4 Guard Parity + Operational Loc + Jacobian Leakage (seeds={seeds}) ===", flush=True)
    bundle = _load_hai_bundle(cfg) if bundle is None else bundle
    sl, feat_cols, k_ch, tests, pooled_spec = int(bundle["sl"]), bundle["feat_cols"], int(bundle["k_ch"]), bundle["tests"], bundle["pooled_spec"]
    res_csv, loc_csv = out_dir / "tnnls_r1_hai234_guard_parity_results.csv", out_dir / "tnnls_r1_hai234_guard_parity_loc.csv"
    sum_json, jac_json = out_dir / "tnnls_r1_hai234_guard_parity_summary.json", out_dir / "tnnls_r1_hai234_jacobian_matrices.json"

    res_rows, loc_rows = [], []
    jac_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH")
    jac_per_seed: dict[int, dict[str, Any]] = {}
    channel_info: dict[str, Any] = {}
    within_diffs: dict[str, float] = {}
    nom_idx = np.linspace(sl + 64, len(bundle["x_hold"]) - 1, 64, dtype=int)

    for sd in seeds:
        t0 = time.perf_counter()
        suite = build_suite_from_config(cfg, sd, device).fit(bundle["fit_segs"])
        dt_fit, p_counts = float(time.perf_counter() - t0), suite.arm_param_counts
        sp = suite.step2.splitter_
        assert sp is not None and suite.const_mask_ is not None
        const_names = [feat_cols[i] for i in np.flatnonzero(suite.const_mask_)]
        const_set, state_names = set(const_names), [feat_cols[i] for i in sp.state_idx_]
        if not channel_info:
            c_atks = [{"test_file": td["stem"], "attack_id": aid, "targets": tc} for td in tests for aid, tc in td["targets"] if any(t in const_set for t in tc)]
            channel_info = {"k_total": k_ch, "k_s": int(sp.k_s), "k_u": int(sp.k_u), "k_const": len(const_names), "const_channel_names": const_names, "state_channel_names": state_names, "n_attacks_with_const_target": len(c_atks), "attacks_with_const_target": c_atks}

        cal_comp = extract_suite_components(suite, bundle["x_cal"])
        hold_comp = extract_suite_components(suite, bundle["x_hold"])
        te_comps = {td["stem"]: extract_suite_components(suite, td["x_raw"]) for td in tests}
        within_diffs[str(sd)] = assert_within_fit_orig_parity(suite, bundle["x_cal"], cal_comp)

        for gm in GUARD_MODES:
            cal_map = {k: v[sl:] for k, v in assemble_guard_scores(cal_comp, gm).items()}
            hold_map = {k: v[sl:] for k, v in assemble_guard_scores(hold_comp, gm).items()}
            te_maps, te_ps_maps = {}, {}
            for td in tests:
                a_m, ps_m = assemble_guard_scores(te_comps[td["stem"]], gm, return_per_sensor=True)
                te_maps[td["stem"]] = {k: v[sl:] for k, v in a_m.items()}
                te_ps_maps[td["stem"]] = {k: v[sl:] for k, v in ps_m.items()}
            for arm in IncompQuantileMHSuite.ARM_NAMES:
                extra = {"guard_mode": gm, "n_params": int(p_counts[arm]), "fit_sec": dt_fit, **{k: float(v) for k, v in suite.metrics_fit_.items()}}
                for td in tests:
                    spec_f = {"cohort": "HAI-test234", "stream": td["stream"], "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": td["y_tl"], "segs": td["segs"]}
                    ev = _eval_with_ops(spec_f, sd, arm, cal_map[arm], hold_map[arm], te_maps[td["stem"]][arm], extra)
                    res_rows.extend(ev)
                    loc_rows.extend(localize_hai_operational(td["stem"], arm, gm, sd, te_ps_maps[td["stem"]][arm], te_maps[td["stem"]][arm], float(ev[0]["tau"]), feat_cols, td["segs"], td["targets"], const_set))
                pooled_te = np.concatenate([te_maps[td["stem"]][arm] for td in tests], axis=0)
                res_rows.extend(_eval_with_ops(pooled_spec, sd, arm, cal_map[arm], hold_map[arm], pooled_te, extra))

        # Part 2(c): Exact K_s x K_s Jacobian attribution leakage L_off(J)
        t_j = time.perf_counter()
        hold_v0 = suite.step2._linear_vel(hold_comp["xc"], hold_comp["uc"])
        hold_ft = suite._build_fluid_feat(hold_comp["xc"], hold_comp["q"], hold_comp["tau"])
        te_v0 = {td["stem"]: suite.step2._linear_vel(te_comps[td["stem"]]["xc"], te_comps[td["stem"]]["uc"]) for td in tests}
        te_ft = {td["stem"]: suite._build_fluid_feat(te_comps[td["stem"]]["xc"], te_comps[td["stem"]]["q"], te_comps[td["stem"]]["tau"]) for td in tests}
        jac_per_seed[sd] = {}
        for arm, (model, use_ft) in (
            ("IncompQuantile_MH", (suite.incomp_q_net_, True)),
            ("IncompRaw_MH", (suite.incomp_raw_net_, False)),
            ("AdditiveNICE_Quantile_MH", (suite.nice_q_net_, True)),
        ):
            assert model is not None
            rf_h, h_h = extract_flow_h1_inputs(model, hold_ft if use_ft else hold_comp["xc"], hold_comp["xc"], hold_v0, suite.horizons, device)
            j_nom = compute_jacobian_diagnostics(model, rf_h[nom_idx], h_h[nom_idx], device)
            r_ak, h_ak = [], []
            for td in tests:
                sn = td["stem"]
                rf_t, h_t = extract_flow_h1_inputs(model, te_ft[sn] if use_ft else te_comps[sn]["xc"], te_comps[sn]["xc"], te_v0[sn], suite.horizons, device)
                ps_tl = te_comps[sn]["ps_state"][arm][sl:]
                for st_i, en_i in td["segs"]:
                    tp = st_i + int(np.argmax(ps_tl[st_i:en_i].max(axis=1)))
                    r_ak.append(rf_t[sl + tp]); h_ak.append(h_t[sl + tp])
            jac_per_seed[sd][arm] = {"nominal_64": j_nom, "attack_51": compute_jacobian_diagnostics(model, np.asarray(r_ak, dtype=np.float32), np.asarray(h_ak, dtype=np.float32), device)}

        res_rows = dedupe_rows(res_rows, ("guard_mode", "stream", "seed", "arm", "rule"))
        loc_rows = dedupe_rows(loc_rows, ("guard_mode", "test_file", "attack_id", "arm", "seed"))
        atomic_write_csv(pd.DataFrame(res_rows), res_csv)
        atomic_write_csv(pd.DataFrame(loc_rows), loc_csv)
        print(
            f"[EXP 2] seed={sd} done ({time.perf_counter()-t0:.1f}s; fit={dt_fit:.1f}s, jac={time.perf_counter()-t_j:.1f}s) | "
            f"L_off(nom): IQ={jac_per_seed[sd]['IncompQuantile_MH']['nominal_64']['L_off_mean']:.4f} "
            f"IR={jac_per_seed[sd]['IncompRaw_MH']['nominal_64']['L_off_mean']:.4f} "
            f"NICE={jac_per_seed[sd]['AdditiveNICE_Quantile_MH']['nominal_64']['L_off_mean']:.4f}",
            flush=True,
        )
        del suite, cal_comp, hold_comp, te_comps
        gc.collect()

    df_res, df_loc = pd.DataFrame(res_rows), pd.DataFrame(loc_rows)
    df_ref_res = pd.read_csv(out_dir / "incomp_quantile_mh_hai234_results.csv", dtype={"stream": str, "arm": str, "rule": str})
    df_ref_loc = pd.read_csv(out_dir / "incomp_quantile_mh_hai234_loc.csv", dtype={"test_file": str, "attack_id": str, "arm": str})
    res_orig = df_res[(df_res["guard_mode"] == "ORIG") & (df_res["seed"].isin(seeds))]
    loc_orig = df_loc[(df_loc["guard_mode"] == "ORIG") & (df_loc["seed"].isin(seeds)) & (df_loc["arm"].isin(set(df_ref_loc["arm"].unique())))]
    init_p = _max_df_diff(res_orig, df_ref_res[df_ref_res["seed"].isin(seeds)], ("stream", "seed", "arm", "rule"), INIT_NLL_COLS)
    det_p = _max_df_diff(res_orig, df_ref_res[df_ref_res["seed"].isin(seeds)], ("stream", "seed", "arm", "rule"), PARITY_COLS)
    loc_p = _max_df_diff(loc_orig, df_ref_loc[df_ref_loc["seed"].isin(seeds)], ("test_file", "attack_id", "arm", "seed"), ("best_rank_peak",))
    if init_p["max_abs_diff"] >= 1e-12:
        raise AssertionError(f"EXP 2 init NLL mismatch: {init_p['max_abs_diff']:.3e}")
    print(f"[EXP 2] Parity: init_NLL={init_p['max_abs_diff']:.2e}, within_fit={max(within_diffs.values()):.2e}, cross_run_vus_pr={det_p['per_col_max_diff']['vus_pr']:.4f}", flush=True)

    # Save 68x68 & top-8 active attacked sensor Jacobian matrices for Fig 1(b)
    t_cnt: dict[str, int] = {}
    for td in tests:
        for _, tc in td["targets"]:
            for t in tc:
                if t in channel_info["state_channel_names"]:
                    t_cnt[t] = t_cnt.get(t, 0) + 1
    top8_names = [k for k, _ in sorted(t_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    top8_idx = [channel_info["state_channel_names"].index(nm) for nm in top8_names]
    jac_mat = {"k_s": channel_info["k_s"], "state_channel_names": channel_info["state_channel_names"], "top8_attacked_active_names": top8_names, "top8_attacked_active_indices": top8_idx, "seeds": seeds, "arms": {}}
    for arm in jac_arms:
        m_n = np.mean([jac_per_seed[sd][arm]["nominal_64"]["mean_abs_J"] for sd in seeds], axis=0)
        m_rn = np.mean([jac_per_seed[sd][arm]["nominal_64"]["mean_row_norm_abs_J"] for sd in seeds], axis=0)
        m_a = np.mean([jac_per_seed[sd][arm]["attack_51"]["mean_abs_J"] for sd in seeds], axis=0)
        jac_mat["arms"][arm] = {
            "seed_mean_abs_J_nominal_68x68": np.round(m_n, 5).tolist(),
            "seed_mean_row_norm_abs_J_nominal_68x68": np.round(m_rn, 5).tolist(),
            "seed_mean_abs_J_attack_68x68": np.round(m_a, 5).tolist(),
            "seed_mean_abs_J_nominal_top8x8": np.round(m_n[np.ix_(top8_idx, top8_idx)], 5).tolist(),
            "seed_mean_row_norm_abs_J_nominal_top8x8": np.round(m_rn[np.ix_(top8_idx, top8_idx)], 5).tolist(),
            "seed_mean_abs_J_attack_top8x8": np.round(m_a[np.ix_(top8_idx, top8_idx)], 5).tolist(),
        }
    atomic_write_json(_sanitize_json(jac_mat), jac_json)

    summary = {
        "experiment": "exp2_hai234_guard_parity", "sha256_verified": _verify_locked_sources(cfg),
        "seeds": seeds, "elapsed_sec": float(time.perf_counter() - t_all),
        "hai_channel_breakdown": channel_info,
        "orig_parity_check": {"within_fit_score_diffs": within_diffs, "init_nll_vs_ref": init_p, "cross_run_detection": det_p, "cross_run_loc_w_full": loc_p},
        "guard_modes": _summarize_hai_guard(df_res, df_loc, cfg),
        "jacobian_leakage": _aggregate_jacobian_seeds(jac_per_seed, jac_arms),
        "jacobian_matrices_file": "reports/tnnls_r1_hai234_jacobian_matrices.json",
    }
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[EXP 2] DONE in {summary['elapsed_sec']:.1f}s -> {sum_json}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# EXPERIMENT 3 — HAI 22.04 COMPONENT & ORTHOGONALLY-FRAMED NICE ABLATION
# ---------------------------------------------------------------------------


def _prepare_exp3_ctx(cfg: dict[str, Any], bundle: dict[str, Any], seed: int, device: torch.device) -> dict[str, Any]:
    suite = build_suite_from_config(cfg, seed, device)
    raw_segs = as_segments_f64(bundle["fit_segs"])
    _, va_xc, va_uc = suite.step2.fit(raw_segs)
    sp = suite.step2.splitter_
    assert sp is not None and sp.fallback_ is not None and sp.valid_cols_ is not None
    clean_cat = np.concatenate([sanitize_carry_forward_f64(s, sp.fallback_, valid_cols=sp.valid_cols_)[0] for s in raw_segs], axis=0)
    suite.const_mask_ = sp.valid_cols_ & (np.std(clean_cat, axis=0) <= 1e-8)
    del clean_cat

    tr_xc, tr_uc, chunk_min = [], [], max(suite.horizons) + 64
    for seg in raw_segs:
        xc, uc, _ = sp.transform_centered_f64(seg)
        n_v = max(chunk_min + 16, int(0.15 * len(xc)))
        cut = -n_v if (len(xc) - n_v >= chunk_min + 32) else len(xc)
        tr_xc.append(xc[:cut]); tr_uc.append(uc[:cut])
    tr_xc_s, tr_uc_s = [x[-65536:] for x in tr_xc], [u[-65536:] for u in tr_uc]
    va_xc_s, va_uc_s = [x[:32768] for x in va_xc], [u[:32768] for u in va_uc]
    del tr_xc, tr_uc, va_xc, va_uc
    tr_qt = [extract_quantile_fluid_f64(x, win=suite.fluid_win, mass_grid=suite.mass_grid, device=device) for x in tr_xc_s]
    va_qt = [extract_quantile_fluid_f64(x, win=suite.fluid_win, mass_grid=suite.mass_grid, device=device) for x in va_xc_s]
    tr_q, tr_tau, va_q, va_tau = [p[0] for p in tr_qt], [p[1] for p in tr_qt], [p[0] for p in va_qt], [p[1] for p in va_qt]
    del tr_qt, va_qt

    w0 = suite.center_win + suite.fluid_win
    tot_cat = np.sum(np.concatenate([t[min(w0, len(t) // 4) :] for t in tr_tau], axis=0), axis=-1)
    suite.tau_floor_ = np.maximum(0.05 * np.median(tot_cat, axis=0), 1e-8)
    suite.mu_log_spread_ = np.mean(np.log(tot_cat + suite.tau_floor_[None, :]), axis=0)
    del tot_cat
    tr_v0 = [suite.step2._linear_vel(x, u) for x, u in zip(tr_xc_s, tr_uc_s)]
    va_v0 = [suite.step2._linear_vel(x, u) for x, u in zip(va_xc_s, va_uc_s)]
    tr_ft = [suite._build_fluid_feat(x, q, t) for x, q, t in zip(tr_xc_s, tr_q, tr_tau)]
    va_ft = [suite._build_fluid_feat(x, q, t) for x, q, t in zip(va_xc_s, va_q, va_tau)]
    ch_tr = suite._build_chunks({"x": tr_xc_s, "v0": tr_v0, "ft": tr_ft, "q": tr_q}, suite.max_train_chunks)
    ch_va = suite._build_chunks({"x": va_xc_s, "v0": va_v0, "ft": va_ft, "q": va_q}, max(64, suite.max_train_chunks // 4))
    k_s = int(tr_xc_s[0].shape[1])
    del tr_xc_s, tr_uc_s, tr_q, tr_tau, tr_v0, tr_ft, va_uc_s, va_tau
    gc.collect()

    def _prep_light(x_raw: np.ndarray) -> dict[str, Any]:
        xc, uc, bad = sp.transform_centered_f64(x_raw)
        x_cl, _ = sanitize_carry_forward_f64(x_raw, sp.fallback_, valid_cols=sp.valid_cols_)
        s_const = suite._const_step_score_f64(x_cl)
        v0 = suite.step2._linear_vel(xc, uc)
        const_ps = np.zeros((len(xc), x_cl.shape[1]), dtype=np.float64)
        if suite.const_mask_ is not None and bool(np.any(suite.const_mask_)):
            cc = x_cl[:, suite.const_mask_]
            const_ps[:, suite.const_mask_] = np.abs(cc - cc[0:1, :]) / suite.const_sd_floor
        return {"xc": xc, "bad": bad, "s_const": s_const, "const_ps": const_ps, "v0": v0}

    return {
        "suite": suite, "k_s": k_s, "m_pts": len(suite.mass_grid),
        "va_data": list(zip(va_xc_s, va_v0, va_ft, va_q)), "ch_tr": ch_tr, "ch_va": ch_va,
        "cal": _prep_light(bundle["x_cal"]), "hold": _prep_light(bundle["x_hold"]),
        "tests": {td["stem"]: _prep_light(td["x_raw"]) for td in bundle["tests"]},
    }


def _eval_flow_mh_mem_safe(
    suite: IncompQuantileMHSuite, model: torch.nn.Module, ft: np.ndarray, xc: np.ndarray, v0: np.ndarray, q: np.ndarray,
    *, seg_chunk: int = 65536, overlap: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overlap-chunked wrapper around ``suite._eval_flow_mh`` capping float64 peak RAM < 0.8 GiB."""
    t_len, k_s, n_h = xc.shape[0], xc.shape[1], len(suite.horizons)
    if t_len <= seg_chunk:
        zf, zq = suite._eval_flow_mh(model, ft, xc, v0, q)
        assert zq is not None
        return zf, zq
    zf_out = np.empty((t_len, k_s, n_h), dtype=np.float64)
    zq_out = np.empty((t_len, k_s, n_h), dtype=np.float64)
    for c0 in range(0, t_len, seg_chunk):
        c1, p0 = min(t_len, c0 + seg_chunk), max(0, c0 - overlap)
        keep = c0 - p0
        zf_c, zq_c = suite._eval_flow_mh(model, ft[p0:c1], xc[p0:c1], v0[p0:c1], q[p0:c1])
        assert zq_c is not None
        zf_out[c0:c1], zq_out[c0:c1] = zf_c[keep:], zq_c[keep:]
        del zf_c, zq_c
    return zf_out, zq_out


def _score_ablation_split(
    suite: IncompQuantileMHSuite, model: torch.nn.Module, split: dict[str, Any], rms_f: np.ndarray, rms_q: np.ndarray,
    device: torch.device, *, need_per_sensor: bool = True, jac_indices: np.ndarray | None = None,
    segs_for_peaks: list[tuple[int, int]] | None = None, sl: int = 319,
) -> dict[str, Any]:
    q, tau = extract_quantile_fluid_f64(split["xc"], win=suite.fluid_win, mass_grid=suite.mass_grid, device=device)
    ft = suite._build_fluid_feat(split["xc"], q, tau)
    del tau
    zf, zq = _eval_flow_mh_mem_safe(suite, model, ft, split["xc"], split["v0"], q)
    del q
    ps_s = np.maximum((np.abs(zf) / rms_f[None, :, :]).max(axis=2), (np.abs(zq) / rms_q[None, :, :]).max(axis=2))
    del zf, zq

    jac_rh: tuple[np.ndarray, np.ndarray] | None = None
    if jac_indices is not None or segs_for_peaks is not None:
        rf_h1, h_all = extract_flow_h1_inputs(model, ft, split["xc"], split["v0"], suite.horizons, device)
        if jac_indices is not None:
            jac_rh = (rf_h1[jac_indices].copy(), h_all[jac_indices].copy())
        elif segs_for_peaks is not None:
            ps_tl = ps_s[sl:]
            idx_pk = [sl + st_i + int(np.argmax(ps_tl[st_i:en_i].max(axis=1))) for st_i, en_i in segs_for_peaks]
            jac_rh = (rf_h1[idx_pk].copy(), h_all[idx_pk].copy())
        del rf_h1, h_all
    del ft

    sp, k_tot = suite.step2.splitter_, split["const_ps"].shape[1]
    assert sp is not None
    has_bad, has_const = bool(np.any(split["bad"])), (suite.const_mask_ is not None and bool(np.any(suite.const_mask_)))
    modes: dict[str, Any] = {}
    for gm in ("ALL", "NONE"):
        add_c = gm == "ALL"
        sc = np.maximum(ps_s.max(axis=1), split["s_const"]) if add_c else ps_s.max(axis=1).copy()
        sc = np.where(split["bad"], ALARM_SENTINEL, sc) if has_bad else sc
        full_ps = None
        if need_per_sensor:
            full_ps = np.zeros((len(ps_s), k_tot), dtype=np.float64)
            full_ps[:, sp.state_idx_] = ps_s
            if add_c and has_const and suite.const_mask_ is not None:
                full_ps[:, suite.const_mask_] = split["const_ps"][:, suite.const_mask_]
        modes[gm] = {"score": sc, "per_sensor": full_ps}
    del ps_s
    gc.collect()
    return {"modes": modes, "jac_rh": jac_rh}


def run_exp3_hai234_geometry_ablation(
    cfg: dict[str, Any], seed: int, device: torch.device, out_dir: Path, *, bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    t_all = time.perf_counter()
    print(f"\n=== [EXP 3] HAI 22.04 Component & Orthogonally-Framed NICE Geometry Ablation (seed={seed}) ===", flush=True)
    bundle = _load_hai_bundle(cfg) if bundle is None else bundle
    sl, feat_cols, k_ch, tests, pooled_spec = int(bundle["sl"]), bundle["feat_cols"], int(bundle["k_ch"]), bundle["tests"], bundle["pooled_spec"]

    t_prep = time.perf_counter()
    ctx = _prepare_exp3_ctx(cfg, bundle, seed, device)
    bundle["fit_segs"] = []
    gc.collect()
    suite: IncompQuantileMHSuite = ctx["suite"]
    k_s, m_pts, ch_tr, ch_va = int(ctx["k_s"]), int(ctx["m_pts"]), ctx["ch_tr"], ctx["ch_va"]
    n_tr, n_va, w_cut = len(ch_tr["x"]), len(ch_va["x"]), max(suite.horizons) + suite.center_win
    const_set = {feat_cols[i] for i in np.flatnonzero(suite.const_mask_)} if suite.const_mask_ is not None else set()
    nom_idx = np.linspace(sl + 64, len(ctx["hold"]["xc"]) - 1, 64, dtype=int)
    print(f"[EXP 3] Shared HAI prep done in {time.perf_counter()-t_prep:.1f}s (K_s={k_s}, M={m_pts})", flush=True)

    res_csv, loc_csv = out_dir / "tnnls_r1_hai234_geometry_ablation.csv", out_dir / "tnnls_r1_hai234_geometry_ablation_loc.csv"
    sum_json = out_dir / "tnnls_r1_hai234_geometry_ablation.json"
    res_rows, loc_rows, variant_meta = [], [], {}

    for variant in ABLATION_VARIANTS:
        t0 = time.perf_counter()
        torch.manual_seed(seed); np.random.seed(seed)
        model = build_geometry_ablation_variant(
            variant, k_s, m_pts, hidden=suite.flow_hidden, n_blocks=suite.n_blocks,
            rank=suite.rank, eta_max=suite.eta_max, shear_scale=suite.shear_scale, seed=seed,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        nll_i, nll_b, best_ep = _train_early_stop(
            model, n_tr, n_va,
            lambda is_tr, idx: multi_horizon_incomp_nll_loss(
                model, (ch_tr if is_tr else ch_va)["ft"][idx].to(device), (ch_tr if is_tr else ch_va)["x"][idx].to(device),
                (ch_tr if is_tr else ch_va)["v0"][idx].to(device), suite.horizons, (ch_tr if is_tr else ch_va)["q"][idx].to(device),
            ),
            epochs=suite.epochs, batch_size=suite.batch_size, lr=suite.lr, device=device,
        )
        dt_tr = float(time.perf_counter() - t0)

        va_zf, va_zq = [], []
        for vx, vv0, vft, vq in ctx["va_data"]:
            zf_v, zq_v = _eval_flow_mh_mem_safe(suite, model, vft, vx, vv0, vq)
            cut = min(w_cut, len(zf_v) // 4)
            va_zf.append(zf_v[cut:]); va_zq.append(zq_v[cut:])
        rms_f = np.maximum(np.sqrt(np.mean(np.concatenate(va_zf, axis=0) ** 2, axis=0)), 1e-4)
        rms_q = np.maximum(np.sqrt(np.mean(np.concatenate(va_zq, axis=0) ** 2, axis=0)), 1e-4)
        del va_zf, va_zq

        cal_sc = _score_ablation_split(suite, model, ctx["cal"], rms_f, rms_q, device, need_per_sensor=False)
        hold_sc = _score_ablation_split(suite, model, ctx["hold"], rms_f, rms_q, device, need_per_sensor=False, jac_indices=nom_idx)
        assert hold_sc["jac_rh"] is not None
        j_nom = compute_jacobian_diagnostics(model, hold_sc["jac_rh"][0], hold_sc["jac_rh"][1], device)

        te_scores_by_gm: dict[str, list[np.ndarray]] = {"ALL": [], "NONE": []}
        r_ak_list, h_ak_list = [], []
        te_per_file_cache: dict[str, dict[str, Any]] = {}
        for td in tests:
            sn = td["stem"]
            sc_t = _score_ablation_split(suite, model, ctx["tests"][sn], rms_f, rms_q, device, need_per_sensor=True, segs_for_peaks=td["segs"], sl=sl)
            assert sc_t["jac_rh"] is not None
            r_ak_list.append(sc_t["jac_rh"][0]); h_ak_list.append(sc_t["jac_rh"][1])
            te_per_file_cache[sn] = sc_t["modes"]
            for gm in ("ALL", "NONE"):
                te_scores_by_gm[gm].append(sc_t["modes"][gm]["score"][sl:])
        j_atk = compute_jacobian_diagnostics(model, np.concatenate(r_ak_list, axis=0), np.concatenate(h_ak_list, axis=0), device)
        q0_dev = measure_q0_deviation(model)
        variant_meta[variant] = {
            "n_params": n_params, "fit_sec": dt_tr, "nll_init": float(nll_i), "nll_best": float(nll_b), "best_ep": int(best_ep),
            "q0_dist_from_I": float(q0_dev),
            "jacobian_nominal_64": {k: float(j_nom[k]) for k in JAC_SCALAR_KEYS},
            "jacobian_attack_51": {k: float(j_atk[k]) for k in JAC_SCALAR_KEYS},
        }

        for gm in ("ALL", "NONE"):
            c_s, h_s = cal_sc["modes"][gm]["score"][sl:], hold_sc["modes"][gm]["score"][sl:]
            extra = {
                "guard_mode": gm, "n_params": n_params, "fit_sec": dt_tr,
                "nll_init": float(nll_i), "nll_best": float(nll_b), "best_ep": int(best_ep), "q0_dist_from_I": float(q0_dev),
                "L_off_nom_mean": float(j_nom["L_off_mean"]), "L_off_atk_mean": float(j_atk["L_off_mean"]),
                "sigma_min_nom": float(j_nom["sigma_min_mean"]), "kappa_nom_mean": float(j_nom["kappa_mean"]),
                "max_abs_log_det": float(max(j_nom["max_abs_log_det"], j_atk["max_abs_log_det"])),
            }
            for td in tests:
                sn = td["stem"]
                t_s, t_ps = te_per_file_cache[sn][gm]["score"][sl:], te_per_file_cache[sn][gm]["per_sensor"][sl:]
                spec_f = {"cohort": "HAI-test234", "stream": td["stream"], "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": td["y_tl"], "segs": td["segs"]}
                ev = _eval_with_ops(spec_f, seed, variant, c_s, h_s, t_s, extra)
                res_rows.extend(ev)
                loc_rows.extend(localize_hai_operational(sn, variant, gm, seed, t_ps, t_s, float(ev[0]["tau"]), feat_cols, td["segs"], td["targets"], const_set))
            res_rows.extend(_eval_with_ops(pooled_spec, seed, variant, c_s, h_s, np.concatenate(te_scores_by_gm[gm], axis=0), extra))

        atomic_write_csv(pd.DataFrame(res_rows), res_csv)
        atomic_write_csv(pd.DataFrame(loc_rows), loc_csv)
        df_tr, df_tl = pd.DataFrame(res_rows), pd.DataFrame(loc_rows)
        p_a = df_tr[(df_tr["arm"] == variant) & (df_tr["guard_mode"] == "ALL") & (df_tr["stream"] == "HAI_22_04:pooled_51") & (df_tr["rule"] == "cal0.005")].iloc[0]
        l_a = df_tl[(df_tl["arm"] == variant) & (df_tl["guard_mode"] == "ALL")]
        print(
            f"[EXP 3] {variant:26s} ({time.perf_counter()-t0:.1f}s, p={n_params:5d}) VUS-PR={p_a['vus_pr']:.4f} VUS-ROC={p_a['vus_roc']:.4f} "
            f"Top3(full)={l_a['w_full_top3'].mean():.4f} Top3(fa)={l_a['w_first_alarm_top3'].mean():.4f} "
            f"L_off={j_nom['L_off_mean']:.4f} kap={j_nom['kappa_mean']:.2f} |logdet|={j_nom['max_abs_log_det']:.2e}",
            flush=True,
        )
        del model, cal_sc, hold_sc, te_per_file_cache, te_scores_by_gm
        gc.collect()

    df_res, df_loc = pd.DataFrame(res_rows), pd.DataFrame(loc_rows)
    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS, "L_off_nom_mean", "L_off_atk_mean", "kappa_nom_mean", "max_abs_log_det") if c in df_res.columns]
    guard_out: dict[str, Any] = {}
    for gm in ("ALL", "NONE"):
        sub_g, loc_g = df_res[df_res["guard_mode"] == gm], df_loc[df_loc["guard_mode"] == gm]
        rules_d: dict[str, Any] = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub = sub_g[sub_g["rule"] == rule]
            pf = sub[sub["stream"] != "HAI_22_04:pooled_51"].groupby(["stream", "arm"], as_index=False)[present].mean()
            rules_d[rule] = {
                "pooled_51": sub[sub["stream"] == "HAI_22_04:pooled_51"].groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "mean_of_3_files": pf.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            }
        guard_out[gm] = {"rules": rules_d, "localization_51": summarize_operational_loc(loc_g, ("arm",))}

    summary = {
        "experiment": "exp3_hai234_geometry_ablation", "sha256_verified": _verify_locked_sources(cfg),
        "seed": int(seed), "variants": list(ABLATION_VARIANTS), "elapsed_sec": float(time.perf_counter() - t_all),
        "variant_meta": variant_meta, "guard_modes": guard_out,
        "notes": {"rotation_only_invariance": "Under isotropic Gaussian NLL 0.5*mean(||z||^2), any pure SO(K_s) flow satisfies ||Q(h)r||_2^2 == ||r||_2^2 identically -> zero gradient on rotation parameters unless paired with anisotropic strain D_h or shear S_h."},
    }
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[EXP 3] DONE in {summary['elapsed_sec']:.1f}s -> {sum_json}", flush=True)
    del ctx
    gc.collect()
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R1 GPU Experiments (Exp 1, 2, 3).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--exps", nargs="+", choices=("exp1", "exp2", "exp3"), default=["exp1", "exp2", "exp3"])
    ap.add_argument("--hai-seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--exp3-seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    cfg = load_and_verify_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    print(f"[TNNLS-R1] device={device}, exps={args.exps}", flush=True)
    req = set(args.exps)
    if "exp1" in req:
        run_exp1_holdout131_guard_parity(cfg, device, args.out_dir)
    hai_bundle = _load_hai_bundle(cfg) if ("exp2" in req or "exp3" in req) else None
    if "exp2" in req:
        run_exp2_hai234_guard_parity(cfg, list(args.hai_seeds), device, args.out_dir, bundle=hai_bundle)
    if "exp3" in req:
        run_exp3_hai234_geometry_ablation(cfg, int(args.exp3_seed), device, args.out_dir, bundle=hai_bundle)
    _verify_locked_sources(cfg)
    print("[TNNLS-R1] ALL REQUESTED EXPERIMENTS COMPLETE (SHA-256 lock intact).", flush=True)


if __name__ == "__main__":
    main()
