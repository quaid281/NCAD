#!/usr/bin/env python3
"""Single-Shot Strictly Frozen Confirmatory Evaluation of Fiber-Cauchy-Fisher
on Untouched Main-118 SMAP+MSL (n=53: 36 Point, 15 Contextual, 2 Mixed).

Reuses the exact frozen Dev-19 Fiber-Cauchy-Fisher scoring rule imported
directly from `scripts/alien_cmd/ablate_scoring_dev19.py` (ZERO tuning,
ZERO parameter changes, [INV-FROZEN-DEV-ONLY]) across 3 seeds {42, 123, 456}.

Evaluates 6 arms on shared per-(stream, seed) residuals:
  - CA-NeuralBTSP: CA-Resolvent, CA-CauchyNLL, Fiber-Cauchy-Fisher
  - Online LOO NLMS (classical control): NLMS-Resolvent, NLMS-CauchyNLL, NLMS-Fiber-Cauchy-Fisher

Outputs:
  - reports/alien_cmd_fcf_untouched_smap_msl.csv
  - reports/alien_cmd_fcf_untouched_smap_msl.json
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Preserve canonical import order (src.models before scripts.*).
import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import OnlineLOO_NLMS, _to_asinh

from scripts.alien_cmd.ablate_scoring_dev19 import (
    empirical_upper_pvals,
    fit_all_scoring_heads,
    fit_conformal_ref,
    fit_coord_damped_stats,
    partition_fiber_base,
    score_all_heads,
    score_cauchy_nll,
)
from scripts.run_alien_btsp_dev19_pilot import _holm_bonferroni, _sync_cuda, _wilcoxon_with_ci
from scripts.run_laminar_paired_benchmarks import W, _standardize_arrays, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

NASA_MANIFEST = ROOT / "reports" / "smap_msl_class_manifest.csv"
NULL_BASELINES = ROOT / "reports" / "btsp_r3_null_pauc_baselines.csv"
REF_BIN_CSV = ROOT / "reports" / "ablation_binary_compress_smap_msl.csv"
REF_M118_CSV = ROOT / "reports" / "alien_cauchynll_untouched_m118.csv"
OUT_CSV = ROOT / "reports" / "alien_cmd_fcf_untouched_smap_msl.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_fcf_untouched_smap_msl.json"

SEEDS: tuple[int, ...] = (42, 123, 456)
HEADS: tuple[str, ...] = ("Resolvent", "CauchyNLL", "Fiber-Cauchy-Fisher")
ARM_ORDER: tuple[str, ...] = (
    "CA-Resolvent",
    "CA-CauchyNLL",
    "Fiber-Cauchy-Fisher",
    "NLMS-Resolvent",
    "NLMS-CauchyNLL",
    "NLMS-Fiber-Cauchy-Fisher",
)
FAILING_CTX4: frozenset[str] = frozenset(("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3"))
SAT_POINT3: frozenset[str] = frozenset(("SMAP:R-1", "SMAP:D-5", "SMAP:B-1"))
SUMMARY_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "point_f1",
    "test_fpr", "hold_fpr", "max_w", "fit_s", "score_s", "ms_per_step",
)
WILCOXON_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")


def _arm_name(predictor: str, head: str) -> str:
    if predictor == "CA-NeuralBTSP":
        return head if head == "Fiber-Cauchy-Fisher" else f"CA-{head}"
    if predictor == "Online LOO NLMS":
        return f"NLMS-{head}"
    raise ValueError(f"Unsupported predictor: {predictor}")


def fit_frozen_fcf_heads(x_tr_seq: np.ndarray, res_sel: np.ndarray, res_q: np.ndarray) -> tuple[dict[str, Any], dict[str, float]]:
    """Fit Resolvent, CauchyNLL, and exact frozen Dev-19 Fiber-Cauchy-Fisher on X_tr + (X_sel, X_q)."""
    t0 = time.perf_counter()
    f_idx, b_idx = partition_fiber_base(x_tr_seq)
    has_split = (len(f_idx) > 0) and (len(b_idx) > 0)
    dt_p = time.perf_counter() - t0

    t0 = time.perf_counter()
    wh_all = _build_whitener_from_residuals([res_sel, res_q], gain_floor=0.0)
    dt_res = time.perf_counter() - t0

    t0 = time.perf_counter()
    st_all = fit_coord_damped_stats(res_sel, res_q)
    dt_chy = time.perf_counter() - t0

    fcf: dict[str, Any] = {"has_split": has_split, "f_idx": f_idx, "b_idx": b_idx}
    if has_split:
        t0 = time.perf_counter()
        st_f = fit_coord_damped_stats(res_sel[:, f_idx], res_q[:, f_idx])
        st_b = fit_coord_damped_stats(res_sel[:, b_idx], res_q[:, b_idx])
        ref_cf = fit_conformal_ref(score_cauchy_nll(res_sel[:, f_idx], st_f), score_cauchy_nll(res_q[:, f_idx], st_f))
        ref_cb = fit_conformal_ref(score_cauchy_nll(res_sel[:, b_idx], st_b), score_cauchy_nll(res_q[:, b_idx], st_b))
        dt_fcf = dt_p + (time.perf_counter() - t0)
        fcf.update({"st_f": st_f, "st_b": st_b, "ref_c_f": ref_cf, "ref_c_b": ref_cb})
    else:
        dt_fcf = dt_p + dt_chy

    return {"wh_all": wh_all, "st_all": st_all, "fcf": fcf}, {
        "Resolvent": dt_res, "CauchyNLL": dt_chy, "Fiber-Cauchy-Fisher": dt_fcf,
    }


def score_frozen_fcf_heads(res_blk: np.ndarray, state: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Score one causal block across Resolvent, CauchyNLL, and frozen Fiber-Cauchy-Fisher."""
    if len(res_blk) == 0:
        z = np.zeros(0, dtype=np.float32)
        return {h: z.copy() for h in HEADS}, {h: 0.0 for h in HEADS}

    scores, times = {}, {}
    t0 = time.perf_counter()
    scores["Resolvent"] = _whiten_norm(res_blk, state["wh_all"])
    times["Resolvent"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores["CauchyNLL"] = score_cauchy_nll(res_blk, state["st_all"])
    times["CauchyNLL"] = time.perf_counter() - t0

    fcf = state["fcf"]
    if fcf["has_split"]:
        f_idx, b_idx = fcf["f_idx"], fcf["b_idx"]
        t0 = time.perf_counter()
        pf_c = empirical_upper_pvals(fcf["ref_c_f"], score_cauchy_nll(res_blk[:, f_idx], fcf["st_f"]))
        pb_c = empirical_upper_pvals(fcf["ref_c_b"], score_cauchy_nll(res_blk[:, b_idx], fcf["st_b"]))
        scores["Fiber-Cauchy-Fisher"] = (-2.0 * (np.log(pf_c) + np.log(pb_c))).astype(np.float32)
        times["Fiber-Cauchy-Fisher"] = time.perf_counter() - t0
    else:
        scores["Fiber-Cauchy-Fisher"] = scores["CauchyNLL"].copy()
        times["Fiber-Cauchy-Fisher"] = times["CauchyNLL"]
    return scores, times


def verify_frozen_parity_and_causality() -> dict[str, Any]:
    """Fail-closed check: 0.0 bit-parity with Dev-19 ablate_scoring_dev19 + 0.0 future leakage."""
    rng = np.random.default_rng(2026)
    max_par, max_caus = 0.0, 0.0
    for name, (n_c, n_b) in (("mixed_1cont_24bin", (1, 24)), ("all_bin_25", (0, 25)), ("all_cont_8", (8, 0))):
        k_tot = n_c + n_b
        def _gen(n: int) -> np.ndarray:
            cols = ([rng.normal(0.0, 1.0, (n, n_c))] if n_c else []) + ([rng.integers(0, 2, (n, n_b)).astype(np.float64)] if n_b else [])
            return np.concatenate(cols, axis=1)

        x_tr, x_sel, x_q, x_te = _gen(200), _gen(120), _gen(120), _gen(100)
        r_sel, r_q, r_te = rng.normal(0.0, 0.4, (120, k_tot)), rng.normal(0.0, 0.4, (120, k_tot)), rng.normal(0.0, 0.4, (100, k_tot))
        st_our, _ = fit_frozen_fcf_heads(x_tr, r_sel, r_q)
        sc_our, _ = score_frozen_fcf_heads(r_te, st_our)
        st_ref, _ = fit_all_scoring_heads(x_tr, x_sel, x_q, r_sel, r_q)
        sc_ref, _ = score_all_heads(x_te, r_te, st_ref)

        r_pert = r_te.copy()
        r_pert[51:] += 100.0
        sc_pert, _ = score_frozen_fcf_heads(r_pert, st_our)
        for h in HEADS:
            dp = float(np.max(np.abs(sc_our[h] - sc_ref[h])))
            dc = float(np.max(np.abs(sc_our[h][:51] - sc_pert[h][:51])))
            max_par, max_caus = max(max_par, dp), max(max_caus, dc)
            if dp != 0.0 or dc != 0.0:
                raise RuntimeError(f"Frozen verification failed on {name}/{h}: parity={dp}, causality={dc}")
    return {"passed": True, "max_dev19_parity_diff": max_par, "max_causality_prefix_diff": max_caus}


def _load_smap_msl_53() -> list[dict[str, Any]]:
    """Load exact 53 untouched Main-118 SMAP+MSL streams merged with analytical chance baselines."""
    man = pd.read_csv(NASA_MANIFEST)
    nulls = pd.read_csv(NULL_BASELINES)[["stream", "ana_rand_05", "ana_rand_01", "ana_rand_e64"]]
    df = man.merge(nulls, on="stream", how="left").sort_values("stream").reset_index(drop=True)
    if len(df) != 53 or int(df["ana_rand_05"].isna().sum()) != 0:
        raise RuntimeError(f"Expected 53 Main-118 SMAP+MSL streams with chance baselines, got {len(df)}.")
    return df.to_dict(orient="records")


def _extract_nlms_residuals(
    k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray, eval_blks: dict[str, np.ndarray]
) -> dict[str, Any]:
    tf = time.perf_counter()
    mdl = OnlineLOO_NLMS(input_dim=k_ch)
    mdl.fit(tr_w, sel_w, q_w)
    fit_s = time.perf_counter() - tf
    res_map, rollout_s, max_w = {}, {}, 0.0
    for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", eval_blks["cal"]), ("hold", eval_blks["hold"]), ("te", eval_blks["te"])):
        if len(bw) == 0:
            res_map[bk] = np.zeros((0, k_ch), dtype=np.float64)
            if bk in ("cal", "hold", "te"):
                rollout_s[bk] = 0.0
            continue
        tb = time.perf_counter()
        y_s = _to_asinh(bw[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_)
        r_blk, mw = mdl._run_residuals(y_s, mdl.selected_hp_)
        dt = time.perf_counter() - tb
        res_map[bk] = np.asarray(r_blk, dtype=np.float64)
        if bk in ("cal", "hold", "te"):
            rollout_s[bk], max_w = dt, max(max_w, float(mw))
    del mdl
    return {"res": res_map, "rollout_s": rollout_s, "fit_s": fit_s, "max_w": max_w}


def _extract_ca_residuals(
    k_ch: int, sd: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], p1_dev: torch.device, p2_dev: torch.device,
) -> dict[str, Any]:
    """Fit Phase-1 (GPU) + Phase-2 CA-NeuralBTSP (CPU) matching run_alien_cauchynll_untouched_eval."""
    torch.manual_seed(sd)
    np.random.seed(sd)
    _sync_cuda(p1_dev)
    t0 = time.perf_counter()
    p1_tmp = TwoPopNeuralBTSPModel(input_dim=k_ch)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_tmp, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
    _sync_cuda(p1_dev)
    p1_state = {k: v.detach().cpu().clone() for k, v in p1_state.items()}
    p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
    p1_master.load_state_dict({k: v.to(p1_dev) for k, v in p1_state.items()})
    p1_master.x_mu_, p1_master.x_sd_ = x_mu.copy(), x_sd.copy()
    p1_master.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
    for p in p1_master.parameters():
        p.requires_grad_(False)
    p1_master.eval()
    del p1_tmp

    ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
    ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    fit_s = time.perf_counter() - t0

    res_map, rollout_s, max_w = {}, {}, 0.0
    with torch.inference_mode():
        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", eval_blks["cal"]), ("hold", eval_blks["hold"]), ("te", eval_blks["te"])):
            if len(bw) == 0:
                res_map[bk] = np.zeros((0, k_ch), dtype=np.float64)
                if bk in ("cal", "hold", "te"):
                    rollout_s[bk] = 0.0
                continue
            _sync_cuda(p1_dev)
            tb = time.perf_counter()
            ye, yb, ph = p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
            d_eff, _, _, mw, _ = ca._rollout_np(ye, yb, ph, enable_plasticity=True)
            _sync_cuda(p1_dev)
            dt = time.perf_counter() - tb
            res_map[bk] = np.asarray(d_eff, dtype=np.float64)
            if bk in ("cal", "hold", "te"):
                rollout_s[bk], max_w = dt, max(max_w, float(mw))
    del ca, p1_master
    gc.collect()
    return {"res": res_map, "rollout_s": rollout_s, "fit_s": fit_s, "max_w": max_w, "p1_val_mse": float(p1_val_mse)}


def _eval_scores(
    cal_r: np.ndarray, hold_r: np.ndarray, te_r: np.ndarray, len_va: int, len_test: int,
    n_te_steps: int, y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
    max_w: float, fit_s: float, score_s: float, te_score_s: float,
) -> dict[str, float]:
    cal_pt, hold_pt, te_pt = _to_trailing_points(cal_r, hold_r, te_r, len_va, len_test)
    all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
    nonfinite = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) else 0.0
    if nonfinite > 0.0:
        cal_s = np.nan_to_num(cal_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        hold_s = np.nan_to_num(hold_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        te_s = np.nan_to_num(te_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
    else:
        cal_s, hold_s, te_s = cal_pt, hold_pt, te_pt

    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    return {
        "pauc5": float(pauc["exact_pauc_05"]), "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]), "early64_er_op": float(strat["early64_er_op"]),
        "event_rec": float(er), "point_f1": float(2 * tp / denom) if denom > 0 else 0.0,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
        "max_w": float(max_w), "fit_s": float(fit_s), "score_s": float(score_s), "te_score_s": float(te_score_s),
        "ms_per_step": 1000.0 * float(te_score_s) / float(max(n_te_steps, 1)), "nonfinite_rate": nonfinite,
    }


def _score_bundle(
    predictor: str, bundle: dict[str, Any], x_tr_seq: np.ndarray,
    len_va: int, len_test: int, n_te_steps: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray, meta: dict[str, Any],
) -> list[dict[str, Any]]:
    res_map, rollout_s = bundle["res"], bundle["rollout_s"]
    st, head_fit_s = fit_frozen_fcf_heads(x_tr_seq, res_map["sel"], res_map["q"])
    blk_sc, blk_tm = {}, {}
    for bk in ("cal", "hold", "te"):
        blk_sc[bk], blk_tm[bk] = score_frozen_fcf_heads(res_map[bk], st)
    n_f, n_b = int(len(st["fcf"]["f_idx"])), int(len(st["fcf"]["b_idx"]))
    out = []
    for head in HEADS:
        sc_tot = sum(rollout_s[bk] + blk_tm[bk][head] for bk in ("cal", "hold", "te"))
        te_tot = rollout_s["te"] + blk_tm["te"][head]
        m = _eval_scores(
            blk_sc["cal"][head], blk_sc["hold"][head], blk_sc["te"][head],
            len_va, len_test, n_te_steps, y_tl, segs, pos, nom,
            bundle["max_w"], bundle["fit_s"] + head_fit_s[head], sc_tot, te_tot,
        )
        out.append({
            **meta, "predictor": predictor, "head": head, "arm": _arm_name(predictor, head),
            "n_fiber_f": n_f, "n_base_b": n_b, **m,
        })
    return out


def _warmup_numba(p2_dev: torch.device) -> None:
    s = np.random.default_rng(0).normal(0.0, 1.0, size=(120, 4)).astype(np.float32)
    w = np.stack([s[i : i + 16] for i in range(100)], axis=0)
    tr_w, sel_w, q_w = w[:40], w[40:70], w[70:]
    nlms = OnlineLOO_NLMS(input_dim=4)
    nlms.fit(tr_w, sel_w, q_w)
    nlms.score_block(q_w)
    ca = CellAutonomousNeuralBTSPModel(input_dim=4, d_node=8, d_ca3=12)
    ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=1, p2_epochs=1, seed=0)
    ca.score_block(q_w, enable_plasticity=True)
    del nlms, ca


def run_smap_msl_53(seeds: tuple[int, ...], out_csv: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run all 6 arms across all 53 Main-118 SMAP+MSL streams x 3 seeds with resume-safe checkpointing."""
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    _warmup_numba(p2_dev)

    targets = _load_smap_msl_53()
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    part_log: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, rec in enumerate(targets, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["chan_id"]), str(rec["stream"])
        pclass = str(rec["post_warmup_class"])
        train, test, y = load_stream(ds, ch)
        n_tot = len(train)
        n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
        x_tr_seq = _standardize_arrays(train[:n_fit])[0]
        f_idx, b_idx = partition_fiber_base(x_tr_seq)
        k_ch = int(train.shape[1])
        mode = "product" if (len(f_idx) > 0 and len(b_idx) > 0) else ("all_cont" if len(b_idx) == 0 else "all_bin")
        part_log.append({
            "stream": s_key, "dataset": ds, "post_warmup_class": pclass,
            "k_channels": k_ch, "n_fiber_f": int(len(f_idx)), "n_base_b": int(len(b_idx)), "mode": mode,
        })

        if all((s_key, sd, a) in done_keys for sd in seeds for a in ARM_ORDER):
            continue

        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        n_te_steps = int(len(te_w))
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        base_common = {
            "cohort": "Main-118", "dataset": ds, "channel": ch, "stream": s_key,
            "post_warmup_class": pclass, "k_channels": k_ch, "n_test_steps": n_te_steps,
            "ana_rand_05": float(rec["ana_rand_05"]), "ana_rand_01": float(rec["ana_rand_01"]),
            "ana_rand_e64": float(rec["ana_rand_e64"]),
        }

        if any((s_key, sd, _arm_name("Online LOO NLMS", h)) not in done_keys for sd in seeds for h in HEADS):
            nlms_b = _extract_nlms_residuals(k_ch, tr_w, sel_w, q_w, eval_blks)
            nlms_tmpl = _score_bundle(
                "Online LOO NLMS", nlms_b, x_tr_seq, len_va, len_test, n_te_steps,
                y_tl, segs, pos, nom, {**base_common, "seed": seeds[0]},
            )
            for sd in seeds:
                for r in nlms_tmpl:
                    if (s_key, sd, r["arm"]) not in done_keys:
                        rows.append({**r, "seed": sd})
                        done_keys.add((s_key, sd, r["arm"]))

        for sd in seeds:
            if all((s_key, sd, _arm_name("CA-NeuralBTSP", h)) in done_keys for h in HEADS):
                continue
            ca_b = _extract_ca_residuals(k_ch, sd, tr_w, sel_w, q_w, eval_blks, p1_dev, p2_dev)
            ca_rows = _score_bundle(
                "CA-NeuralBTSP", ca_b, x_tr_seq, len_va, len_test, n_te_steps,
                y_tl, segs, pos, nom, {**base_common, "seed": sd},
            )
            for r in ca_rows:
                if (s_key, sd, r["arm"]) not in done_keys:
                    rows.append(r)
                    done_keys.add((s_key, sd, r["arm"]))

        df_cur = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
        atomic_write_csv(df_cur, out_csv)
        s_ca = df_cur[(df_cur["stream"] == s_key) & (df_cur["predictor"] == "CA-NeuralBTSP")].groupby("arm")["pauc5"].mean()
        print(
            f"[M118-FCF {idx:2d}/53] {s_key:11s} ({pclass:10s}) F={len(f_idx):2d},B={len(b_idx):2d} | "
            f"Res={s_ca['CA-Resolvent']:.3f} Chy={s_ca['CA-CauchyNLL']:.3f} FCF={s_ca['Fiber-Cauchy-Fisher']:.3f} "
            f"(ch={float(rec['ana_rand_05']):.3f}) ({time.perf_counter() - t0:.1f}s)", flush=True,
        )

    df_final = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
    atomic_write_csv(df_final, out_csv)
    return df_final, part_log


def _wilcoxon_wtl(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    res = _wilcoxon_with_ci(a, b)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    return {
        **res,
        "wins": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
    }


def _agg_slice(sl: pd.DataFrame) -> dict[str, Any]:
    st_ch = sl.drop_duplicates("stream")
    ch5 = float(st_ch["ana_rand_05"].mean())
    ch1 = float(st_ch["ana_rand_01"].mean())
    che = float(st_ch["ana_rand_e64"].mean())
    tbl = sl.groupby("arm", as_index=False).agg(
        n_streams=("stream", "count"),
        **{m: (m, "mean") for m in SUMMARY_METRICS},
        fpr_p95=("test_fpr", lambda s: float(np.quantile(s.to_numpy(float), 0.95))),
    )
    tbl["excess_pauc5"] = tbl["pauc5"] - ch5
    tbl["excess_pauc1"] = tbl["pauc1"] - ch1
    tbl["excess_early64"] = tbl["early64"] - che
    tbl["arm"] = pd.Categorical(tbl["arm"], categories=list(ARM_ORDER), ordered=True)
    tbl = tbl.sort_values("arm")
    tbl["arm"] = tbl["arm"].astype(str)
    return {
        "n_streams": int(len(st_ch)),
        "chance": {"ana_rand_05": ch5, "ana_rand_01": ch1, "ana_rand_e64": che},
        "arms": tbl.to_dict(orient="records"),
    }


def _verify_ref_parity(df: pd.DataFrame) -> dict[str, Any]:
    """Compare CA/NLMS Resolvent & CauchyNLL against existing Main-118 SMAP+MSL reports."""
    checks: dict[str, Any] = {}
    cols = ["pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr"]
    arm_map = [
        ("CA-Resolvent", "CA-NeuralBTSP", "Resolvent_L2"),
        ("CA-CauchyNLL", "CA-NeuralBTSP", "CoordDamp_CauchyNLL"),
        ("NLMS-Resolvent", "Online LOO NLMS", "Resolvent_L2"),
        ("NLMS-CauchyNLL", "Online LOO NLMS", "CoordDamp_CauchyNLL"),
    ]
    if REF_BIN_CSV.exists():
        ref = pd.read_csv(REF_BIN_CSV)
        ref = ref[ref["arm"] == "Raw"]
        for our_a, pred, head in arm_map:
            m = df[df["arm"] == our_a][["stream", "seed", *cols]].merge(
                ref[(ref["predictor"] == pred) & (ref["head"] == head)][["stream", "seed", *cols]],
                on=["stream", "seed"], suffixes=("_o", "_r"),
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in cols} if len(m) else {}
            checks[f"{our_a}_vs_bin_raw53"] = {"n_matched": int(len(m)), "max_diff": max(diffs.values(), default=float("nan")), "per_metric": diffs}
    if REF_M118_CSV.exists():
        ref = pd.read_csv(REF_M118_CSV)
        ref = ref[ref["suite"] == "Contextual-15"]
        for our_a, pred, head in arm_map:
            m = df[df["arm"] == our_a][["stream", "seed", *cols]].merge(
                ref[(ref["predictor"] == pred) & (ref["head"] == head)][["stream", "seed", *cols]],
                on=["stream", "seed"], suffixes=("_o", "_r"),
            )
            diffs = {c: float(np.max(np.abs(m[f"{c}_o"] - m[f"{c}_r"]))) for c in cols} if len(m) else {}
            checks[f"{our_a}_vs_m118_ctx15"] = {"n_matched": int(len(m)), "max_diff": max(diffs.values(), default=float("nan")), "per_metric": diffs}
    return checks


def _build_slice_wilcoxon(sl: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Paired Wilcoxon vs analytical chance and Fiber-Cauchy-Fisher vs all baselines."""
    vs_chance: list[dict[str, Any]] = []
    for metric, ch_col in (("pauc5", "ana_rand_05"), ("pauc1", "ana_rand_01"), ("early64", "ana_rand_e64")):
        blk = []
        for arm in ARM_ORDER:
            sub = sl[sl["arm"] == arm].sort_values("stream")
            res = _wilcoxon_wtl(sub[metric].to_numpy(float), sub[ch_col].to_numpy(float))
            blk.append({"arm": arm, "metric": metric, "chance_col": ch_col, **res})
        for row, ph in zip(blk, _holm_bonferroni([r["p_raw"] for r in blk])):
            row["p_holm"] = ph
        vs_chance.extend(blk)

    pairs = [
        ("Fiber-Cauchy-Fisher", "CA-Resolvent"),
        ("Fiber-Cauchy-Fisher", "CA-CauchyNLL"),
        ("Fiber-Cauchy-Fisher", "NLMS-Fiber-Cauchy-Fisher"),
        ("NLMS-Fiber-Cauchy-Fisher", "NLMS-Resolvent"),
        ("NLMS-Fiber-Cauchy-Fisher", "NLMS-CauchyNLL"),
    ]
    vs_base: list[dict[str, Any]] = []
    for metric in WILCOXON_METRICS:
        blk = []
        for cand, base in pairs:
            cs = sl[sl["arm"] == cand].set_index("stream")
            bs = sl[sl["arm"] == base].set_index("stream")
            common = cs.index.intersection(bs.index)
            res = _wilcoxon_wtl(cs.loc[common, metric].to_numpy(float), bs.loc[common, metric].to_numpy(float))
            blk.append({"cand_arm": cand, "base_arm": base, "metric": metric, **res})
        for row, ph in zip(blk, _holm_bonferroni([r["p_raw"] for r in blk])):
            row["p_holm"] = ph
        vs_base.extend(blk)
    return {"vs_chance": vs_chance, "vs_baselines": vs_base}


def _per_stream_table(sl: pd.DataFrame) -> list[dict[str, Any]]:
    rows_out = []
    for s_key in sorted(sl["stream"].unique()):
        sub = sl[sl["stream"] == s_key]
        first = sub.iloc[0]
        rec: dict[str, Any] = {
            "stream": s_key, "dataset": str(first["dataset"]),
            "post_warmup_class": str(first["post_warmup_class"]),
            "is_fail4": s_key in FAILING_CTX4, "is_sat3": s_key in SAT_POINT3,
            "n_fiber_f": int(first["n_fiber_f"]), "n_base_b": int(first["n_base_b"]),
            "ana_rand_05": float(first["ana_rand_05"]), "ana_rand_01": float(first["ana_rand_01"]),
        }
        for r in sub.to_dict(orient="records"):
            a = str(r["arm"])
            for m in ("pauc5", "pauc1", "early64", "event_rec", "test_fpr", "hold_fpr"):
                rec[f"{a}__{m}"] = float(r[m])
        rows_out.append(rec)
    return rows_out


def build_summary_json(df: pd.DataFrame, verify_rep: dict[str, Any], part_log: list[dict[str, Any]]) -> dict[str, Any]:
    s_avg = df.groupby(
        ["arm", "predictor", "head", "dataset", "stream", "post_warmup_class"], as_index=False
    ).mean(numeric_only=True)
    slice_map = {
        "all_53": s_avg,
        "point_36": s_avg[s_avg["post_warmup_class"] == "point"],
        "point_sat3": s_avg[s_avg["stream"].isin(SAT_POINT3)],
        "point_other33": s_avg[(s_avg["post_warmup_class"] == "point") & (~s_avg["stream"].isin(SAT_POINT3))],
        "contextual_15": s_avg[s_avg["post_warmup_class"] == "contextual"],
        "contextual_fail4": s_avg[s_avg["stream"].isin(FAILING_CTX4)],
        "contextual_other11": s_avg[(s_avg["post_warmup_class"] == "contextual") & (~s_avg["stream"].isin(FAILING_CTX4))],
        "mixed_2": s_avg[s_avg["post_warmup_class"] == "mixed"],
    }
    mode_counts = pd.Series([p["mode"] for p in part_log]).value_counts().to_dict()
    return {
        "audit": {
            "cohort": "Main-118 SMAP+MSL (untouched)",
            "n_rows": int(len(df)), "n_streams": int(df["stream"].nunique()),
            "seeds": sorted(int(s) for s in df["seed"].unique()),
            "n_arms": int(df["arm"].nunique()),
            "rows_per_arm_min": int(df.groupby("arm").size().min()),
            "rows_per_arm_max": int(df.groupby("arm").size().max()),
            "n_nonfinite_metric_cells": int(np.sum(~np.isfinite(df[list(SUMMARY_METRICS)].to_numpy(float)))),
            "frozen_parity_and_causality": verify_rep,
            "baseline_parity": _verify_ref_parity(df),
            "partition_mode_counts": mode_counts,
            "channel_partitions": part_log,
        },
        "slices": {k: _agg_slice(v) for k, v in slice_map.items()},
        "wilcoxon": {k: _build_slice_wilcoxon(v) for k, v in slice_map.items()},
        "per_stream_contextual_15": _per_stream_table(slice_map["contextual_15"]),
        "per_stream_point_sat3": _per_stream_table(slice_map["point_sat3"]),
    }


def _print_summary(summary: dict[str, Any]) -> None:
    for key in ("all_53", "point_36", "point_sat3", "point_other33", "contextual_15", "contextual_fail4", "contextual_other11", "mixed_2"):
        sl = summary["slices"][key]
        ch = sl["chance"]
        print(f"\n=== {key} (n={sl['n_streams']}; chance p5={ch['ana_rand_05']:.4f}, p1={ch['ana_rand_01']:.4f}, e64={ch['ana_rand_e64']:.4f}) ===", flush=True)
        print("Arm                        |  pAUC5  (ex5)  pAUC1  (ex1)    E64     ER     F1  tFPR%  hFPR%   p95%", flush=True)
        for r in sl["arms"]:
            print(
                f"{r['arm']:26s} | {r['pauc5']:.4f} ({r['excess_pauc5']:+.3f}) {r['pauc1']:.4f} ({r['excess_pauc1']:+.3f}) "
                f"{r['early64']:.4f} {r['event_rec']:.4f} {r['point_f1']:.4f} "
                f"{100*r['test_fpr']:6.2f} {100*r['hold_fpr']:6.2f} {100*r['fpr_p95']:6.2f}", flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen Main-118 SMAP+MSL confirmatory eval for Fiber-Cauchy-Fisher.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    verify_rep = verify_frozen_parity_and_causality()
    print(f"[VERIFY] {verify_rep}", flush=True)
    if args.verify_only:
        return

    df, part_log = run_smap_msl_53(tuple(int(s) for s in args.seeds), args.out_csv)
    summary = build_summary_json(df, verify_rep, part_log)
    atomic_write_json(summary, args.out_json)
    _print_summary(summary)
    print("\n[BASELINE PARITY]", summary["audit"]["baseline_parity"], flush=True)


if __name__ == "__main__":
    main()
