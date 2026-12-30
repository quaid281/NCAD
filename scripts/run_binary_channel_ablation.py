#!/usr/bin/env python3
"""Diagnostic Ablation: X_tr-Only Binary/Indicator Compression vs Raw Matrix.

Tests the mechanistic hypothesis uncovered by the 249-stream Cauchy-NLL audit:
  - Did SMAP (K=25) and MSL (K=55) lose under CoordDamp_CauchyNLL because
    24-54 binary command flags outvoted the lone continuous telemetry channel?
  - Does compressing X_tr-detected binary indicator columns into parameter-free
    effective-rank continuous PCA coordinates (m = ceil(R_eff)) rescue SMAP/MSL
    while preserving (or improving) performance on coupled multi-sensor HAI 22.04?

Four strictly X_tr-fitted, dataset-agnostic arms (identical across CA-NeuralBTSP,
Delta-Rule Control, and Online LOO NLMS under both Resolvent_L2 and
CoordDamp_CauchyNLL, 3 seeds {42, 123, 456}):
  1. Raw               : Original K channels unchanged.
  2. BinExog_ScoreCont : Exact same Raw Stage-1/Stage-3 predictor, but Stage-2
                         scoring evaluates only non-binary/non-const-zero cols.
  3. BinPCA_Active     : Replace active 2-valued cols (nunique(X_tr)==2) with
                         their top m=ceil(R_eff) continuous PCA coords (fit X_tr).
  4. BinPCA_All01      : Replace active 2-valued cols + const-zero unused flags
                         with those same m=ceil(R_eff) continuous PCA coords
                         (SMAP: 25->~4, MSL: 55->~5, HAI 22.04: 86->63).

Outputs (non-destructive exploration; zero tracked src/ or paper/ edits):
  - reports/ablation_binary_compress_smap_msl.{csv,json}
  - reports/ablation_binary_compress_hai.{csv,json}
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

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    _delta_fwp_rollout_numba,
    _to_asinh,
)

from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _evaluate_arm_on_tests,
    build_hai_5block_split,
)
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

MANIFEST_PATH = ROOT / "reports" / "dataset_manifest_282.csv"
OUT_NASA_CSV = ROOT / "reports" / "ablation_binary_compress_smap_msl.csv"
OUT_NASA_JSON = ROOT / "reports" / "ablation_binary_compress_smap_msl.json"
OUT_HAI_CSV = ROOT / "reports" / "ablation_binary_compress_hai.csv"
OUT_HAI_JSON = ROOT / "reports" / "ablation_binary_compress_hai.json"
OUT_CICIDS_CSV = ROOT / "reports" / "ablation_binary_compress_cicids.csv"
OUT_CICIDS_JSON = ROOT / "reports" / "ablation_binary_compress_cicids.json"

SEEDS: tuple[int, ...] = (42, 123, 456)
PREDICTORS: tuple[str, ...] = ("CA-NeuralBTSP", "Delta-Rule Control", "Online LOO NLMS")
HEADS: tuple[str, ...] = ("Resolvent_L2", "CoordDamp_CauchyNLL")


def fit_binary_compressor(x_tr: np.ndarray) -> dict[str, Any]:
    """Identify binary/const-zero columns and fit parameter-free R_eff PCA strictly on X_tr."""
    x = np.asarray(x_tr, dtype=np.float64)
    k = x.shape[1]
    n_uniq = np.array([len(np.unique(x[:, j])) for j in range(k)], dtype=np.int64)
    # Detect raw {0, 1} indicator columns (excluding constant-1.0 sensors); fallback to z-scored 2-valued cols (e.g. HAI)
    is_01 = np.all((x == 0.0) | (x == 1.0), axis=0) & ~np.all(x == 1.0, axis=0)
    if int(np.sum(is_01)) >= 3:
        is_active_bin = is_01 & (n_uniq == 2)
        is_const_zero = is_01 & (n_uniq == 1)
    else:
        is_active_bin = n_uniq == 2
        is_const_zero = np.array(
            [n_uniq[j] == 1 and abs(float(x[0, j])) < 1e-12 for j in range(k)],
            dtype=bool,
        )
    # Safeguard: if every column looks binary/const-zero, keep non-const-zero or all
    keep_all01 = ~(is_active_bin | is_const_zero)
    if not np.any(keep_all01):
        keep_all01 = ~is_const_zero
    if not np.any(keep_all01):
        keep_all01 = np.ones(k, dtype=bool)
    keep_active = ~is_active_bin

    act_idx = np.flatnonzero(is_active_bin)
    if len(act_idx) >= 3:
        b = x[:, act_idx]
        mu = b.mean(axis=0)
        sd = b.std(axis=0)
        sd[sd < 1e-12] = 1.0
        bc = (b - mu[None, :]) / sd[None, :]
        cov = (bc.T @ bc) / max(1, len(bc) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        pos = eigvals[eigvals > 1e-12]
        if len(pos) > 0:
            r_eff = float((pos.sum() ** 2) / np.sum(pos ** 2))
            m = max(1, min(len(pos), int(math.ceil(r_eff))))
            proj = eigvecs[:, :m]
        else:
            r_eff, m, proj = 0.0, 0, np.zeros((len(act_idx), 0), dtype=np.float64)
    else:
        mu = np.zeros(0, dtype=np.float64)
        sd = np.ones(0, dtype=np.float64)
        r_eff, m, proj = 0.0, 0, np.zeros((len(act_idx), 0), dtype=np.float64)

    return {
        "k_raw": int(k),
        "act_idx": act_idx,
        "keep_active_idx": np.flatnonzero(keep_active),
        "keep_all01_idx": np.flatnonzero(keep_all01),
        "n_active_bin": int(len(act_idx)),
        "n_const_zero": int(np.sum(is_const_zero)),
        "r_eff": float(r_eff),
        "m_pca": int(m),
        "mu": mu,
        "sd": sd,
        "proj": proj,
    }


def transform_array(arr: np.ndarray, comp: dict[str, Any], mode: str) -> np.ndarray:
    """Transform a 2D [T, K] or 3D [N, W, K] array using X_tr-fitted compressor."""
    if mode == "Raw" or len(arr) == 0:
        return arr.astype(np.float32, copy=False)
    keep = comp["keep_active_idx"] if mode == "BinPCA_Active" else comp["keep_all01_idx"]
    act = comp["act_idx"]
    m = comp["m_pca"]
    if len(act) < 3 or m == 0:
        return arr[..., keep].astype(np.float32, copy=False) if mode == "BinPCA_All01" else arr.astype(np.float32, copy=False)

    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-1]).astype(np.float32, copy=False)
    kept = flat[:, keep]
    mu32 = comp["mu"].astype(np.float32)
    sd32 = comp["sd"].astype(np.float32)
    proj32 = comp["proj"].astype(np.float32)
    bc = (flat[:, act] - mu32[None, :]) / sd32[None, :]
    z_pca = bc @ proj32
    out = np.concatenate([kept, z_pca], axis=1)
    return out.reshape(*orig_shape[:-1], out.shape[1])


def _fit_two_heads(res_sel: np.ndarray, res_q: np.ndarray, score_cols: np.ndarray | None = None) -> dict[str, Any]:
    rs = res_sel[:, score_cols] if score_cols is not None else res_sel
    rq = res_q[:, score_cols] if score_cols is not None else res_q
    wh = _build_whitener_from_residuals([rs, rq], gain_floor=0.0)
    parts = [r[min(16, len(r) // 4) :] for r in (rs, rq) if len(r) > 0]
    cat = np.concatenate(parts, axis=0).astype(np.float64)
    mu_d = wh["mu_d"].astype(np.float64)
    c = cat - mu_d[None, :]
    var_ch = np.mean(c * c, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
    delta_ch = float(max(0.02, 0.05 * med_v))
    w_coord = var_ch / ((var_ch + delta_ch) ** 2)
    return {"mu_d": mu_d, "w_d": wh["w_d"].astype(np.float64), "w_coord": w_coord, "score_cols": score_cols}


def _apply_head(res: np.ndarray, st: dict[str, Any], head: str) -> np.ndarray:
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    r_sub = res[:, st["score_cols"]] if st["score_cols"] is not None else res
    c = r_sub.astype(np.float64) - st["mu_d"][None, :]
    if head == "Resolvent_L2":
        return np.linalg.norm(c @ st["w_d"], axis=1).astype(np.float32)
    if head == "CoordDamp_CauchyNLL":
        return np.sum(np.log1p((c * c) * st["w_coord"][None, :]), axis=1).astype(np.float32)
    raise ValueError(f"Unknown head: {head}")


def _eval_nasa_scores(
    cal_r: np.ndarray, hold_r: np.ndarray, te_r: np.ndarray,
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]],
    pos: np.ndarray, nom: np.ndarray,
) -> dict[str, float]:
    cal_s, hold_s, te_s = _to_trailing_points(cal_r, hold_r, te_r, len_va, len_test)
    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    test_fpr = float(np.mean(pred[nom])) if np.any(nom) else float("nan")
    hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    return {
        "pauc5": float(pauc["exact_pauc_05"]),
        "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]),
        "event_rec": float(er),
        "point_f1": f1,
        "test_fpr": test_fpr,
        "hold_fpr": hold_fpr,
    }


def _run_representation_blocks(
    rep_name: str,
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray],
    score_modes: list[tuple[str, np.ndarray | None]],
    p1_dev: torch.device,
    p2_dev: torch.device,
) -> dict[tuple[str, int, str, str], tuple[dict[str, np.ndarray], float]]:
    """Train & stream-score (NLMS, CA-NeuralBTSP, Delta-Rule) for one input representation.

    Returns dict keyed by (arm_name, seed, predictor, head) -> (block_scores_dict, max_w).
    """
    k_ch = int(tr_w.shape[-1])
    results: dict[tuple[str, int, str, str], tuple[dict[str, np.ndarray], float]] = {}

    # 1) Deterministic Online LOO NLMS once
    nlms = OnlineLOO_NLMS(input_dim=k_ch)
    nlms.fit(tr_w, sel_w, q_w)
    r_sel, _ = nlms._run_residuals(_to_asinh(sel_w[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
    r_q, _ = nlms._run_residuals(_to_asinh(q_w[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
    nlms_sts = {arm: _fit_two_heads(r_sel, r_q, cols) for arm, cols in score_modes}
    del r_sel, r_q
    nlms_sc: dict[tuple[str, str], dict[str, np.ndarray]] = {(arm, h): {} for arm, _ in score_modes for h in HEADS}
    nlms_mw = 0.0
    for bk, bw in eval_blks.items():
        if len(bw) == 0:
            for arm, _ in score_modes:
                for h in HEADS:
                    nlms_sc[(arm, h)][bk] = np.zeros(0, dtype=np.float32)
            continue
        res, mw = nlms._run_residuals(_to_asinh(bw[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
        nlms_mw = max(nlms_mw, float(mw))
        for arm, _ in score_modes:
            for h in HEADS:
                nlms_sc[(arm, h)][bk] = _apply_head(res, nlms_sts[arm], h)
        del res
    for sd in SEEDS:
        for arm, _ in score_modes:
            for h in HEADS:
                results[(arm, sd, "Online LOO NLMS", h)] = (nlms_sc[(arm, h)], nlms_mw)
    del nlms, nlms_sts
    gc.collect()

    # 2) Three seeds of shared Phase-1 -> CA-NeuralBTSP + Delta-Rule Control
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        p1_tmp = TwoPopNeuralBTSPModel(input_dim=k_ch)
        p1_state, x_mu, x_sd, _ = fit_phase1_backbone(p1_tmp, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
        p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
        p1_master.load_state_dict({k: v.to(p1_dev) for k, v in p1_state.items()})
        p1_master.x_mu_, p1_master.x_sd_ = x_mu.copy(), x_sd.copy()
        for p in p1_master.parameters():
            p.requires_grad_(False)
        p1_master.eval()
        del p1_tmp

        ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
        ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        dlt = NeuralDeltaFWP(input_dim=k_ch)
        dlt.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        dlt_eta, dlt_rho = dlt._eta_rho_float()

        enc_sel = p1_master._encode_ca3_batched(sel_w[:, -1, :].astype(np.float32, copy=False))
        enc_q = p1_master._encode_ca3_batched(q_w[:, -1, :].astype(np.float32, copy=False))
        sts: dict[tuple[str, str], dict[str, Any]] = {}
        ca_rs, ca_rq = ca._rollout_np(*enc_sel, True)[0], ca._rollout_np(*enc_q, True)[0]
        dl_rs = _delta_fwp_rollout_numba(*enc_sel, dlt_eta, dlt_rho)[0]
        dl_rq = _delta_fwp_rollout_numba(*enc_q, dlt_eta, dlt_rho)[0]
        for arm, cols in score_modes:
            sts[("CA-NeuralBTSP", arm)] = _fit_two_heads(ca_rs, ca_rq, cols)
            sts[("Delta-Rule Control", arm)] = _fit_two_heads(dl_rs, dl_rq, cols)
        del enc_sel, enc_q, ca_rs, ca_rq, dl_rs, dl_rq

        sc_buf: dict[tuple[str, str, str], dict[str, np.ndarray]] = {
            (p, arm, h): {} for p in ("CA-NeuralBTSP", "Delta-Rule Control") for arm, _ in score_modes for h in HEADS
        }
        mw_buf = {"CA-NeuralBTSP": 0.0, "Delta-Rule Control": 0.0}

        for bk, bw in eval_blks.items():
            if len(bw) == 0:
                for k_t in sc_buf:
                    sc_buf[k_t][bk] = np.zeros(0, dtype=np.float32)
                continue
            ye, yb, ph = p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
            r_ca = ca._rollout_np(ye, yb, ph, True)
            mw_buf["CA-NeuralBTSP"] = max(mw_buf["CA-NeuralBTSP"], float(r_ca[3]))
            for arm, _ in score_modes:
                for h in HEADS:
                    sc_buf[("CA-NeuralBTSP", arm, h)][bk] = _apply_head(r_ca[0], sts[("CA-NeuralBTSP", arm)], h)
            del r_ca

            res_d, mw_d = _delta_fwp_rollout_numba(ye, yb, ph, dlt_eta, dlt_rho)
            mw_buf["Delta-Rule Control"] = max(mw_buf["Delta-Rule Control"], float(mw_d))
            for arm, _ in score_modes:
                for h in HEADS:
                    sc_buf[("Delta-Rule Control", arm, h)][bk] = _apply_head(res_d, sts[("Delta-Rule Control", arm)], h)
            del res_d, ye, yb, ph
            gc.collect()

        for p in ("CA-NeuralBTSP", "Delta-Rule Control"):
            for arm, _ in score_modes:
                for h in HEADS:
                    results[(arm, sd, p, h)] = (sc_buf[(p, arm, h)], mw_buf[p])
        del ca, dlt, p1_master, sc_buf, sts
        gc.collect()

    return results


def run_nasa_shard(shard_idx: int, num_shards: int) -> None:
    t0 = time.perf_counter()
    man = pd.read_csv(MANIFEST_PATH)
    sub = man[(man["cohort"] == "Archive-118") & (man["dataset"].isin(["SMAP", "MSL"]))].sort_values("stream").reset_index(drop=True)
    all_recs = sub[["dataset", "channel", "stream"]].to_dict(orient="records")
    recs = [r for i, r in enumerate(all_recs) if i % num_shards == shard_idx] if num_shards > 1 else all_recs
    out_csv = OUT_NASA_CSV if num_shards <= 1 else OUT_NASA_CSV.with_name(f"{OUT_NASA_CSV.stem}_shard{shard_idx}.csv")

    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(recs, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        n_tot = len(train)
        n_fit = n_tot - int(n_tot * 0.35) - max(416, int(n_tot * 0.22))
        comp = fit_binary_compressor(train[:n_fit])

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        rep_specs = [
            ("Raw", [("Raw", None), ("BinExog_ScoreCont", comp["keep_all01_idx"])]),
            ("BinPCA_Active", [("BinPCA_Active", None)]),
            ("BinPCA_All01", [("BinPCA_All01", None)]),
        ]
        for rep_mode, score_modes in rep_specs:
            tr_arr = transform_array(train, comp, rep_mode)
            te_arr = transform_array(test, comp, rep_mode)
            sp = _split_nominal_5block_post(tr_arr, te_arr)
            tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
            len_va, len_test = sp["len_va"], sp["len_test"]
            n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
            sel_w = post_w[max(0, sel_end - 2048) : sel_end]
            q_w = post_w[sp["q_start"] : sp["q_end"]]
            eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
            k_in = int(tr_arr.shape[1])

            res_map = _run_representation_blocks(rep_mode, tr_w, sel_w, q_w, eval_blks, score_modes, p1_dev, p2_dev)
            for (arm, sd, pred, head), (sc, mw) in res_map.items():
                k_sc = int(len(comp["keep_all01_idx"])) if arm == "BinExog_ScoreCont" else k_in
                m = _eval_nasa_scores(sc["cal"], sc["hold"], sc["te"], len_va, len_test, y_tl, segs, pos, nom)
                rows.append({
                    "dataset": ds, "stream": s_key, "arm": arm, "k_raw": comp["k_raw"],
                    "k_in": k_in, "k_score": k_sc, "r_eff": comp["r_eff"], "m_pca": comp["m_pca"],
                    "seed": sd, "predictor": pred, "head": head, "max_w": float(mw), **m,
                })
            del tr_arr, te_arr, sp, res_map
            gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(
            f"[NASA sh{shard_idx} {idx:02d}/{len(recs):02d}] {s_key:12s} "
            f"K={comp['k_raw']}->All01:{len(comp['keep_all01_idx'])+comp['m_pca']} "
            f"(R_eff={comp['r_eff']:.2f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    if num_shards <= 1:
        merge_nasa()


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) == 0 or np.all(np.abs(diff) < 1e-12):
        return float(np.mean(diff)) if len(diff) else 0.0, 1.0
    _, p = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(np.mean(diff)), float(p)


def merge_nasa() -> None:
    shards = sorted(OUT_NASA_CSV.parent.glob(f"{OUT_NASA_CSV.stem}_shard*.csv"))
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True) if shards else pd.read_csv(OUT_NASA_CSV)
    df = df.drop_duplicates(subset=["stream", "arm", "seed", "predictor", "head"], keep="last")
    atomic_write_csv(df, OUT_NASA_CSV)
    for p in shards:
        p.unlink(missing_ok=True)

    ps = df.groupby(["dataset", "stream", "arm", "predictor", "head"], as_index=False)[
        ["k_in", "k_score", "pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr", "max_w"]
    ].mean()

    summary: dict[str, Any] = {"n_streams": int(ps["stream"].nunique()), "n_rows": int(len(df))}
    for scope_name, sub in [("SMAP+MSL (n=53)", ps), ("SMAP (n=40)", ps[ps["dataset"] == "SMAP"]), ("MSL (n=13)", ps[ps["dataset"] == "MSL"])]:
        tbl = sub.groupby(["predictor", "head", "arm"], as_index=False).agg(
            k_in=("k_in", "mean"), k_sc=("k_score", "mean"),
            pauc5=("pauc5", "mean"), pauc1=("pauc1", "mean"), early64=("early64", "mean"),
            event_rec=("event_rec", "mean"), point_f1=("point_f1", "mean"),
            test_fpr=("test_fpr", "mean"), p95_fpr=("test_fpr", lambda s: float(np.quantile(s, 0.95))),
        )
        summary[scope_name] = tbl.to_dict(orient="records")
        print(f"\n=== {scope_name} ===")
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Paired Wilcoxon vs Raw Resolvent_L2 for CA-NeuralBTSP
    ca_p = ps[ps["predictor"] == "CA-NeuralBTSP"].copy()
    base = ca_p[(ca_p["arm"] == "Raw") & (ca_p["head"] == "Resolvent_L2")].sort_values("stream")
    print("\n=== SMAP+MSL (n=53) CA-NeuralBTSP: Each Arm vs Raw Resolvent_L2 (Wilcoxon) ===")
    w_rows = []
    for head in HEADS:
        for arm in ("Raw", "BinExog_ScoreCont", "BinPCA_Active", "BinPCA_All01"):
            if arm == "Raw" and head == "Resolvent_L2":
                continue
            cur = ca_p[(ca_p["arm"] == arm) & (ca_p["head"] == head)].sort_values("stream")
            rec: dict[str, Any] = {"head": head, "arm": arm}
            for col in ("pauc5", "pauc1", "early64", "event_rec", "test_fpr"):
                d, pv = _paired_wilcoxon(cur[col].to_numpy(), base[col].to_numpy())
                rec[f"d_{col}"], rec[f"p_{col}"] = d, pv
            w_rows.append(rec)
    summary["ca_vs_raw_l2"] = w_rows
    print(pd.DataFrame(w_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    atomic_write_json(summary, OUT_NASA_JSON)


def run_hai() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(HAI_DATA_DIR, cfg)
    comp = fit_binary_compressor(split["tr_w"][:, -1, :])
    print(
        f"[HAI] K_raw={comp['k_raw']}, active_bin={comp['n_active_bin']}, const_zero={comp['n_const_zero']}, "
        f"R_eff={comp['r_eff']:.2f}, m_pca={comp['m_pca']}, "
        f"K_All01={len(comp['keep_all01_idx']) + comp['m_pca']}, K_Cont={len(comp['keep_all01_idx'])}",
        flush=True,
    )

    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    all_rows: list[dict[str, Any]] = []

    rep_specs = [
        ("Raw", [("Raw", None), ("BinExog_ScoreCont", comp["keep_all01_idx"])]),
        ("BinPCA_All01", [("BinPCA_All01", None)]),
    ]
    for rep_mode, score_modes in rep_specs:
        # _training_tail uses the last 16 steps of tr_w; all eval/sel/q blocks use only [:, -1, :] (RAM-safe!)
        tr_w = transform_array(split["tr_w"][:, -16:, :], comp, rep_mode)
        sel_w = transform_array(split["sel_w"][:, -1:, :], comp, rep_mode)
        q_w = transform_array(split["q_w"][:, -1:, :], comp, rep_mode)
        eval_blks = {
            "cal": transform_array(split["cal_w"][:, -1:, :], comp, rep_mode),
            "hold": transform_array(split["hold_w"][:, -1:, :], comp, rep_mode),
            **{td["name"]: transform_array(td["te_w"][:, -1:, :], comp, rep_mode) for td in split["tests"]},
        }
        k_in = int(tr_w.shape[-1])
        res_map = _run_representation_blocks(rep_mode, tr_w, sel_w, q_w, eval_blks, score_modes, p1_dev, p2_dev)
        for (arm, sd, pred, head), (sc, mw) in res_map.items():
            k_sc = int(len(comp["keep_all01_idx"])) if arm == "BinExog_ScoreCont" else k_in
            te_scs = {td["name"]: sc[td["name"]] for td in split["tests"]}
            rows_arm = _evaluate_arm_on_tests(
                f"{arm}__{pred}__{head}", sd, sc["cal"], sc["hold"], te_scs,
                split, {"max_abs_w": float(mw), "p1_val_mse": float("nan")}, gain_floor=0.0,
            )
            for r in rows_arm:
                r["arm"], r["predictor"], r["head"] = arm, pred, head
                r["k_in"], r["k_score"] = k_in, k_sc
            all_rows.extend(rows_arm)
        del tr_w, sel_w, q_w, eval_blks, res_map
        gc.collect()
        atomic_write_csv(pd.DataFrame(all_rows), OUT_HAI_CSV)
        print(f"[HAI] representation {rep_mode} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    atomic_write_csv(df, OUT_HAI_CSV)
    p58 = df[df["scope"] == "pooled_58"]
    agg = p58.groupby(["predictor", "head", "arm"], as_index=False)[
        ["k_in", "k_score", "exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "n_detected", "f1", "test_fpr", "hold_fpr", "mean_delay", "max_abs_w"]
    ].mean()
    atomic_write_json({"elapsed_s": float(time.perf_counter() - t0), "comp_meta": {k: comp[k] for k in ("k_raw", "n_active_bin", "n_const_zero", "r_eff", "m_pca")}, "pooled_58": agg.to_dict(orient="records")}, OUT_HAI_JSON)
    print("\n=== HAI 22.04 BINARY COMPRESSION ABLATION (pooled_58, 3 seeds) ===")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def run_cicids() -> None:
    """Sequential RAM-safe BinPCA_All01 confirmation on all 6 CICIDS (K=72) streams."""
    t0 = time.perf_counter()
    man = pd.read_csv(MANIFEST_PATH)
    sub = man[(man["cohort"] == "Prospective-131") & (man["dataset"] == "cicids")].sort_values("stream").reset_index(drop=True)
    recs = sub[["dataset", "channel", "stream"]].to_dict(orient="records")
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(recs, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        n_tot = len(train)
        n_fit = n_tot - int(n_tot * 0.35) - max(416, int(n_tot * 0.22))
        comp = fit_binary_compressor(train[:n_fit])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        rep_specs = [
            ("Raw", [("Raw", None), ("BinExog_ScoreCont", comp["keep_all01_idx"])]),
            ("BinPCA_All01", [("BinPCA_All01", None)]),
        ]
        for rep_mode, score_modes in rep_specs:
            tr_arr = transform_array(train, comp, rep_mode)
            te_arr = transform_array(test, comp, rep_mode)
            sp = _split_nominal_5block_post(tr_arr, te_arr)
            tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
            len_va, len_test = sp["len_va"], sp["len_test"]
            n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
            sel_w = post_w[max(0, sel_end - 2048) : sel_end]
            q_w = post_w[sp["q_start"] : sp["q_end"]]
            eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
            k_in = int(tr_arr.shape[1])

            res_map = _run_representation_blocks(rep_mode, tr_w, sel_w, q_w, eval_blks, score_modes, p1_dev, p2_dev)
            for (arm, sd, pred, head), (sc, mw) in res_map.items():
                k_sc = int(len(comp["keep_all01_idx"])) if arm == "BinExog_ScoreCont" else k_in
                m = _eval_nasa_scores(sc["cal"], sc["hold"], sc["te"], len_va, len_test, y_tl, segs, pos, nom)
                rows.append({
                    "dataset": ds, "stream": s_key, "arm": arm, "k_raw": comp["k_raw"],
                    "k_in": k_in, "k_score": k_sc, "r_eff": comp["r_eff"], "m_pca": comp["m_pca"],
                    "seed": sd, "predictor": pred, "head": head, "max_w": float(mw), **m,
                })
            del tr_arr, te_arr, sp, res_map
            gc.collect()

        atomic_write_csv(pd.DataFrame(rows), OUT_CICIDS_CSV)
        print(
            f"[CICIDS {idx:02d}/{len(recs):02d}] {s_key:10s} K={comp['k_raw']}->"
            f"All01:{len(comp['keep_all01_idx'])+comp['m_pca']} (act={comp['n_active_bin']}, cz={comp['n_const_zero']}, "
            f"R_eff={comp['r_eff']:.2f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    atomic_write_csv(df, OUT_CICIDS_CSV)
    ps = df.groupby(["stream", "arm", "predictor", "head"], as_index=False)[
        ["k_in", "k_score", "pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr", "max_w"]
    ].mean()
    tbl = ps.groupby(["predictor", "head", "arm"], as_index=False).agg(
        k_in=("k_in", "mean"), k_sc=("k_score", "mean"),
        pauc5=("pauc5", "mean"), pauc1=("pauc1", "mean"), early64=("early64", "mean"),
        event_rec=("event_rec", "mean"), point_f1=("point_f1", "mean"),
        test_fpr=("test_fpr", "mean"), p95_fpr=("test_fpr", lambda s: float(np.quantile(s, 0.95))),
    )
    atomic_write_json({"elapsed_s": float(time.perf_counter() - t0), "n_streams": int(ps["stream"].nunique()), "table": tbl.to_dict(orient="records")}, OUT_CICIDS_JSON)
    print("\n=== CICIDS (n=6, K=72) BINARY COMPRESSION CONFIRMATION (3 seeds) ===")
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("nasa", "merge-nasa", "hai", "cicids"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.task == "nasa":
        run_nasa_shard(args.shard_idx, args.num_shards)
    elif args.task == "merge-nasa":
        merge_nasa()
    elif args.task == "hai":
        run_hai()
    elif args.task == "cicids":
        run_cicids()


if __name__ == "__main__":
    main()
