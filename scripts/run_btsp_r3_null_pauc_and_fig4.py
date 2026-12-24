#!/usr/bin/env python3
"""Third-Pass IEEE TNNLS Audit Diagnostics (Numba-accelerated).

Runs three lightweight diagnostics:
  1. Event-length-aware random (analytical + empirical i.i.d.) and
     autocorrelation-preserving circular-shift pAUC baselines (exact full-sweep
     pAUC@5%, pAUC@1%, and Early-64 pAUC@5%) across Archive-118,
     Tuning-Excluded-131, Pooled-35 (actual CA-NeuralBTSP + NeuralBTSP + NLMS),
     and HAI 22.04 (actual CA-NeuralBTSP + NeuralBTSP + NLMS).
  2. 10-seed ``abcab_5800`` median trajectories for ``Hsig_Clip`` and
     ``CA_SinglePop`` (plus parity check on ``CA_NeuralBTSP``) for Figure 4(a).
  3. Numerical audit of the EMA-lag-adjusted capacity bound in Eq. (7).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.btsp_audit_controls import CASinglePopPlasticBTSP
from src.models.ca_clipped_delta import (
    fit_ca_clipped_delta_phase2,
    rollout_ca_clipped_delta_blocks,
    warmup_clipped_delta_kernels,
)
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import OnlineLOO_NLMS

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
    _fit_arm_phase2,
    _rollout_blocks,
    _warmup_kernels,
)
from scripts.run_tnnls_r2_scale_and_regime import _build_multiregime_episodes
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
ARM_BY_NAME = {c.name: c for c in ARM_CONFIGS}


def analytical_random_pauc(segs: list[tuple[int, int]], early_h: int = 64) -> dict[str, float]:
    """Exact expected normalized pAUC of an i.i.d. random detector on event lengths {L_m}."""
    if not segs:
        return {"ana_rand_05": float("nan"), "ana_rand_01": float("nan"), "ana_rand_e64": float("nan")}
    lens = np.array([max(1, int(b - a)) for a, b in segs], dtype=np.float64)
    lens_e64 = np.minimum(lens, float(early_h))

    def _exp(arr: np.ndarray, alpha: float) -> float:
        return float(np.mean(1.0 - (1.0 - (1.0 - alpha) ** (arr + 1.0)) / (alpha * (arr + 1.0))))

    return {
        "ana_rand_05": _exp(lens, 0.05),
        "ana_rand_01": _exp(lens, 0.01),
        "ana_rand_e64": _exp(lens_e64, 0.05),
    }


def empirical_iid_random_pauc(
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    n_draws: int = 20,
    seed: int = 42,
    early_h: int = 64,
) -> dict[str, float]:
    """Empirical i.i.d. uniform random detector via exact_pauc_er (full + Early-64)."""
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1):
        return {"iid_rand_05": float("nan"), "iid_rand_01": float("nan"), "iid_rand_e64": float("nan")}
    segs_e64 = [(a, min(b, a + early_h)) for a, b in segs]
    rng = np.random.default_rng(seed)
    p05, p01, pe64 = [], [], []
    n_len = len(y_tl)
    for _ in range(n_draws):
        sc = rng.random(n_len, dtype=np.float64)
        ev = exact_pauc_er(sc, y_tl, segs, max_fprs=(0.05, 0.01))
        ev_e = exact_pauc_er(sc, y_tl, segs_e64, max_fprs=(0.05,))
        p05.append(ev["exact_pauc_05"])
        p01.append(ev["exact_pauc_01"])
        pe64.append(ev_e["exact_pauc_05"])
    return {
        "iid_rand_05": float(np.mean(p05)),
        "iid_rand_01": float(np.mean(p01)),
        "iid_rand_e64": float(np.mean(pe64)),
    }


def circular_shift_null_pauc(
    scores: np.ndarray,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    n_shifts: int = 50,
    seed: int = 42,
    early_h: int = 64,
) -> dict[str, float]:
    """Autocorrelation-preserving circular-shift null via exact_pauc_er."""
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1) or len(scores) < 4:
        return {"circ_null_05": float("nan"), "circ_null_01": float("nan"), "circ_null_e64": float("nan")}
    segs_e64 = [(a, min(b, a + early_h)) for a, b in segs]
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, len(sc), size=n_shifts)
    p05, p01, pe64 = [], [], []
    for sh in shifts:
        rolled = np.roll(sc, int(sh))
        ev = exact_pauc_er(rolled, y_tl, segs, max_fprs=(0.05, 0.01))
        ev_e = exact_pauc_er(rolled, y_tl, segs_e64, max_fprs=(0.05,))
        p05.append(ev["exact_pauc_05"])
        p01.append(ev["exact_pauc_01"])
        pe64.append(ev_e["exact_pauc_05"])
    return {
        "circ_null_05": float(np.mean(p05)),
        "circ_null_01": float(np.mean(p01)),
        "circ_null_e64": float(np.mean(pe64)),
    }


def _eval_model_and_null(
    prefix: str, sc: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]], n_shifts: int, seed: int
) -> dict[str, float]:
    segs_e64 = [(a, min(b, a + 64)) for a, b in segs]
    ev = exact_pauc_er(sc, y_tl, segs, max_fprs=(0.05, 0.01))
    ev_e = exact_pauc_er(sc, y_tl, segs_e64, max_fprs=(0.05,))
    cn = circular_shift_null_pauc(sc, y_tl, segs, n_shifts=n_shifts, seed=seed)
    return {
        f"{prefix}_05": ev["exact_pauc_05"],
        f"{prefix}_01": ev["exact_pauc_01"],
        f"{prefix}_e64": ev_e["exact_pauc_05"],
        f"{prefix}_circ_05": cn["circ_null_05"],
        f"{prefix}_circ_01": cn["circ_null_01"],
        f"{prefix}_circ_e64": cn["circ_null_e64"],
    }


def _fit_v1_ca_numba_scores(
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    cal_w: np.ndarray,
    hold_w: np.ndarray,
    te_blocks: list[np.ndarray],
    k_ch: int,
    p1_dev: torch.device,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, list[np.ndarray]]]:
    """Fit shared Phase-1 on GPU and Numba-BPTT Phase-2 for V1_Base and CA_Full."""
    p2_dev = torch.device("cpu")
    p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=seed)
    enc_base = {
        bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
        for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w))
    }
    enc_tes = [p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False)) for bw in te_blocks]
    ys, ybs, _ = enc_base["sel"]
    warm_s = min(16, max(0, len(ys) // 4))
    sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)

    p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
    p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
    p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
    p1_cpu.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
    for p in p1_cpu.parameters():
        p.requires_grad_(False)
    p1_cpu.eval()

    x_sel = sel_w[:, -1, :].astype(np.float32, copy=False)
    x_q = q_w[:, -1, :].astype(np.float32, copy=False)

    out: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
    for key, arm_name in (("v1", "V1_Base"), ("ca", "CA_Full")):
        cfg = ARM_BY_NAME[arm_name]
        enc_first = {**enc_base, "te": enc_tes[0]}
        params, _ = _fit_arm_phase2(cfg, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_first, p1_val_mse, p2_dev, seed)
        ro0, _, _, _, _ = _rollout_blocks(cfg, params, enc_first)
        wh = _build_whitener_from_residuals([ro0["sel"]["d_eff"], ro0["q"]["d_eff"]])
        cal_sc = _whiten_norm(ro0["cal"]["d_eff"], wh)
        te_sc_list = [_whiten_norm(ro0["te"]["d_eff"], wh)]
        for enc_t in enc_tes[1:]:
            empty_blk = (np.zeros((0, k_ch), np.float64), np.zeros((0, k_ch), np.float64), np.zeros((0, k_ch, p1_model.d_ca3), np.float64))
            ro_t, _, _, _, _ = _rollout_blocks(cfg, params, {"sel": empty_blk, "q": empty_blk, "cal": empty_blk, "hold": empty_blk, "te": enc_t})
            te_sc_list.append(_whiten_norm(ro_t["te"]["d_eff"], wh))
        out[key] = (cal_sc, te_sc_list)

    del p1_model, p1_cpu
    return out


def run_null_pauc_mtsbench(n_draws: int = 20, n_shifts: int = 50) -> dict[str, Any]:
    """Compute analytical, i.i.d. random, and circular-shift null across 249 streams + Pooled-35."""
    dm = pd.read_csv(REP / "dataset_manifest_282.csv")
    pooled_set = {f"{ds}:{ch}" for ds, ch in list(ACT11_STREAMS) + list(REM24_STREAMS)}
    target_df = dm[dm["cohort"].isin(["Archive-118", "Prospective-131", "Tuning-Excluded-131"])].copy().reset_index(drop=True)
    target_df["cohort"] = target_df["cohort"].replace({"Prospective-131": "Tuning-Excluded-131"})
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, rec in enumerate(target_df.to_dict(orient="records"), start=1):
        cohort, ds, ch = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"])
        s_key = f"{ds}:{ch}"
        is_pooled = s_key in pooled_set
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        lens = [b - a for a, b in segs]

        row: dict[str, Any] = {
            "cohort": cohort,
            "dataset": ds,
            "stream": s_key,
            "is_pooled35": int(is_pooled),
            "k_channels": k_ch,
            "n_events": len(segs),
            "median_ev_len": float(np.median(lens)) if lens else float("nan"),
            "mean_ev_len": float(np.mean(lens)) if lens else float("nan"),
        }
        row.update(analytical_random_pauc(segs))
        row.update(empirical_iid_random_pauc(y_tl, segs, n_draws=n_draws, seed=42 + idx))

        nlms = OnlineLOO_NLMS(input_dim=k_ch)
        nlms.fit(tr_w, sel_w, q_w)
        c_nlms, _ = nlms.score_block(cal_w)
        h_nlms, _ = nlms.score_block(hold_w)
        t_nlms, _ = nlms.score_block(te_w)
        _, _, t_nlms_pt = _to_trailing_points(c_nlms, h_nlms, t_nlms, len_va, len_test)
        row.update(_eval_model_and_null("nlms", t_nlms_pt, y_tl, segs, n_shifts=n_shifts, seed=1000 + idx))

        if is_pooled:
            sc_map = _fit_v1_ca_numba_scores(tr_w, sel_w, q_w, cal_w, hold_w, [te_w], k_ch, dev_gpu, seed=42)
            for key, s_off in (("v1", 2000), ("ca", 3000)):
                c_raw, te_raw_list = sc_map[key]
                _, _, t_pt = _to_trailing_points(c_raw, np.zeros(len(hold_w), np.float32), te_raw_list[0], len_va, len_test)
                row.update(_eval_model_and_null(key, t_pt, y_tl, segs, n_shifts=n_shifts, seed=s_off + idx))

        rows.append(row)
        if idx % 20 == 0 or idx == len(target_df):
            print(f"[NULL-pAUC {idx:3d}/{len(target_df)}] {cohort} {s_key} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, REP / "btsp_r3_null_pauc_baselines.csv")

    def _agg_block(sub: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
        valid = sub[sub["n_events"] > 0]
        st = {c: float(valid[c].mean()) for c in cols if c in valid.columns}
        mac = {c: float(valid.groupby("dataset")[c].mean().mean()) for c in cols if c in valid.columns}
        return {
            "n_streams": int(len(valid)),
            "median_ev_len": float(valid["median_ev_len"].median()),
            "stream_mean": st,
            "dataset_macro": mac,
        }

    base_cols = [
        "ana_rand_05", "ana_rand_01", "ana_rand_e64",
        "iid_rand_05", "iid_rand_01", "iid_rand_e64",
        "nlms_05", "nlms_01", "nlms_e64", "nlms_circ_05", "nlms_circ_01", "nlms_circ_e64",
    ]
    p35_cols = base_cols + [
        "v1_05", "v1_01", "v1_e64", "v1_circ_05", "v1_circ_01", "v1_circ_e64",
        "ca_05", "ca_01", "ca_e64", "ca_circ_05", "ca_circ_01", "ca_circ_e64",
    ]
    return {
        "Archive-118": _agg_block(df[df["cohort"] == "Archive-118"], base_cols),
        "Tuning-Excluded-131": _agg_block(df[df["cohort"] == "Tuning-Excluded-131"], base_cols),
        "TE131_ECG": _agg_block(df[df["dataset"].isin(["MITDB", "SVDB"])], base_cols),
        "TE131_CICIDS": _agg_block(df[df["dataset"] == "CICIDS"], base_cols),
        "Pooled-35": _agg_block(df[df["is_pooled35"] == 1], p35_cols),
    }


def run_null_pauc_hai(n_draws: int = 20, n_shifts: int = 50) -> dict[str, Any]:
    """Compute analytical, i.i.d. random, and per-file circular-shift null on HAI 22.04."""
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    sp = build_hai_5block_split(HAI_DATA_DIR, cfg)
    k_ch = int(sp["k_channels"])
    tr_w, sel_w, q_w, cal_w, hold_w = sp["tr_w"], sp["sel_w"], sp["q_w"], sp["cal_w"], sp["hold_w"]
    tests = sp["tests"]
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")

    y_list = [t["y_tl"] for t in tests]
    y_pool = np.concatenate(y_list, axis=0)
    segs_pool: list[tuple[int, int]] = []
    segs_pool_e64: list[tuple[int, int]] = []
    offset = 0
    for yt in y_list:
        for a, b in _fast_segs(yt):
            segs_pool.append((offset + a, offset + b))
            segs_pool_e64.append((offset + a, offset + min(b, a + 64)))
        offset += len(yt)
    lens = [b - a for a, b in segs_pool]

    out: dict[str, Any] = {
        "n_events": len(segs_pool),
        "median_ev_len": float(np.median(lens)),
        "mean_ev_len": float(np.mean(lens)),
        **analytical_random_pauc(segs_pool),
        **empirical_iid_random_pauc(y_pool, segs_pool, n_draws=n_draws, seed=42),
    }
    print(f"[HAI NULL] Analytical/i.i.d. done ({time.perf_counter()-t0:.1f}s): ana@5={out['ana_rand_05']:.4f}, e64={out['ana_rand_e64']:.4f}", flush=True)

    sc_map = _fit_v1_ca_numba_scores(tr_w, sel_w, q_w, cal_w, hold_w, [t["te_w"] for t in tests], k_ch, dev_gpu, seed=42)
    nlms = OnlineLOO_NLMS(input_dim=k_ch)
    nlms.fit(tr_w, sel_w, q_w)
    nlms_list = [nlms.score_block(tf["te_w"])[0] for tf in tests]

    for name, raw_list in (("v1", sc_map["v1"][1]), ("ca", sc_map["ca"][1]), ("nlms", nlms_list)):
        file_scores = [_to_trailing_1d(r, tf["len_test"], sp["win_c"], sp["win_s"]).astype(np.float64) for r, tf in zip(raw_list, tests)]
        sc_pool = np.concatenate(file_scores, axis=0)
        ev = exact_pauc_er(sc_pool, y_pool, segs_pool, max_fprs=(0.05, 0.01))
        ev_e = exact_pauc_er(sc_pool, y_pool, segs_pool_e64, max_fprs=(0.05,))
        rng = np.random.default_rng(700 + len(name))
        c05, c01, ce64 = [], [], []
        for _ in range(n_shifts):
            rolled_pool = np.concatenate([np.roll(fs, int(rng.integers(1, len(fs)))) for fs in file_scores], axis=0)
            ce = exact_pauc_er(rolled_pool, y_pool, segs_pool, max_fprs=(0.05, 0.01))
            cee = exact_pauc_er(rolled_pool, y_pool, segs_pool_e64, max_fprs=(0.05,))
            c05.append(ce["exact_pauc_05"])
            c01.append(ce["exact_pauc_01"])
            ce64.append(cee["exact_pauc_05"])
        out[name] = {
            "pauc_05": ev["exact_pauc_05"],
            "pauc_01": ev["exact_pauc_01"],
            "early64_05": ev_e["exact_pauc_05"],
            "circ_05": float(np.mean(c05)),
            "circ_01": float(np.mean(c01)),
            "circ_e64": float(np.mean(ce64)),
        }
        print(f"[HAI NULL] {name} ({time.perf_counter()-t0:.1f}s): {out[name]}", flush=True)
    del nlms, sc_map
    gc.collect()
    return out


def run_fig4_trajectories(n_seeds: int = 10) -> dict[str, Any]:
    """Collect 10-seed stride-2 median trajectories on abcab_5800 for Hsig_Clip and CA_SinglePop."""
    t0 = time.perf_counter()
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_cpu = torch.device("cpu")
    curves: dict[str, list[np.ndarray]] = {"CA_NeuralBTSP": [], "Hsig_Clip": [], "CA_SinglePop": []}
    for sd in range(n_seeds):
        if sd == 0:
            torch.manual_seed(41)
        ep = _build_multiregime_episodes(sd)
        tr, sel, q, cal, abcab = ep["tr"], ep["sel"], ep["q"], ep["cal"], ep["abcab"]

        p1_model = TwoPopNeuralBTSPModel(input_dim=8)
        p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr, sel, dev_gpu, p1_epochs=30, seed=42 + sd)
        p1_cpu = TwoPopNeuralBTSPModel(input_dim=8).to(dev_cpu)
        p1_cpu.load_state_dict({k: v.to(dev_cpu) for k, v in p1_state.items()})
        p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
        p1_cpu.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
        for p in p1_cpu.parameters():
            p.requires_grad_(False)
        p1_cpu.eval()

        empty_blk = (np.zeros((0, 8), np.float64), np.zeros((0, 8), np.float64), np.zeros((0, 8, p1_model.d_ca3), np.float64))
        enc_e = {bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32)) for bk, bw in (("sel", sel), ("q", q), ("cal", cal), ("te", abcab))}
        enc_e["hold"] = empty_blk
        ys, ybs, _ = enc_e["sel"]
        sig_np = np.sqrt(np.mean((ys[min(16, len(ys) // 4) :] - ybs[min(16, len(ybs) // 4) :]) ** 2, axis=0) + 1e-4).astype(np.float32)

        ca_params, _ = _fit_arm_phase2(ARM_BY_NAME["CA_Full"], p1_cpu, 8, p1_model.d_ca3, sig_np, sel[:, -1, :].astype(np.float32), q[:, -1, :].astype(np.float32), enc_e, p1_val_mse, dev_cpu, 42 + sd)
        ro_ca = _rollout_blocks(ARM_BY_NAME["CA_Full"], ca_params, enc_e)[0]
        wh_ca = _build_whitener_from_residuals([ro_ca["sel"]["d_eff"], ro_ca["q"]["d_eff"]])
        ca_tau = max(float(_rate_threshold(_whiten_norm(ro_ca["cal"]["d_eff"], wh_ca), 0.005)), 1e-8)
        curves["CA_NeuralBTSP"].append(_whiten_norm(ro_ca["te"]["d_eff"], wh_ca) / ca_tau)

        hc_params, _ = fit_ca_clipped_delta_phase2(
            p1_cpu, 8, p1_model.d_ca3, sig_np, enc_e, p1_val_mse, dev_cpu, 42 + sd,
            drive_scale=float(p1_cpu.w_max), per_ch_eta=False, per_ch_theta=False,
        )
        ro_e = rollout_ca_clipped_delta_blocks(hc_params, enc_e)[0]
        wh_hc = _build_whitener_from_residuals([ro_e["sel"]["d_eff"], ro_e["q"]["d_eff"]])
        hc_tau = max(float(_rate_threshold(_whiten_norm(ro_e["cal"]["d_eff"], wh_hc), 0.005)), 1e-8)
        curves["Hsig_Clip"].append(_whiten_norm(ro_e["te"]["d_eff"], wh_hc) / hc_tau)

        m_sp = CASinglePopPlasticBTSP(input_dim=8).to(dev_cpu)
        m_sp.fit_two_phase(tr, sel, q, dev_cpu, p2_epochs=45, seed=42 + sd, phase1_source=p1_cpu)
        sp_tau = max(float(_rate_threshold(m_sp.score_block(cal, True)[0], 0.005)), 1e-8)
        curves["CA_SinglePop"].append(m_sp.score_block(abcab, True)[0] / sp_tau)
        del p1_model, p1_cpu, m_sp
        print(f"[FIG4-TRAJ seed {sd+1:2d}/{n_seeds}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    n_steps = len(curves["CA_NeuralBTSP"][0])
    stride_idx = np.arange(0, n_steps, 2)
    out = {
        "n_seeds": n_seeds,
        "steps": stride_idx.tolist(),
        "models": {
            m: {"median": np.median(np.stack(arrs, axis=0), axis=0)[stride_idx].tolist()}
            for m, arrs in curves.items()
        },
    }
    atomic_write_json(out, REP / "btsp_r3_fig4_trajectories.json")
    print("[FIG4-TRAJ] Saved -> btsp_r3_fig4_trajectories.json", flush=True)
    return out


def audit_eq7_ema_lag() -> dict[str, float]:
    """Check impact of EMA lag term in Eq. (7) capacity bound on the 128-point ramp sweep."""
    with open(REP / "nbtsp_theory_probe_summary.json", "r", encoding="utf-8") as fh:
        th = json.load(fh)["theory"]
    t_hor = float(th.get("horizon_T", 2000))
    lam_d = float(th.get("lam_d", 0.92))
    lag_num = 1.0 - (lam_d ** t_hor)
    eff_t = t_hor - (lam_d * lag_num) / (1.0 - lam_d)
    return {"T": t_hor, "lam_d": lam_d, "eff_T": eff_t, "cap_rate_ratio_lag_vs_nolag": t_hor / eff_t}


def main() -> None:
    torch.set_num_threads(4)
    _warmup_kernels()
    warmup_clipped_delta_kernels()

    parser = argparse.ArgumentParser(description="Third-pass IEEE TNNLS audit diagnostics.")
    parser.add_argument("--skip-mtsbench", action="store_true")
    parser.add_argument("--skip-hai", action="store_true")
    parser.add_argument("--skip-fig4", action="store_true")
    args = parser.parse_args()

    summary: dict[str, Any] = {"eq7_ema_lag": audit_eq7_ema_lag()}
    if not args.skip_fig4:
        run_fig4_trajectories(n_seeds=10)
    if not args.skip_hai:
        summary["HAI_22.04"] = run_null_pauc_hai(n_draws=20, n_shifts=50)
    if not args.skip_mtsbench:
        summary["mTSBench"] = run_null_pauc_mtsbench(n_draws=20, n_shifts=50)
    atomic_write_json(summary, REP / "btsp_r3_null_pauc_summary.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
