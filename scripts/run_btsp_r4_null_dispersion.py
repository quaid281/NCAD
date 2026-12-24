#!/usr/bin/env python3
"""Fourth-Pass IEEE TNNLS Audit: Model-Specific Circular-Shift Nulls & Dispersion.

Computes exact 50-shift autocorrelation-preserving circular-shift mean +/- SD
and matched seed-42 observed scores (exact_pauc_05, exact_pauc_01, Early-64):
  1. Pooled-35 (n=35 streams, seed 42): CA-NeuralBTSP, NeuralBTSP,
     NeuralDelta FWP, Online LOO NLMS.
  2. HAI 22.04 (4 test files, 58 pooled attacks, seed 42): CA-NeuralBTSP,
     NeuralBTSP, NeuralDelta FWP, Online LOO NLMS (shifting independently
     within each test file before pooling).
  3. Archive-118 (n=117) and Tuning-Excluded-131 (n=131): NLMS-derived
     50-shift circular-shift mean +/- SD (stream-mean SD and replicate SD).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS

from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _to_trailing_1d,
    build_hai_5block_split,
)
from scripts.run_btsp_r3_null_pauc_and_fig4 import _fit_v1_ca_numba_scores
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_r2_ca_isolation import _warmup_kernels
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"


def fast_exact_pauc_er(
    scores: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]], max_fprs: tuple[float, ...] = (0.05, 0.01)
) -> dict[str, float]:
    """Vectorized exact full-sweep pAUC matching exact_pauc_er to <= 1e-15."""
    if not segs or not np.any(y_tl == 0) or not np.any(y_tl == 1):
        return {f"exact_pauc_{int(round(a * 100)):02d}": float("nan") for a in max_fprs}
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    nom = np.sort(sc[y_tl == 0])
    peaks = np.sort(np.array([float(np.max(sc[a:b])) for a, b in segs], dtype=np.float64))
    n_nom, n_seg = float(len(nom)), float(len(peaks))
    max_a = max(max_fprs)
    k_cut = max(0, len(nom) - int(np.ceil(max_a * n_nom)) - 2)
    t_min = nom[k_cut]
    u_desc = np.unique(np.concatenate([nom[nom >= t_min], peaks[peaks >= t_min]]))[::-1]
    fp_cnt = len(nom) - np.searchsorted(nom, u_desc, side="right")
    hit_cnt = len(peaks) - np.searchsorted(peaks, u_desc, side="right")
    fprs = np.concatenate(([0.0], fp_cnt / n_nom, [1.0]))
    ers = np.concatenate(([0.0], hit_cnt / n_seg, [1.0]))
    out: dict[str, float] = {}
    for a in max_fprs:
        idx = int(np.searchsorted(fprs, a, side="right")) - 1
        x_sub, y_sub = fprs[: idx + 1], ers[: idx + 1]
        area = float(np.sum(0.5 * (y_sub[:-1] + y_sub[1:]) * np.maximum(0.0, x_sub[1:] - x_sub[:-1])))
        if idx + 1 < len(fprs) and fprs[idx] < a and fprs[idx + 1] > fprs[idx]:
            x0, x1, y0, y1 = fprs[idx], fprs[idx + 1], ers[idx], ers[idx + 1]
            y_lim = y0 + ((a - x0) / (x1 - x0)) * (y1 - y0)
            area += 0.5 * (y0 + y_lim) * (a - x0)
        out[f"exact_pauc_{int(round(a * 100)):02d}"] = float(area / a)
    return out


def circ_shift_replicates(
    sc: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]], n_shifts: int = 50, seed: int = 42
) -> dict[str, Any]:
    """Return observed metrics and per-shift replicate arrays (len n_shifts)."""
    segs_e = [(a, min(b, a + 64)) for a, b in segs]
    ev = fast_exact_pauc_er(sc, y_tl, segs, (0.05, 0.01))
    ev_e = fast_exact_pauc_er(sc, y_tl, segs_e, (0.05,))
    rng = np.random.default_rng(seed)
    c05, c01, ce64 = np.empty(n_shifts), np.empty(n_shifts), np.empty(n_shifts)
    for b, sh in enumerate(rng.integers(1, len(sc), size=n_shifts)):
        rolled = np.roll(sc, int(sh))
        re = fast_exact_pauc_er(rolled, y_tl, segs, (0.05, 0.01))
        ree = fast_exact_pauc_er(rolled, y_tl, segs_e, (0.05,))
        c05[b], c01[b], ce64[b] = re["exact_pauc_05"], re["exact_pauc_01"], ree["exact_pauc_05"]
    return {
        "obs_05": ev["exact_pauc_05"], "obs_01": ev["exact_pauc_01"], "obs_e64": ev_e["exact_pauc_05"],
        "rep_05": c05, "rep_01": c01, "rep_e64": ce64,
    }


def _summarize_cohort_reps(stream_recs: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate stream-mean observed, null mean, mean within-stream SD, and replicate-mean SD."""
    obs_05 = float(np.mean([r["obs_05"] for r in stream_recs]))
    obs_01 = float(np.mean([r["obs_01"] for r in stream_recs]))
    obs_e64 = float(np.mean([r["obs_e64"] for r in stream_recs]))
    m05 = np.stack([r["rep_05"] for r in stream_recs], axis=0)  # [N_streams, B]
    m01 = np.stack([r["rep_01"] for r in stream_recs], axis=0)
    me64 = np.stack([r["rep_e64"] for r in stream_recs], axis=0)
    return {
        "n_streams": len(stream_recs),
        "obs_05": obs_05, "obs_01": obs_01, "obs_e64": obs_e64,
        "circ_05_mean": float(np.mean(m05)),
        "circ_05_sd_within_stream": float(np.mean(np.std(m05, axis=1, ddof=1))),
        "circ_05_sd_cohort_rep": float(np.std(np.mean(m05, axis=0), ddof=1)),
        "excess_05": float(obs_05 - np.mean(m05)),
        "circ_01_mean": float(np.mean(m01)),
        "circ_01_sd_within_stream": float(np.mean(np.std(m01, axis=1, ddof=1))),
        "circ_01_sd_cohort_rep": float(np.std(np.mean(m01, axis=0), ddof=1)),
        "excess_01": float(obs_01 - np.mean(m01)),
        "circ_e64_mean": float(np.mean(me64)),
        "circ_e64_sd_within_stream": float(np.mean(np.std(me64, axis=1, ddof=1))),
        "circ_e64_sd_cohort_rep": float(np.std(np.mean(me64, axis=0), ddof=1)),
        "excess_e64": float(obs_e64 - np.mean(me64)),
    }


def run_hai_4models(n_shifts: int = 50) -> dict[str, Any]:
    """Model-specific circular-shift mean +/- SD on HAI 22.04 for CA, V1, FWP, NLMS (seed 42)."""
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    sp = build_hai_5block_split(HAI_DATA_DIR, cfg)
    k_ch = int(sp["k_channels"])
    tr_w, sel_w, q_w, cal_w, hold_w = sp["tr_w"], sp["sel_w"], sp["q_w"], sp["cal_w"], sp["hold_w"]
    tests = sp["tests"]
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_list = [t["y_tl"] for t in tests]
    y_pool = np.concatenate(y_list, axis=0)
    segs_pool, segs_e64, off = [], [], 0
    for yt in y_list:
        for a, b in _fast_segs(yt):
            segs_pool.append((off + a, off + b))
            segs_e64.append((off + a, off + min(b, a + 64)))
        off += len(yt)

    # Fit shared Phase-1 + V1/CA via fast Numba, plus FWP on same Phase-1, plus NLMS
    p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, dev_gpu, p1_epochs=30, seed=42)
    p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(torch.device("cpu"))
    p1_cpu.load_state_dict({k: v.cpu() for k, v in p1_state.items()})
    p1_cpu.x_mu_, p1_cpu.x_sd_, p1_cpu.telemetry_ = x_mu.copy(), x_sd.copy(), {"p1_val_mse": float(p1_val_mse)}
    for p in p1_cpu.parameters():
        p.requires_grad_(False)
    p1_cpu.eval()

    sc_v1ca = _fit_v1_ca_numba_scores(tr_w, sel_w, q_w, cal_w, hold_w, [t["te_w"] for t in tests], k_ch, dev_gpu, seed=42)

    fwp = NeuralDeltaFWP(input_dim=k_ch).to(dev_gpu)
    fwp.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=42, phase1_source=p1_cpu)
    fwp_list = [fwp.score_block(tf["te_w"])[0] for tf in tests]

    nlms = OnlineLOO_NLMS(input_dim=k_ch)
    nlms.fit(tr_w, sel_w, q_w)
    nlms_list = [nlms.score_block(tf["te_w"])[0] for tf in tests]

    out: dict[str, Any] = {}
    for name, raw_list, sd_off in (
        ("NeuralBTSP", sc_v1ca["v1"][1], 702),
        ("CA_NeuralBTSP", sc_v1ca["ca"][1], 702),
        ("NeuralDeltaFWP", fwp_list, 703),
        ("OnlineLOO_NLMS", nlms_list, 704),
    ):
        f_scores = [_to_trailing_1d(r, tf["len_test"], sp["win_c"], sp["win_s"]).astype(np.float64) for r, tf in zip(raw_list, tests)]
        sc_pool = np.concatenate(f_scores, axis=0)
        ev = fast_exact_pauc_er(sc_pool, y_pool, segs_pool, (0.05, 0.01))
        ev_e = fast_exact_pauc_er(sc_pool, y_pool, segs_e64, (0.05,))
        rng = np.random.default_rng(sd_off)
        c05, c01, ce64 = np.empty(n_shifts), np.empty(n_shifts), np.empty(n_shifts)
        for b in range(n_shifts):
            rp = np.concatenate([np.roll(fs, int(rng.integers(1, len(fs)))) for fs in f_scores], axis=0)
            ce = fast_exact_pauc_er(rp, y_pool, segs_pool, (0.05, 0.01))
            cee = fast_exact_pauc_er(rp, y_pool, segs_e64, (0.05,))
            c05[b], c01[b], ce64[b] = ce["exact_pauc_05"], ce["exact_pauc_01"], cee["exact_pauc_05"]
        out[name] = {
            "obs_05": ev["exact_pauc_05"], "obs_01": ev["exact_pauc_01"], "obs_e64": ev_e["exact_pauc_05"],
            "circ_05_mean": float(np.mean(c05)), "circ_05_sd": float(np.std(c05, ddof=1)),
            "excess_05": float(ev["exact_pauc_05"] - np.mean(c05)),
            "circ_01_mean": float(np.mean(c01)), "circ_01_sd": float(np.std(c01, ddof=1)),
            "excess_01": float(ev["exact_pauc_01"] - np.mean(c01)),
            "circ_e64_mean": float(np.mean(ce64)), "circ_e64_sd": float(np.std(ce64, ddof=1)),
            "excess_e64": float(ev_e["exact_pauc_05"] - np.mean(ce64)),
        }
        print(f"[HAI-R4] {name:16s} ({time.perf_counter()-t0:.1f}s) @5={out[name]['obs_05']:.3f} vs {out[name]['circ_05_mean']:.3f}+/-{out[name]['circ_05_sd']:.3f} | @1={out[name]['obs_01']:.3f} vs {out[name]['circ_01_mean']:.3f}+/-{out[name]['circ_01_sd']:.3f} | e64={out[name]['obs_e64']:.3f} vs {out[name]['circ_e64_mean']:.3f}+/-{out[name]['circ_e64_sd']:.3f}", flush=True)
    del p1_model, p1_cpu, fwp, nlms, sc_v1ca
    gc.collect()
    return out


def run_pooled35_4models(n_shifts: int = 50) -> dict[str, Any]:
    """Model-specific circular-shift mean +/- SD on Pooled-35 (seed 42) for CA, V1, FWP, NLMS."""
    t0 = time.perf_counter()
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = list(ACT11_STREAMS) + list(REM24_STREAMS)
    recs: dict[str, list[dict[str, Any]]] = {m: [] for m in ("CA_NeuralBTSP", "NeuralBTSP", "NeuralDeltaFWP", "OnlineLOO_NLMS")}

    for idx, (ds, ch) in enumerate(streams, start=1):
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

        p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
        p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, dev_gpu, p1_epochs=30, seed=42)
        p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(torch.device("cpu"))
        p1_cpu.load_state_dict({k: v.cpu() for k, v in p1_state.items()})
        p1_cpu.x_mu_, p1_cpu.x_sd_, p1_cpu.telemetry_ = x_mu.copy(), x_sd.copy(), {"p1_val_mse": float(p1_val_mse)}
        for p in p1_cpu.parameters():
            p.requires_grad_(False)
        p1_cpu.eval()

        sc_v1ca = _fit_v1_ca_numba_scores(tr_w, sel_w, q_w, cal_w, hold_w, [te_w], k_ch, dev_gpu, seed=42)
        fwp = NeuralDeltaFWP(input_dim=k_ch).to(dev_gpu)
        fwp.fit_two_phase(tr_w, sel_w, q_w, dev_gpu, p2_epochs=45, seed=42, phase1_source=p1_cpu)
        fwp_c, fwp_h, fwp_t = fwp.score_block(cal_w)[0], fwp.score_block(hold_w)[0], fwp.score_block(te_w)[0]
        nlms = OnlineLOO_NLMS(input_dim=k_ch)
        nlms.fit(tr_w, sel_w, q_w)
        nl_c, nl_h, nl_t = nlms.score_block(cal_w)[0], nlms.score_block(hold_w)[0], nlms.score_block(te_w)[0]

        for name, c_raw, h_raw, t_raw, sd_off in (
            ("CA_NeuralBTSP", sc_v1ca["ca"][0], np.zeros(len(hold_w), np.float32), sc_v1ca["ca"][1][0], 3000),
            ("NeuralBTSP", sc_v1ca["v1"][0], np.zeros(len(hold_w), np.float32), sc_v1ca["v1"][1][0], 2000),
            ("NeuralDeltaFWP", fwp_c, fwp_h, fwp_t, 4000),
            ("OnlineLOO_NLMS", nl_c, nl_h, nl_t, 1000),
        ):
            _, _, t_pt = _to_trailing_points(c_raw, h_raw, t_raw, len_va, len_test)
            recs[name].append(circ_shift_replicates(t_pt, y_tl, segs, n_shifts=n_shifts, seed=sd_off + idx))
        del p1_model, p1_cpu, fwp, nlms, sc_v1ca
        if idx % 10 == 0 or idx == len(streams):
            print(f"[P35-R4 {idx:2d}/{len(streams)}] {ds}:{ch} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return {m: _summarize_cohort_reps(v) for m, v in recs.items()}


def _nlms_stream_worker(args: tuple[int, str, str, str, int]) -> tuple[str, dict[str, Any] | None]:
    """Compute 50-shift NLMS circular-shift replicates for one mTSBench stream."""
    idx, cohort, ds, ch, n_shifts = args
    train, test, y = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
    sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
    cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    segs = _fast_segs(y_tl)
    if not segs:
        return cohort, None
    nlms = OnlineLOO_NLMS(input_dim=int(train.shape[1]))
    nlms.fit(tr_w, sel_w, q_w)
    c, h, t = nlms.score_block(cal_w)[0], nlms.score_block(hold_w)[0], nlms.score_block(te_w)[0]
    _, _, t_pt = _to_trailing_points(c, h, t, len_va, len_test)
    return cohort, circ_shift_replicates(t_pt, y_tl, segs, n_shifts=n_shifts, seed=1000 + idx)


def run_archive_te_nlms_sd(n_shifts: int = 50, workers: int = 8) -> dict[str, Any]:
    """Compute 50-shift NLMS circular-shift dispersion on Archive-118 and Tuning-Excluded-131."""
    t0 = time.perf_counter()
    dm = pd.read_csv(REP / "dataset_manifest_282.csv")
    target = dm[dm["cohort"].isin(["Archive-118", "Prospective-131", "Tuning-Excluded-131"])].copy().reset_index(drop=True)
    target["cohort"] = target["cohort"].replace({"Prospective-131": "Tuning-Excluded-131"})
    jobs = [(i, str(r["cohort"]), str(r["dataset"]), str(r["channel"]), n_shifts) for i, r in enumerate(target.to_dict("records"), 1)]
    buckets: dict[str, list[dict[str, Any]]] = {"Archive-118": [], "Tuning-Excluded-131": []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for cohort, rec in ex.map(_nlms_stream_worker, jobs):
            if rec is not None:
                buckets[cohort].append(rec)
    out = {k: _summarize_cohort_reps(v) for k, v in buckets.items()}
    print(f"[NLMS-SD] Done 249 streams in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlms-only", action="store_true")
    args = ap.parse_args()
    out_path = REP / "btsp_r4_model_specific_null_dispersion.json"
    if args.nlms_only:
        cur = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        cur["Archive_TE_NLMS_50shifts"] = run_archive_te_nlms_sd(n_shifts=50, workers=8)
        atomic_write_json(cur, out_path)
        print(json.dumps(cur["Archive_TE_NLMS_50shifts"], indent=2), flush=True)
        return
    torch.set_num_threads(4)
    _warmup_kernels()
    res = {
        "HAI_22.04_seed42_50shifts": run_hai_4models(n_shifts=50),
        "Pooled35_seed42_50shifts": run_pooled35_4models(n_shifts=50),
        "Archive_TE_NLMS_50shifts": run_archive_te_nlms_sd(n_shifts=50, workers=8),
    }
    atomic_write_json(res, out_path)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
