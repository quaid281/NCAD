#!/usr/bin/env python3
"""IEEE TNNLS Fifth-Pass (R5) Final Causal, Mathematical, and Manifest Audits.

Produces:
  - ``reports/tnnls_r5_timesnet_causal_archive118.csv`` (118 streams x 3 seeds,
    strictly causal per-window FFT inference with exact full-sweep pAUC).
  - ``reports/dataset_manifest_282.csv`` (complete reproducible 282-stream
    dataset, channel, split-boundary, and label manifest).
  - ``reports/tnnls_r5_audits.json`` consolidating:
      1. ``timesnet_causal`` : Archive-118 3-seed causal TimesNet summary + B=81
                               perturbation invariance & B=1 equivalence check.
      2. ``schur_maxk``      : Exact per-channel max_k Schur-stability audit for
                               CA-NeuralBTSP on Pooled-35 (105 runs) + 818-run check.
      3. ``smap_exceed``     : Exact pointwise correction-capacity exceedance and
                               weight-saturation fractions on SMAP R-1, D-5, B-1.
      4. ``manifest_timing`` : 282-stream manifest summary, edge-case label audit,
                               and single-process vs. 3-seed runtime quantiles.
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
from numba import njit
import torch
import torch.nn.functional as F
import torch.optim as optim

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to avoid circular imports.
import src.models  # noqa: F401
from src.data.data_loader import DataLoader
from src.models.baselines.timesnet import TimesNet
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.neural_btsp_ablations import fit_phase1_backbone

from scripts.run_btsp_crosswin_ablation import _load_suite_streams
from scripts.run_laminar_paired_benchmarks import C, S, W, _build_schedule, load_stream
from scripts.run_tnnls_r2_ca_isolation import ARM_CONFIGS, _fit_arm_phase2, _warmup_kernels
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
    _rate_threshold,
    atomic_write_csv,
    atomic_write_json,
)
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

REP = ROOT / "reports"
OUT_JSON = REP / "tnnls_r5_audits.json"
OUT_TIMESNET = REP / "tnnls_r5_timesnet_causal_archive118.csv"
OUT_MANIFEST = REP / "dataset_manifest_282.csv"
SEEDS_3 = (42, 123, 456)


# ==================== 1. Strictly Causal Per-Window TimesNet (Archive-118) ====================

def _verify_timesnet_causal_probe() -> dict[str, Any]:
    """Verify exact B=1 equivalence and zero future perturbation at B=81 on broadband noise."""
    cpu = torch.device("cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x_broad = rng.normal(size=(400, 6)).astype(np.float32)
    model = TimesNet(c_in=6, d_model=16, d_ff=32, e_layers=1, dropout=0.0, per_sample_fft=True).to(cpu).eval()

    win_base = torch.from_numpy(DataLoader.create_windows(x_broad, W, step=1, copy=True))
    with torch.inference_mode():
        s_b1 = torch.cat(
            [model.compute_anomaly_scores(win_base[i : i + 1], per_sample_fft=False)[:, C:].mean(dim=-1) for i in range(len(win_base))]
        ).numpy()
        s_b81 = model.compute_anomaly_scores(win_base, per_sample_fft=True)[:, C:].mean(dim=-1).numpy()
    b1_eq_diff = float(np.max(np.abs(s_b1 - s_b81)))

    worst_past, min_fut = 0.0, float("inf")
    for tc in (330, 355, 380):
        xp = x_broad.copy()
        xp[tc + 1 :] += 100.0
        win_p = torch.from_numpy(DataLoader.create_windows(xp, W, step=1, copy=True))
        with torch.inference_mode():
            sp = model.compute_anomaly_scores(win_p, per_sample_fft=True)[:, C:].mean(dim=-1).numpy()
        n_past = tc - W + 2
        worst_past = max(worst_past, float(np.max(np.abs(s_b81[:n_past] - sp[:n_past]))))
        min_fut = min(min_fut, float(np.max(np.abs(s_b81[n_past:] - sp[n_past:]))))

    return {
        "max_abs_diff_vs_b1_streaming_cpu": b1_eq_diff,
        "max_past_present_perturbation_b81_broadband": worst_past,
        "min_future_response_diff": min_fut,
        "strictly_causal_batched": bool(worst_past < 1e-6),
        "matches_b1_streaming": bool(b1_eq_diff < 1e-5),
    }


def _train_eval_timesnet_causal(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    device: torch.device,
    score_bs: int = 4096,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train standard TimesNet on offline X_tr/X_sel and score strictly causally (per_sample_fft=True)."""
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)
    bs = 64 if len(tr_gpu) >= 256 else 16

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, 11):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            loss = F.mse_loss(model(b, per_sample_fft=False), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()
        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 512):
                vb = val_gpu[i : i + 512]
                vl = F.mse_loss(model(vb, per_sample_fft=False), vb)
                tot += float(vl.item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if ep == 1 or v_loss < best_loss - 1e-4:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if ep >= 4 and no_imp >= 3:
            break

    model.load_state_dict(best_state)
    model.eval()
    use_bf16 = device.type == "cuda"

    def _score_causal(arr: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(arr), score_bs):
                xb = torch.from_numpy(np.ascontiguousarray(arr[i : i + score_bs])).float().to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        sc = model.compute_anomaly_scores(xb, per_sample_fft=True)[:, C:].mean(dim=-1)
                else:
                    sc = model.compute_anomaly_scores(xb, per_sample_fft=True)[:, C:].mean(dim=-1)
                chunks.append(sc.float().detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    va_s, te_s = _score_causal(va_w), _score_causal(te_w)
    del model, tr_gpu, val_gpu
    return va_s, te_s, n_params


def _summarize_timesnet_df(df: pd.DataFrame) -> dict[str, Any]:
    s_avg = df.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    bm_avg = s_avg.groupby("dataset", as_index=False).mean(numeric_only=True)
    mcols = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay")
    return {
        "n_rows": int(len(df)),
        "n_streams": int(s_avg["stream"].nunique()),
        "n_datasets": int(bm_avg["dataset"].nunique()),
        "seeds": sorted(df["seed"].astype(int).unique().tolist()),
        "n_nans_core": int(df[list(mcols[:-1])].isna().sum().sum()),
        "stream_mean": {c: float(s_avg[c].mean()) for c in mcols},
        "benchmark_macro": {c: float(bm_avg[c].mean()) for c in mcols},
        "per_dataset": {
            str(r["dataset"]): {c: float(r[c]) for c in mcols}
            for r in bm_avg.to_dict(orient="records")
        },
        "causal_probe": _verify_timesnet_causal_probe(),
    }


def run_timesnet_causal_archive118(
    seeds: list[int],
    device: torch.device,
    shard_id: int,
    num_shards: int,
    merge_only: bool,
    limit: int = 0,
) -> dict[str, Any]:
    """Run or merge sharded strictly causal per-window TimesNet across Archive-118."""
    if merge_only:
        parts = sorted(REP.glob("tnnls_r5_timesnet_causal_shard*.csv"))
        df = (
            pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
            .drop_duplicates(["stream", "seed"], keep="last")
            if parts
            else pd.read_csv(OUT_TIMESNET)
        )
        if parts:
            atomic_write_csv(df, OUT_TIMESNET)
        return _summarize_timesnet_df(df)

    out_csv = REP / f"tnnls_r5_timesnet_causal_shard{shard_id}.csv" if num_shards > 1 else OUT_TIMESNET
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"])) for r in rows}

    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if limit > 0:
        sched = sched[:limit]
    if num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % num_shards == shard_id]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        s_key = f"{ds}:{ch}"
        todo = [sd for sd in seeds if (s_key, sd) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test, k_ch = int(sp["len_va"]), int(sp["len_test"]), int(train.shape[1])
        n_cal_w = len(va_w) // 2
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        for sd in todo:
            torch.manual_seed(sd)
            np.random.seed(sd)
            t_run = time.perf_counter()
            va_s, te_s, n_params = _train_eval_timesnet_causal(tr_w, val_mon_w, va_w, te_w, k_ch, device)
            cal_pt, hold_pt, te_pt = _to_trailing_points(va_s[:n_cal_w], va_s[n_cal_w:], te_s, len_va, len_test)
            th = float(_rate_threshold(cal_pt, 0.005))
            hold_fpr = float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan")
            pred = (te_pt > th).astype(np.int8)
            pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
            tp = int(np.sum((pred > 0) & pos))
            fp = int(np.sum((pred > 0) & nom))
            fn = int(np.sum((pred == 0) & pos))
            denom = 2 * tp + fp + fn
            f1 = float(2 * tp / denom) if denom > 0 else 0.0
            er, dl = _fast_event_stats(segs, pred)
            rows.append({
                "suite": "archive118", "stream": s_key, "dataset": ds, "channel": str(ch),
                "k_channels": k_ch, "seed": int(sd), "model": "TimesNet_Causal", "n_params": n_params,
                "exact_pauc_05": float(pauc["exact_pauc_05"]), "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er), "f1": f1,
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "hold_fpr": hold_fpr, "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                "run_sec": float(time.perf_counter() - t_run),
            })
            done.add((s_key, sd))
            if device.type == "cuda":
                gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R5-TN S{shard_id} {idx:3d}/{len(sched)}] {s_key} (K={k_ch}) p05={rows[-1]['exact_pauc_05']:.3f} fpr={rows[-1]['test_fpr']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return _summarize_timesnet_df(pd.DataFrame(rows)) if num_shards == 1 else {"shard_id": shard_id, "n_rows": len(rows)}


# ==================== 2. Per-Channel max_k Schur-Stability Audit ====================

@njit(cache=True)
def _ca_per_channel_mean_gate_numba(
    ye: np.ndarray,
    yb: np.ndarray,
    ph: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: np.ndarray,
    theta: np.ndarray,
    rho: float,
    w_max: float,
) -> np.ndarray:
    """Numba-compiled exact per-channel test-block mean plateau gate g_k* (t > 4) for CA-NeuralBTSP."""
    n_steps, k_ch = ye.shape
    d_ca3 = ph.shape[2]
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros(k_ch, dtype=np.float64)
    q = np.zeros(k_ch, dtype=np.float64)
    w_pl = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_pl = np.zeros(k_ch, dtype=np.float64)
    g_sum = np.zeros(k_ch, dtype=np.float64)
    g_cnt = 0

    for t in range(n_steps):
        for k in range(k_ch):
            dot = b_pl[k]
            for d in range(d_ca3):
                dot += w_pl[k, d] * ph[t, k, d]
            d_st = ye[t, k] - yb[t, k]
            d_pl = d_st - dot
            zg = 6.0 * (d_st * d_st - d_pl * d_pl)
            if zg > 30.0:
                zg = 30.0
            elif zg < -30.0:
                zg = -30.0
            gam = 1.0 / (1.0 + np.exp(-zg))
            d_eff = (1.0 - gam) * d_st + gam * d_pl
            vd[k] = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * d_eff
            e_sq = 1.0
            for d in range(d_ca3):
                ev = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * ph[t, k, d]
                e[k, d] = ev
                e_sq += ev * ev
            if t > 4:
                zp = 4.0 * (np.sqrt(vd[k] * vd[k] + 1e-6) - theta[k])
                if zp > 30.0:
                    zp = 30.0
                elif zp < -30.0:
                    zp = -30.0
                gk = 1.0 / (1.0 + np.exp(-zp))
                g_sum[k] += gk
                qk = lam_p * q[k] + (1.0 - lam_p) * (gk * d_pl)
                q[k] = qk
                sc = eta[k] * qk / e_sq
                for d in range(d_ca3):
                    dw = sc * e[k, d]
                    wd = (1.0 - rho) * w_pl[k, d]
                    if dw >= 0.0:
                        w_pl[k, d] = wd + (w_max - wd) * (dw / (1.0 + dw))
                    else:
                        am = -dw
                        w_pl[k, d] = wd - (w_max + wd) * (am / (1.0 + am))
                bd = (1.0 - rho) * b_pl[k]
                if sc >= 0.0:
                    b_pl[k] = bd + (w_max - bd) * (sc / (1.0 + sc))
                else:
                    am = -sc
                    b_pl[k] = bd - (w_max + bd) * (am / (1.0 + am))
        if t > 4:
            g_cnt += 1
    return g_sum / float(max(g_cnt, 1))


def _ca_per_channel_mean_gate(
    ye: np.ndarray, yb: np.ndarray, ph: np.ndarray, params: dict[str, Any], w_max: float = 2.5
) -> np.ndarray:
    """Compute exact per-channel test-block mean plateau gate g_k* (t > 4) for CA-NeuralBTSP."""
    return _ca_per_channel_mean_gate_numba(
        np.ascontiguousarray(ye, dtype=np.float64),
        np.ascontiguousarray(yb, dtype=np.float64),
        np.ascontiguousarray(ph, dtype=np.float64),
        np.ascontiguousarray(params["lam_d"], dtype=np.float64),
        float(params["lam_p"]),
        np.ascontiguousarray(params["lam_e"], dtype=np.float64),
        np.ascontiguousarray(params["eta"], dtype=np.float64),
        np.ascontiguousarray(params["theta"], dtype=np.float64),
        float(params["rho"]),
        float(w_max),
    )


def run_schur_maxk_audit(p1_dev: torch.device, p2_dev: torch.device) -> dict[str, Any]:
    """Exact per-channel max_k Schur-stability audit for CA-NeuralBTSP on Pooled-35 (105 runs) + logged isolation audit."""
    cfg_ca = next(c for c in ARM_CONFIGS if c.name == "CA_Full")
    streams = list(ACT11_STREAMS) + list(REM24_STREAMS)
    runs: list[dict[str, Any]] = []
    w_max = 2.5

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        train, test, _ = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        post_w = sp["post_w"]
        sel_end = int(sp["n_sel_w"])
        sel_w, q_w, te_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]], sp["te_w"]
        k_ch = int(train.shape[1])
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)

        for sd in SEEDS_3:
            torch.manual_seed(sd)
            np.random.seed(sd)
            p1_m = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_st, x_mu, x_sd, p1_mse = fit_phase1_backbone(p1_m, sp["tr_w"], sel_w, p1_dev, p1_epochs=30, seed=sd)
            enc_full = {
                "sel": p1_m._encode_ca3_batched(x_sel),
                "q": p1_m._encode_ca3_batched(x_q),
                "te": p1_m._encode_ca3_batched(te_w[:, -1, :].astype(np.float32, copy=False)),
            }
            ys, ybs, _ = enc_full["sel"]
            sig_nom = np.sqrt(np.mean((ys[min(16, len(ys) // 4) :] - ybs[min(16, len(ybs) // 4) :]) ** 2, axis=0) + 1e-4).astype(np.float32)
            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_st.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()
            params, _ = _fit_arm_phase2(cfg_ca, p1_cpu, k_ch, int(p1_m.d_ca3), sig_nom, x_sel, x_q, enc_full, float(p1_mse), p2_dev, sd)

            ye_te, yb_te, ph_te = enc_full["te"]
            g_k = _ca_per_channel_mean_gate(ye_te, yb_te, ph_te, params, w_max=w_max)
            eta_k = np.asarray(params["eta"], dtype=np.float64)
            lam_p, rho = float(params["lam_p"]), float(params["rho"])
            denom = (2.0 - rho) * (1.0 + lam_p)
            ratio_g1 = (w_max * eta_k * (1.0 - lam_p)) / denom
            ratio_gk = (w_max * eta_k * g_k * (1.0 - lam_p)) / denom
            ratio_g1_lam0 = (w_max * eta_k) / (2.0 - rho)
            runs.append({
                "stream": f"{ds}:{ch}", "seed": sd, "K": k_ch, "lam_p": lam_p, "rho": rho,
                "max_k_eta": float(np.max(eta_k)), "max_k_gk": float(np.max(g_k)),
                "max_k_ratio_g1_exact_lamp": float(np.max(ratio_g1)),
                "max_k_ratio_gk_exact_lamp": float(np.max(ratio_gk)),
                "max_k_ratio_g1_lam0": float(np.max(ratio_g1_lam0)),
                "all_k_pass_g1_exact_lamp": bool(np.all(ratio_g1 < 1.0)),
                "all_k_pass_gk_exact_lamp": bool(np.all(ratio_gk < 1.0)),
                "all_k_pass_g1_lam0": bool(np.all(ratio_g1_lam0 < 1.0)),
            })
            del p1_m, p1_cpu
        if idx % 10 == 0 or idx == len(streams):
            print(f"[R5-SCHUR {idx:2d}/{len(streams)}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    rdf = pd.DataFrame(runs)
    # Also verify exact logged max_eta on isolation CSV (all CA variants)
    iso = pd.read_csv(REP / "tnnls_r2_ca_isolation.csv")
    iso_ca = iso[iso["arm"] == "CA_Full"]
    iso_r_g1 = (w_max * iso_ca["max_eta"].to_numpy(float)) / (2.0 - 0.02)
    return {
        "pooled35_ca_exact_per_channel": {
            "n_runs": int(len(rdf)),
            "total_channels_checked": int(rdf["K"].sum()),
            "pct_runs_all_k_pass_g1_exact_lamp": float(100.0 * rdf["all_k_pass_g1_exact_lamp"].mean()),
            "pct_runs_all_k_pass_gk_exact_lamp": float(100.0 * rdf["all_k_pass_gk_exact_lamp"].mean()),
            "pct_runs_all_k_pass_g1_lam0": float(100.0 * rdf["all_k_pass_g1_lam0"].mean()),
            "worst_run_max_k_ratio_g1_exact_lamp": float(rdf["max_k_ratio_g1_exact_lamp"].max()),
            "worst_run_max_k_ratio_gk_exact_lamp": float(rdf["max_k_ratio_gk_exact_lamp"].max()),
            "median_run_max_k_ratio_gk_exact_lamp": float(rdf["max_k_ratio_gk_exact_lamp"].median()),
            "worst_run_max_k_ratio_g1_lam0": float(rdf["max_k_ratio_g1_lam0"].max()),
            "min_lam_p_observed": float(rdf["lam_p"].min()),
            "max_eta_k_observed": float(rdf["max_k_eta"].max()),
        },
        "logged_iso_ca_full_conservative_lam0_g1": {
            "n_runs": int(len(iso_ca)),
            "pct_pass_max_eta_g1_lam0": float(100.0 * np.mean(iso_r_g1 < 1.0)),
            "max_ratio_max_eta_g1_lam0": float(np.max(iso_r_g1)),
        },
        "structural_note": (
            "For CA-NeuralBTSP, eta_k = 0.95*sigmoid(alpha_{eta,k}) < 0.95 structurally, so "
            "kappa_k = W_max * eta_k * g_k* < 2.375 even at g_k*=1. Any lam_p > 0.091 guarantees "
            "kappa_k*(1-lam_p) < (2-rho)*(1+lam_p) for every channel k simultaneously; on Pooled-35 "
            "min observed lam_p and exact per-channel max_k ratios are audited directly above."
        ),
    }


# ==================== 3. SMAP Pointwise Capacity Exceedance Audit ====================

@njit(cache=True)
def _ca_rollout_with_weights_numba(
    ye: np.ndarray,
    yb: np.ndarray,
    ph: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: np.ndarray,
    theta: np.ndarray,
    rho: float,
    w_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numba-compiled CA-NeuralBTSP rollout recording per-step plastic predictions and weight/bias maxima."""
    n_steps, k_ch = ye.shape
    d_ca3 = ph.shape[2]
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros(k_ch, dtype=np.float64)
    q = np.zeros(k_ch, dtype=np.float64)
    w_pl = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_pl = np.zeros(k_ch, dtype=np.float64)

    dy_pl = np.empty((n_steps, k_ch), dtype=np.float64)
    b_abs = np.empty((n_steps, k_ch), dtype=np.float64)
    w_row_max = np.empty((n_steps, k_ch), dtype=np.float64)

    for t in range(n_steps):
        for k in range(k_ch):
            dot = b_pl[k]
            wm = 0.0
            for d in range(d_ca3):
                wv = w_pl[k, d]
                dot += wv * ph[t, k, d]
                aw = abs(wv)
                if aw > wm:
                    wm = aw
            dy_pl[t, k] = dot
            b_abs[t, k] = abs(b_pl[k])
            w_row_max[t, k] = wm

            d_st = ye[t, k] - yb[t, k]
            d_pl = d_st - dot
            zg = 6.0 * (d_st * d_st - d_pl * d_pl)
            if zg > 30.0:
                zg = 30.0
            elif zg < -30.0:
                zg = -30.0
            gam = 1.0 / (1.0 + np.exp(-zg))
            d_eff = (1.0 - gam) * d_st + gam * d_pl
            vd[k] = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * d_eff
            e_sq = 1.0
            for d in range(d_ca3):
                ev = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * ph[t, k, d]
                e[k, d] = ev
                e_sq += ev * ev
            if t > 4:
                zp = 4.0 * (np.sqrt(vd[k] * vd[k] + 1e-6) - theta[k])
                if zp > 30.0:
                    zp = 30.0
                elif zp < -30.0:
                    zp = -30.0
                gk = 1.0 / (1.0 + np.exp(-zp))
                qk = lam_p * q[k] + (1.0 - lam_p) * (gk * d_pl)
                q[k] = qk
                sc = eta[k] * qk / e_sq
                for d in range(d_ca3):
                    dw = sc * e[k, d]
                    wd = (1.0 - rho) * w_pl[k, d]
                    if dw >= 0.0:
                        w_pl[k, d] = wd + (w_max - wd) * (dw / (1.0 + dw))
                    else:
                        am = -dw
                        w_pl[k, d] = wd - (w_max + wd) * (am / (1.0 + am))
                bd = (1.0 - rho) * b_pl[k]
                if sc >= 0.0:
                    b_pl[k] = bd + (w_max - bd) * (sc / (1.0 + sc))
                else:
                    am = -sc
                    b_pl[k] = bd - (w_max + bd) * (am / (1.0 + am))
    return dy_pl, b_abs, w_row_max


def _ca_rollout_with_weights(
    m_ca: CellAutonomousNeuralBTSPModel, ye: np.ndarray, yb: np.ndarray, ph: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact CA-NeuralBTSP rollout recording per-step plastic predictions and weight/bias maxima."""
    return _ca_rollout_with_weights_numba(
        np.ascontiguousarray(ye, dtype=np.float64),
        np.ascontiguousarray(yb, dtype=np.float64),
        np.ascontiguousarray(ph, dtype=np.float64),
        torch.sigmoid(m_ca.logit_lam_d).detach().cpu().numpy().astype(np.float64),
        float(torch.sigmoid(m_ca.logit_lam_p).item()),
        torch.sigmoid(m_ca.logit_lam_e).detach().cpu().numpy().astype(np.float64),
        (0.95 * torch.sigmoid(m_ca.raw_eta)).detach().cpu().numpy().astype(np.float64),
        (F.softplus(m_ca.raw_theta) * m_ca.sig_nom).detach().cpu().numpy().astype(np.float64),
        float(0.02 * torch.sigmoid(m_ca.raw_rho).item()),
        float(m_ca.w_max),
    )


def run_smap_pointwise_exceedance(device: torch.device) -> dict[str, Any]:
    """Compute exact pointwise |d_st| > W_max*(1+||phi||_1) exceedance and saturation fractions on SMAP R-1, D-5, B-1."""
    out: list[dict[str, Any]] = []
    w_max = 2.5
    for ch in ("R-1", "D-5", "B-1"):
        train, test, y = load_stream("SMAP", ch)
        sp = _split_nominal_5block_post(train, test)
        post_w = sp["post_w"]
        sel_end = int(sp["n_sel_w"])
        sel_w, q_w, te_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]], sp["te_w"]
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        nom = ~(y_tl > 0.5)

        recs = []
        for sd in SEEDS_3:
            m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            m_v1.fit_two_phase(sp["tr_w"], sel_w, q_w, device, p1_epochs=30, p2_epochs=1, seed=sd)
            m_ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
            m_ca.fit_two_phase(sp["tr_w"], sel_w, q_w, device, p2_epochs=45, seed=sd, phase1_source=m_v1)

            ye, yb, ph = m_ca.backbone._encode_ca3_batched(te_w[:, -1, :].astype(np.float32, copy=False))
            d_st = ye - yb
            dy_pl, b_abs, w_row_max = _ca_rollout_with_weights(m_ca, ye, yb, ph)
            cap = w_max * (1.0 + np.sum(np.abs(ph), axis=2))
            exc = np.abs(d_st) > cap
            exc_nom = exc[nom]
            k_star = int(np.argmax(np.mean(np.abs(d_st[nom]), axis=0)))
            abs_d_ks = np.abs(d_st[nom, k_star])
            cap_ks = cap[nom, k_star]
            sat_b_ks = b_abs[nom, k_star] >= 0.95 * w_max
            sat_any_ks = np.maximum(b_abs[nom, k_star], w_row_max[nom, k_star]) >= 0.95 * w_max
            recs.append({
                "seed": sd, "k_star": k_star,
                "frac_nom_cells_exceed_cap_all_ch": float(np.mean(exc_nom)),
                "frac_nom_steps_any_ch_exceed_cap": float(np.mean(np.any(exc_nom, axis=1))),
                "frac_nom_steps_kstar_exceed_cap": float(np.mean(abs_d_ks > cap_ks)),
                "frac_nom_steps_kstar_exceed_bias2p5": float(np.mean(abs_d_ks > w_max)),
                "frac_nom_steps_kstar_bias_sat95": float(np.mean(sat_b_ks)),
                "frac_nom_steps_kstar_param_sat95": float(np.mean(sat_any_ks)),
                "mean_abs_dst_kstar_nom": float(np.mean(abs_d_ks)),
                "mean_cap_kstar_nom": float(np.mean(cap_ks)),
                "mean_abs_dy_kstar_nom": float(np.mean(np.abs(dy_pl[nom, k_star]))),
                "mean_abs_dpl_kstar_nom": float(np.mean(np.abs(d_st[nom, k_star] - dy_pl[nom, k_star]))),
                "max_b_abs_kstar_nom": float(np.max(b_abs[nom, k_star])),
                "max_w_abs_kstar_nom": float(np.max(w_row_max[nom, k_star])),
            })
            del m_v1, m_ca
        sdf = pd.DataFrame(recs)
        ncols = [c for c in sdf.columns if c not in ("seed", "k_star")]
        out.append({
            "stream": f"SMAP:{ch}", "K": k_ch, "n_nom_steps": int(np.sum(nom)),
            "seed_mean": {c: float(sdf[c].mean()) for c in ncols},
            "per_seed": recs,
        })
    return {"smap_pointwise_exceedance": out}


# ==================== 4. Complete 282-Stream Manifest & Runtime Quantiles ====================

def _resolve_stream_files(ds: str, ch: str) -> tuple[str, str]:
    d = ROOT / "mTSBench_data" / ds
    if ch == "default":
        tr = d / f"{ds}_train.csv"
        tr = tr if tr.exists() else d / f"{ds}.csv"
        te = d / f"{ds}_test.csv"
    else:
        tr = d / f"{ds}_{ch}_train.csv"
        tr = tr if tr.exists() else d / f"{ch}_train.csv"
        te = d / f"{ds}_{ch}_test.csv"
        te = te if te.exists() else d / f"{ch}_test.csv"
    return str(tr.relative_to(ROOT)).replace("\\", "/"), str(te.relative_to(ROOT)).replace("\\", "/")


def run_manifest_and_timing_audit() -> dict[str, Any]:
    """Build reproducible 282-stream dataset manifest and compute exact runtime quantiles."""
    cohorts = [
        ("Dev-19", _load_suite_streams("dev19")),
        ("Archive-118", _load_suite_streams("archive118")),
        ("GHL-14", _load_suite_streams("ghl14")),
        ("Prospective-131", discover_prospective_streams(("cicids", "MITDB", "SVDB"))),
    ]
    rows: list[dict[str, Any]] = []
    zero_pos, zero_nom = 0, 0
    for cohort, st_list in cohorts:
        for ds, ch in st_list:
            tr_rel, te_rel = _resolve_stream_files(ds, ch)
            train, test, y = load_stream(ds, ch)
            sp = _split_nominal_5block_post(train, test)
            n_tot, n_val, off = int(len(train)), int(sp["len_va"]), int(sp["offset_va"])
            n_tr, n_fit = n_tot - n_val, (n_tot - n_val) - off
            n_sel_w, q_s, q_e = int(sp["n_sel_w"]), int(sp["q_start"]), int(sp["q_end"])
            sel_s, n_va_w = max(0, n_sel_w - 2048), int(len(sp["va_w"]))
            n_cal = n_va_w // 2
            n_hold = n_va_w - n_cal - S
            y_tl = y[W - 1 :] if len(y) > W - 1 else y
            segs_raw, segs_al = _fast_segs(y), _fast_segs(y_tl)
            n_pos_al, n_nom_al = int(np.sum(y_tl > 0.5)), int(np.sum(y_tl <= 0.5))
            zero_pos += int(len(segs_al) == 0)
            zero_nom += int(n_nom_al == 0)
            rows.append({
                "cohort": cohort, "dataset": ds, "channel": ch, "stream": f"{ds}:{ch}",
                "train_csv": tr_rel, "test_csv": te_rel, "k_channels": int(train.shape[1]),
                "n_train": n_tot, "n_test": int(len(test)), "n_fit": n_fit,
                "n_sel": n_sel_w - sel_s, "n_q": q_e - q_s, "n_cal": n_cal, "n_hold": n_hold,
                "n_te_aligned": int(len(y_tl)), "n_events_raw": int(len(segs_raw)),
                "n_events_aligned": int(len(segs_al)), "anom_rate_aligned_pct": float(100.0 * n_pos_al / max(len(y_tl), 1)),
                "n_const_train_channels": int(np.sum(train.std(axis=0) < 1e-8)),
                "n_nonfinite": int((~np.isfinite(train)).sum() + (~np.isfinite(test)).sum()),
                "preprocessing": "official mTSBench CSV feature cols (excl. timestamp/label); zero imputation; float32; fit-block z-score",
            })
    mdf = pd.DataFrame(rows)
    atomic_write_csv(mdf, OUT_MANIFEST)

    # Runtime quantiles (single-process s42 vs 3-seed pooled)
    timing: dict[str, Any] = {}
    for suite in ("archive118", "prospective131"):
        v1 = pd.read_csv(REP / f"nbtsp_scale_{suite}_real.csv")
        v1 = v1[v1["arm"] == "NeuralBTSP_Standalone"]
        ca42 = pd.read_csv(REP / f"ca_neural_btsp_v2_{suite}_real.csv")
        ca42 = ca42[ca42["arm"] == "CA_NeuralBTSP_V2"]
        r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
        ca_all = pd.concat([ca42, r2[(r2["suite"] == suite) & (r2["arm"] == "CA_NeuralBTSP_V2")]], ignore_index=True).drop_duplicates(["stream", "seed"])

        def _q(df_in: pd.DataFrame, col: str) -> dict[str, float]:
            v = df_in[col].dropna().to_numpy(float)
            return {
                "n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)),
                "p95": float(np.percentile(v, 95.0)), "max": float(np.max(v)),
            }

        timing[suite] = {
            "NeuralBTSP_3seed": {"fit_sec": _q(v1, "fit_sec"), "score_sec": _q(v1, "score_sec")},
            "CA_NeuralBTSP_s42_single_proc": {"fit_sec": _q(ca42, "fit_sec"), "score_sec": _q(ca42, "score_sec")},
            "CA_NeuralBTSP_3seed_sharded": {"fit_sec": _q(ca_all, "fit_sec"), "score_sec": _q(ca_all, "score_sec")},
        }

    return {
        "manifest_path": str(OUT_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "total_streams": int(len(mdf)),
        "cohort_counts": mdf["cohort"].value_counts().to_dict(),
        "total_nonfinite_values": int(mdf["n_nonfinite"].sum()),
        "streams_with_zero_aligned_events": int(zero_pos),
        "streams_with_zero_aligned_nominal": int(zero_nom),
        "runtime_quantiles": timing,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", nargs="+", choices=("timesnet", "schur_maxk", "smap_exceed", "manifest"), default=["schur_maxk", "smap_exceed", "manifest"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_3))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-timesnet", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    payload: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    if "timesnet" in args.parts:
        res_tn = run_timesnet_causal_archive118(args.seeds, dev, args.shard_id, args.num_shards, args.merge_timesnet, limit=args.limit)
        if args.merge_timesnet or args.num_shards == 1:
            payload["part1_timesnet_causal_archive118"] = res_tn
            atomic_write_json(payload, OUT_JSON)
            print("[DONE] Part 1: Strictly causal Archive-118 TimesNet saved.", flush=True)
    if "schur_maxk" in args.parts:
        _warmup_kernels()
        payload["part2_schur_maxk_audit"] = run_schur_maxk_audit(dev, p2_dev)
        atomic_write_json(payload, OUT_JSON)
        print("[DONE] Part 2: Per-channel max_k Schur audit saved.", flush=True)
    if "smap_exceed" in args.parts:
        payload["part3_smap_pointwise_exceedance"] = run_smap_pointwise_exceedance(dev)
        atomic_write_json(payload, OUT_JSON)
        print("[DONE] Part 3: SMAP pointwise exceedance saved.", flush=True)
    if "manifest" in args.parts:
        payload["part4_manifest_and_timing"] = run_manifest_and_timing_audit()
        atomic_write_json(payload, OUT_JSON)
        print("[DONE] Part 4: 282-stream dataset manifest & runtime quantiles saved.", flush=True)


if __name__ == "__main__":
    main()
