#!/usr/bin/env python3
"""BTSP Experiment #5: Equal-Norm Directional Fault Probe Across Residual Variance Spectrum.

For each stream and seed in Pooled-35 (act11 + rem24, 35 streams: 20 with constant train
channels, 15 without), fits ``CellAutonomousNeuralBTSPModel`` once, extracts causal ``d_eff``
residual trajectories on ``(sel, q, cal, hold, te)``, and evaluates 8 score filters on those
identical residuals:
  1. ``Resolvent_F0``    : current filter ``sqrt(lam) / (lam + delta)``
  2. ``Resolvent_F0.1``  : resolvent with ``gain_floor = 0.1``
  3. ``Resolvent_F0.25`` : resolvent with ``gain_floor = 0.25``
  4. ``Resolvent_F0.5``  : resolvent with ``gain_floor = 0.5``
  5. ``Resolvent_F1.0``  : resolvent with ``gain_floor = 1.0``
  6. ``InvSqrt_Delta``   : ``1 / sqrt(lam + delta)`` (same ``delta`` as resolvent)
  7. ``InvSqrt_1e3``     : ``1 / sqrt(lam + 1e-3)``
  8. ``Raw_L2_Norm``     : ``gain = 1.0`` (unwhitened Euclidean residual norm)

Reports both:
  - Directional detection rate when injecting equal-norm perturbations ``+/- A * q_i``
    (``A in {0.5, 1.0, 2.0, 4.0}``) along eigenvectors binned from zero/constant & low-variance
    to high-variance directions.
  - Real-stream performance and false-alarm cost (``exact_pauc_05``, ``event_recall``,
    ``hold_fpr``, ``test_fpr``) overall and split by ``n_const_train_channels == 0`` vs ``> 0``.
"""

from __future__ import annotations

import argparse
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
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

FAULT_AMPS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
FILTER_SPECS: tuple[tuple[str, str, float], ...] = (
    ("Resolvent_F0", "resolvent", 0.0),
    ("Resolvent_F0.1", "resolvent", 0.1),
    ("Resolvent_F0.25", "resolvent", 0.25),
    ("Resolvent_F0.5", "resolvent", 0.5),
    ("Resolvent_F1.0", "resolvent", 1.0),
    ("InvSqrt_Delta", "inv_sqrt_delta", 0.0),
    ("InvSqrt_1e3", "inv_sqrt_fixed", 1e-3),
    ("Raw_L2_Norm", "raw", 0.0),
)


def fit_residual_spectrum(res_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Center and eigendecompose nominal (sel, q) residuals with canonical warmup trim."""
    trimmed = [r[min(16, len(r) // 4) :] for r in res_list if len(r) > 4]
    d_cat = np.concatenate(trimmed, axis=0).astype(np.float64, copy=False)
    mu = d_cat.mean(axis=0)
    xc = d_cat - mu[None, :]
    cov = np.atleast_2d((xc.T @ xc) / float(max(len(xc) - 1, 1)))
    ev, evec = np.linalg.eigh(0.5 * (cov + cov.T))
    ev = np.maximum(ev, 0.0)
    delta = max(2e-2, 0.05 * float(np.median(ev) + 1e-4))
    return mu, ev, evec, float(delta)


def build_score_filter_matrix(
    ev: np.ndarray, evec: np.ndarray, delta: float, kind: str, param: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric score-filter matrix ``W`` and per-mode gain vector ``gain``."""
    if kind == "resolvent":
        gain = np.sqrt(ev) / (ev + delta)
        if param > 0.0:
            gain = np.where(ev < delta, np.maximum(gain, 0.5 * param / np.sqrt(delta)), gain)
    elif kind == "inv_sqrt_delta":
        gain = 1.0 / np.sqrt(ev + delta)
    elif kind == "inv_sqrt_fixed":
        gain = 1.0 / np.sqrt(ev + float(param))
    elif kind == "raw":
        gain = np.ones_like(ev, dtype=np.float64)
    else:
        raise ValueError(f"Unknown filter kind: {kind}")
    w_mat = (evec * gain[None, :]) @ evec.T
    return w_mat, gain


def classify_variance_band(ev: np.ndarray, delta: float) -> list[str]:
    """Assign each sorted eigenvalue into {zero_const, low_damped, mid_var, high_var}."""
    active = ev[ev >= 1e-8]
    med_act = float(np.median(active)) if len(active) else delta
    bands: list[str] = []
    for lam in ev:
        if lam < 1e-8:
            bands.append("zero_const")
        elif lam < delta:
            bands.append("low_damped")
        elif lam <= max(med_act, delta):
            bands.append("mid_var")
        else:
            bands.append("high_var")
    return bands


def evaluate_filters_on_residuals(
    d_blocks: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
    meta: dict[str, Any],
    *,
    max_probe_pts: int = 512,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all 8 score filters on real splits and equal-norm eigen-direction injections."""
    mu, ev, evec, delta = fit_residual_spectrum([d_blocks["sel"], d_blocks["q"]])
    bands = classify_variance_band(ev, delta)
    d_hold_raw = d_blocks["hold"].astype(np.float64, copy=False)
    if len(d_hold_raw) > max_probe_pts:
        idx = np.linspace(0, len(d_hold_raw) - 1, max_probe_pts, dtype=int)
        d_probe = d_hold_raw[idx] - mu[None, :]
    else:
        d_probe = d_hold_raw - mu[None, :]

    real_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []

    for fname, kind, param in FILTER_SPECS:
        w_mat, gain = build_score_filter_matrix(ev, evec, delta, kind, param)
        sc_cal = np.linalg.norm((d_blocks["cal"].astype(np.float64) - mu) @ w_mat, axis=1).astype(np.float32)
        sc_hold = np.linalg.norm((d_blocks["hold"].astype(np.float64) - mu) @ w_mat, axis=1).astype(np.float32)
        sc_te = np.linalg.norm((d_blocks["te"].astype(np.float64) - mu) @ w_mat, axis=1).astype(np.float32)
        cal_pt, hold_pt, te_pt = _to_trailing_points(sc_cal, sc_hold, sc_te, len_va, len_test)
        th = float(_rate_threshold(cal_pt, 0.005))
        pred = (te_pt > th).astype(np.int8)
        pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
        er, _ = _fast_event_stats(segs, pred)
        tp = int(np.sum((pred > 0) & pos))
        fp = int(np.sum((pred > 0) & nom))
        fn = int(np.sum((pred == 0) & pos))
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        real_rows.append(
            {
                **meta,
                "filter": fname,
                "delta": delta,
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er),
                "f1": f1,
                "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "threshold": th,
            }
        )

        # Equal-norm directional injection along each eigenvector q_i (vectorized in eigen-basis!)
        # Note: ||W (d + A q_i)||_2^2 = ||z||_2^2 + 2 A gain_i z_i + A^2 gain_i^2, where z = (d - mu) Q diag(gain).
        z_eig = (d_probe @ evec) * gain[None, :]  # (N_p, K)
        z_norm_sq = np.sum(z_eig * z_eig, axis=1, keepdims=True)  # (N_p, 1)
        th_sq = th * th
        for amp in FAULT_AMPS:
            ag = amp * gain[None, :]  # (1, K)
            pos_sq = z_norm_sq + 2.0 * ag * z_eig + ag * ag
            neg_sq = z_norm_sq - 2.0 * ag * z_eig + ag * ag
            det_per_dir = 0.5 * (np.mean(pos_sq > th_sq, axis=0) + np.mean(neg_sq > th_sq, axis=0))
            for band_name in ("zero_const", "low_damped", "mid_var", "high_var"):
                b_idx = [i for i, b in enumerate(bands) if b == band_name]
                if not b_idx:
                    continue
                dir_rows.append(
                    {
                        **meta,
                        "filter": fname,
                        "fault_amp": float(amp),
                        "band": band_name,
                        "n_dirs": int(len(b_idx)),
                        "det_rate": float(np.mean(det_per_dir[b_idx])),
                        "mean_gain": float(np.mean(gain[b_idx])),
                    }
                )
    return real_rows, dir_rows


def _build_summary(real_df: pd.DataFrame, dir_df: pd.DataFrame) -> dict[str, Any]:
    manifest = pd.read_csv(ROOT / "reports/dataset_manifest_282.csv")[["stream", "n_const_train_channels"]]
    r_m = real_df.merge(manifest, on="stream", how="left")
    s_real = r_m.groupby(["filter", "dataset", "stream", "n_const_train_channels"], as_index=False)[
        ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "hold_fpr", "test_fpr"]
    ].mean()
    s_dir = dir_df.groupby(["filter", "fault_amp", "band", "stream"], as_index=False)[["det_rate", "mean_gain"]].mean()

    def _agg_real(df: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for flt, g in df.groupby("filter"):
            out.append(
                {
                    "filter": flt,
                    "n_streams": int(len(g)),
                    "exact_pauc_05": float(g["exact_pauc_05"].mean()),
                    "exact_pauc_01": float(g["exact_pauc_01"].mean()),
                    "event_recall": float(g["event_recall"].mean()),
                    "f1": float(g["f1"].mean()),
                    "hold_fpr": float(g["hold_fpr"].mean()),
                    "test_fpr": float(g["test_fpr"].mean()),
                    "test_fpr_p95": float(np.percentile(g["test_fpr"], 95.0)),
                }
            )
        return out

    return {
        "n_streams": int(s_real["stream"].nunique()),
        "n_seeds": int(real_df["seed"].nunique()),
        "real_all": _agg_real(s_real),
        "real_n_const_0": _agg_real(s_real[s_real["n_const_train_channels"] == 0]),
        "real_n_const_gt0": _agg_real(s_real[s_real["n_const_train_channels"] > 0]),
        "directional_sensitivity": (
            s_dir.groupby(["fault_amp", "band", "filter"], as_index=False)
            .agg(n_streams=("stream", "count"), det_rate=("det_rate", "mean"), mean_gain=("mean_gain", "mean"))
            .to_dict("records")
        ),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="BTSP Experiment #5: Equal-norm spectral fault probe.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-prefix", type=str, default="reports/btsp_spectral_fault_probe")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_real = ROOT / f"{args.out_prefix}_real.csv"
    out_dir = ROOT / f"{args.out_prefix}_dir.csv"
    out_json = ROOT / f"{args.out_prefix}_summary.json"

    real_rows = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    dir_rows = pd.read_csv(out_dir).to_dict("records") if out_dir.exists() else []
    done = {(str(r["stream"]), int(r["seed"])) for r in real_rows}

    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if args.limit > 0:
        streams = streams[: args.limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [sd for sd in args.seeds if (s_key, sd) not in done]
        if not todo:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        for sd in todo:
            torch.manual_seed(sd)
            np.random.seed(sd)
            m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            m_v1.fit_two_phase(tr_w, sel_w, q_w, device, p1_epochs=30, p2_epochs=1, seed=sd)
            m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
            m_v2.fit_two_phase(tr_w, sel_w, q_w, device, seed=sd, phase1_source=m_v1)
            d_blocks: dict[str, np.ndarray] = {}
            for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w)):
                ye, yb, ph = m_v2.backbone._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                de, _, _, _, _ = m_v2._rollout_np(ye, yb, ph, enable_plasticity=True)
                d_blocks[bk] = de
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            rr, dr = evaluate_filters_on_residuals(d_blocks, len_va, len_test, y_tl, segs, pos, nom, meta)
            real_rows.extend(rr)
            dir_rows.extend(dr)
            done.add((s_key, sd))
            del m_v1, m_v2
        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(dir_rows), out_dir)
        print(f"[SPEC-PROBE {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ({time.perf_counter() - t0:.1f}s)", flush=True)

    atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(dir_rows)), out_json)
    print(f"[SPEC-PROBE] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
