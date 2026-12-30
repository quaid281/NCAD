#!/usr/bin/env python3
"""Compute Table V(b) Equal-Norm Directional Detection Rates for CoordDamp_CauchyNLL (nu=1.0).

Matches scripts/run_btsp_spectral_fault_probe.py bit-for-bit on Pooled-35 (3 seeds)
so the Coord. Cauchy NLL row in Table V(b) is directly comparable to Resolvent (F=0),
InvSqrt, and Raw L2 Norm.

Output: reports/cauchynll_spectral_probe_summary.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.neural_btsp_ablations import fit_phase1_backbone

from scripts.run_btsp_spectral_fault_probe import (
    FAULT_AMPS,
    classify_variance_band,
    fit_residual_spectrum,
)
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import ACT11_STREAMS, _to_trailing_points
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

OUT_JSON = ROOT / "reports" / "cauchynll_spectral_probe_summary.json"
SEEDS: tuple[int, ...] = (42, 123, 456)


def main() -> None:
    t0 = time.perf_counter()
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    streams = list(ACT11_STREAMS) + list(REM24_STREAMS)
    real_rows: list[dict[str, Any]] = []
    dir_rows: list[dict[str, Any]] = []

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        blks = {"sel": sel_w, "q": q_w, "cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        nom = ~(y_tl > 0.5)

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

            ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
            ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)

            d_blks = {}
            for bk, bw in blks.items():
                ye, yb, ph = p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                d_blks[bk] = ca._rollout_np(ye, yb, ph, True)[0].astype(np.float64)

            mu, ev, evec, delta_eig = fit_residual_spectrum([d_blks["sel"], d_blks["q"]])
            bands = classify_variance_band(ev, delta_eig)
            trimmed = [r[min(16, len(r) // 4) :] for r in (d_blks["sel"], d_blks["q"]) if len(r) > 4]
            cat = np.concatenate(trimmed, axis=0) - mu[None, :]
            var_ch = np.mean(cat * cat, axis=0)
            pos_v = var_ch[var_ch > 1e-12]
            med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
            delta_ch = float(max(0.02, 0.05 * med_v))
            w_coord = var_ch / ((var_ch + delta_ch) ** 2)

            def _sc(arr: np.ndarray) -> np.ndarray:
                c = arr - mu[None, :]
                return np.sum(np.log1p((c * c) * w_coord[None, :]), axis=1).astype(np.float32)

            cal_pt, hold_pt, te_pt = _to_trailing_points(_sc(d_blks["cal"]), _sc(d_blks["hold"]), _sc(d_blks["te"]), len_va, len_test)
            th = float(_rate_threshold(cal_pt, 0.005))
            pred = (te_pt > th).astype(np.int8)
            pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
            er, _ = _fast_event_stats(segs, pred)
            real_rows.append({
                "stream": s_key, "seed": sd,
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er),
                "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
            })

            # Equal-norm directional injection +/- A * q_i along each residual eigenvector q_i
            d_hold_c = d_blks["hold"] - mu[None, :]
            if len(d_hold_c) > 512:
                d_probe = d_hold_c[np.linspace(0, len(d_hold_c) - 1, 512, dtype=int)]
            else:
                d_probe = d_hold_c
            # (N_p, 1, K) +/- A * (1, K_dirs, K_coords) -> score along axis=-1
            q_dirs = evec.T  # (K_dirs, K_coords)
            for amp in FAULT_AMPS:
                dp = d_probe[:, None, :] + amp * q_dirs[None, :, :]
                dm = d_probe[:, None, :] - amp * q_dirs[None, :, :]
                sp_arr = np.sum(np.log1p((dp * dp) * w_coord[None, None, :]), axis=2)
                sm_arr = np.sum(np.log1p((dm * dm) * w_coord[None, None, :]), axis=2)
                det_per_dir = 0.5 * (np.mean(sp_arr > th, axis=0) + np.mean(sm_arr > th, axis=0))
                for bname in ("zero_const", "low_damped", "mid_var", "high_var"):
                    b_idx = [i for i, b in enumerate(bands) if b == bname]
                    if b_idx:
                        dir_rows.append({"stream": s_key, "seed": sd, "fault_amp": float(amp), "band": bname, "det_rate": float(np.mean(det_per_dir[b_idx]))})
        if idx % 10 == 0 or idx == len(streams):
            print(f"[Probe {idx:02d}/{len(streams):02d}] {s_key:24s} ({time.perf_counter()-t0:.1f}s)", flush=True)

    r_df = pd.DataFrame(real_rows).groupby("stream", as_index=False).mean(numeric_only=True)
    d_df = pd.DataFrame(dir_rows).groupby(["fault_amp", "band", "stream"], as_index=False)["det_rate"].mean()
    d_agg = d_df.groupby(["fault_amp", "band"], as_index=False)["det_rate"].mean()
    summary = {
        "n_streams": int(len(r_df)),
        "exact_pauc_05": float(r_df["exact_pauc_05"].mean()),
        "exact_pauc_01": float(r_df["exact_pauc_01"].mean()),
        "event_recall": float(r_df["event_recall"].mean()),
        "test_fpr_pct": float(r_df["test_fpr"].mean() * 100.0),
        "test_fpr_p95_pct": float(np.percentile(r_df["test_fpr"] * 100.0, 95.0)),
        "directional_pct": {f"{r['band']}_A{r['fault_amp']:g}": round(float(r["det_rate"] * 100.0), 2) for r in d_agg.to_dict("records")},
    }
    atomic_write_json(summary, OUT_JSON)
    print("\n=== TABLE V(b) COORD-DAMP CAUCHY NLL (nu=1.0) ===")
    print(summary)


if __name__ == "__main__":
    main()
