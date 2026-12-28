#!/usr/bin/env python3
"""Weight-cap (W_max) sensitivity sweep on Pooled-35 (act11 + rem24, 3 seeds).

Evaluates W_max in {1.25, 1.75, 2.5, 3.75} (-50%, -30%, canonical, +50%) for both
CA-NeuralBTSP (CA_Full) and global NeuralBTSP (V1_Base), sharing ONE canonical
frozen Phase-1 backbone per (stream, seed) matching ``run_tnnls_r2_ca_isolation.py``.

Writes:
  - ``reports/btsp_wmax_sensitivity_pooled35.csv``
  - ``reports/btsp_wmax_sensitivity_pooled35.json``
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models before scripts.* to prevent circular imports.
import src.models  # noqa: F401
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
    ARM_CONFIGS,
    ISO_CONTRAST_METRICS,
    ISO_SUMMARY_METRICS,
    ArmConfig,
    _eval_scores_full,
    _fit_arm_phase2,
    _paired_wilcoxon_family,
    _rollout_blocks,
    _summarize_group_table,
    _warmup_kernels,
)
from scripts.run_tnnls_reviewer_controls import _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

WMAX_GRID: tuple[float, ...] = (1.25, 1.75, 2.5, 3.75)
ISO_CSV = ROOT / "reports" / "tnnls_r2_ca_isolation.csv"
ARM_MAP: dict[str, ArmConfig] = {c.name: c for c in ARM_CONFIGS}
BASE_ARMS: tuple[tuple[str, ArmConfig], ...] = (
    ("CA_Full", ARM_MAP["CA_Full"]),
    ("V1_Base", ARM_MAP["V1_Base"]),
)


def _arm_tag(base_name: str, w_max: float) -> str:
    return f"{base_name}_wmax{w_max:.2f}"


def _phase1_spread(df_new: pd.DataFrame, iso_df: pd.DataFrame) -> dict[str, Any]:
    ref = iso_df[iso_df["arm"] == "CA_Full"][["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"])
    sub = df_new[["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"]).merge(
        ref, on=["stream", "seed"], suffixes=("_new", "_ref")
    )
    spread = float(np.max(np.abs(sub["p1_val_mse_new"] - sub["p1_val_mse_ref"]))) if len(sub) else float("nan")
    return {"n_pairs": int(len(sub)), "max_abs_p1_val_mse_spread_vs_CA_Full": spread}


def _build_summary(df: pd.DataFrame, iso_df: pd.DataFrame | None) -> dict[str, Any]:
    s_avg = df.groupby(["arm", "base_arm", "w_max", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    order = tuple(_arm_tag(b, wm) for b, _ in BASE_ARMS for wm in WMAX_GRID)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "arm", order, ISO_SUMMARY_METRICS)
    contrasts: dict[str, Any] = {}
    for base_name, _ in BASE_ARMS:
        ref = _arm_tag(base_name, 2.5)
        pairs = [(_arm_tag(base_name, wm), ref) for wm in WMAX_GRID if abs(wm - 2.5) > 1e-9]
        contrasts[base_name] = _paired_wilcoxon_family(s_avg, "arm", pairs, ISO_CONTRAST_METRICS)
    return {
        "n_rows": int(len(df)),
        "n_streams": int(df["stream"].nunique()),
        "n_seeds": int(df["seed"].nunique()),
        "wmax_grid": list(WMAX_GRID),
        "phase1_identity_check": _phase1_spread(df, iso_df) if iso_df is not None else None,
        "overall_stream_summary": stream_tbl,
        "overall_benchmark_macro": macro_tbl,
        "paired_contrasts_vs_2p5": contrasts,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run W_max sensitivity sweep on Pooled-35.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-prefix", type=str, default=None)
    args = ap.parse_args(argv)

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        numba.set_num_threads(min(args.threads, int(numba.config.NUMBA_NUM_THREADS)))
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    _warmup_kernels()

    if args.out_prefix:
        out_csv = ROOT / f"{args.out_prefix}.csv"
        out_json = ROOT / f"{args.out_prefix}.json"
    else:
        out_csv = ROOT / "reports" / "btsp_wmax_sensitivity_pooled35.csv"
        out_json = ROOT / "reports" / "btsp_wmax_sensitivity_pooled35.json"

    rows = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    all_tags = [_arm_tag(b, wm) for b, _ in BASE_ARMS for wm in WMAX_GRID]

    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if args.limit > 0:
        streams = streams[: args.limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo_seeds = [sd for sd in args.seeds if any((s_key, sd, tg) not in done for tg in all_tags)]
        if not todo_seeds:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = (
            sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        )
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel = sel_w[:, -1, :].astype(np.float32, copy=False)
        x_q = q_w[:, -1, :].astype(np.float32, copy=False)

        for sd in todo_seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(p1_dev)
            t_p1 = time.perf_counter()
            p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev)
            p1_sec = time.perf_counter() - t_p1
            p1_param_cnt = int(sum(p.numel() for p in _p1_parameters(p1_model)))
            enc_full = {
                bk: p1_model._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                for bk, bw in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))
            }
            ys, ybs, _ = enc_full["sel"]
            warm_s = min(16, max(0, len(ys) // 4))
            sig_nom_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)

            p1_cpu = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            p1_cpu.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
            p1_cpu.x_mu_, p1_cpu.x_sd_ = x_mu.copy(), x_sd.copy()
            for p in p1_cpu.parameters():
                p.requires_grad_(False)
            p1_cpu.eval()

            for base_name, cfg in BASE_ARMS:
                for wm in WMAX_GRID:
                    tg = _arm_tag(base_name, wm)
                    if (s_key, sd, tg) in done:
                        continue
                    p1_cpu.w_max = float(wm)
                    params, tel = _fit_arm_phase2(
                        cfg, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd
                    )
                    tw = time.perf_counter()
                    ro, max_w, mean_g, sc_sec, te_sc_sec = _rollout_blocks(cfg, params, enc_full)
                    wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                    fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
                    ev = _eval_scores_full(
                        _whiten_norm(ro["cal"]["d_eff"], wh),
                        _whiten_norm(ro["hold"]["d_eff"], wh),
                        _whiten_norm(ro["te"]["d_eff"], wh),
                        len_va, len_test, y_tl, segs, pos, nom,
                    )
                    rows.append(
                        {
                            **meta, "arm": tg, "base_arm": base_name, "w_max": float(wm), **ev, **tel,
                            "rho": float(params["rho"]), "lam_p": float(params["lam_p"]),
                            "max_abs_w": max_w, "mean_plat_gate": mean_g,
                            "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                            "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"])),
                        }
                    )
                    done.add((s_key, sd, tg))
            del p1_model, p1_cpu

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        ca_25 = next((r["exact_pauc_05"] for r in reversed(rows) if r["stream"] == s_key and r["arm"] == "CA_Full_wmax2.50"), float("nan"))
        ca_125 = next((r["exact_pauc_05"] for r in reversed(rows) if r["stream"] == s_key and r["arm"] == "CA_Full_wmax1.25"), float("nan"))
        ca_375 = next((r["exact_pauc_05"] for r in reversed(rows) if r["stream"] == s_key and r["arm"] == "CA_Full_wmax3.75"), float("nan"))
        print(
            f"[WMAX {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) CA p05: 1.25={ca_125:.3f} 2.50={ca_25:.3f} 3.75={ca_375:.3f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    df_out = pd.DataFrame(rows)
    iso_df = pd.read_csv(ISO_CSV) if ISO_CSV.exists() else None
    summary = _build_summary(df_out, iso_df)
    atomic_write_json(summary, out_json)
    print(f"[WMAX] Complete in {time.perf_counter() - t0:.1f}s -> {out_csv.name}, {out_json.name}", flush=True)


if __name__ == "__main__":
    main()
