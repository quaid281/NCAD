#!/usr/bin/env python3
"""BTSP Experiments #2 & #3 on Pooled-35 (act11 + rem24, 3 seeds).

Shares ONE canonical frozen Phase-1 backbone per (stream, seed) matching
``scripts/run_tnnls_r2_ca_isolation.py`` and ``scripts/run_tnnls_r3_controls_and_audit.py``:
  - Exp #2 (Clipped delta rule inside the full CA circuit):
      * ``CA_ClippedDelta_Scaled``   : clip((1-rho)*w + w_max*drive, -w_max, w_max)
      * ``CA_ClippedDelta_Unscaled`` : clip((1-rho)*w + drive,       -w_max, w_max)
  - Exp #3 (Variant H with one global sigmoid plasticity rate):
      * ``V1_PerChanComp_RevisedP2_SigEta`` : copy of VARIANT_H with
        ``sigmoid_eta=True, init_raw_eta=-1.2``.

Writes:
  - ``reports/btsp_clipped_delta_pooled35.{csv,json}``
  - ``reports/btsp_variant_h_sigeta_pooled35.{csv,json}``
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
from src.models.ca_clipped_delta import (
    fit_ca_clipped_delta_phase2,
    rollout_ca_clipped_delta_blocks,
    warmup_clipped_delta_kernels,
)
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import _p1_parameters, fit_phase1_backbone

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_tnnls_mechanism_probes import _whiten_norm
from scripts.run_tnnls_r2_ca_isolation import (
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
from scripts.run_tnnls_r3_controls_and_audit import VARIANT_H
from scripts.run_tnnls_reviewer_controls import _sync_cuda
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

VARIANT_H_SIGETA = VARIANT_H._replace(
    name="V1_PerChanComp_RevisedP2_SigEta",
    label="Arm H_sig",
    sigmoid_eta=True,
    init_raw_eta=-1.2,
)
CLIP_ARMS: tuple[tuple[str, float], ...] = (
    ("CA_ClippedDelta_Scaled", 2.5),
    ("CA_ClippedDelta_Unscaled", 1.0),
)
ISO_CSV = ROOT / "reports" / "tnnls_r2_ca_isolation.csv"
VARH_CSV = ROOT / "reports" / "tnnls_r3_variant_h.csv"


def assert_variant_h_sigeta_contract() -> list[str]:
    """Fail closed unless VARIANT_H_SIGETA differs from VARIANT_H only in sigmoid_eta & init_raw_eta."""
    diff = [f for f in ArmConfig._fields if getattr(VARIANT_H_SIGETA, f) != getattr(VARIANT_H, f)]
    expected = ["init_raw_eta", "label", "name", "sigmoid_eta"]
    if sorted(diff) != expected:
        raise RuntimeError(f"VARIANT_H_SIGETA diff mismatch: expected {expected}, got {diff}")
    return diff


def _phase1_spread(df_new: pd.DataFrame, iso_df: pd.DataFrame) -> dict[str, Any]:
    ref = iso_df[iso_df["arm"] == "CA_Full"][["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"])
    sub = df_new[["stream", "seed", "p1_val_mse"]].drop_duplicates(["stream", "seed"]).merge(
        ref, on=["stream", "seed"], suffixes=("_new", "_ref")
    )
    spread = float(np.max(np.abs(sub["p1_val_mse_new"] - sub["p1_val_mse_ref"]))) if len(sub) else float("nan")
    return {"n_pairs": int(len(sub)), "max_abs_p1_val_mse_spread_vs_CA_Full": spread, "identical": bool(spread == 0.0)}


def _build_clipped_json(clip_df: pd.DataFrame, iso_df: pd.DataFrame) -> dict[str, Any]:
    ref_arms = ["CA_Full", "V1_Base", "CA_BudgetMatched_s4"]
    cols = [c for c in iso_df.columns if c in clip_df.columns]
    merged = pd.concat([iso_df[iso_df["arm"].isin(ref_arms)][cols], clip_df[cols]], ignore_index=True)
    order = ("CA_Full", "CA_ClippedDelta_Scaled", "CA_ClippedDelta_Unscaled", "CA_BudgetMatched_s4", "V1_Base")
    s_avg = merged.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "arm", order, ISO_SUMMARY_METRICS)
    clip_stats = {
        arm: {
            "mean_clip_frac": float(clip_df[clip_df["arm"] == arm]["te_clip_frac"].mean()),
            "max_clip_frac": float(clip_df[clip_df["arm"] == arm]["te_clip_frac"].max()),
            "max_abs_w_max": float(clip_df[clip_df["arm"] == arm]["max_abs_w"].max()),
            "mean_learned_eta": float(clip_df[clip_df["arm"] == arm]["learned_eta"].mean()),
        }
        for arm, _ in CLIP_ARMS
    }
    pairs = [
        ("CA_ClippedDelta_Scaled", "CA_Full"),
        ("CA_ClippedDelta_Unscaled", "CA_Full"),
        ("CA_ClippedDelta_Scaled", "CA_ClippedDelta_Unscaled"),
        ("CA_ClippedDelta_Scaled", "V1_Base"),
        ("CA_ClippedDelta_Unscaled", "V1_Base"),
    ]
    return {
        "n_rows": int(len(clip_df)),
        "n_streams": int(clip_df["stream"].nunique()),
        "n_seeds": int(clip_df["seed"].nunique()),
        "phase1_identity_check": _phase1_spread(clip_df, iso_df),
        "clip_telemetry": clip_stats,
        "overall_stream_summary": stream_tbl,
        "overall_benchmark_macro": macro_tbl,
        "paired_contrasts": _paired_wilcoxon_family(s_avg, "arm", pairs, ISO_CONTRAST_METRICS),
    }


def _build_sigeta_json(sig_df: pd.DataFrame, iso_df: pd.DataFrame, varh_df: pd.DataFrame) -> dict[str, Any]:
    cols = [c for c in iso_df.columns if c in sig_df.columns and c in varh_df.columns]
    merged = pd.concat(
        [iso_df[iso_df["arm"].isin(("V1_Base", "V1_RevisedP2Only", "CA_BudgetMatched_s4", "CA_Full"))][cols], varh_df[cols], sig_df[cols]],
        ignore_index=True,
    )
    order = ("V1_Base", "V1_RevisedP2Only", VARIANT_H.name, VARIANT_H_SIGETA.name, "CA_BudgetMatched_s4", "CA_Full")
    s_avg = merged.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    stream_tbl, macro_tbl = _summarize_group_table(s_avg, "arm", order, ISO_SUMMARY_METRICS)
    pairs = [
        (VARIANT_H_SIGETA.name, VARIANT_H.name),
        (VARIANT_H_SIGETA.name, "CA_Full"),
        (VARIANT_H_SIGETA.name, "V1_RevisedP2Only"),
        (VARIANT_H_SIGETA.name, "V1_Base"),
    ]
    return {
        "n_rows": int(len(sig_df)),
        "n_streams": int(sig_df["stream"].nunique()),
        "n_seeds": int(sig_df["seed"].nunique()),
        "config": VARIANT_H_SIGETA._asdict(),
        "differs_from_variant_h_only_in": assert_variant_h_sigeta_contract(),
        "phase1_identity_check": _phase1_spread(sig_df, iso_df),
        "learned_eta_stats": {
            "min": float(sig_df["min_eta"].min()),
            "mean": float(sig_df["learned_eta"].mean()),
            "max": float(sig_df["max_eta"].max()),
            "n_runs_eta_zero": int((sig_df["max_eta"] <= 1e-12).sum()),
            "variant_h_n_runs_eta_zero": int((varh_df["max_eta"] <= 1e-12).sum()),
        },
        "overall_stream_summary": stream_tbl,
        "overall_benchmark_macro": macro_tbl,
        "paired_contrasts": _paired_wilcoxon_family(s_avg, "arm", pairs, ISO_CONTRAST_METRICS),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run BTSP Experiments #2 (Clipped Delta) & #3 (Variant H SigEta).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-prefix", type=str, default=None, help="Optional throwaway prefix for smoke runs.")
    args = ap.parse_args(argv)

    assert_variant_h_sigeta_contract()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        numba.set_num_threads(min(args.threads, int(numba.config.NUMBA_NUM_THREADS)))
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    _warmup_kernels()
    warmup_clipped_delta_kernels()

    if args.out_prefix:
        clip_csv = ROOT / f"{args.out_prefix}_clipped.csv"
        sig_csv = ROOT / f"{args.out_prefix}_sigeta.csv"
        clip_json = ROOT / f"{args.out_prefix}_clipped.json"
        sig_json = ROOT / f"{args.out_prefix}_sigeta.json"
    else:
        clip_csv = ROOT / "reports/btsp_clipped_delta_pooled35.csv"
        sig_csv = ROOT / "reports/btsp_variant_h_sigeta_pooled35.csv"
        clip_json = ROOT / "reports/btsp_clipped_delta_pooled35.json"
        sig_json = ROOT / "reports/btsp_variant_h_sigeta_pooled35.json"

    clip_rows = pd.read_csv(clip_csv).to_dict(orient="records") if clip_csv.exists() else []
    sig_rows = pd.read_csv(sig_csv).to_dict(orient="records") if sig_csv.exists() else []
    done_clip = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in clip_rows}
    done_sig = {(str(r["stream"]), int(r["seed"])) for r in sig_rows}

    streams = [("act11", ds, ch) for ds, ch in ACT11_STREAMS] + [("rem24", ds, ch) for ds, ch in REM24_STREAMS]
    if args.limit > 0:
        streams = streams[: args.limit]
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo_seeds = [
            sd for sd in args.seeds
            if (s_key, sd) not in done_sig or any((s_key, sd, a) not in done_clip for a, _ in CLIP_ARMS)
        ]
        if not todo_seeds:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]
        k_ch, y_tl = int(train.shape[1]), (y[W - 1 :] if len(y) > W - 1 else y)
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)
        x_sel, x_q = sel_w[:, -1, :].astype(np.float32, copy=False), q_w[:, -1, :].astype(np.float32, copy=False)

        for sd in todo_seeds:
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(p1_dev)
            t_p1 = time.perf_counter()
            p1_model = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_model, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            _sync_cuda(p1_dev)
            p1_sec, p1_param_cnt = time.perf_counter() - t_p1, int(sum(p.numel() for p in _p1_parameters(p1_model)))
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

            for arm_name, d_scale in CLIP_ARMS:
                if (s_key, sd, arm_name) in done_clip:
                    continue
                params, tel = fit_ca_clipped_delta_phase2(
                    p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, enc_full, p1_val_mse, p2_dev, sd, drive_scale=d_scale
                )
                tw = time.perf_counter()
                ro, max_w, mean_g, sc_sec, te_sc_sec, clip_frac = rollout_ca_clipped_delta_blocks(params, enc_full)
                wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
                ev = _eval_scores_full(
                    _whiten_norm(ro["cal"]["d_eff"], wh),
                    _whiten_norm(ro["hold"]["d_eff"], wh),
                    _whiten_norm(ro["te"]["d_eff"], wh),
                    len_va, len_test, y_tl, segs, pos, nom,
                )
                clip_rows.append(
                    {
                        **meta, "arm": arm_name, "drive_scale": d_scale, **ev, **tel,
                        "rho": float(params["rho"]), "lam_p": float(params["lam_p"]),
                        "max_abs_w": max_w, "mean_plat_gate": mean_g, "te_clip_frac": clip_frac,
                        "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                        "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"])),
                    }
                )
                done_clip.add((s_key, sd, arm_name))

            if (s_key, sd) not in done_sig:
                params, tel = _fit_arm_phase2(
                    VARIANT_H_SIGETA, p1_cpu, k_ch, p1_model.d_ca3, sig_nom_np, x_sel, x_q, enc_full, p1_val_mse, p2_dev, sd
                )
                tw = time.perf_counter()
                ro, max_w, mean_g, sc_sec, te_sc_sec = _rollout_blocks(VARIANT_H_SIGETA, params, enc_full)
                wh = _build_whitener_from_residuals([ro["sel"]["d_eff"], ro["q"]["d_eff"]])
                fit_sec = p1_sec + tel["p2_sec"] + (time.perf_counter() - tw - sc_sec)
                ev = _eval_scores_full(
                    _whiten_norm(ro["cal"]["d_eff"], wh),
                    _whiten_norm(ro["hold"]["d_eff"], wh),
                    _whiten_norm(ro["te"]["d_eff"], wh),
                    len_va, len_test, y_tl, segs, pos, nom,
                )
                sig_rows.append(
                    {
                        **meta, "arm": VARIANT_H_SIGETA.name, **ev, **tel,
                        "rho": float(params["rho"]), "lam_p": float(params["lam_p"]),
                        "max_abs_w": max_w, "mean_plat_gate": mean_g,
                        "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sc_sec,
                        "n_params": float(p1_param_cnt + int(tel["p2_param_cnt"])),
                    }
                )
                done_sig.add((s_key, sd))
            del p1_model, p1_cpu

        atomic_write_csv(pd.DataFrame(clip_rows), clip_csv)
        atomic_write_csv(pd.DataFrame(sig_rows), sig_csv)
        c_last = clip_rows[-2]["exact_pauc_05"] if len(clip_rows) >= 2 else float("nan")
        s_last = sig_rows[-1]["exact_pauc_05"] if sig_rows else float("nan")
        print(f"[BTSP-CTRL {idx:2d}/{len(streams)}] {s_key} (K={k_ch}) ClipSc={c_last:.3f} H_sig={s_last:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.limit == 0 and ISO_CSV.exists():
        iso_df = pd.read_csv(ISO_CSV)
        atomic_write_json(_build_clipped_json(pd.DataFrame(clip_rows), iso_df), clip_json)
        if VARH_CSV.exists():
            atomic_write_json(_build_sigeta_json(pd.DataFrame(sig_rows), iso_df, pd.read_csv(VARH_CSV)), sig_json)
        print(f"[BTSP-CTRL] Saved JSON summaries -> {clip_json.name}, {sig_json.name}", flush=True)


if __name__ == "__main__":
    main()
