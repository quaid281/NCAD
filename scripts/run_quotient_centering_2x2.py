#!/usr/bin/env python3
"""Galilean Experiment #1: 2x2 Centering x Training Factorial + Sustained-Offset Probe.

Evaluates four arms sharing the identical Quotient-Sphere + Resolvent-ZCA (u=1e-3) head:
  - ``Centered_Trained``    (center=True,  vicreg_epochs=6)  -- current flagship
  - ``Centered_Untrained``  (center=True,  vicreg_epochs=0)
  - ``Uncentered_Trained``  (center=False, vicreg_epochs=6)
  - ``Uncentered_Untrained``(center=False, vicreg_epochs=0)

Runs across ``dev19``, ``archive118``, and ``holdout131`` (3 seeds) plus a controlled
synthetic sustained-offset probe where the offset persists past ``W - 1 = 63`` steps
(where uncentered detectors stay alerted and centered detectors return to baseline).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models before scripts.tnnls_revision to prevent circular imports.
from src.models.invariant_attractor import DEFAULT_WIN_LEN

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    contrasts_full,
    encode_pre_sphere_std,
    fit_scale_norm_resolvent,
    fit_shared_vicreg_encoder,
    lift_dict,
    make_tr_windows,
    record_with_diag,
)
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, SUITE_N
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_quotient_memory_complete import STEP_HORIZON, STEP_T0
from scripts.run_quotient_reviewer_ablations import SUMMARY_COLS, _read_csv, _sanitize_json
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

ARMS: tuple[tuple[str, bool, int], ...] = (
    ("Centered_Trained", True, 6),
    ("Centered_Untrained", True, 0),
    ("Uncentered_Trained", False, 6),
    ("Uncentered_Untrained", False, 0),
)
SUITES: tuple[str, ...] = ("dev19", "archive118", "holdout131")


def run_suite(
    suite: str,
    out_csv: Path,
    seeds: tuple[int, ...],
    device: torch.device,
    *,
    resume: bool = True,
    max_streams: int | None = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]
    arm_names = [a[0] for a in ARMS]
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
        for r in rows
        if r.get("rule") == "cal0.005"
    }
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        todo_seeds = [int(sd) for sd in seeds if any((str(ds), str(ch), int(sd), a) not in done for a in arm_names)]
        if not todo_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp, tr64 = _split_nominal_5block_post(train, test), make_tr64_windows(train)
        va_w, k_ch, t_nom = sp["post_w"][int(sp["offset_va"]) :], int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd in todo_seeds:
            for arm_name, center, epochs in ARMS:
                if (str(ds), str(ch), sd, arm_name) in done:
                    continue
                model, fit_dt = fit_shared_vicreg_encoder(
                    tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=epochs, center=center
                )
                n_params = int(model.encoder_params)
                ts = time.perf_counter()
                tr_lat = lift_dict(encode_pre_sphere_std(model, tr64, device, center=center))["QuotSphere"]
                va_lat = lift_dict(encode_pre_sphere_std(model, va_w, device, center=center))["QuotSphere"]
                te_lat = lift_dict(encode_pre_sphere_std(model, sp["te_w"], device, center=center))["QuotSphere"]
                mem, diag = fit_scale_norm_resolvent(tr_lat, mode="fixed", u_or_alpha=DEFAULT_U)
                va_s, te_s = mem.score_latents(va_lat), mem.score_latents(te_lat)
                arm_dt = fit_dt + float(time.perf_counter() - ts)
                record_with_diag(
                    arm_name, va_s, te_s, diag, sp, ds, ch, k_ch, t_nom, sd, n_params, arm_dt, y, cache, rows
                )
                done.add((str(ds), str(ch), sd, arm_name))
                del model, tr_lat, va_lat, te_lat, mem
        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[CENTER-2x2 {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def run_sustained_offset_probe(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Synthetic sustained step-offset probe across amplitudes {2, 5, 10} sigma held for STEP_HORIZON steps."""
    rows: list[dict[str, Any]] = []
    h_rec = DEFAULT_WIN_LEN - 1
    for sd in seeds:
        tr_s = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=sd * 100 + 77)
        sp_b = _split_nominal_5block_post(tr_s, x_b)
        n_fit = (len(tr_s) - int(len(tr_s) * 0.35)) - max(416, int(len(tr_s) * 0.22))
        sd_tr = tr_s[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01))
        sp_st = {
            amp: _split_nominal_5block_post(
                tr_s,
                x_b + np.where(np.arange(len(x_b))[:, None] >= STEP_T0, amp * pre_sc, 0.0).astype(np.float32),
            )
            for amp in (2.0, 5.0, 10.0)
        }
        va_w = sp_b["post_w"][int(sp_b["offset_va"]) :]
        tr_w = make_tr_windows(tr_s, DEFAULT_WIN_LEN)
        for arm_name, center, epochs in ARMS:
            model, _ = fit_shared_vicreg_encoder(
                tr_w, K_CHANNELS, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=epochs, center=center
            )
            z_tr = lift_dict(encode_pre_sphere_std(model, tr_w, device, center=center))["QuotSphere"]
            mem, _ = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=DEFAULT_U)
            va_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, va_w, device, center=center))["QuotSphere"])
            v_s, _, _ = _series((va_sc, va_sc[:1]), sp_b["len_va"], W, "trailing")
            tau = max(float(_rate_threshold(v_s[: len(v_s) // 2], 0.005)), 1e-9)
            b_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, sp_b["te_w"], device, center=center))["QuotSphere"])
            _, base_s, tm = _series((b_sc[:1], b_sc), W, len(x_b), "trailing")
            i0 = STEP_T0 - int(np.flatnonzero(tm)[0])
            nom_fpr_pre = float(np.mean(base_s[:i0] > tau)) if i0 > 0 else float("nan")
            for amp in (2.0, 5.0, 10.0):
                st_sc = mem.score_latents(
                    lift_dict(encode_pre_sphere_std(model, sp_st[amp]["te_w"], device, center=center))["QuotSphere"]
                )
                _, st_s, _ = _series((st_sc[:1], st_sc), W, len(x_b), "trailing")
                s_post = st_s[i0 : i0 + STEP_HORIZON]
                s_ref = base_s[i0 : i0 + STEP_HORIZON]
                rows.append(
                    {
                        "seed": int(sd),
                        "model": arm_name,
                        "center": bool(center),
                        "trained": bool(epochs > 0),
                        "offset_sigma": float(amp),
                        "tau_cal005": tau,
                        "pre_step_nom_fpr": nom_fpr_pre,
                        "det_rate_transient_ltW": float(np.mean(s_post[:h_rec] > tau)),
                        "det_rate_sustained_geW": float(np.mean(s_post[h_rec:] > tau)),
                        "ref_fpr_geW": float(np.mean(s_ref[h_rec:] > tau)),
                        "mean_ratio_sustained_geW": float(np.mean(s_post[h_rec:]) / tau),
                        "max_abs_diff_post_W": float(np.max(np.abs(s_post[h_rec:] - s_ref[h_rec:]))),
                    }
                )
            del model, mem
        gc.collect()
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.select_dtypes("number").columns if c not in ("seed", "offset_sigma")]
    return {
        "n_seeds": len(seeds),
        "step_horizon": STEP_HORIZON,
        "window_len": DEFAULT_WIN_LEN,
        "summary": df.groupby(["offset_sigma", "model"], as_index=False)[num_cols].mean().to_dict("records"),
        "raw_rows": rows,
    }


def summarize_suite(df: pd.DataFrame) -> dict[str, Any]:
    if "stream" not in df.columns:
        df = df.copy()
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    comps = {
        "Centered_Trained": ["Uncentered_Trained", "Centered_Untrained", "Uncentered_Untrained"],
        "Uncentered_Trained": ["Uncentered_Untrained"],
        "Centered_Untrained": ["Uncentered_Untrained"],
    }
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in SUMMARY_COLS if c in s_avg.columns]
        out["rules"][rule] = {
            "overall": s_avg.groupby("model", as_index=False)[cols].mean().to_dict("records"),
            "dataset_macro": s_avg.groupby(["model", "dataset"])[cols].mean().groupby("model").mean().reset_index().to_dict("records"),
            "contrasts": contrasts_full(s_avg, list(comps), comps),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Galilean 2x2 Centering x Training Factorial + Sustained-Offset Probe.")
    ap.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    summary: dict[str, Any] = {"seeds": list(seeds), "arms": [a[0] for a in ARMS], "suites": {}}
    for suite in args.suites:
        out_csv = REPORTS / f"quotient_centering_2x2_{suite}{'_smoke' if args.max_streams else ''}.csv"
        df = run_suite(suite, out_csv, seeds, device, resume=not args.no_resume, max_streams=args.max_streams)
        if args.max_streams is None:
            summary["suites"][suite] = summarize_suite(df)
    if not args.skip_probe and args.max_streams is None:
        summary["sustained_offset_probe"] = run_sustained_offset_probe(seeds, device)
    if args.max_streams is None:
        out_json = REPORTS / "quotient_centering_2x2_summary.json"
        atomic_write_json(_sanitize_json(summary), out_json)
        print(f"[CENTER-2x2] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
