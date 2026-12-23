#!/usr/bin/env python3
"""Galilean Experiment #4: Training-Epoch Sweep (0, 1, 3, 6, 12) + Impulse/Sustained Probes.

Evaluates ``QuotientZCA`` (``QuotSphere`` + Resolvent-ZCA, u=1e-3) across VICReg training
epochs in ``{0, 1, 3, 6, 12}``, reporting:
  - Real-benchmark ``pA@5``, ``exact_pauc_05``, ``pA@1``, ``ER``, ``test_fpr``, ``hold_fpr``
  - Latent covariance Shannon effective rank, stable rank (R_stab), and ``n_damped_axes``
  - Controlled synthetic impulse-fault vs. sustained-fault (correlation/variance shift &
    step-offset) detection sensitivity across the same epoch grid.
"""

from __future__ import annotations

import argparse
import gc
import math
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
from scripts.run_quotient_reviewer_ablations import SUMMARY_COLS, _sanitize_json
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

EPOCHS_GRID: tuple[int, ...] = (0, 1, 3, 6, 12)
SUITES: tuple[str, ...] = ("dev19", "archive118", "holdout131")


def latent_spectral_metrics(z_tr: torch.Tensor, reg: float = DEFAULT_U) -> dict[str, float]:
    """Compute Shannon effective rank, stable rank (R_stab), and damped-axis count on ``z_tr``."""
    z64 = z_tr.detach().to(device="cpu", dtype=torch.float64)
    zc = z64 - z64.mean(dim=0)
    cov = (zc.T @ zc) / float(max(len(zc) - 1, 1))
    ev = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov + cov.T)), min=0.0).numpy()
    tot = float(ev.sum())
    if tot <= 1e-18:
        return {"eff_rank_shannon": 0.0, "stable_rank": 0.0, "n_damped_axes": float(len(ev))}
    p = ev[ev > 1e-18] / tot
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    stable_rank = float(tot / max(float(ev.max()), 1e-18))
    n_damped = float(int(np.sum(ev < float(reg))))
    return {"eff_rank_shannon": eff_rank, "stable_rank": stable_rank, "n_damped_axes": n_damped}


def run_suite(
    suite: str,
    out_csv: Path,
    epochs_grid: tuple[int, ...],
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
    arm_names = [f"QuotZCA_Ep{ep}" for ep in epochs_grid]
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
            for ep in epochs_grid:
                arm = f"QuotZCA_Ep{ep}"
                if (str(ds), str(ch), sd, arm) in done:
                    continue
                model, fit_dt = fit_shared_vicreg_encoder(
                    tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=ep, center=True
                )
                n_params = int(model.encoder_params)
                ts = time.perf_counter()
                tr_lat = lift_dict(encode_pre_sphere_std(model, tr64, device, center=True))["QuotSphere"]
                va_lat = lift_dict(encode_pre_sphere_std(model, va_w, device, center=True))["QuotSphere"]
                te_lat = lift_dict(encode_pre_sphere_std(model, sp["te_w"], device, center=True))["QuotSphere"]
                mem, diag = fit_scale_norm_resolvent(tr_lat, mode="fixed", u_or_alpha=DEFAULT_U)
                diag.update(latent_spectral_metrics(tr_lat, reg=DEFAULT_U))
                diag["vicreg_epochs"] = float(ep)
                va_s, te_s = mem.score_latents(va_lat), mem.score_latents(te_lat)
                arm_dt = fit_dt + float(time.perf_counter() - ts)
                record_with_diag(arm, va_s, te_s, diag, sp, ds, ch, k_ch, t_nom, sd, n_params, arm_dt, y, cache, rows)
                done.add((str(ds), str(ch), sd, arm))
                del model, tr_lat, va_lat, te_lat, mem
        del sp, tr64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[EP-SWEEP {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def run_fault_probes(epochs_grid: tuple[int, ...], seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Synthetic impulse (4-step spike) and sustained (variance/coupling & step) fault sensitivity."""
    rows: list[dict[str, Any]] = []
    h_rec = DEFAULT_WIN_LEN - 1
    for sd in seeds:
        rng = np.random.default_rng(sd * 313 + 7)
        tr_s = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_b = generate_nominal_telemetry(STEP_T0 + STEP_HORIZON + 64, seed=sd * 100 + 77)
        sp_b = _split_nominal_5block_post(tr_s, x_b)
        n_fit = (len(tr_s) - int(len(tr_s) * 0.35)) - max(416, int(len(tr_s) * 0.22))
        sd_tr = tr_s[:n_fit].astype(np.float64).std(0)
        pre_sc = np.where(sd_tr < 1e-8, 1.0, np.maximum(sd_tr, 0.01)).astype(np.float32)

        # Build faulted test streams
        fault_streams: dict[str, tuple[np.ndarray, int, int]] = {}
        # 1) Impulse spikes (4-step localized spikes on 2 channels at 3 sigma and 6 sigma)
        for amp in (3.0, 6.0):
            x_imp = x_b.copy()
            x_imp[STEP_T0 : STEP_T0 + 4, :2] += amp * pre_sc[:2]
            fault_streams[f"impulse_4step_{amp:g}sigma"] = (x_imp, STEP_T0, STEP_T0 + 4)
        # 2) Sustained correlation/variance fault (160 steps: sign-flip on ch 0 + 1.5 sigma HF jitter on ch 1)
        x_sus = x_b.copy()
        hf_noise = rng.normal(0.0, 1.5, size=(STEP_HORIZON,)).astype(np.float32) * pre_sc[1]
        x_sus[STEP_T0 : STEP_T0 + STEP_HORIZON, 0] = -x_sus[STEP_T0 : STEP_T0 + STEP_HORIZON, 0]
        x_sus[STEP_T0 : STEP_T0 + STEP_HORIZON, 1] += hf_noise
        fault_streams["sustained_corr_var_shift"] = (x_sus, STEP_T0, STEP_T0 + STEP_HORIZON)
        # 3) Sustained 5-sigma step offset (transient <W vs post-horizon >=W)
        x_step = x_b.copy()
        x_step[STEP_T0 : STEP_T0 + STEP_HORIZON, :] += 5.0 * pre_sc[None, :]
        fault_streams["sustained_step_5sigma"] = (x_step, STEP_T0, STEP_T0 + STEP_HORIZON)

        sp_f = {k: _split_nominal_5block_post(tr_s, x) for k, (x, _, _) in fault_streams.items()}
        va_w = sp_b["post_w"][int(sp_b["offset_va"]) :]
        tr_w = make_tr_windows(tr_s, DEFAULT_WIN_LEN)

        for ep in epochs_grid:
            model, _ = fit_shared_vicreg_encoder(
                tr_w, K_CHANNELS, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=ep, center=True
            )
            z_tr = lift_dict(encode_pre_sphere_std(model, tr_w, device, center=True))["QuotSphere"]
            spec = latent_spectral_metrics(z_tr, reg=DEFAULT_U)
            mem, _ = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=DEFAULT_U)
            va_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, va_w, device, center=True))["QuotSphere"])
            v_s, _, _ = _series((va_sc, va_sc[:1]), sp_b["len_va"], W, "trailing")
            tau = max(float(_rate_threshold(v_s[: len(v_s) // 2], 0.005)), 1e-9)
            b_sc = mem.score_latents(lift_dict(encode_pre_sphere_std(model, sp_b["te_w"], device, center=True))["QuotSphere"])
            _, base_s, tm = _series((b_sc[:1], b_sc), W, len(x_b), "trailing")
            i0 = STEP_T0 - int(np.flatnonzero(tm)[0])
            nom_fpr = float(np.mean(base_s[:i0] > tau)) if i0 > 0 else float("nan")

            for fname, (_, t_start, t_end) in fault_streams.items():
                f_sc = mem.score_latents(
                    lift_dict(encode_pre_sphere_std(model, sp_f[fname]["te_w"], device, center=True))["QuotSphere"]
                )
                _, fs, _ = _series((f_sc[:1], f_sc), W, len(x_b), "trailing")
                span = t_end - t_start
                seg = fs[i0 : i0 + span]
                rec: dict[str, Any] = {
                    "seed": int(sd),
                    "epochs": int(ep),
                    "fault": fname,
                    "nom_fpr": nom_fpr,
                    "event_detected": float(np.any(seg > tau)),
                    "point_det_rate": float(np.mean(seg > tau)),
                    "peak_ratio": float(np.max(seg) / tau),
                    "det_rate_geW": float(np.mean(seg[h_rec:] > tau)) if span > h_rec else float("nan"),
                    **spec,
                }
                rows.append(rec)
            del model, mem
        gc.collect()
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.select_dtypes("number").columns if c not in ("seed", "epochs")]
    return {
        "n_seeds": len(seeds),
        "summary": df.groupby(["fault", "epochs"], as_index=False)[num_cols].mean().to_dict("records"),
    }


def summarize_suite(df: pd.DataFrame, epochs_grid: tuple[int, ...]) -> dict[str, Any]:
    if "stream" not in df.columns:
        df = df.copy()
        df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    extra = ["eff_rank_shannon", "stable_rank", "n_damped_axes", "cov_trace"]
    cols = [c for c in (*SUMMARY_COLS, *extra) if c in df.columns]
    comps = {"QuotZCA_Ep6": [f"QuotZCA_Ep{e}" for e in epochs_grid if e != 6]}
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        c_use = [c for c in cols if c in s_avg.columns]
        out["rules"][rule] = {
            "overall": s_avg.groupby("model", as_index=False)[c_use].mean().to_dict("records"),
            "dataset_macro": s_avg.groupby(["model", "dataset"])[c_use].mean().groupby("model").mean().reset_index().to_dict("records"),
            "contrasts_vs_Ep6": contrasts_full(s_avg, list(comps), comps),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Galilean training-epoch sweep (0, 1, 3, 6, 12) + fault probes.")
    ap.add_argument("--suites", nargs="+", choices=SUITES, default=["dev19", "archive118"])
    ap.add_argument("--epochs", nargs="+", type=int, default=list(EPOCHS_GRID))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs_grid = tuple(int(e) for e in args.epochs)
    seeds = tuple(int(s) for s in args.seeds)
    summary: dict[str, Any] = {"seeds": list(seeds), "epochs": list(epochs_grid), "suites": {}}
    for suite in args.suites:
        out_csv = REPORTS / f"quotient_epoch_sweep_{suite}{'_smoke' if args.max_streams else ''}.csv"
        df = run_suite(suite, out_csv, epochs_grid, seeds, device, resume=not args.no_resume, max_streams=args.max_streams)
        if args.max_streams is None:
            summary["suites"][suite] = summarize_suite(df, epochs_grid)
    if not args.skip_probe and args.max_streams is None:
        summary["fault_probes"] = run_fault_probes(epochs_grid, seeds, device)
    if args.max_streams is None:
        out_json = REPORTS / "quotient_epoch_sweep_summary.json"
        atomic_write_json(_sanitize_json(summary), out_json)
        print(f"[EP-SWEEP] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
