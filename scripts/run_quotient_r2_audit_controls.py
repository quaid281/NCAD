#!/usr/bin/env python3
"""Second-Pass TNNLS Reviewer Audit Controls for Galilean Quotient Normal-Memory.

Implements four targeted, reproducible experiments:
  1. Boundedness-matched Ridge (4u = 4e-3, ceiling 31.62) + Exact Null-Space Probe (S3f)
     alongside full Probe S3 (ambient + spherical + tangent) on K=9 synthetic telemetry.
  2. Boundedness-matched Ridge (4u = 4e-3) on Archive-118 and Holdout-131 (shared 6-ep encoder).
  3. Pre-sphere (R^31) vs. Post-sphere (S^31) Effective Rank decomposition across training
     epochs {0, 1, 3, 6, 12} on Dev-19 and Archive-118.
  4. Exact component-by-component static & working memory accounting at K=9.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models first to avoid circular imports with scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    QuotientGaussianControl,
    QuotientScoreAttractor,
)

from scripts import run_quotient_rev3_controls as rev3
from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    contrasts_full,
    encode_pre_sphere_std,
    fit_shared_vicreg_encoder,
    lift_dict,
)
from scripts._quotient_rev_models import ENC_BATCH, GeomPrecBundle, PrecisionMemory, lift_pre_sphere_latents
from scripts._quotient_rev_probes import _cal_split_trailing
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, SUITE_N
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_quotient_epoch_sweep import EPOCHS_GRID, latent_spectral_metrics
from scripts.run_quotient_reviewer_ablations import SUMMARY_COLS, _read_csv, _sanitize_json
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

RIDGE_4U: float = 4.0 * DEFAULT_U


def compute_exact_memory_accounting(k_ch: int = 9, win_len: int = DEFAULT_WIN_LEN) -> dict[str, Any]:
    """Programmatically verify exact byte-level static and activation memory at K=9."""
    model = QuotientScoreAttractor(input_dim=int(k_ch), win_len=int(win_len))
    enc_params = int(sum(p.numel() for p in model.encoder.parameters()))
    dsm_params = int(sum(p.numel() for p in model.score_net.parameters()))
    enc_bytes_fp32 = enc_params * 4
    dsm_bytes_fp32 = dsm_params * 4

    # Non-neural buffers in exact runtime dtypes:
    # Input scaler (mu, sd) in float64: 2 * K * 8
    scaler_bytes_fp64 = 2 * int(k_ch) * 8
    # Pre-sphere stats (u_mean: 31 floats, u_rms: 1 float): stored fp32 in encoder buffer, fp64 during fit
    presphere_bytes_fp32 = (int(model.latent_dim) - 1 + 1) * 4
    presphere_bytes_fp64 = (int(model.latent_dim) - 1 + 1) * 8
    # Scalar threshold tau (float64)
    tau_bytes_fp64 = 8
    # ZCA memory: z_mean (d,) + omega_sqrt (d, d) in float64
    d = int(model.latent_dim)
    zca_mem_bytes_fp64 = (d + d * d) * 8

    # Totals (conservative float64 for all scalar/vector calibration buffers)
    aux_bytes_fp64 = scaler_bytes_fp64 + presphere_bytes_fp64 + tau_bytes_fp64
    zca_static_bytes = enc_bytes_fp32 + aux_bytes_fp64 + zca_mem_bytes_fp64
    dsm_static_bytes = enc_bytes_fp32 + dsm_bytes_fp32 + aux_bytes_fp64

    # Working activations (K=9, W=64, F=32, fp32)
    # PyTorch peak in Block 3: input + h + norm + padded + dw + gelu + pw ~ 36.0 KiB
    # Fused MCU layout: window buffer (64*9*4=2304B) + ping-pong feature maps (2*32*64*4=16384B) ~ 16.5-18.25 KiB
    window_buf_bytes = int(win_len) * int(k_ch) * 4
    pingpong_feat_bytes = 2 * 32 * int(win_len) * 4
    return {
        "k_channels": int(k_ch),
        "win_len": int(win_len),
        "latent_dim": d,
        "encoder_params": enc_params,
        "dsm_mlp_params": dsm_params,
        "combined_dsm_params": enc_params + dsm_params,
        "components_bytes": {
            "encoder_weights_fp32": enc_bytes_fp32,
            "dsm_mlp_weights_fp32": dsm_bytes_fp32,
            "input_scaler_fp64": scaler_bytes_fp64,
            "presphere_stats_fp32": presphere_bytes_fp32,
            "presphere_stats_fp64": presphere_bytes_fp64,
            "threshold_tau_fp64": tau_bytes_fp64,
            "zca_mean_and_omega_sqrt_fp64": zca_mem_bytes_fp64,
            "aux_buffers_fp64_total": aux_bytes_fp64,
        },
        "components_kib": {
            "encoder_weights_fp32": enc_bytes_fp32 / 1024.0,
            "dsm_mlp_weights_fp32": dsm_bytes_fp32 / 1024.0,
            "input_scaler_fp64": scaler_bytes_fp64 / 1024.0,
            "presphere_stats_fp64": presphere_bytes_fp64 / 1024.0,
            "threshold_tau_fp64": tau_bytes_fp64 / 1024.0,
            "aux_buffers_fp64_total": aux_bytes_fp64 / 1024.0,
            "zca_mean_and_omega_sqrt_fp64": zca_mem_bytes_fp64 / 1024.0,
            "zca_static_total_kib": zca_static_bytes / 1024.0,
            "dsm_static_total_kib": dsm_static_bytes / 1024.0,
            "window_ring_buffer_fp32_kib": window_buf_bytes / 1024.0,
            "pingpong_feature_maps_fp32_kib": pingpong_feat_bytes / 1024.0,
        },
    }


def _project_tangent_or_sphere(z: torch.Tensor, vec: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply perturbation ``vec`` in ambient, tangent-plane, or unit-sphere coordinates."""
    if mode == "ambient":
        return z + vec.unsqueeze(0)
    if mode == "tangent":
        # Project vec onto tangent space T_z S^{d-1}, preserving norm of perturbation component
        proj = vec.unsqueeze(0) - (z @ vec).unsqueeze(-1) * z
        return F.normalize(z + proj, p=2, dim=-1, eps=1e-6)
    if mode == "sphere":
        return F.normalize(z + vec.unsqueeze(0), p=2, dim=-1, eps=1e-6)
    raise ValueError(f"Unknown mode '{mode}'.")


def run_probe_s3_with_ridge4u_and_exact_null(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Probe S3 comparing Resolvent(u), Ridge(u), boundedness-matched Ridge(4u), + exact null-space S3f."""
    prec_specs: tuple[tuple[str, str, float], ...] = (
        ("Resolvent_1e3", "resolvent", DEFAULT_U),
        ("Ridge_1e3", "ridge", DEFAULT_U),
        ("Ridge_4u", "ridge", RIDGE_4U),
        ("Ledoit_Wolf", "ledoit_wolf", DEFAULT_U),
        ("Truncated_Pinv", "truncated_pinv", DEFAULT_U),
        ("Euclidean", "euclidean", DEFAULT_U),
    )
    rows: list[dict[str, Any]] = []
    spec_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []

    for sd in seeds:
        train = generate_nominal_telemetry(T_TRAIN_NOM, seed=sd * 100 + 1)
        x_te = generate_nominal_telemetry(3500, seed=sd * 100 + 11)
        sp = _split_nominal_5block_post(train, x_te)
        tr64 = make_tr64_windows(train)
        bundle = GeomPrecBundle(tr64, K_CHANNELS, sd, device)
        _, _, z_tr = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(tr64, batch_size=ENC_BATCH))
        _, _, z_va = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(sp["post_w"][int(sp["offset_va"]) :], batch_size=ENC_BATCH))
        _, _, z_te = lift_pre_sphere_latents(bundle.encode_pre_sphere_std(sp["te_w"], batch_size=ENC_BATCH))

        z64 = z_tr.to(torch.float64)
        cov = ((z64 - z64.mean(0)).T @ (z64 - z64.mean(0))) / float(len(z64) - 1)
        evals, evecs = torch.linalg.eigh(0.5 * (cov + cov.T))
        ev_desc = torch.clamp(evals, min=0.0).flip(0)
        vec_desc = evecs.flip(1)
        v10 = vec_desc[:, 9].to(torch.float32)
        v31 = vec_desc[:, 30].to(torch.float32)
        lam31 = float(ev_desc[30])

        mems = {name: PrecisionMemory(mode, reg).fit_latents(z_tr) for name, mode, reg in prec_specs}
        cal = {name: _cal_split_trailing(mems[name].score_latents(z_va), sp["len_va"]) for name, _, _ in prec_specs}
        for name, _, reg in prec_specs:
            w = mems[name].weights_desc_
            assert w is not None
            spec_rows.append({
                "seed": int(sd), "model": name, "reg": float(reg),
                "lambda_31": lam31, "w_31": float(w[30]), "gain_31": float(math.sqrt(max(float(w[30]), 0.0))),
                "ceiling": float(1.0 / math.sqrt(reg)) if "Resolvent" in name else (float(2.0 / math.sqrt(reg)) if "Ridge" in name else float("nan")),
            })

        _, _, tm = _series((np.zeros(len(z_te), np.float32)[:1], np.zeros(len(z_te), np.float32)), W, len(x_te), "trailing")
        t_start = int(np.flatnonzero(tm)[0])
        y_te = np.zeros(len(x_te), dtype=np.int64)
        ep_mask = np.zeros(len(z_te), dtype=bool)
        for t0 in (600, 1200, 1800, 2400, 3000):
            y_te[t0 : t0 + 12] = 1
            ep_mask[t0 - t_start : t0 - t_start + 12] = True
        y_tl = y_te[tm]
        segs = _fast_segs(y_tl)

        scenarios = [
            ("S3c_NullEig_v31_0p08", "ambient", 0.08 * v31, None),
            ("S3d_NullDrift_0p04", "ambient", 0.15 * v10, 0.04 * v31),
            ("S3e_NullDrift_0p08", "ambient", 0.15 * v10, 0.08 * v31),
            ("S3e_NullDrift_0p08_Sphere", "sphere", 0.15 * v10, 0.08 * v31),
            ("S3e_NullDrift_0p08_Tangent", "tangent", 0.15 * v10, 0.08 * v31),
        ]
        for sc_name, pmode, anom_vec, bg_vec in scenarios:
            z_mod = _project_tangent_or_sphere(z_te, bg_vec, pmode) if bg_vec is not None else z_te.clone()
            z_mod[ep_mask] = _project_tangent_or_sphere(z_mod[ep_mask], anom_vec, "ambient")
            for name, _, _ in prec_specs:
                te_s = mems[name].score_latents(z_mod)
                _, t_s, _ = _series((te_s[:1], te_s), W, len(x_te), "trailing")
                c_, h_, _ = cal[name]
                eval_curve_and_rules({"scenario": sc_name, "seed": int(sd)}, name, c_, h_, t_s, y_tl, segs, int(sd), rows, include_spot=False)

        # S3f: Exact covariance-null-space probe (project z_tr orthogonal to v_32 -> lambda_32 == 0 identically)
        v_null = vec_desc[:, 31].to(torch.float64)
        mu64 = z64.mean(0, keepdim=True)
        zc64 = z64 - mu64
        z_tr_rankdef = (mu64 + zc64 - (zc64 @ v_null).unsqueeze(-1) * v_null.unsqueeze(0)).to(torch.float32)
        mems_rd = {name: PrecisionMemory(mode, reg).fit_latents(z_tr_rankdef) for name, mode, reg in prec_specs[:3]}
        cal_rd = {name: _cal_split_trailing(mems_rd[name].score_latents(z_va), sp["len_va"]) for name, _, _ in prec_specs[:3]}
        for delta in (0.08, 0.25):
            # Ambient exact-null shift along v_null in float64
            base_z = z_te.to(torch.float64)
            shifted_z = base_z + float(delta) * v_null.unsqueeze(0)
            for name in ("Resolvent_1e3", "Ridge_1e3", "Ridge_4u"):
                m = mems_rd[name]
                assert m.mean_ is not None and m.omega_sqrt_ is not None
                s0 = torch.linalg.norm((base_z - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                s1 = torch.linalg.norm((shifted_z - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                max_abs_diff = float(np.max(np.abs(s1 - s0)))
                # Pure exact-null fault detection
                z_fault = base_z.clone()
                z_fault[ep_mask] = z_fault[ep_mask] + float(delta) * v_null.unsqueeze(0)
                sf = torch.linalg.norm((z_fault - m.mean_) @ m.omega_sqrt_, dim=-1).numpy().astype(np.float32)
                _, t_s, _ = _series((sf[:1], sf), W, len(x_te), "trailing")
                c_, h_, tau = cal_rd[name]
                fault_er = float(np.mean([np.any(t_s[a:b] > tau) for a, b in segs]))
                drift_fpr = float(np.mean(s1 > tau))
                null_rows.append({
                    "seed": int(sd), "model": name, "delta": float(delta),
                    "lambda_null_tr": float(m.evals_desc_[-1]) if m.evals_desc_ is not None else float("nan"),
                    "max_abs_score_delta_fp64": max_abs_diff,
                    "null_fault_er_cal005": fault_er,
                    "null_drift_fpr_cal005": drift_fpr,
                })
        del bundle; gc.collect()

    df = pd.DataFrame(rows)
    df_cal = df[df["rule"] == "cal0.005"] if "rule" in df.columns else df
    cols = ["pauc_er_05", "pauc_er_01", "event_recall", "test_fpr", "hold_fpr"]
    df_sp = pd.DataFrame(spec_rows)
    df_null = pd.DataFrame(null_rows)
    return {
        "spectrum": df_sp.groupby("model", as_index=False)[[c for c in df_sp.select_dtypes("number") if c != "seed"]].mean().to_dict("records"),
        "scenarios_cal005": df_cal.groupby(["scenario", "model"], as_index=False)[cols].mean().to_dict("records"),
        "exact_null_s3f": df_null.groupby(["delta", "model"], as_index=False)[[c for c in df_null.select_dtypes("number") if c not in ("seed", "delta")]].mean().to_dict("records"),
    }


def run_presphere_vs_postsphere_rank(
    suite: str,
    out_csv: Path,
    epochs_grid: tuple[int, ...],
    seeds: tuple[int, ...],
    device: torch.device,
    *,
    resume: bool = True,
    max_streams: int | None = None,
) -> dict[str, Any]:
    """Measure pre-sphere (R^31) vs. post-sphere (S^31) covariance spectrum across training epochs."""
    streams = _discover_suite_streams(suite)
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), int(r["epoch"])) for r in rows}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [(int(sd), int(ep)) for sd in seeds for ep in epochs_grid if (s_key, int(sd), int(ep)) not in done]
        if not todo:
            continue
        train, _, _ = load_stream(ds, ch)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        del train
        for sd, ep in todo:
            model, _ = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=ep, center=True)
            u_s = encode_pre_sphere_std(model, tr64, device, center=True)
            z_tr = lift_dict(u_s)["QuotSphere"]

            # Pre-sphere stats (native u=1e-3 and scale-matched u=0.0815*tr/31)
            u64 = u_s.to(torch.float64)
            uc = u64 - u64.mean(0)
            cov_u = (uc.T @ uc) / float(max(len(uc) - 1, 1))
            ev_u = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov_u + cov_u.T)), min=0.0).numpy()
            tr_u = float(ev_u.sum())
            u_match = max(0.0815 * (tr_u / float(len(ev_u))), 1e-12)
            sp_pre = latent_spectral_metrics(u_s, reg=u_match)
            sp_post = latent_spectral_metrics(z_tr, reg=DEFAULT_U)

            z64 = z_tr.to(torch.float64)
            zc = z64 - z64.mean(0)
            cov_z = (zc.T @ zc) / float(max(len(zc) - 1, 1))
            ev_z = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov_z + cov_z.T)), min=0.0).numpy()
            tr_z = float(ev_z.sum())

            rows.append({
                "suite": suite, "dataset": ds, "channel": ch, "stream": s_key,
                "seed": sd, "epoch": ep,
                "pre_eff_rank": sp_pre["eff_rank_shannon"],
                "pre_stable_rank": sp_pre["stable_rank"],
                "pre_cov_trace": tr_u,
                "pre_top1_share": float(ev_u.max() / max(tr_u, 1e-18)),
                "pre_n_damped_matched": sp_pre["n_damped_axes"],
                "post_eff_rank": sp_post["eff_rank_shannon"],
                "post_stable_rank": sp_post["stable_rank"],
                "post_cov_trace": tr_z,
                "post_top1_share": float(ev_z.max() / max(tr_z, 1e-18)),
                "post_n_damped_1e3": sp_post["n_damped_axes"],
            })
            done.add((s_key, sd, ep))
            del model, u_s, z_tr
        del tr64
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        if idx % 20 == 0 or idx == len(streams):
            print(f"[RANK {suite.upper()} {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    mcols = [
        "pre_eff_rank", "pre_stable_rank", "pre_cov_trace", "pre_top1_share", "pre_n_damped_matched",
        "post_eff_rank", "post_stable_rank", "post_cov_trace", "post_top1_share", "post_n_damped_1e3",
    ]
    s_avg = df.groupby(["epoch", "dataset", "stream"], as_index=False)[mcols].mean()
    return {
        "suite": suite,
        "n_streams": int(s_avg["stream"].nunique()),
        "by_epoch": s_avg.groupby("epoch", as_index=False)[mcols].mean().to_dict("records"),
    }


def run_ridge4u_benchmark(suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device, *, max_streams: int | None = None) -> dict[str, Any]:
    """Evaluate boundedness-matched Ridge (4u=4e-3) alongside Resolvent(u) and Ridge(u)."""
    arms = [
        ("Resolvent_Fixed", "QuotSphere", "fixed", DEFAULT_U),
        ("Ridge_Fixed", "QuotSphere", "ridge:fixed", DEFAULT_U),
        ("Ridge_4u", "QuotSphere", "ridge:fixed", RIDGE_4U),
    ]
    rev3.run_exp_a_suite(suite, out_csv, arms, seeds, device, resume=True, max_streams=max_streams)
    df = _read_csv(out_csv)
    comps = {"Ridge_4u": ["Resolvent_Fixed", "Ridge_Fixed"]}
    out: dict[str, Any] = {"suite": suite, "n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        s_avg = _stream_rule_table(df, rule)
        cols = [c for c in list(SUMMARY_COLS) + ["max_score_all"] if c in s_avg.columns]
        out["rules"][rule] = {
            "overall": s_avg.groupby("model", as_index=False)[cols].mean().to_dict("records"),
            "max_score_over_all_runs": df[df["rule"] == rule].groupby("model")["max_score_all"].max().to_dict() if "max_score_all" in df.columns else {},
            "dataset_macro": s_avg.groupby(["model", "dataset"])[cols].mean().groupby("model").mean().reset_index().to_dict("records"),
            "contrasts": contrasts_full(s_avg, list(comps), comps) if len(s_avg["stream"].unique()) >= 3 else {},
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", nargs="+", choices=["memory", "s3", "ridge4u", "rank"], default=["memory", "s3", "ridge4u", "rank"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    out_json = REPORTS / "quotient_r2_audit_summary.json"
    summary: dict[str, Any] = {}
    if out_json.exists():
        import json
        summary = json.loads(out_json.read_text(encoding="utf-8"))

    if "memory" in args.parts:
        summary["memory_accounting_k9"] = compute_exact_memory_accounting(k_ch=9)
        atomic_write_json(_sanitize_json(summary), out_json)
        print("[MEM] exact K=9 accounting written.", flush=True)

    if "s3" in args.parts:
        summary["probe_s3_ridge4u_and_null"] = run_probe_s3_with_ridge4u_and_exact_null(seeds, device)
        atomic_write_json(_sanitize_json(summary), out_json)
        print("[S3] Probe S3 + Ridge_4u + exact null S3f written.", flush=True)

    if "ridge4u" in args.parts:
        summary["ridge4u_benchmarks"] = {}
        for suite in ("archive118", "holdout131"):
            csv_p = REPORTS / f"quotient_ridge4u_{suite}.csv"
            summary["ridge4u_benchmarks"][suite] = run_ridge4u_benchmark(suite, csv_p, seeds, device, max_streams=args.max_streams)
            atomic_write_json(_sanitize_json(summary), out_json)
        print("[RIDGE4U] Archive-118 & Holdout-131 written.", flush=True)

    if "rank" in args.parts:
        summary["presphere_vs_postsphere_rank"] = {}
        for suite in ("dev19", "archive118"):
            csv_p = REPORTS / f"quotient_rank_decomp_{suite}.csv"
            summary["presphere_vs_postsphere_rank"][suite] = run_presphere_vs_postsphere_rank(
                suite, csv_p, EPOCHS_GRID, seeds, device, max_streams=args.max_streams
            )
            atomic_write_json(_sanitize_json(summary), out_json)
        print("[RANK] Pre-sphere vs. post-sphere rank decomposition written.", flush=True)


if __name__ == "__main__":
    main()
