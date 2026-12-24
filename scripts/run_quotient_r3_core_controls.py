#!/usr/bin/env python3
"""Third-Pass TNNLS Reviewer Audit Core Controls for Galilean Quotient Normal-Memory.

Single-pass reproducible execution of four R3 reviewer diagnostics:
  1. Probe S3/S3f ambient vs. sphere-renormalized exact-null invariance + cutoff-normalized
     perturbation sensitivity |s(z + v) - s(z)| / tau (Sections 4.1, 4.3, 4.4).
  2. Clean-context FPR (FPR_clean = P(s_t > tau | y_t=...=y_{t-319}=0)) alongside raw tFPR
     and hFPR across Dev-19, Archive-118, and Holdout-131 (Section 8.1).
  3. Boundedness-matched Ridge (4u = 4e-3) exact VUS (W=64) and miss-aware detection delay
     across Archive-118 and Holdout-131 under cal0.005 and SPOT (Section 7.2).
  4. Inverse-gnomonic anchor sensitivity a in {1, 2, sqrt(31), 10, 20} on frozen pre-sphere
     latents across Dev-19, Archive-118, and Holdout-131 (Section 8.4).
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

import src.models  # noqa: F401
from src.models.invariant_attractor import DEFAULT_WIN_LEN

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    encode_pre_sphere_std,
    fit_shared_vicreg_encoder,
    lift_dict,
)
from scripts._quotient_rev_models import ENC_BATCH, GeomPrecBundle, PrecisionMemory, lift_pre_sphere_latents
from scripts._quotient_rev_probes import _cal_split_trailing
from scripts._quotient_vus_calib import compute_delay_summary, compute_vus_metrics
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import FairZeroParamControls
from scripts.run_galilean_ljepa_frozen_eval import SEEDS
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.run_quotient_r2_audit_controls import RIDGE_4U
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.run_spectral_ns_envelope_probes import K_CHANNELS, T_TRAIN_NOM, generate_nominal_telemetry
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID, _TRAPZ
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

ANCHOR_GRID: tuple[float, ...] = (1.0, 2.0, math.sqrt(31.0), 10.0, 20.0)


def clean_context_mask_320(y_full: np.ndarray, tm: np.ndarray, context_window: int = W) -> np.ndarray:
    """Exact mask of scored timestamps where y[t - context_window + 1 : t + 1] are all zero."""
    pos = (np.asarray(y_full).ravel() > 0).astype(np.int64)
    n = len(pos)
    cs = np.concatenate(([0], np.cumsum(pos)))
    idx = np.flatnonzero(tm)
    lo = np.maximum(0, idx - int(context_window) + 1)
    hi = idx + 1
    return (cs[hi] - cs[lo]) == 0


def lift_with_anchor(u_s: torch.Tensor, anchor: float) -> torch.Tensor:
    """Generalized inverse-gnomonic lift Phi_a(u) = [u; a] / sqrt(||u||^2 + a^2)."""
    if anchor <= 0.0:
        raise ValueError(f"anchor must be positive, got {anchor}.")
    a_col = torch.full((u_s.shape[0], 1), float(anchor), dtype=u_s.dtype, device=u_s.device)
    return F.normalize(torch.cat([u_s, a_col], dim=-1), p=2, dim=-1, eps=1e-6)


def _pauc_er_11(te_s: np.ndarray, y_te: np.ndarray, segs: list[tuple[int, int]]) -> tuple[float, float]:
    if not segs or not np.any(y_te == 0):
        return float("nan"), float("nan")
    nom = te_s[y_te == 0]
    peaks = np.array([float(np.max(te_s[a:b])) for a, b in segs], dtype=np.float64)
    ys = [0.0] + [float(np.mean(peaks > float(np.quantile(nom, 1.0 - f, method="higher")))) for f in FPR_GRID]
    xs = np.array([0.0, *FPR_GRID], dtype=np.float64)
    ya = np.array(ys, dtype=np.float64)
    i5 = int(np.searchsorted(xs, 0.05)) + 1
    i1 = int(np.searchsorted(xs, 0.01)) + 1
    return float(_TRAPZ(ya[:i5], xs[:i5]) / 0.05), float(_TRAPZ(ya[:i1], xs[:i1]) / 0.01)


def run_probe_s3_s3f_cutoff_normalized(seeds: tuple[int, ...], device: torch.device) -> dict[str, Any]:
    """Compare ambient vs. sphere-renormalized exact-null shifts + |delta s| / tau on S3 & S3f."""
    prec_specs = (
        ("Resolvent_1e3", "resolvent", DEFAULT_U),
        ("Ridge_1e3", "ridge", DEFAULT_U),
        ("Ridge_4u", "ridge", RIDGE_4U),
        ("Ledoit_Wolf", "ledoit_wolf", DEFAULT_U),
    )
    s3_rows: list[dict[str, Any]] = []
    s3f_rows: list[dict[str, Any]] = []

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
        vec_desc = evecs.flip(1)
        v31 = vec_desc[:, 30].to(torch.float64)
        v_null = vec_desc[:, 31].to(torch.float64)

        mems = {name: PrecisionMemory(mode, reg).fit_latents(z_tr) for name, mode, reg in prec_specs}
        cals = {name: _cal_split_trailing(mems[name].score_latents(z_va), sp["len_va"]) for name, _, _ in prec_specs}

        base_z = z_te.to(torch.float64)
        for pmode in ("ambient", "sphere"):
            sh = base_z + 0.08 * v31.unsqueeze(0)
            if pmode == "sphere":
                sh = F.normalize(sh, p=2, dim=-1, eps=1e-12)
            for name, _, _ in prec_specs:
                m = mems[name]
                assert m.mean_ is not None and m.omega_sqrt_ is not None
                s0 = torch.linalg.norm((base_z - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                s1 = torch.linalg.norm((sh - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                _, _, tau = cals[name]
                diff = np.abs(s1 - s0)
                s3_rows.append({
                    "seed": int(sd), "model": name, "pert_mode": pmode, "tau": float(tau),
                    "mean_abs_delta": float(np.mean(diff)),
                    "max_abs_delta": float(np.max(diff)),
                    "mean_rel_delta_over_tau": float(np.mean(diff) / max(float(tau), 1e-12)),
                    "max_rel_delta_over_tau": float(np.max(diff) / max(float(tau), 1e-12)),
                    "drift_fpr": float(np.mean(s1 > tau)),
                })

        # Rank-deficient S3f: exact lambda_32 == 0
        mu64 = z64.mean(0, keepdim=True)
        zc64 = z64 - mu64
        z_tr_rd = (mu64 + zc64 - (zc64 @ v_null).unsqueeze(-1) * v_null.unsqueeze(0)).to(torch.float32)
        mems_rd = {name: PrecisionMemory(mode, reg).fit_latents(z_tr_rd) for name, mode, reg in prec_specs[:3]}
        cals_rd = {name: _cal_split_trailing(mems_rd[name].score_latents(z_va), sp["len_va"]) for name, _, _ in prec_specs[:3]}

        for delta in (0.08, 0.25):
            for pmode in ("ambient", "sphere"):
                sh = base_z + float(delta) * v_null.unsqueeze(0)
                if pmode == "sphere":
                    sh = F.normalize(sh, p=2, dim=-1, eps=1e-12)
                for name in ("Resolvent_1e3", "Ridge_1e3", "Ridge_4u"):
                    m = mems_rd[name]
                    assert m.mean_ is not None and m.omega_sqrt_ is not None
                    s0 = torch.linalg.norm((base_z - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                    s1 = torch.linalg.norm((sh - m.mean_) @ m.omega_sqrt_, dim=-1).numpy()
                    _, _, tau = cals_rd[name]
                    diff = np.abs(s1 - s0)
                    s3f_rows.append({
                        "seed": int(sd), "model": name, "delta": float(delta), "pert_mode": pmode, "tau": float(tau),
                        "mean_abs_delta": float(np.mean(diff)),
                        "max_abs_delta": float(np.max(diff)),
                        "mean_rel_delta_over_tau": float(np.mean(diff) / max(float(tau), 1e-12)),
                        "max_rel_delta_over_tau": float(np.max(diff) / max(float(tau), 1e-12)),
                        "drift_fpr": float(np.mean(s1 > tau)),
                    })
        del bundle
        gc.collect()

    df_s3 = pd.DataFrame(s3_rows)
    df_s3f = pd.DataFrame(s3f_rows)
    num3 = [c for c in df_s3.select_dtypes("number") if c != "seed"]
    num3f = [c for c in df_s3f.select_dtypes("number") if c not in ("seed", "delta")]
    return {
        "probe_s3_cutoff_norm": df_s3.groupby(["pert_mode", "model"], as_index=False)[num3].mean().to_dict("records"),
        "probe_s3f_ambient_vs_sphere": df_s3f.groupby(["delta", "pert_mode", "model"], as_index=False)[num3f].mean().to_dict("records"),
    }


def _eval_stream_scores(
    suite: str, ds: str, ch: str, sd: int, arm: str,
    va_s: np.ndarray, te_s: np.ndarray, sp: dict[str, Any], y_full: np.ndarray,
    *, compute_vus: bool = False, extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    cal_s, hold_s = v_s[:h_s], v_s[h_s + S :]
    y_tl = y_full[tm]
    cm = clean_context_mask_320(y_full, tm, context_window=W)
    nom = y_tl == 0
    segs = _fast_segs(y_tl)
    pa5, pa1 = _pauc_er_11(t_s, y_tl, segs)
    vus = compute_vus_metrics(y_tl, t_s, window_size=DEFAULT_WIN_LEN) if (compute_vus and segs) else {"vus_pr": float("nan"), "vus_roc": float("nan")}

    tau_cal = float(_rate_threshold(cal_s, 0.005))
    tau_spot = float(thresholds(cal_s)[0]["SPOT"])
    out: list[dict[str, Any]] = []
    for rule, tau in (("cal0.005", tau_cal), ("SPOT", tau_spot)):
        pred = (t_s > tau).astype(np.int8)
        dly = compute_delay_summary(segs, pred)
        rec = {
            "suite": suite, "dataset": ds, "channel": ch, "stream": f"{ds}:{ch}",
            "seed": int(sd), "arm": arm, "rule": rule,
            "pauc_er_05": pa5, "pauc_er_01": pa1,
            "vus_pr": float(vus["vus_pr"]), "vus_roc": float(vus["vus_roc"]),
            "hold_fpr": float(np.mean(hold_s > tau)),
            "test_fpr": float(np.mean(pred[nom] > 0)) if np.any(nom) else float("nan"),
            "clean_context_fpr": float(np.mean(pred[cm] > 0)) if np.any(cm) else float("nan"),
            "clean_frac_of_nom": float(np.sum(cm) / max(int(np.sum(nom)), 1)),
            "event_recall": float(dly["event_recall"]),
            "miss_rate": float(dly["miss_rate"]),
            "cond_delay": float(dly["cond_delay_mean"]),
            "censored_delay": float(dly["censored_delay_mean"]),
            "det_le64": float(dly["det_le64"]),
            "max_score_all": float(max(np.max(v_s), np.max(t_s))),
        }
        if extra:
            rec.update(extra)
        out.append(rec)
    return out


def run_suite_core_controls(
    suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: int | None = None,
) -> dict[str, Any]:
    """Single-pass clean-context FPR, Ridge-4u exact VUS/delay, and anchor sweep on one suite."""
    streams = _discover_suite_streams(suite)
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"])) for r in rows if str(r["arm"]) == "Anchor_20.0" and str(r["rule"]) == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [int(sd) for sd in seeds if (s_key, int(sd)) not in done]
        if not todo:
            continue
        train, test, y_full = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        va_w, te_w = sp["va_w"], sp["te_w"]
        del train, test

        # Deterministic Centered-MultiLag (0-param) once per stream
        zpc = FairZeroParamControls(device=device, batch_size=ENC_BATCH).fit(tr64)
        ml_va = zpc.score_windows(va_w)["RidgeWhitened_MultiLagDiff_ZeroPred"]
        ml_te = zpc.score_windows(te_w)["RidgeWhitened_MultiLagDiff_ZeroPred"]
        del zpc

        for sd in todo:
            # 1) Trained 6-ep encoder -> Quotient_ZCA, Ridge_u, Ridge_4u (with VUS!), + Anchor sweep
            m6, _ = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=6, center=True)
            u_tr = encode_pre_sphere_std(m6, tr64, device, batch_size=ENC_BATCH, center=True)
            u_va = encode_pre_sphere_std(m6, va_w, device, batch_size=ENC_BATCH, center=True)
            u_te = encode_pre_sphere_std(m6, te_w, device, batch_size=ENC_BATCH, center=True)
            del m6

            z_tr, z_va, z_te = lift_dict(u_tr)["QuotSphere"], lift_dict(u_va)["QuotSphere"], lift_dict(u_te)["QuotSphere"]
            for arm, mode, reg, do_vus in (
                ("Quotient_ZCA", "resolvent", DEFAULT_U, False),
                ("Ridge_1e3", "ridge", DEFAULT_U, False),
                ("Ridge_4u", "ridge", RIDGE_4U, True),
            ):
                mem = PrecisionMemory(mode, reg).fit_latents(z_tr)
                rows.extend(_eval_stream_scores(
                    suite, ds, ch, sd, arm, mem.score_latents(z_va), mem.score_latents(z_te),
                    sp, y_full, compute_vus=do_vus,
                ))

            # Anchor sweep on identical frozen u_tr / u_va / u_te
            for a in ANCHOR_GRID:
                tag = "Anchor_sqrt31" if abs(a - math.sqrt(31.0)) < 1e-6 else f"Anchor_{a:.1f}"
                za_tr, za_va, za_te = lift_with_anchor(u_tr, a), lift_with_anchor(u_va, a), lift_with_anchor(u_te, a)
                mem_a = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(za_tr)
                rows.extend(_eval_stream_scores(
                    suite, ds, ch, sd, tag, mem_a.score_latents(za_va), mem_a.score_latents(za_te),
                    sp, y_full, compute_vus=False,
                    extra={"anchor": float(a), "lift_lip": 1.0 / float(a), "comb_lip": 1.0 / (2.0 * float(a) * math.sqrt(DEFAULT_U))},
                ))
            del u_tr, u_va, u_te, z_tr, z_va, z_te

            # 2) Zero-epoch Quotient_ZCA_Rand
            m0, _ = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=0, center=True)
            z0_tr = lift_dict(encode_pre_sphere_std(m0, tr64, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            z0_va = lift_dict(encode_pre_sphere_std(m0, va_w, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            z0_te = lift_dict(encode_pre_sphere_std(m0, te_w, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            del m0
            mem0 = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z0_tr)
            rows.extend(_eval_stream_scores(
                suite, ds, ch, sd, "Quotient_ZCA_Rand", mem0.score_latents(z0_va), mem0.score_latents(z0_te),
                sp, y_full, compute_vus=False,
            ))
            del z0_tr, z0_va, z0_te

            # 3) Record Centered_MultiLag for this seed (for exact paired stream averaging)
            rows.extend(_eval_stream_scores(suite, ds, ch, sd, "Centered_MultiLag", ml_va, ml_te, sp, y_full, compute_vus=False))
            done.add((s_key, int(sd)))

        del sp, tr64, va_w, te_w, y_full, ml_va, ml_te
        gc.collect()
        if idx % 10 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[R3-CORE {suite} {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, out_csv)
    mcols = ["pauc_er_05", "pauc_er_01", "vus_pr", "vus_roc", "hold_fpr", "test_fpr", "clean_context_fpr", "clean_frac_of_nom", "event_recall", "miss_rate", "cond_delay", "censored_delay", "det_le64", "max_score_all"]
    out_sum: dict[str, Any] = {}
    for rule in ("cal0.005", "SPOT"):
        sub = df[df["rule"] == rule]
        # Average seeds within each stream first, then across streams (consistent with manuscript protocol)
        per_str = sub.groupby(["arm", "dataset", "stream"], as_index=False)[mcols].mean()
        overall = per_str.groupby("arm", as_index=False)[mcols].mean().to_dict("records")
        macro = per_str.groupby(["arm", "dataset"], as_index=False)[["pauc_er_05", "test_fpr", "clean_context_fpr"]].mean().groupby("arm", as_index=False)[["pauc_er_05", "test_fpr", "clean_context_fpr"]].mean().to_dict("records")
        out_sum[rule] = {"stream_mean": overall, "dataset_macro": macro}
    return out_sum


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("all", "s3f", "core"), default="all")
    ap.add_argument("--suites", nargs="+", default=["dev19", "archive118", "holdout131"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-json", type=Path, default=REPORTS / "quotient_r3_core_summary.json")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    ms = int(args.max_streams) if int(args.max_streams) > 0 else None
    summary: dict[str, Any] = {}
    if args.part in ("all", "s3f"):
        summary["s3_s3f"] = run_probe_s3_s3f_cutoff_normalized(seeds, device)
    if args.part in ("all", "core"):
        summary["suites"] = {}
        for suite in args.suites:
            out_csv = REPORTS / f"quotient_r3_core_{suite}.csv"
            summary["suites"][suite] = run_suite_core_controls(suite, out_csv, seeds, device, resume=not args.no_resume, max_streams=ms)
    atomic_write_json(_sanitize_json(summary), args.out_json)
    print(f"\n[R3-CORE] Saved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
