#!/usr/bin/env python3
"""Causal VICReg Learning-Objective Ablation (Section 5 of Third-Pass TNNLS Audit).

Isolates the variance hinge vs. off-diagonal covariance penalty across epochs {0, 1, 3, 6} on
Dev-19, Archive-118, and HAI 22.04 (3 seeds):
  - NoTraining       (0 ep)
  - VarOnly          (var_weight=1.0, cov_weight=0.0)
  - CovOnly_0p04     (var_weight=0.0, cov_weight=0.04)
  - CovOnly_1p0      (var_weight=0.0, cov_weight=1.0)
  - VarPlusCov_Def   (var_weight=1.0, cov_weight=0.04)

Tracks pre-sphere (R^31) and post-sphere (S^31) Shannon effective rank, top-1 variance share,
damped axes (< u), pA@5, tFPR, and 320-step clean-context FPR.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.invariant_attractor import DEFAULT_WIN_LEN, QuotientScoreAttractor

from scripts._quotient_rev3_helpers import DEFAULT_U, REPORTS, encode_pre_sphere_std, lift_dict
from scripts._quotient_rev_models import ENC_BATCH, PrecisionMemory
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_galilean_ljepa_frozen_eval import SEEDS
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_quotient_epoch_sweep import latent_spectral_metrics
from scripts.run_quotient_hai2204_eval import FROZEN_CFG_PATH, SCORE_BATCH, _pauc_er_grid_11, build_hai_quotient_split
from scripts.run_quotient_r3_core_controls import _pauc_er_11, clean_context_mask_320
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

OBJECTIVE_SPECS: tuple[tuple[str, float, float, tuple[int, ...]], ...] = (
    ("NoTraining", 0.0, 0.0, (0,)),
    ("VarOnly", 1.0, 0.0, (1, 3, 6)),
    ("CovOnly_0p04", 0.0, 0.04, (1, 3, 6)),
    ("CovOnly_1p0", 0.0, 1.0, (1, 3, 6)),
    ("VarPlusCov_Def", 1.0, 0.04, (1, 3, 6)),
)


def _fit_encoder_objective(
    tr64: np.ndarray, k_ch: int, seed: int, device: torch.device,
    *, epochs: int, var_weight: float, cov_weight: float,
) -> QuotientScoreAttractor:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = QuotientScoreAttractor(input_dim=int(k_ch), win_len=DEFAULT_WIN_LEN, center=True).to(device)
    model.fit_nominal(
        tr64, val_windows=None, seed=int(seed), vicreg_epochs=int(epochs), dsm_epochs=0,
        var_weight=float(var_weight), cov_weight=float(cov_weight),
    )
    return model


def _spectral_diag(u_s: torch.Tensor, z_tr: torch.Tensor) -> dict[str, float]:
    u64 = u_s.to(torch.float64)
    uc = u64 - u64.mean(0)
    cov_u = (uc.T @ uc) / float(max(len(uc) - 1, 1))
    ev_u = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov_u + cov_u.T)), min=0.0).numpy()
    u_match = max(0.0815 * (float(ev_u.sum()) / float(len(ev_u))), 1e-12)
    sp_pre = latent_spectral_metrics(u_s, reg=u_match)
    sp_post = latent_spectral_metrics(z_tr, reg=DEFAULT_U)
    pre_top1 = float(ev_u.max() / max(float(ev_u.sum()), 1e-18))
    post_sr = float(sp_post["stable_rank"])
    post_top1 = float(1.0 / post_sr) if post_sr > 1e-12 else 0.0
    return {
        "pre_eff_rank": float(sp_pre["eff_rank_shannon"]),
        "pre_top1_var": pre_top1,
        "post_eff_rank": float(sp_post["eff_rank_shannon"]),
        "post_top1_var": post_top1,
        "post_n_damped": float(sp_post["n_damped_axes"]),
    }


def run_vicreg_ablation_suite(
    suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: int | None = None,
) -> list[dict[str, Any]]:
    streams = _discover_suite_streams(suite)
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["objective"]), int(r["epoch"])) for r in rows}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [
            (int(sd), obj, vw, cw, ep)
            for sd in seeds for obj, vw, cw, eps in OBJECTIVE_SPECS for ep in eps
            if (s_key, int(sd), obj, int(ep)) not in done
        ]
        if not todo:
            continue
        train, test, y_full = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        va_w, te_w = sp["va_w"], sp["te_w"]
        del train, test

        for sd, obj, vw, cw, ep in todo:
            m = _fit_encoder_objective(tr64, k_ch, sd, device, epochs=ep, var_weight=vw, cov_weight=cw)
            u_tr = encode_pre_sphere_std(m, tr64, device, batch_size=ENC_BATCH, center=True)
            u_va = encode_pre_sphere_std(m, va_w, device, batch_size=ENC_BATCH, center=True)
            u_te = encode_pre_sphere_std(m, te_w, device, batch_size=ENC_BATCH, center=True)
            del m
            z_tr, z_va, z_te = lift_dict(u_tr)["QuotSphere"], lift_dict(u_va)["QuotSphere"], lift_dict(u_te)["QuotSphere"]
            diag = _spectral_diag(u_tr, z_tr)
            mem = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z_tr)
            v_s, t_s, tm = _series((mem.score_latents(z_va), mem.score_latents(z_te)), sp["len_va"], sp["len_test"], "trailing")
            h_s = len(v_s) // 2
            cal_s, hold_s = v_s[:h_s], v_s[h_s + S :]
            y_tl = y_full[tm]
            cm = clean_context_mask_320(y_full, tm, context_window=W)
            nom = y_tl == 0
            segs = _fast_segs(y_tl)
            pa5, pa1 = _pauc_er_11(t_s, y_tl, segs)
            tau = float(_rate_threshold(cal_s, 0.005))
            pred = t_s > tau
            rows.append({
                "suite": suite, "dataset": ds, "channel": ch, "stream": s_key,
                "seed": sd, "objective": obj, "epoch": ep,
                "pauc_er_05": pa5, "pauc_er_01": pa1,
                "hold_fpr": float(np.mean(hold_s > tau)),
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "clean_context_fpr": float(np.mean(pred[cm])) if np.any(cm) else float("nan"),
                **diag,
            })
            done.add((s_key, sd, obj, ep))
        del sp, tr64, va_w, te_w, y_full
        gc.collect()
        if idx % 10 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[VICREG {suite} {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, out_csv)
    mcols = ["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "clean_context_fpr", "pre_eff_rank", "pre_top1_var", "post_eff_rank", "post_top1_var", "post_n_damped"]
    per_str = df.groupby(["objective", "epoch", "stream"], as_index=False)[mcols].mean()
    return per_str.groupby(["objective", "epoch"], as_index=False)[mcols].mean().to_dict("records")


def run_vicreg_ablation_hai(out_csv: Path, seeds: tuple[int, ...], device: torch.device) -> list[dict[str, Any]]:
    cfg = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_quotient_split(DEFAULT_DATA_DIR, cfg)
    k_ch = int(split["k_channels"])
    tr64, cal64, hold64, tests = split["tr64"], split["cal64"], split["hold64"], split["tests"]
    y_all = np.concatenate([t["y"] for t in tests], axis=0)
    cm_all = np.concatenate([t["clean_mask"] for t in tests], axis=0)
    nom_all = y_all == 0
    segs_all = _fast_segs(y_all)

    rows: list[dict[str, Any]] = []
    for sd in seeds:
        for obj, vw, cw, eps in OBJECTIVE_SPECS:
            for ep in eps:
                m = _fit_encoder_objective(tr64, k_ch, sd, device, epochs=ep, var_weight=vw, cov_weight=cw)
                u_tr = encode_pre_sphere_std(m, tr64, device, batch_size=SCORE_BATCH, center=True)
                z_tr = lift_dict(u_tr)["QuotSphere"]
                diag = _spectral_diag(u_tr, z_tr)
                mem = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z_tr)
                cal_s = mem.score_latents(lift_dict(encode_pre_sphere_std(m, cal64, device, batch_size=SCORE_BATCH, center=True))["QuotSphere"])
                hold_s = mem.score_latents(lift_dict(encode_pre_sphere_std(m, hold64, device, batch_size=SCORE_BATCH, center=True))["QuotSphere"])
                te_all = np.concatenate([
                    mem.score_latents(lift_dict(encode_pre_sphere_std(m, t["windows"], device, batch_size=SCORE_BATCH, center=True))["QuotSphere"])
                    for t in tests
                ], axis=0)
                del m
                pa5, pa1 = _pauc_er_grid_11(te_all, y_all, segs_all)
                tau = float(_rate_threshold(cal_s, 0.005))
                pred = te_all > tau
                rows.append({
                    "suite": "hai2204", "seed": int(sd), "objective": obj, "epoch": int(ep),
                    "pauc_er_05": pa5, "pauc_er_01": pa1,
                    "hold_fpr": float(np.mean(hold_s > tau)),
                    "test_fpr": float(np.mean(pred[nom_all])),
                    "clean_context_fpr": float(np.mean(pred[cm_all])),
                    **diag,
                })
                gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[VICREG hai2204] seed={sd} complete", flush=True)

    df = pd.DataFrame(rows)
    mcols = ["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "clean_context_fpr", "pre_eff_rank", "pre_top1_var", "post_eff_rank", "post_top1_var", "post_n_damped"]
    return df.groupby(["objective", "epoch"], as_index=False)[mcols].mean().to_dict("records")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suites", nargs="+", default=["dev19", "archive118", "hai2204"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-json", type=Path, default=REPORTS / "quotient_r3_vicreg_ablation_summary.json")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    ms = int(args.max_streams) if int(args.max_streams) > 0 else None
    summary: dict[str, Any] = {}
    for suite in args.suites:
        out_csv = REPORTS / f"quotient_r3_vicreg_{suite}.csv"
        if suite == "hai2204":
            summary[suite] = run_vicreg_ablation_hai(out_csv, seeds, device)
        else:
            summary[suite] = run_vicreg_ablation_suite(suite, out_csv, seeds, device, resume=not args.no_resume, max_streams=ms)
    atomic_write_json(_sanitize_json(summary), args.out_json)
    print(f"\n[VICREG] Saved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
