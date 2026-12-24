#!/usr/bin/env python3
"""Fourth-Pass TNNLS Audit Extraction: VICReg Covariance Trace, RMS Scale, Floor Rate, and HAI VUS-PR.

Extracts exact unstandardized pre-sphere covariance trace tr(C_raw), fitted RMS scale rho_u,
0.01-floor activation rate (raw_rms < 0.01), and HAI 22.04 exact VUS-PR/VUS-ROC (W=64) across
all 5 VICReg objectives x epochs {0, 1, 3, 6} x 3 seeds, stepping epochs 0->1->3->6 in a single
constant-LR AdamW loop bit-for-bit identical to QuotientMultiscaleEncoder.fit_stage1.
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
from src.models.invariant_attractor.quotient_score import galilean_window_center, vicreg_var_cov_loss

from scripts._quotient_rev3_helpers import DEFAULT_U, REPORTS, encode_pre_sphere_std, lift_dict
from scripts._quotient_rev_models import PrecisionMemory
from scripts._quotient_vus_calib import compute_vus_metrics
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_galilean_ljepa_frozen_eval import SEEDS
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import load_stream
from scripts.run_quotient_hai2204_eval import FROZEN_CFG_PATH, SCORE_BATCH, build_hai_quotient_split
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json

TRAINED_SPECS: tuple[tuple[str, float, float], ...] = (
    ("VarOnly", 1.0, 0.0),
    ("CovOnly_0p04", 0.0, 0.04),
    ("CovOnly_1p0", 0.0, 1.0),
    ("VarPlusCov_Def", 1.0, 0.04),
)
CHECKPOINT_EPOCHS: tuple[int, ...] = (1, 3, 6)
FLOOR_EPS: float = 1e-4  # smooth additive floor in fit_lift_scale => min rho_u = sqrt(1e-4) = 0.01


@torch.inference_mode()
def measure_raw_cov_and_rms(model: QuotientScoreAttractor, xt_all: torch.Tensor) -> dict[str, float]:
    """Compute exact unstandardized tr(C_raw), raw_rms, fitted rho_u, and floor diagnostics."""
    model.eval()
    chunks = [model.encoder.encode_raw(xt_all[i : i + 512]) for i in range(0, len(xt_all), 512)]
    u_raw = torch.cat(chunks, dim=0)
    u64 = u_raw.detach().to(device="cpu", dtype=torch.float64)
    uc = u64 - u64.mean(dim=0, keepdim=True)
    n_obs, dim = int(uc.shape[0]), int(uc.shape[1])
    cov_raw = (uc.T @ uc) / float(max(n_obs - 1, 1))
    ev = torch.clamp(torch.linalg.eigvalsh(0.5 * (cov_raw + cov_raw.T)), min=0.0)
    cov_trace = float(ev.sum().item())
    probs = ev / max(cov_trace, 1e-18)
    nz = probs > 1e-15
    eff_rank = float(torch.exp(-(probs[nz] * torch.log(probs[nz])).sum()).item()) if bool(nz.any()) else 0.0
    raw_var_mean = float(torch.mean(uc * uc).item())
    raw_rms = float(np.sqrt(max(raw_var_mean, 0.0)))
    rms_scale = float(np.sqrt(raw_var_mean + FLOOR_EPS))
    model.encoder.fit_lift_scale(u_raw)
    return {
        "raw_cov_trace": cov_trace,
        "raw_rms": raw_rms,
        "rms_scale": rms_scale,
        "rms_floor_dom": float(raw_rms < 0.01),
        "rms_near_floor": float(rms_scale <= 0.015),
        "pre_eff_rank_check": eff_rank,
        "min_eig_raw": float(ev.min().item()),
        "max_eig_raw": float(ev.max().item()),
        "dim": float(dim),
    }


def step_objective_checkpoints(
    tr64: np.ndarray, k_ch: int, seed: int, device: torch.device,
    *, var_weight: float, cov_weight: float, checkpoints: tuple[int, ...] = CHECKPOINT_EPOCHS,
    batch_size: int = 128, xt_precentered: torch.Tensor | None = None,
) -> list[tuple[int, QuotientScoreAttractor, dict[str, float]]]:
    """Run one constant-LR AdamW trajectory matching fit_stage1 bit-for-bit at each checkpoint."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = QuotientScoreAttractor(input_dim=int(k_ch), win_len=DEFAULT_WIN_LEN, center=True).to(device)
    if xt_precentered is None:
        tr_t = torch.from_numpy(np.ascontiguousarray(tr64[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)).to(device)
        xt_all, _ = galilean_window_center(tr_t, win_len=DEFAULT_WIN_LEN, center=True)
    else:
        xt_all = xt_precentered
    bs = min(int(batch_size), max(8, len(xt_all)))
    np_rng = np.random.default_rng(int(seed))
    max_ep = max(checkpoints) if checkpoints else 0
    out: list[tuple[int, QuotientScoreAttractor, dict[str, float]]] = []

    if 0 in checkpoints:
        diag0 = measure_raw_cov_and_rms(model, xt_all)
        out.append((0, model, diag0))

    if max_ep > 0 and len(xt_all) >= 4 and (var_weight > 0.0 or cov_weight > 0.0):
        enc_opt = torch.optim.AdamW(model.encoder.parameters(), lr=1e-3, weight_decay=1e-2)
        for ep in range(1, max_ep + 1):
            model.encoder.train()
            perm = torch.from_numpy(np_rng.permutation(len(xt_all))).to(device)
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
                if len(idx) < 2:
                    continue
                loss = vicreg_var_cov_loss(model.encoder.encode_raw(xt_all[idx]), var_weight=float(var_weight), cov_weight=float(cov_weight))
                if torch.isfinite(loss):
                    enc_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
                    enc_opt.step()
            if ep in checkpoints:
                diag = measure_raw_cov_and_rms(model, xt_all)
                out.append((ep, model, diag))
    return out


def extract_suite_trace(suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device, *, resume: bool = True) -> list[dict[str, Any]]:
    streams = _discover_suite_streams(suite)
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["objective"]), int(r["epoch"])) for r in rows}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if all((s_key, int(sd), "VarPlusCov_Def", 6) in done for sd in seeds):
            continue
        train, _, _ = load_stream(ds, ch)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        del train
        tr_t = torch.from_numpy(np.ascontiguousarray(tr64[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)).to(device)
        xt_all, _ = galilean_window_center(tr_t, win_len=DEFAULT_WIN_LEN, center=True)
        del tr_t

        for sd in seeds:
            if (s_key, int(sd), "NoTraining", 0) not in done:
                res0 = step_objective_checkpoints(tr64, k_ch, int(sd), device, var_weight=0.0, cov_weight=0.0, checkpoints=(0,), xt_precentered=xt_all)
                _, m0, d0 = res0[0]
                rows.append({"suite": suite, "dataset": ds, "stream": s_key, "seed": int(sd), "objective": "NoTraining", "epoch": 0, **d0})
                done.add((s_key, int(sd), "NoTraining", 0))
                del m0

            for obj, vw, cw in TRAINED_SPECS:
                if all((s_key, int(sd), obj, ep) in done for ep in CHECKPOINT_EPOCHS):
                    continue
                ckpts = step_objective_checkpoints(tr64, k_ch, int(sd), device, var_weight=vw, cov_weight=cw, checkpoints=CHECKPOINT_EPOCHS, xt_precentered=xt_all)
                for ep, _, d in ckpts:
                    if (s_key, int(sd), obj, int(ep)) not in done:
                        rows.append({"suite": suite, "dataset": ds, "stream": s_key, "seed": int(sd), "objective": obj, "epoch": int(ep), **d})
                        done.add((s_key, int(sd), obj, int(ep)))
                del ckpts
        del tr64, xt_all
        if idx % 10 == 0 or idx == len(streams):
            gc.collect()
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[R4-TRACE {suite} {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    atomic_write_csv(df, out_csv)
    return _aggregate_trace_with_r3(suite, df)


def extract_hai_trace_and_vus(out_csv: Path, seeds: tuple[int, ...], device: torch.device) -> list[dict[str, Any]]:
    cfg = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_quotient_split(DEFAULT_DATA_DIR, cfg)
    k_ch, tr64, tests = int(split["k_channels"]), split["tr64"], split["tests"]
    y_all = np.concatenate([t["y"] for t in tests], axis=0)
    rows: list[dict[str, Any]] = []

    def _score_vus(model: QuotientScoreAttractor) -> dict[str, float]:
        u_tr = encode_pre_sphere_std(model, tr64, device, batch_size=SCORE_BATCH, center=True)
        z_tr = lift_dict(u_tr)["QuotSphere"]
        mem = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z_tr)
        te_all = np.concatenate([
            mem.score_latents(lift_dict(encode_pre_sphere_std(model, t["windows"], device, batch_size=SCORE_BATCH, center=True))["QuotSphere"])
            for t in tests
        ], axis=0)
        vus = compute_vus_metrics(y_all, te_all, window_size=DEFAULT_WIN_LEN)
        return {"vus_pr": float(vus["vus_pr"]), "vus_roc": float(vus["vus_roc"])}

    tr_t = torch.from_numpy(np.ascontiguousarray(tr64[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)).to(device)
    xt_all, _ = galilean_window_center(tr_t, win_len=DEFAULT_WIN_LEN, center=True)
    del tr_t

    for sd in seeds:
        res0 = step_objective_checkpoints(tr64, k_ch, int(sd), device, var_weight=0.0, cov_weight=0.0, checkpoints=(0,), xt_precentered=xt_all)
        _, m0, d0 = res0[0]
        rows.append({"suite": "hai2204", "seed": int(sd), "objective": "NoTraining", "epoch": 0, **d0, **_score_vus(m0)})
        del m0

        for obj, vw, cw in TRAINED_SPECS:
            torch.manual_seed(int(sd))
            np.random.seed(int(sd))
            model = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN, center=True).to(device)
            bs = min(128, max(8, len(xt_all)))
            np_rng = np.random.default_rng(int(sd))
            enc_opt = torch.optim.AdamW(model.encoder.parameters(), lr=1e-3, weight_decay=1e-2)
            for ep in range(1, max(CHECKPOINT_EPOCHS) + 1):
                model.encoder.train()
                perm = torch.from_numpy(np_rng.permutation(len(xt_all))).to(device)
                for i in range(0, len(perm), bs):
                    idx = perm[i : i + bs]
                    if len(idx) < 2:
                        continue
                    loss = vicreg_var_cov_loss(model.encoder.encode_raw(xt_all[idx]), var_weight=float(vw), cov_weight=float(cw))
                    if torch.isfinite(loss):
                        enc_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
                        enc_opt.step()
                if ep in CHECKPOINT_EPOCHS:
                    d = measure_raw_cov_and_rms(model, xt_all)
                    rows.append({"suite": "hai2204", "seed": int(sd), "objective": obj, "epoch": int(ep), **d, **_score_vus(model)})
            del model
            gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R4-TRACE hai2204] seed={sd} complete", flush=True)

    df = pd.DataFrame(rows)
    return _aggregate_trace_with_r3("hai2204", df)


def _aggregate_trace_with_r3(suite: str, tr_df: pd.DataFrame) -> list[dict[str, Any]]:
    r3_df = pd.read_csv(REPORTS / f"quotient_r3_vicreg_{suite}.csv")
    keys = ["objective", "epoch", "seed"] if suite == "hai2204" else ["stream", "objective", "epoch", "seed"]
    merged = pd.merge(r3_df, tr_df, on=keys, how="inner")
    assert len(merged) == len(r3_df), f"Row mismatch on {suite}: {len(merged)} vs {len(r3_df)}"
    max_rank_diff = float(np.max(np.abs(merged["pre_eff_rank"] - merged["pre_eff_rank_check"])))
    if max_rank_diff > 1e-4:
        raise RuntimeError(f"Checkpoint equivalence mismatch on {suite}: max_rank_diff={max_rank_diff:.3e}")

    mcols = ["pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "clean_context_fpr",
             "pre_eff_rank", "post_eff_rank", "pre_top1_var", "post_n_damped",
             "raw_cov_trace", "raw_rms", "rms_scale", "rms_floor_dom", "rms_near_floor"]
    if "vus_pr" in merged.columns:
        mcols.extend(["vus_pr", "vus_roc"])

    by_seed = merged.groupby(["objective", "epoch", "seed"], as_index=False)[mcols].mean()
    out: list[dict[str, Any]] = []
    for (obj, ep), grp in by_seed.groupby(["objective", "epoch"]):
        sub_all = merged[(merged["objective"] == obj) & (merged["epoch"] == ep)]
        rec: dict[str, Any] = {
            "objective": str(obj), "epoch": int(ep), "max_rank_diff": max_rank_diff,
            "rms_scale_min": float(sub_all["rms_scale"].min()),
            "raw_rms_min": float(sub_all["raw_rms"].min()),
            "raw_cov_trace_min": float(sub_all["raw_cov_trace"].min()),
            "raw_cov_trace_median": float(sub_all["raw_cov_trace"].median()),
            "rms_scale_median": float(sub_all["rms_scale"].median()),
            "n_runs": int(len(sub_all)),
        }
        for c in mcols:
            rec[c] = float(grp[c].mean())
            if c in ("pauc_er_05", "test_fpr", "vus_pr", "raw_cov_trace", "rms_scale"):
                rec[f"{c}_seed_sd"] = float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suites", nargs="+", default=["dev19", "archive118", "hai2204"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-json", type=Path, default=REPORTS / "quotient_r4_vicreg_trace_summary.json")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    summary: dict[str, Any] = {}
    for suite in args.suites:
        out_csv = REPORTS / f"quotient_r4_vicreg_trace_{suite}.csv"
        if suite == "hai2204":
            summary[suite] = extract_hai_trace_and_vus(out_csv, seeds, device)
        else:
            summary[suite] = extract_suite_trace(suite, out_csv, seeds, device)
    atomic_write_json(_sanitize_json(summary), args.out_json)
    print(f"\n[R4-TRACE] Saved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
