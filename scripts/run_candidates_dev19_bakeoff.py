#!/usr/bin/env python3
"""Serialized GPU Dev-19 Bakeoff for Candidate Architectures vs. FluidFlow & SOTA Baselines.

Evaluates PMI_DiffAD, MaskedXC, LIF_SSM, CATCH, and TimesNet across the 19 non-GHL
development streams x 3 seeds {42, 123, 456} under the canonical 5-block chronological
protocol (`_split_nominal_5block_post`), trailing mapping, and `eval_curve_and_rules`.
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
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models...` BEFORE `scripts.tnnls_revision.common_eval` / `src.scoring`
# so the circular import in `btsp_cam_memory` cannot trigger.
from src.models.baselines import CATCH, TimesNet

from src.models.candidates import CANDIDATE_ARM_NAMES, CANDIDATE_BUILDERS

from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.tnnls_revision.common_eval import (
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

ALL_MODELS = ("PMI_DiffAD", "MaskedXC", "LIF_SSM", "CATCH", "TimesNet")
FLUID_REF_MODELS = (
    "FluidFlow_RelTrans",
    "FluidFlow_RePanel",
    "FluidFlow_ZCA_Softmax",
    "FluidFlow_LocalRe",
)
SUMMARY_RULES = ("cal0.005", "posthoc_f01", "posthoc_f05")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _train_eval_catch(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train CATCH (ICLR 2025) for up to 12 epochs with batch_size <= 256 and score windows."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = CATCH(
        c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05
    ).to(device)
    n_params = _count_params(model)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-5)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for _ in range(1, 13):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(b)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        v_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 64):
                v_losses.append(float(model.compute_loss(val_gpu[i : i + 64]).item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 4:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 256):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 256])).float().to(device)
                chunks.append(model.compute_anomaly_scores(b, context_len=C).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    va_s, te_s = _score(va_w), _score(te_w)
    del model, tr_gpu, val_gpu, opt, sched, best_state
    _cleanup_gpu()
    return va_s, te_s, n_params


def _train_eval_timesnet(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train TimesNet (ICLR 2023) for up to 12 epochs with batch_size <= 256 and score windows."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device)
    n_params = _count_params(model)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-5)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for ep in range(1, 13):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            loss = F.mse_loss(model(b), b)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 128):
                vb = val_gpu[i : i + 128]
                vl = F.mse_loss(model(vb), vb)
                tot += float(vl.item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if ep == 1 or v_loss < best_loss - 1e-4:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if ep >= 4 and no_imp >= 4:
            break

    model.load_state_dict(best_state)
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 256):
                xb = torch.from_numpy(np.ascontiguousarray(w[i : i + 256])).float().to(device)
                chunks.append(model.compute_anomaly_scores(xb)[:, C:].mean(dim=-1).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    va_s, te_s = _score(va_w), _score(te_w)
    del model, tr_gpu, val_gpu, opt, sched, best_state
    _cleanup_gpu()
    return va_s, te_s, n_params


def _expected_arms(model_name: str) -> tuple[str, ...]:
    return CANDIDATE_ARM_NAMES.get(model_name, (model_name,))


def _train_eval_candidate(
    model_name: str,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Dispatch candidate model training and scoring cleanly."""
    if model_name not in CANDIDATE_BUILDERS:
        raise RuntimeError(f"Candidate '{model_name}' is not registered in src.models.candidates.")
    arms, n_params = CANDIDATE_BUILDERS[model_name](sp, k_ch, seed, device)
    _cleanup_gpu()
    return arms, n_params


def _run_model_seed(
    model_name: str,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int, float]:
    t0 = time.perf_counter()
    if model_name == "CATCH":
        va_s, te_s, n_params = _train_eval_catch(
            sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, seed, device
        )
        arms = {"CATCH": (va_s, te_s)}
    elif model_name == "TimesNet":
        va_s, te_s, n_params = _train_eval_timesnet(
            sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, seed, device
        )
        arms = {"TimesNet": (va_s, te_s)}
    else:
        arms, n_params = _train_eval_candidate(model_name, sp, k_ch, seed, device)
    return arms, int(n_params), float(time.perf_counter() - t0)


def summarize_bakeoff(out_csv: Path, fluid_csv: Path, summary_json: Path) -> None:
    """Merge bakeoff CSV with FluidFlow dev19 results, print clean tables, and write JSON summary."""
    if not out_csv.exists():
        raise FileNotFoundError(f"Bakeoff CSV not found: {out_csv}")
    cand_df = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    frames = [cand_df]
    if fluid_csv.exists():
        fl_df = pd.read_csv(fluid_csv, dtype={"dataset": str, "channel": str})
        fl_df = fl_df[fl_df["model"].isin(FLUID_REF_MODELS)].copy()
        frames.append(fl_df)
    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)

    spot_pr = (
        df[df["rule"] == "SPOT"]
        .groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"]
        .mean()
    )
    med_time = (
        df.groupby("model")["seed_time_s"].median().to_dict()
        if "seed_time_s" in df.columns
        else {}
    )

    metric_cols = [
        "f1", "precision", "recall", "pr_auc", "event_recall", "er_perm", "er_excess_perm",
        "exact_pauc_05", "exact_pauc_01", "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test", "n_params",
    ]
    rename_map = {
        "f1": "Pt-F1", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC",
        "event_recall": "ER", "er_excess_perm": "Exc. ER", "exact_pauc_05": "pA@5", "exact_pauc_01": "pA@1",
        "hold_fpr": "hFPR", "test_fpr": "tFPR", "fa_ep_1k_test": "FA ep/1k", "fa_burst_test": "FA burst len",
    }

    summary_payload: dict[str, Any] = {"rules": {}, "source_csv": str(out_csv)}
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)

    for rule in SUMMARY_RULES:
        sub = df[df["rule"] == rule].copy()
        if sub.empty:
            continue
        sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(
            spot_pr, on=["dataset", "stream", "seed", "model"], how="left"
        )
        s_avg = sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)
        present_cols = [c for c in metric_cols if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[present_cols].mean()
        n_map = s_avg.groupby("model")["stream"].nunique().to_dict()
        tbl["n_streams"] = tbl["model"].map(n_map)
        tbl["med_gpu_s"] = tbl["model"].map(
            lambda m: float(med_time[m]) if m in med_time and pd.notna(med_time[m]) else float("nan")
        )
        disp = tbl.rename(columns=rename_map)
        sort_col = "pA@5" if "pA@5" in disp.columns else "Pt-F1"
        disp = disp.sort_values(sort_col, ascending=False)
        print(f"\n=== DEV-19 BAKEOFF ({rule}) ===")
        print(disp.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
        summary_payload["rules"][rule] = disp.to_dict("records")

    atomic_write_json(summary_payload, summary_json)
    print(f"\nSaved summary JSON -> {summary_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", choices=(*ALL_MODELS, "all"), default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--max-streams", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "candidates_dev19_bakeoff.csv")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    out_csv = args.out if args.out.is_absolute() else (ROOT / args.out)
    fluid_csv = ROOT / "reports" / "fluid_sota_dev19.csv"
    summary_json = ROOT / "reports" / "candidates_dev19_summary.json"

    if args.models is None and args.summarize:
        summarize_bakeoff(out_csv, fluid_csv, summary_json)
        return

    raw_models = list(ALL_MODELS) if args.models is None or "all" in args.models else list(dict.fromkeys(args.models))
    models = [m for m in ALL_MODELS if m in raw_models]

    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if out_csv.exists()
        else []
    )
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
        for r in rows
        if r.get("rule") == "cal0.005"
    }

    streams = load_streams_19()
    if args.max_streams is not None:
        streams = streams[: args.max_streams]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        need = [
            (sd, m)
            for sd in args.seeds
            for m in models
            if any((str(ds), str(ch), int(sd), arm) not in done for arm in _expected_arms(m))
        ]
        if not need:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        len_va, len_test = sp["len_va"], sp["len_test"]
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        n_cal_w = len(sp["va_w"]) // 2

        y_tl_cache: np.ndarray | None = None
        segs_cache: list[tuple[int, int]] | None = None
        has_both = False

        for sd in args.seeds:
            for mod_name in models:
                exp_arms = _expected_arms(mod_name)
                if all((str(ds), str(ch), int(sd), arm) in done for arm in exp_arms):
                    continue
                arms, n_params, seed_time_s = _run_model_seed(mod_name, sp, k_ch, int(sd), device)
                for arm_name, (va_s, te_s) in arms.items():
                    if (str(ds), str(ch), int(sd), arm_name) in done:
                        continue
                    v_s, t_s, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                    h_s = len(v_s) // 2
                    if y_tl_cache is None:
                        y_tl_cache = y[tm]
                        segs_cache = _fast_segs(y_tl_cache)
                        has_both = bool(np.any(y_tl_cache == 0) and np.any(y_tl_cache == 1))

                    assert y_tl_cache is not None and segs_cache is not None
                    if has_both and segs_cache:
                        ep = exact_pauc_er(t_s, y_tl_cache, segs_cache, max_fprs=(0.05, 0.01))
                        ep05, ep01 = float(ep["exact_pauc_05"]), float(ep["exact_pauc_01"])
                    else:
                        ep05, ep01 = float("nan"), float("nan")

                    meta: dict[str, Any] = {
                        "dataset": str(ds),
                        "channel": str(ch),
                        "k_channels": k_ch,
                        "t_nom": t_nom,
                        "seed": int(sd),
                        "n_cal": float(n_cal_w),
                        "n_params": n_params,
                        "seed_time_s": seed_time_s,
                        "exact_pauc_05": ep05,
                        "exact_pauc_01": ep01,
                    }
                    eval_curve_and_rules(
                        meta,
                        arm_name,
                        v_s[:h_s],
                        v_s[h_s + S :],
                        t_s,
                        y_tl_cache,
                        segs_cache,
                        int(sd),
                        rows,
                        include_spot=True,
                    )
                    done.add((str(ds), str(ch), int(sd), arm_name))

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(
            f"[CAND-DEV19 {idx:2d}/{len(streams)}] {ds}:{ch} ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )

    if args.summarize:
        summarize_bakeoff(out_csv, fluid_csv, summary_json)


if __name__ == "__main__":
    main()
