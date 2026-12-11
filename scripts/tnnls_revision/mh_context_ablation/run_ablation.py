#!/usr/bin/env python3
"""Timeboxed GPU Runner for the Multi-Horizon Context Encoder Ablation (Dev-19 & Archive-118)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series
from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    _build_schedule,
    _fast_val_checkpoint_train,
    _single_pass_val_metric,
    load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.mh_context_ablation.models import (
    ALL_ARMS,
    build_mh_ctx_arm,
    inspect_context_telemetry,
)
from scripts.tnnls_revision.r6_audit.common_r6 import (
    block_perm_hold_fpr,
    eval_curve_and_rules,
    saliency_rms_np,
)
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_dials,
    _fast_segs,
    _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.config import CSMConfig
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel


def _short_sustained_breakdown(
    pt: np.ndarray, segs: list[tuple[int, int]]
) -> dict[str, float]:
    """Compute short (<64), sustained (>=64), and late-sustained (>=80, after step +64) recall."""
    short_segs = [(a, b) for a, b in segs if (b - a) < S]
    sust_segs = [(a, b) for a, b in segs if (b - a) >= S]
    late_segs = [(a + S, b) for a, b in segs if (b - a) >= (S + 16)]

    er_short = (
        float(np.mean([float(np.any(pt[a:b])) for a, b in short_segs])) if short_segs else float("nan")
    )
    er_sust = (
        float(np.mean([float(np.any(pt[a:b])) for a, b in sust_segs])) if sust_segs else float("nan")
    )
    if late_segs:
        late_cat = np.concatenate([pt[a:b] for a, b in late_segs])
        late_step_rec_sust = float(np.mean(late_cat)) if len(late_cat) else float("nan")
    else:
        late_step_rec_sust = float("nan")
    return {
        "er_short": er_short,
        "er_sust": er_sust,
        "late_step_rec_sust": late_step_rec_sust,
        "n_short": float(len(short_segs)),
        "n_sust": float(len(sust_segs)),
    }


def _measure_infer_ms_1k(
    model: torch.nn.Module, te_w: np.ndarray, batch_size: int = 1024
) -> float:
    """Measure batched residual-extraction latency (ms per 1,000 windows) on `te_w`."""
    if len(te_w) == 0:
        return float("nan")
    sample = te_w[: min(len(te_w), 2048)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.extract_raw_and_whitened_residuals(sample, context_len=C, batch_size=batch_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-9)
    return float((dt * 1000.0) * (1000.0 / float(len(sample))))


def _run_stream_seed(
    ds: str,
    ch: str,
    seed: int,
    sp: dict[str, Any],
    y: np.ndarray,
    k_ch: int,
    t_nom: int,
    arms: list[str],
    device: torch.device,
    rows: list[dict[str, Any]],
    perm_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
) -> None:
    """Train & evaluate all requested arms on one `(stream, seed)` pair under 5-block isolation."""
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2
    cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for arm in arms:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_mh_ctx_arm(arm, k_ch, device)
        params_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        t_tr0 = time.perf_counter()
        _fast_val_checkpoint_train(model, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
        train_sec = float(time.perf_counter() - t_tr0)
        val_metric = float(_single_pass_val_metric(model, val_gpu, cfg_l))

        model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
        post_raw, post_white = model.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
        te_raw, te_white = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
        infer_ms_1k = _measure_infer_ms_1k(model, te_w, batch_size=1024)
        telemetry = inspect_context_telemetry(model, va_w[: min(n_cal_w, 512)], context_len=C)
        del model

        q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
        va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
        va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
        q_ew, _ = stabilize_whitened_subblocks(q_white, te_white[:2], q_raw, te_raw[:2], n_cal_w, q_white, q_raw)

        # Canonical trailing label alignment matching R6
        res_ref = _eval_dials(va_ew, te_ew, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
        y_tl = res_ref["y_tl"]
        segs = _fast_segs(y_tl)

        meta = {
            "dataset": ds,
            "channel": ch,
            "arm": arm,
            "k_channels": k_ch,
            "t_nom": t_nom,
            "seed": seed,
            "n_cal": float(n_cal_w),
        }

        # Score BOTH ZCA_Softmax and 128Dial_RelTrans on identical frozen residuals
        va_soft = saliency_rms_np(va_ew.reshape(len(va_ew), -1))
        te_soft = saliency_rms_np(te_ew.reshape(len(te_ew), -1))

        panel = RelationalTransitionDialPanel().fit(q_ew, va_ew[:n_cal_w])
        va_rel = np.concatenate([panel.score_windows(va_ew[:n_cal_w]), panel.score_windows(va_ew[n_cal_w:])])
        te_rel = panel.score_windows(te_ew)

        for scorer_name, ws_pair in (("ZCA_Softmax", (va_soft, te_soft)), ("128Dial_RelTrans", (va_rel, te_rel))):
            v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
            assert len(t_s) == len(y_tl), f"Trailing alignment mismatch: {len(t_s)} vs {len(y_tl)}"
            h_s = len(v_s) // 2
            cal_s, hold_s = v_s[:h_s], v_s[h_s + S :]

            n_before = len(rows)
            eval_curve_and_rules(
                {**meta, "scorer": scorer_name},
                f"{arm}__{scorer_name}",
                cal_s,
                hold_s,
                t_s,
                y_tl,
                segs,
                seed,
                rows,
                include_spot=False,
            )
            th_p995 = _rate_threshold(cal_s, 0.005)
            ss_info = _short_sustained_breakdown(t_s > th_p995, segs)
            for row in rows[n_before:]:
                if row["rule"] == "cal0.005":
                    row.update(ss_info)

            cf, pf, tau_i = block_perm_hold_fpr(v_s, h_s, 0.995, 1.0, -1e9, seed)
            perm_rows.append(
                {
                    **meta,
                    "scorer": scorer_name,
                    "model": f"{arm}__{scorer_name}_p995",
                    "chron_hfpr": cf,
                    "perm_hfpr": pf,
                    "tau_int": tau_i,
                }
            )

        diag_rows.append(
            {
                "dataset": ds,
                "channel": ch,
                "seed": seed,
                "arm": arm,
                "k_channels": k_ch,
                "t_nom": t_nom,
                "val_metric": val_metric,
                "train_sec": train_sec,
                "infer_ms_1k": infer_ms_1k,
                "params_train": params_train,
                **telemetry,
            }
        )


def _save_shard_outputs(
    rows: list[dict[str, Any]],
    perm_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    out_csv: Path,
    perm_csv: Path,
    diag_csv: Path,
) -> None:
    atomic_write_csv(pd.DataFrame(rows), out_csv)
    atomic_write_csv(pd.DataFrame(perm_rows), perm_csv)
    atomic_write_csv(pd.DataFrame(diag_rows), diag_csv)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", choices=("dev19", "archive118"), default="dev19")
    ap.add_argument("--arms", type=str, default=",".join(ALL_ARMS))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed-outer", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=2000.0)
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "mh_ctx_ablation")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(f"Unknown arm {a!r} in --arms.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.suite}_shard{args.shard_id}.csv"
    perm_csv = out_dir / f"{args.suite}_perm_shard{args.shard_id}.csv"
    diag_csv = out_dir / f"{args.suite}_diag_shard{args.shard_id}.csv"

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    perm_rows: list[dict[str, Any]] = pd.read_csv(perm_csv).to_dict("records") if perm_csv.exists() else []
    diag_rows: list[dict[str, Any]] = pd.read_csv(diag_csv).to_dict("records") if diag_csv.exists() else []

    arm_done_map: dict[tuple[str, str, int], set[str]] = {}
    for r in diag_rows:
        key = (str(r["dataset"]), str(r["channel"]), int(r["seed"]))
        arm_done_map.setdefault(key, set()).add(str(r["arm"]))

    if args.suite == "dev19":
        sched = _build_schedule("dev19_4block")
    else:
        sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.monotonic()

    if args.seed_outer:
        units = [(sd, idx, ds, ch) for sd in SEEDS_3 for idx, (ds, ch, _) in enumerate(sched, start=1)]
    else:
        units = [(sd, idx, ds, ch) for idx, (ds, ch, _) in enumerate(sched, start=1) for sd in SEEDS_3]

    split_cache: dict[tuple[str, str], tuple[dict[str, Any], np.ndarray, int, int]] = {}
    for sd, idx, ds, ch in units:
        if (time.monotonic() - t_start) >= args.max_wall_seconds:
            print(f"[MH-CTX S{args.shard_id}] Reached max-wall-seconds ({args.max_wall_seconds:.0f}s); stopping cleanly.", flush=True)
            break
        key = (ds, str(ch), sd)
        done_arms = arm_done_map.get(key, set())
        missing_arms = [a for a in arms if a not in done_arms]
        if not missing_arms:
            continue

        skey = (ds, str(ch))
        if skey not in split_cache:
            train, test, y = load_stream(ds, ch)
            split_cache[skey] = (_split_nominal_5block_post(train, test), y, int(train.shape[1]), int(len(train)))
        sp, y, k_ch, t_nom = split_cache[skey]

        _run_stream_seed(ds, str(ch), sd, sp, y, k_ch, t_nom, missing_arms, device, rows, perm_rows, diag_rows)
        arm_done_map.setdefault(key, set()).update(missing_arms)
        _save_shard_outputs(rows, perm_rows, diag_rows, out_csv, perm_csv, diag_csv)
        print(
            f"[MH-CTX {args.suite} S{args.shard_id}] seed={sd} {idx:3d}/{len(sched)} {ds}:{ch} ({time.monotonic() - t_start:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
