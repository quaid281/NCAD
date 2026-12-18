#!/usr/bin/env python3
"""Benchmark Frozen `FluidFlow_JEPA` Against Published SOTA Baselines across `dev19`, `archive118`, and `holdout131`.

Trains a single `FluidFlow_JEPA` checkpoint per `(stream, seed)` under the exact 5-block
disjoint chronological protocol (`X_fit -> X_sel -> X_q -> X_cal -> X_hold`), fits Stage-4
monitors strictly on `(X_sel, X_q)`, and evaluates 4 same-checkpoint heads:
  - `FluidFlow_RelTrans`
  - `FluidFlow_RePanel`
  - `FluidFlow_ZCA_Softmax`
  - `FluidFlow_LocalRe`
"""

from __future__ import annotations

import argparse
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

from scripts.run_laminar_paired_benchmarks import C, S, _fast_val_checkpoint_train, load_stream
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
    _series,
    atomic_write_csv,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules, saliency_rms_np
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from src.config import CSMConfig
from src.models.fluid_laminar_jepa import FluidFlowLaminarJEPAModel, build_fluid_laminar_model
from src.scoring.fluid_monitors import LocalReynoldsMonitor, LocalReynoldsPanel
from src.scoring.laminar_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

HEADS = (
    "FluidFlow_RelTrans",
    "FluidFlow_RePanel",
    "FluidFlow_ZCA_Softmax",
    "FluidFlow_LocalRe",
)


def _discover_suite_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "dev19":
        return load_streams_19()
    if suite == "archive118":
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        all_t2 = [tuple(ln.strip().split(":")) for ln in lines if ln.strip()]
        return [(ds, ch) for ds, ch in all_t2 if (ds.lower(), ch) not in DEVELOPMENT_STREAMS]
    if suite == "holdout131":
        return discover_prospective_streams()
    raise ValueError(f"Unsupported suite '{suite}'.")


def _slice_diag(diag: dict[str, np.ndarray], sl: slice) -> dict[str, np.ndarray]:
    return {k: v[sl] for k, v in diag.items()}


def _run_one_stream_seed(
    ds: str,
    ch: str,
    seed: int,
    sp: dict[str, Any],
    y: np.ndarray,
    k_ch: int,
    t_nom: int,
    device: torch.device,
    rows: list[dict[str, Any]],
) -> None:
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
    model = build_fluid_laminar_model(k_ch, "FluidFlow_JEPA", device=device)
    assert isinstance(model, FluidFlowLaminarJEPAModel)
    _fast_val_checkpoint_train(model, tr_w, val_mon_w, cfg, device, epochs=12, patience=4)
    model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)

    n_params = int(sum(p.numel() for p in model.parameters()))
    spec = model.predictor.spectral_diagnostics()
    post_d = model.extract_flow_diagnostics(sp["post_w"], context_len=C, batch_size=2048)
    te_d = model.extract_flow_diagnostics(te_w, context_len=C, batch_size=2048)
    del model

    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - 2048), sel_end)
    q_sl = slice(sp["q_start"], sp["q_end"])
    va_sl = slice(sp["offset_va"], None)

    sel_raw, sel_white = post_d["raw"][sel_sl], post_d["white"][sel_sl]
    q_raw, q_white = post_d["raw"][q_sl], post_d["white"][q_sl]
    va_raw, va_white = post_d["raw"][va_sl], post_d["white"][va_sl]
    te_raw, te_white = te_d["raw"], te_d["white"]

    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, te_white[:2], q_raw, te_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, te_white[:2], sel_raw, te_raw[:2], n_cal_w, q_white, q_raw)

    sel_diag = _slice_diag({"visc_energy": post_d["visc_energy"], "ftle": post_d["ftle"]}, sel_sl)
    q_diag = _slice_diag({"visc_energy": post_d["visc_energy"], "ftle": post_d["ftle"]}, q_sl)
    va_diag = _slice_diag({"visc_energy": post_d["visc_energy"], "ftle": post_d["ftle"]}, va_sl)
    va_cal_diag = _slice_diag(va_diag, slice(None, n_cal_w))
    va_hld_diag = _slice_diag(va_diag, slice(n_cal_w, None))
    te_diag = {"visc_energy": te_d["visc_energy"], "ftle": te_d["ftle"]}

    rel_panel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    re_panel = LocalReynoldsPanel().fit(sel_ew, q_ew, sel_diag, q_diag)
    re_scalar = LocalReynoldsMonitor(causal_clamp=False).fit(sel_ew, q_ew, sel_diag, q_diag)

    head_pairs: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = [
        (
            "FluidFlow_RelTrans",
            (
                np.concatenate([rel_panel.score_windows(va_ew[:n_cal_w]), rel_panel.score_windows(va_ew[n_cal_w:])]),
                rel_panel.score_windows(te_ew),
            ),
        ),
        (
            "FluidFlow_RePanel",
            (
                np.concatenate(
                    [
                        re_panel.score_windows(va_ew[:n_cal_w], va_cal_diag),
                        re_panel.score_windows(va_ew[n_cal_w:], va_hld_diag),
                    ]
                ),
                re_panel.score_windows(te_ew, te_diag),
            ),
        ),
        (
            "FluidFlow_ZCA_Softmax",
            (
                saliency_rms_np(va_ew.reshape(len(va_ew), -1)),
                saliency_rms_np(te_ew.reshape(len(te_ew), -1)),
            ),
        ),
        (
            "FluidFlow_LocalRe",
            (
                np.concatenate(
                    [
                        re_scalar.score_windows(va_ew[:n_cal_w], va_cal_diag),
                        re_scalar.score_windows(va_ew[n_cal_w:], va_hld_diag),
                    ]
                ),
                re_scalar.score_windows(te_ew, te_diag),
            ),
        ),
    ]

    # Precompute timeline y_tl and segments from trailing mask
    _, _, tm = _series(head_pairs[0][1], len_va, len_test, "trailing")
    y_tl = y[tm]
    segs = _fast_segs(y_tl)
    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))

    base_meta: dict[str, Any] = {
        "dataset": str(ds),
        "channel": str(ch),
        "k_channels": int(k_ch),
        "t_nom": int(t_nom),
        "seed": int(seed),
        "n_cal": float(n_cal_w),
        "n_params": n_params,
        "visc_min": float(spec["visc_min"]),
        "visc_max": float(spec["visc_max"]),
        "contraction_max": float(spec["contraction_max"]),
    }

    for head_name, ws_pair in head_pairs:
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        if has_both and segs:
            ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
            ep05, ep01 = float(ep["exact_pauc_05"]), float(ep["exact_pauc_01"])
        else:
            ep05, ep01 = float("nan"), float("nan")
        meta = {**base_meta, "exact_pauc_05": ep05, "exact_pauc_01": ep01}
        eval_curve_and_rules(
            meta,
            head_name,
            v_s[:h_s],
            v_s[h_s + S :],
            t_s,
            y_tl,
            segs,
            seed,
            rows,
            include_spot=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", choices=("dev19", "archive118", "holdout131"), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=None)
    ap.add_argument("--out-prefix", type=str, required=True)
    args = ap.parse_args()

    out_csv = Path(
        f"{ROOT / args.out_prefix}_shard{args.shard_id}.csv"
        if args.num_shards > 1
        else f"{ROOT / args.out_prefix}.csv"
    )
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if out_csv.exists()
        else []
    )
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]))
        for r in rows
        if r.get("model") == "FluidFlow_RePanel" and r.get("rule") == "cal0.005"
    }

    sched = _discover_suite_streams(args.suite)
    if args.max_streams is not None:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(sched, start=1):
        need = [sd for sd in args.seeds if (str(ds), str(ch), int(sd)) not in done]
        if not need:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        for sd in need:
            _run_one_stream_seed(ds, ch, sd, sp, y, int(train.shape[1]), int(len(train)), device, rows)
            done.add((str(ds), str(ch), int(sd)))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(
            f"[FLUID-{args.suite.upper()} S{args.shard_id} {idx:3d}/{len(sched)}] "
            f"{ds}:{ch} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    print(f"[FLUID-{args.suite.upper()} S{args.shard_id}] Done -> {out_csv} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
