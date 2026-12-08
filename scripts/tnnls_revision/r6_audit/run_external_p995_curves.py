#!/usr/bin/env python3
"""R6 External Baselines at SPOT + p99.5 + Circular-Shift Excess ER + ER-vs-FPR Curves.

Evaluates PCA-LinPred-LN, TranAD, TimesNet, NCAD, and AnomalyTransformer across
all 118 untouched archive streams x 3 seeds {42, 123, 456} with identical curve
and circular-shift chance metrics.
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _series
from scripts.run_laminar_paired_benchmarks import S, _build_schedule, load_stream
from scripts.run_multiseed_heldout_benchmark import train_model
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r2_archive_audit_and_baselines import _train_eval_reconstruction_baseline
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from scripts.tnnls_revision.run_r5_external_baselines import _train_eval_anomaly_transformer, _train_eval_ncad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    args = ap.parse_args()

    rep = ROOT / "reports"
    out_csv = rep / (f"r6_external_shard{args.shard_id}.csv" if args.num_shards > 1 else "r6_external_smoke.csv")
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r["rule"] == "cal0.005"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    models_all = ("PCA-LinPred-LN", "TranAD", "TimesNet", "NCAD", "AnomalyTransformer")
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        ch_s = str(ch)
        if all((ds, ch_s, sd, m) in done for sd in SEEDS_3 for m in models_all):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        k_ch, t_nom = int(train.shape[1]), int(len(train))

        # PCA is deterministic across seeds — compute once per stream
        if any((ds, ch_s, sd, "PCA-LinPred-LN") not in done for sd in SEEDS_3):
            tr_pca = tr_w[np.linspace(0, len(tr_w) - 1, min(len(tr_w), 1536), dtype=int)]
            sc_fn = train_model("PCA-LinPred-LN", tr_pca, k_ch, device, 1)
            va_pca = np.concatenate([sc_fn(va_w[i : i + 2048]) for i in range(0, len(va_w), 2048)])
            te_pca = np.concatenate([sc_fn(te_w[i : i + 2048]) for i in range(0, len(te_w), 2048)])
            v_s, t_s, tm = _series((va_pca, te_pca), len_va, len_test, "trailing")
            h_s = len(v_s) // 2
            y_tl = y[tm]
            segs = _fast_segs(y_tl)
            for sd in SEEDS_3:
                if (ds, ch_s, sd, "PCA-LinPred-LN") not in done:
                    meta = {"dataset": ds, "channel": ch_s, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
                    eval_curve_and_rules(meta, "PCA-LinPred-LN", v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows)
                    done.add((ds, ch_s, sd, "PCA-LinPred-LN"))

        for sd in SEEDS_3:
            meta = {"dataset": ds, "channel": ch_s, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
            for mod in ("TranAD", "TimesNet", "NCAD", "AnomalyTransformer"):
                if (ds, ch_s, sd, mod) in done:
                    continue
                torch.manual_seed(sd); np.random.seed(sd)
                if mod in ("TranAD", "TimesNet"):
                    va_s, te_s, _ = _train_eval_reconstruction_baseline(mod, tr_w, val_mon_w, va_w, te_w, k_ch, device)
                elif mod == "NCAD":
                    va_s, te_s = _train_eval_ncad(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                else:
                    va_s, te_s = _train_eval_anomaly_transformer(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                v_s, t_s, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                h_s = len(v_s) // 2
                y_tl = y[tm]
                segs = _fast_segs(y_tl)
                eval_curve_and_rules(meta, mod, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows)
                done.add((ds, ch_s, sd, mod))
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R6-EXT S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch_s} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
