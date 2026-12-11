#!/usr/bin/env python3
"""R7 Recent External Baselines: CATCH (ICLR 2025) and DCdetector (KDD 2023).

Evaluates both baselines across all 118 untouched archive streams x 3 seeds {42, 123, 456}
under identical 5-block chronological splits, SPOT + p99.5, and ER-vs-FPR curves.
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
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _series
from scripts.run_laminar_paired_benchmarks import C, S, W, _build_schedule, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.models.baselines import CATCH, DCdetector


def _train_eval_catch(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train CATCH (ICLR 2025) with early stopping and score target windows."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for _ in range(1, 11):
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

        model.eval()
        v_losses = []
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

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu
    return out


def _train_eval_dcdetector(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train DCdetector (KDD 2023) with dual-scale contrastive loss and score target windows."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = DCdetector(c_in=k_ch, patch_size1=8, patch_size2=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for _ in range(1, 11):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            z1, z2 = model(b)
            loss = model.contrastive_loss(z1, z2)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_losses = []
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 64):
                vb = val_gpu[i : i + 64]
                if len(vb) < 2:
                    continue
                z1, z2 = model(vb)
                v_losses.append(float(model.contrastive_loss(z1, z2).item()))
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
                s = model.compute_anomaly_scores(b)[:, C:].mean(dim=-1)
                chunks.append(s.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-streams", type=int, default=0)
    args = ap.parse_args()

    rep = ROOT / "reports"
    out_csv = rep / (f"r7_recent_ext_shard{args.shard_id}.csv" if args.num_shards > 1 else "r7_recent_ext_smoke.csv")
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r["rule"] == "cal0.005"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        ch_s = str(ch)
        if all((ds, ch_s, sd, m) in done for sd in SEEDS_3 for m in ("CATCH", "DCdetector")):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        k_ch, t_nom = int(train.shape[1]), int(len(train))

        for sd in SEEDS_3:
            meta = {"dataset": ds, "channel": ch_s, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
            for mod, fn in (("CATCH", _train_eval_catch), ("DCdetector", _train_eval_dcdetector)):
                if (ds, ch_s, sd, mod) in done:
                    continue
                va_s, te_s = fn(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                v_s, t_s, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                h_s = len(v_s) // 2
                y_tl = y[tm]
                segs = _fast_segs(y_tl)
                eval_curve_and_rules(meta, mod, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows)
                done.add((ds, ch_s, sd, mod))

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R7-EXT S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch_s} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
