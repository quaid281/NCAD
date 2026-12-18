#!/usr/bin/env python3
"""Benchmark 5 external baselines (MCUSUM, MEWMA, PCA_SPE, NCAD, AnomalyTransformer).

Evaluates strictly under the same 5-block protocol, trailing point mapping, and
X_cal p99.5 calibration as the BTSP two-tier benchmarks across ghl14, dev19, act11.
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
import torch.nn.functional as F
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_episodic_escape_ablation import _parse_explicit_streams
from scripts.run_laminar_paired_benchmarks import C, W, load_stream
from scripts.run_two_tier_ablation import _resolve_streams, _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_external_baselines import _train_eval_ncad
from src.models.baselines.anomaly_transformer import AnomalyTransformer
from src.scoring import MultivariateCUSUMBaseline, MultivariateEWMABaseline, PCASPEBaseline

BASELINES = ("MCUSUM", "MEWMA", "PCA_SPE", "NCAD", "AnomalyTransformer")


def _train_eval_at_fast(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Anomaly Transformer and score va/te windows with bf16 autocast on CUDA."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = AnomalyTransformer(c_in=k_ch, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device)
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
            lp, ls = model.minimax_losses(b, lambda_weight=3.0)
            if not (torch.isfinite(lp) and torch.isfinite(ls)):
                continue
            lp.backward(retain_graph=True)
            ls.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_losses = []
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 128):
                vb = val_gpu[i : i + 128]
                rec, _, _ = model(vb)
                v_losses.append(float(F.mse_loss(rec, vb).item()))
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
    use_amp = device.type == "cuda"

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 256):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 256])).float().to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s = model.compute_anomaly_scores(b)[:, C:].mean(dim=-1)
                else:
                    s = model.compute_anomaly_scores(b)[:, C:].mean(dim=-1)
                chunks.append(s.float().detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu
    return out


def _score_trailing_cal995(
    arm: str,
    s_va: np.ndarray,
    s_te: np.ndarray,
    n_cal_w: int,
    meta: dict[str, Any],
    len_va: int,
    len_test: int,
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
) -> dict[str, Any]:
    cal_pt, hold_pt, te_pt = _to_trailing_points(s_va[:n_cal_w], s_va[n_cal_w:], s_te, len_va, len_test)
    th = _rate_threshold(cal_pt, 0.005)
    hold_fpr = float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan")
    pred = (te_pt > th).astype(np.int8)
    pauc = exact_pauc_er(te_pt, y_tl, segs_real, max_fprs=(0.05, 0.01))
    tp_cnt = int(np.sum((pred > 0) & pos_real))
    fp_cnt = int(np.sum((pred > 0) & nom_real))
    fn_cnt = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp_cnt + fp_cnt + fn_cnt
    f1 = float(2 * tp_cnt / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)
    return {
        **meta,
        "arm": arm,
        "head": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er),
        "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
    }


def _build_summary(real_df: pd.DataFrame) -> dict[str, Any]:
    metrics = ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "mean_delay"]
    overall, per_ds, ghl_sub = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in metrics}}
        overall = s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records")
        per_ds = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records")
        ghl = s_r[s_r["dataset"] == "GHL"].copy()
        if not ghl.empty:
            ghl["ghl_fault_type"] = np.where(ghl["stream"].str.contains("Lev_fault"), "Lev_fault", "Temp_fault")
            ghl_sub = ghl.groupby(["ghl_fault_type", "arm"], as_index=False).agg(**agg).to_dict("records")
    return {"overall_real": overall, "per_dataset_real": per_ds, "ghl_subgroups": ghl_sub}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 5 external baselines under 5-block trailing protocol.")
    parser.add_argument("--suite", choices=("ghl14", "dev19", "act11"), default="ghl14")
    parser.add_argument("--streams", nargs="+", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--out-prefix", "--out", dest="out_prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_prefix = ROOT / (args.out_prefix if args.out_prefix else f"reports/ext_baselines_{args.suite}")
    out_real = Path(f"{out_prefix}_real.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(df, out_real)
        atomic_write_json(_build_summary(df), out_json)
        print(f"Merged {len(parts)} shards -> real={len(df)}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")

    rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_streams(args.suite, _parse_explicit_streams(args.streams))
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in args.seeds for a in BASELINES):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)

        cls_models = {
            "MCUSUM": MultivariateCUSUMBaseline().fit(tr_w),
            "MEWMA": MultivariateEWMABaseline().fit(tr_w),
            "PCA_SPE": PCASPEBaseline().fit(tr_w),
        }
        cls_scores = {
            nm: (m.score_windows(va_w), m.score_windows(te_w)) for nm, m in cls_models.items()
        }

        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in BASELINES):
                continue
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}
            for nm, (s_va, s_te) in cls_scores.items():
                if (s_key, sd, nm) not in done_keys:
                    rows.append(_score_trailing_cal995(nm, s_va, s_te, n_cal_w, meta, len_va, len_test, y_tl, segs_real, pos_real, nom_real))
                    done_keys.add((s_key, sd, nm))

            if (s_key, sd, "NCAD") not in done_keys:
                n_va, n_te = _train_eval_ncad(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                rows.append(_score_trailing_cal995("NCAD", n_va, n_te, n_cal_w, meta, len_va, len_test, y_tl, segs_real, pos_real, nom_real))
                done_keys.add((s_key, sd, "NCAD"))

            if (s_key, sd, "AnomalyTransformer") not in done_keys:
                at_va, at_te = _train_eval_at_fast(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                rows.append(_score_trailing_cal995("AnomalyTransformer", at_va, at_te, n_cal_w, meta, len_va, len_test, y_tl, segs_real, pos_real, nom_real))
                done_keys.add((s_key, sd, "AnomalyTransformer"))

        atomic_write_csv(pd.DataFrame(rows), out_real)
        print(f"[EXT S{args.shard_idx} {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
