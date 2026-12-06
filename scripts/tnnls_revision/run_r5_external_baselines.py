#!/usr/bin/env python3
"""Phase 1.5 External Baselines: NCAD (Carmona et al., 2021) and Anomaly Transformer (Xu et al., 2022).

Evaluates both baselines on:
  1. 118 untouched archive streams x 3 seeds {42, 123, 456} (disjoint 5-block protocol)
  2. 19 non-GHL dev streams x 3 seeds {42, 123, 456} (disjoint 4-block protocol)
Recording trailing (SPOT, cal0.005, posthoc_f01, posthoc_f05, PR-AUC, ER_perm) and smear (SPOT).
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series
from scripts.run_laminar_paired_benchmarks import (
    C, S, W, _build_schedule, _split_nominal_dev_4block, load_stream,
)
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_series, _fast_segs, _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _eval_rule_with_chance
from src.config import CSMConfig
from src.engine.builder import build_encoder
from src.models.baselines.anomaly_transformer import AnomalyTransformer
from src.models.encoders.tcn_encoder import contrastive_loss
from src.models.losses.anomaly_injector import AnomalyInjectionConfig, ContextualAnomalyInjector

SEEDS_3 = (42, 123, 456)


def _train_eval_ncad(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train contrastive HybridTCNEncoder (NCAD) and score validation/test windows."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    cfg = CSMConfig(model_type="ncad", context_size=C, suspect_size=S, latent_dim=32)
    model = build_encoder(cfg, input_dim=k_ch, device=device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=seed)
    val_inj = ContextualAnomalyInjector(AnomalyInjectionConfig(injection_ratio=0.5), seed=seed + 1)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16

    for _ in range(1, 11):
        model.train()
        perm = np.random.permutation(len(tr_sub))
        for i in range(0, len(perm), bs):
            clean = tr_sub[perm[i : i + bs]]
            mod_w, lbl = inj.inject_batch(clean, C)
            ft = torch.from_numpy(mod_w).float().to(device)
            ct = torch.from_numpy(clean[:, :C]).float().to(device)
            lt = torch.from_numpy(lbl).float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(ft), model(ct), lt, margin=cfg.margin)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_losses = []
        with torch.inference_mode():
            for i in range(0, len(val_mon_w), 128):
                clean = val_mon_w[i : i + 128]
                mod_w, lbl = val_inj.inject_batch(clean, C)
                ft = torch.from_numpy(mod_w).float().to(device)
                ct = torch.from_numpy(clean[:, :C]).float().to(device)
                lt = torch.from_numpy(lbl).float().to(device)
                v_losses.append(float(contrastive_loss(model(ft), model(ct), lt, margin=cfg.margin).item()))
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
            for i in range(0, len(w), 512):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 512])).float().to(device)
                d = torch.norm(model(b) - model(b[:, :C]), dim=-1)
                chunks.append(d.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model
    return out


def _train_eval_anomaly_transformer(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Anomaly Transformer with two-phase minimax loss and score target windows."""
    torch.manual_seed(seed); np.random.seed(seed)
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
            for i in range(0, len(val_gpu), 64):
                vb = val_gpu[i : i + 64]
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

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 128):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 128])).float().to(device)
                s = model.compute_anomaly_scores(b)[:, C:].mean(dim=-1)
                chunks.append(s.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu
    return out


def _record_baseline_rows(
    meta: dict[str, Any], mod_name: str, ws_pair: tuple[np.ndarray, np.ndarray],
    len_va: int, len_test: int, y: np.ndarray, seed: int, is_archive: bool,
    rows: list[dict[str, Any]],
) -> None:
    """Compute trailing (and smear) metrics from validation/test window score arrays."""
    v_tr, t_tr, tm_tr = _series(ws_pair, len_va, len_test, "trailing")
    h_tr = len(v_tr) // 2
    c_tr, hold_tr = v_tr[:h_tr], v_tr[h_tr + S :]
    y_tr = y[tm_tr]
    segs_tr = _fast_segs(y_tr)
    th_spot = float(thresholds(c_tr)[0]["SPOT"])

    if is_archive:
        rows.append({**meta, "model": mod_name, "mapping": "trailing", "rule": "deployed",
                     **_eval_rule_with_chance(c_tr, hold_tr, t_tr, y_tr, th_spot, segs_tr, True, seed)})
        rows.append({**meta, "model": mod_name, "mapping": "trailing", "rule": "cal0.005",
                     **_eval_rule_with_chance(c_tr, hold_tr, t_tr, y_tr, _rate_threshold(c_tr, 0.005), segs_tr, False, seed)})
        if np.any(y_tr == 0) and np.any(y_tr == 1):
            nom = t_tr[y_tr == 0]
            for f in (0.01, 0.05):
                rows.append({**meta, "model": mod_name, "mapping": "trailing", "rule": f"posthoc_f{int(f * 100):02d}",
                             **_eval_rule_with_chance(c_tr, hold_tr, t_tr, y_tr, float(np.quantile(nom, 1.0 - f, method="higher")), segs_tr, False, seed)})
    else:
        rows.append({**meta, "model": mod_name, "mapping": "trailing", "rule": "deployed",
                     **_eval_series(c_tr, hold_tr, t_tr, y_tr, th_spot, segs=segs_tr, include_pr=True)})

    v_sm, t_sm, tm_sm = _series(ws_pair, len_va, len_test, "smear")
    h_sm = len(v_sm) // 2
    c_sm, hold_sm = v_sm[:h_sm], v_sm[h_sm + S :]
    y_sm = y[tm_sm]
    segs_sm = _fast_segs(y_sm)
    rows.append({**meta, "model": mod_name, "mapping": "smear", "rule": "deployed",
                 **_eval_series(c_sm, hold_sm, t_sm, y_sm, float(thresholds(c_sm)[0]["SPOT"]), segs=segs_sm, include_pr=True)})


def _summarize(df: pd.DataFrame) -> dict[str, Any]:
    cols = ["cal_rate", "hold_fpr", "test_fpr", "f1", "precision", "recall", "pr_auc",
            "event_recall", "er_perm", "er_excess_perm", "mean_delay", "delay_perm", "delay_gain_perm", "fa_ep_1k_test"]
    out: dict[str, Any] = {}
    for (suite, mapping, rule, model), grp in df.groupby(["suite", "mapping", "rule", "model"]):
        g = grp.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
        key = f"{suite}|{mapping}|{rule}|{model}"
        out[key] = {
            "n_streams": int(len(g)),
            **{c: float(g[c].mean()) for c in cols if c in g.columns},
            "hold_fpr_med": float(g["hold_fpr"].median()),
            "test_fpr_med": float(g["test_fpr"].median()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    rep = ROOT / "reports"
    sum_json = rep / "r5_external_baselines_summary.json"
    out_csv = rep / (f"r5_ext_baselines_shard{args.shard_id}.csv" if args.num_shards > 1 else "r5_ext_baselines_smoke.csv")

    if args.analyze_only:
        shards = sorted(rep.glob("r5_ext_baselines_shard*.csv"))
        df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)
        df = df.drop_duplicates(subset=["suite", "dataset", "channel", "seed", "model", "mapping", "rule"], keep="last")
        summary = _summarize(df)
        atomic_write_json(summary, sum_json)
        print(f"Saved external baselines summary -> {sum_json} (rows={len(df)})")
        for k, v in sorted(summary.items()):
            print(f"  {k:48s} | n={v['n_streams']:3d} | ER={v['event_recall']:.4f} | Exc={v.get('er_excess_perm', float('nan')):+.4f} | F1={v['f1']:.4f} | PRAUC={v['pr_auc']:.4f} | hFPR={v['hold_fpr']:.4f} | tFPR={v['test_fpr']:.4f} (med={v['test_fpr_med']:.4f}) | dl={v['mean_delay']:.1f}")
        return

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["suite"]), str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
            for r in rows if r["mapping"] == "trailing" and r["rule"] == "deployed"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched_118 = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    sched_dev = _build_schedule("dev19_4block")
    if args.max_streams > 0:
        sched_118 = sched_118[: args.max_streams]
        sched_dev = sched_dev[: min(args.max_streams, len(sched_dev))]
    if args.num_shards > 1:
        sched_118 = [it for i, it in enumerate(sched_118) if i % args.num_shards == args.shard_id]
        sched_dev = [it for i, it in enumerate(sched_dev) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    for suite_name, sched, is_arch in [("archive118_5block", sched_118, True), ("dev19_4block", sched_dev, False)]:
        for idx, (ds, ch, _) in enumerate(sched, start=1):
            train, test, y = load_stream(ds, ch)
            k_ch, t_nom = int(train.shape[1]), int(len(train))
            if is_arch:
                sp = _split_nominal_5block_post(train, test)
                tr_w, val_mon_w, va_w, te_w, len_va, len_test = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], sp["len_va"], sp["len_test"]
            else:
                tr_w, q_w, va_w, te_w, len_va = _split_nominal_dev_4block(train, test)
                val_mon_w, len_test = q_w, int(len(test))
            for sd in SEEDS_3:
                meta = {"dataset": ds, "channel": str(ch), "k_channels": k_ch, "t_nom": t_nom, "seed": sd, "suite": suite_name}
                if (suite_name, ds, str(ch), sd, "NCAD") not in done:
                    ws_n = _train_eval_ncad(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                    _record_baseline_rows(meta, "NCAD", ws_n, len_va, len_test, y, sd, is_arch, rows)
                    done.add((suite_name, ds, str(ch), sd, "NCAD"))
                if (suite_name, ds, str(ch), sd, "AnomalyTransformer") not in done:
                    ws_a = _train_eval_anomaly_transformer(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                    _record_baseline_rows(meta, "AnomalyTransformer", ws_a, len_va, len_test, y, sd, is_arch, rows)
                    done.add((suite_name, ds, str(ch), sd, "AnomalyTransformer"))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[S{args.shard_id} {suite_name[:4]} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
