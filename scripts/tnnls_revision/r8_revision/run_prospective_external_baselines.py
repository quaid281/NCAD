#!/usr/bin/env python3
"""R8 External Baselines on Frozen Prospective Holdout Cohort (n=131: MITDB, SVDB, CICIDS).

Evaluates PCA-LinPred-LN (exact GPU F.conv1d formulation), NCAD, and reduced-capacity CATCH
across all 131 frozen prospective holdout streams x 3 seeds {42, 123, 456} under identical
5-block chronological splits, SPOT, and p99.5.
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reviewer_analyses.run_matched_budget_archive import _series
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r6_audit.run_prospective_validation import (
    PROSPECTIVE_DATASETS,
    discover_prospective_streams,
)
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.config import CSMConfig
from src.engine.builder import build_encoder
from src.models.baselines import CATCH
from src.models.encoders.tcn_encoder import contrastive_loss
from src.models.losses.anomaly_injector import AnomalyInjectionConfig, ContextualAnomalyInjector


def _windows_to_seq(w: np.ndarray) -> np.ndarray:
    """Reconstruct contiguous `(T, K)` array from stride-1 `(N, W, K)` windows without copying."""
    if len(w) == 0:
        return np.empty((0, W, w.shape[-1]), dtype=np.float32)
    return np.concatenate([w[:, 0, :], w[-1, 1:, :]], axis=0)


def fit_eval_pca_linpred_gpu(
    tr_win: np.ndarray,
    va_win: np.ndarray,
    te_win: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact GPU F.conv1d implementation of `PCA-LinPred-LN` matching `train_model` to <1e-4."""
    d_lat = 32
    k_ch = int(tr_win.shape[2])
    tr_sub = tr_win[np.linspace(0, len(tr_win) - 1, min(len(tr_win), 1536), dtype=int)]
    xc = tr_sub[:, :C, :].reshape(len(tr_sub), -1).astype(np.float64)
    xt = tr_sub[:, C:, :].reshape(len(tr_sub), -1).astype(np.float64)
    muc, mut = xc.mean(axis=0), xt.mean(axis=0)
    vc = np.linalg.svd(xc - muc, full_matrices=False)[2][:d_lat]
    vt = np.linalg.svd(xt - mut, full_matrices=False)[2][:d_lat]
    cc = (xc - muc) @ vc.T
    ct = (xt - mut) @ vt.T
    lam = 1e-3 * float(np.trace(cc.T @ cc)) / float(cc.shape[0])
    w_lin = np.linalg.solve(cc.T @ cc + lam * np.eye(d_lat), cc.T @ ct)

    # Exact convolution kernels: [32, K, C] and [32, K, S] with bias = -mu @ V^T
    kc_t = torch.from_numpy(vc.reshape(d_lat, C, k_ch).transpose(0, 2, 1)).float().to(device)
    kt_t = torch.from_numpy(vt.reshape(d_lat, S, k_ch).transpose(0, 2, 1)).float().to(device)
    bc_t = torch.from_numpy(-(muc @ vc.T)).float().to(device)
    bt_t = torch.from_numpy(-(mut @ vt.T)).float().to(device)
    w_t = torch.from_numpy(w_lin).float().to(device)

    def _ln(v: torch.Tensor) -> torch.Tensor:
        return (v - v.mean(dim=-1, keepdim=True)) / (v.std(dim=-1, unbiased=False, keepdim=True) + 1e-6)

    def _score_seq(win_arr: np.ndarray) -> np.ndarray:
        seq = _windows_to_seq(win_arr)
        n_win = len(win_arr)
        with torch.inference_mode():
            x_seq = torch.from_numpy(np.ascontiguousarray(seq.T)).float().to(device).unsqueeze(0)  # [1, K, T]
            # Context windows start at 0..n_win-1 (length n_win + C - 1); target starts at C..
            proj_c = F.conv1d(x_seq[:, :, : n_win + C - 1], kc_t, bias=bc_t)[0].transpose(0, 1)  # [N, 32]
            proj_t = F.conv1d(x_seq[:, :, C:], kt_t, bias=bt_t)[0].transpose(0, 1)  # [N, 32]
            e = _ln(proj_t) - _ln(proj_c) @ w_t
            w_sal = torch.softmax(e.abs() / 0.5, dim=-1)
            out = 0.5 * torch.linalg.vector_norm(e, dim=-1) + 0.5 * torch.sqrt(
                float(d_lat) * (w_sal * (e ** 2)).sum(dim=-1)
            )
            return out.detach().cpu().numpy().astype(np.float32)

    return _score_seq(va_win), _score_seq(te_win)


def _ncad_encode_no_traj(model: torch.nn.Module, inputs: torch.Tensor, use_bf16_blocks: bool = True) -> torch.Tensor:
    """Exact HybridTCNEncoder inference pass skipping unused `z_traj` / `_qr_retract` allocation."""
    x = inputs.transpose(1, 2)
    if getattr(model, "channel_stem", None) is not None and x.shape[-1] >= model.stem_kernel:
        stem_out = F.gelu(model.channel_stem(F.pad(x, (model.stem_kernel - 1, 0))))
        stem_rms = torch.sqrt(torch.mean(stem_out.pow(2), dim=-1, keepdim=True) + 1.0)
        x = x + torch.tanh(model.stem_gate) * (stem_out / stem_rms)
    x = model.input_projection(x)
    if getattr(model, "hankel_filter", None) is not None:
        x = model.hankel_filter(x.transpose(1, 2)).transpose(1, 2)
    if getattr(model, "dyadic_block", None) is not None:
        x = model.dyadic_block(x)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_blocks and inputs.is_cuda):
        for block in model.blocks:
            x = block(x)
    x = x.float()
    last_features = x[:, :, -1]
    max_features = torch.max(x, dim=2).values
    avg_features = torch.mean(x, dim=2)
    temporal_features = model.temporal_dense(torch.cat([last_features, max_features, avg_features], dim=1))
    stat_features = model.stat_dense(model._statistical_spectral_features(x))
    fused = torch.cat([temporal_features, stat_features], dim=1)
    if isinstance(model.bottleneck, torch.nn.Sequential) and len(model.bottleneck) == 2:
        latent = model.bottleneck[1](model.bottleneck[0](fused))
    else:
        latent = model.bottleneck(fused)
    if getattr(model, "resolvent_bottleneck", None) is not None:
        latent = model.resolvent_bottleneck(latent)
    return torch.nan_to_num(latent)


def _train_eval_ncad_fast(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train NCAD and score validation/test windows with bfloat16 batched GPU inference."""
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    score_bs = 4096 if k_ch <= 16 else 512

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), score_bs):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + score_bs])).float().to(device)
                d = torch.norm(_ncad_encode_no_traj(model, b) - _ncad_encode_no_traj(model, b[:, :C]), dim=-1)
                chunks.append(d.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model
    return out


def _train_eval_catch_fast(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    va_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Train reduced-capacity CATCH and score validation/test windows with bfloat16 batched inference."""
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    score_bs = 2048 if k_ch <= 16 else 256

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), score_bs):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + score_bs])).float().to(device)
                chunks.append(model.compute_anomaly_scores(b, context_len=C).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w))
    del model, tr_gpu, val_gpu
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--one-per-dataset", action="store_true")
    ap.add_argument("--prefix", type=str, default="r8_prospective_ext")
    ap.add_argument("--ncad-seeds", nargs="+", type=int, default=[42])
    args = ap.parse_args()

    rep = ROOT / "reports"
    suf = f"shard{args.shard_id}.csv" if args.num_shards > 1 else "smoke.csv"
    out_csv = rep / f"{args.prefix}_{suf}"
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
        for r in rows
        if r["rule"] == "cal0.005"
    }

    sched = discover_prospective_streams(PROSPECTIVE_DATASETS)
    if args.one_per_dataset:
        seen_ds: set[str] = set()
        picked: list[tuple[str, str]] = []
        for ds, ch in sched:
            if ds not in seen_ds:
                picked.append((ds, ch))
                seen_ds.add(ds)
        sched = picked
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    ncad_seeds = tuple(args.ncad_seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(sched, start=1):
        need_pca = any((ds, ch, sd, "PCA-LinPred-LN") not in done for sd in SEEDS_3)
        need_catch = any((ds, ch, sd, "CATCH") not in done for sd in SEEDS_3)
        need_ncad = any((ds, ch, sd, "NCAD") not in done for sd in ncad_seeds)
        if not (need_pca or need_catch or need_ncad):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        k_ch, t_nom = int(train.shape[1]), int(len(train))

        if need_pca:
            t_m = time.perf_counter()
            va_pca, te_pca = fit_eval_pca_linpred_gpu(tr_w, va_w, te_w, device)
            v_s, t_s, tm = _series((va_pca, te_pca), len_va, len_test, "trailing")
            h_s = len(v_s) // 2
            y_tl = y[tm]
            segs = _fast_segs(y_tl)
            for sd in SEEDS_3:
                if (ds, ch, sd, "PCA-LinPred-LN") not in done:
                    meta = {"dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
                    eval_curve_and_rules(meta, "PCA-LinPred-LN", v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows)
                    done.add((ds, ch, sd, "PCA-LinPred-LN"))
            print(f"  [PCA] {ds}:{ch} done in {time.perf_counter() - t_m:.1f}s", flush=True)

        for sd in SEEDS_3:
            meta = {"dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
            runs: list[tuple[str, Any]] = [("CATCH", _train_eval_catch_fast)]
            if sd in ncad_seeds:
                runs.append(("NCAD", _train_eval_ncad_fast))
            for mod, fn in runs:
                if (ds, ch, sd, mod) in done:
                    continue
                t_m = time.perf_counter()
                va_s, te_s = fn(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                v_s, t_s, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                h_s = len(v_s) // 2
                y_tl = y[tm]
                segs = _fast_segs(y_tl)
                eval_curve_and_rules(meta, mod, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, sd, rows)
                done.add((ds, ch, sd, mod))
                print(f"  [{mod} s={sd}] {ds}:{ch} done in {time.perf_counter() - t_m:.1f}s", flush=True)

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R8-PRO-EXT S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
