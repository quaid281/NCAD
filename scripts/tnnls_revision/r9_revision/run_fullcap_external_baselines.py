#!/usr/bin/env python3
"""R9 Full/Published-Capacity External Baselines (`CATCH` & `Anomaly Transformer`) on 37 Zero-Tuning Streams.

Evaluates full-capacity configurations (`d_model=128, n_heads=8, e_layers=3, d_ff=256`,
up to 4,096 training windows, 20 epochs with patience 5) across all 37 zero-tuning external
archive streams (`SMD`, `Exathlon`, `PSM`, `CreditCard`) x 3 seeds `{42, 123, 456}`.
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series
from scripts.run_laminar_paired_benchmarks import C, S, W, _build_schedule, load_stream
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID
from scripts.tnnls_revision.r9_revision.metrics_r9 import (
    early_and_stratified_er,
    exact_pauc_er,
    pauc_excess_er,
)
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3, _eval_rule_with_chance
from src.models.baselines import CATCH, AnomalyTransformer

_TRAPZ = getattr(np, "trapezoid", np.trapz)
EXT37_DATASETS = {"smd", "exathlon", "psm", "creditcard"}


def _train_eval_catch_fullcap(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 4096, dtype=int)] if len(tr_w) > 4096 else tr_w
    model = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=128, n_heads=8, e_layers=3, d_ff=256, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for ep in range(1, 21):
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
        v_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 64):
                v_losses.append(float(model.compute_loss(val_gpu[i : i + 64]).item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep >= 6:
            no_imp += 1
            if no_imp >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(w), 256):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 256])).float().to(device)
                chunks.append(model.compute_anomaly_scores(b, context_len=C).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w), int(n_params))
    del model, tr_gpu, val_gpu
    return out


def _train_eval_at_fullcap(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 4096, dtype=int)] if len(tr_w) > 4096 else tr_w
    model = AnomalyTransformer(c_in=k_ch, d_model=128, n_heads=8, e_layers=3, d_ff=256, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 32 if len(tr_sub) >= 128 else 16
    tr_gpu = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_gpu = torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device)

    for ep in range(1, 21):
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
        v_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 64):
                vb = val_gpu[i : i + 64]
                rec, _, _ = model(vb)
                v_losses.append(float(F.mse_loss(rec, vb).item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep >= 6:
            no_imp += 1
            if no_imp >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(w), 64):
                b = torch.from_numpy(np.ascontiguousarray(w[i : i + 64])).float().to(device)
                s = model.compute_anomaly_scores(b)[:, C:].mean(dim=-1)
                chunks.append(s.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    out = (_score(va_w), _score(te_w), int(n_params))
    del model, tr_gpu, val_gpu
    return out


def _record_ext_rows(
    meta: dict[str, Any], mod_name: str, ws_pair: tuple[np.ndarray, np.ndarray],
    len_va: int, len_test: int, y: np.ndarray, seed: int, n_params: int, rows: list[dict[str, Any]],
) -> None:
    v_s, t_s, tm = _series(ws_pair, len_va, len_test, "trailing")
    h_s = len(v_s) // 2
    c_, hold_ = v_s[:h_s], v_s[h_s + S :]
    y_tl = y[tm]
    segs = _fast_segs(y_tl)

    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))
    pauc_05, pauc_01 = float("nan"), float("nan")
    if has_both and segs:
        nom = t_s[y_tl == 0]
        peaks = np.array([float(np.max(t_s[a:b])) for a, b in segs], dtype=np.float64)
        xs, ys = [0.0], [0.0]
        for f in FPR_GRID:
            th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
            xs.append(float(f))
            ys.append(float(np.mean(peaks > th_f)))
        xa, ya = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        pauc_05 = float(_TRAPZ(ya[: int(np.searchsorted(xa, 0.05)) + 1], xa[: int(np.searchsorted(xa, 0.05)) + 1]) / 0.05)
        pauc_01 = float(_TRAPZ(ya[: int(np.searchsorted(xa, 0.01)) + 1], xa[: int(np.searchsorted(xa, 0.01)) + 1]) / 0.01)

    ex = exact_pauc_er(t_s, y_tl, segs, randomized_ties=False)
    exc_p = pauc_excess_er(t_s, y_tl, segs, n_shifts=200, seed=seed)

    for rule_name, th in (("SPOT", float(thresholds(c_)[0]["SPOT"])), ("cal0.005", _rate_threshold(c_, 0.005))):
        res = _eval_rule_with_chance(c_, hold_, t_s, y_tl, th, segs, True, seed)
        early = early_and_stratified_er(t_s, y_tl, segs, th)
        rows.append({
            **meta, "model": mod_name, "rule": rule_name, "params": n_params,
            "pauc_er_05": pauc_05, "pauc_er_01": pauc_01,
            **res, **ex, **exc_p, **early,
        })


def _measure_fullcap_footprint() -> list[dict[str, Any]]:
    """Measure trainable parameters and per-window CPU/GPU latency at K=25, 38."""
    out: list[dict[str, Any]] = []
    devs: list[tuple[str, torch.device, int]] = [("cpu_1thread", torch.device("cpu"), 1)]
    if torch.cuda.is_available():
        devs.append(("gpu_cuda_b64", torch.device("cuda"), 64))
    prev_th = torch.get_num_threads()
    try:
        for dlabel, dev, bsz in devs:
            if dev.type == "cpu":
                torch.set_num_threads(1)
            for k_ch in (25, 38):
                for mname, builder in (
                    ("CATCH_FullCap", lambda kc: CATCH(kc, W, 16, 128, 8, 3, 256, 0.05)),
                    ("CATCH_RedCap", lambda kc: CATCH(kc, W, 16, 48, 4, 2, 96, 0.05)),
                    ("AT_FullCap", lambda kc: AnomalyTransformer(kc, 128, 8, 3, 256, 0.05)),
                    ("AT_RedCap", lambda kc: AnomalyTransformer(kc, 48, 4, 2, 96, 0.05)),
                ):
                    m = builder(k_ch).to(dev).eval()
                    n_p = sum(p.numel() for p in m.parameters())
                    xb = torch.randn(bsz, W, k_ch, device=dev)
                    with torch.inference_mode():
                        for _ in range(5):
                            _ = m.compute_anomaly_scores(xb) if "AT" in mname else m.compute_anomaly_scores(xb, context_len=C)
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        t0 = time.perf_counter()
                        n_it = 30 if dev.type == "cuda" else 20
                        for _ in range(n_it):
                            _ = m.compute_anomaly_scores(xb) if "AT" in mname else m.compute_anomaly_scores(xb, context_len=C)
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        ms = 1000.0 * (time.perf_counter() - t0) / (n_it * bsz)
                    out.append({"device": dlabel, "k_channels": k_ch, "model": mname, "params": n_p, "ms_per_win": round(ms, 4)})
                    del m, xb
    finally:
        torch.set_num_threads(prev_th)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--out-csv", type=str, default="reports/r9_fullcap_ext37.csv")
    args = ap.parse_args()

    out_csv = ROOT / args.out_csv
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r["rule"] == "cal0.005"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [
        it for it in _build_schedule("tier2_141_5block")
        if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS and it[0].lower() in EXT37_DATASETS
    ]
    if args.max_streams == 0:
        assert len(sched) == 37, f"Expected 37 external zero-tune streams, got {len(sched)}"
    else:
        sched = sched[: args.max_streams]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        ch_s = str(ch)
        if all((ds, ch_s, sd, m) in done for sd in SEEDS_3 for m in ("CATCH_FullCap", "AnomalyTransformer_FullCap")):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        k_ch, t_nom = int(train.shape[1]), int(len(train))

        for sd in SEEDS_3:
            meta = {"dataset": ds, "channel": ch_s, "k_channels": k_ch, "t_nom": t_nom, "seed": sd}
            for mname, fn in (("CATCH_FullCap", _train_eval_catch_fullcap), ("AnomalyTransformer_FullCap", _train_eval_at_fullcap)):
                if (ds, ch_s, sd, mname) in done:
                    continue
                va_s, te_s, np_cnt = fn(tr_w, val_mon_w, va_w, te_w, k_ch, sd, device)
                _record_ext_rows(meta, mname, (va_s, te_s), len_va, len_test, y, sd, np_cnt, rows)
                done.add((ds, ch_s, sd, mname))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[R9-EXT37 {idx:2d}/{len(sched)}] {ds}:{ch_s} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if args.max_streams == 0:
        fp_rows = _measure_fullcap_footprint()
        atomic_write_json({"footprint": fp_rows}, ROOT / "reports/r9_fullcap_footprint.json")


if __name__ == "__main__":
    main()
