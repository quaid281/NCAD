#!/usr/bin/env python3
"""249-Stream Untouched Scale Check: Resolvent_L2 vs Locked CoordDamp_CauchyNLL (nu=1.0).

Evaluates the exact 4 Table-II adaptive models (CA-NeuralBTSP, NeuralBTSP,
Delta-Rule Control, Online LOO NLMS) across Main-118 (n=118) and
Tuning-Excluded-131 (n=131), 3 seeds {42, 123, 456}, with bit-exact shared
Phase-1 checkpoints and shared per-block CA3 encodings (3x faster, streaming
RAM-safe even on 72-ch CICIDS and 520k-step MITDB).

Outputs:
  - reports/cauchynll_scale_main118.{csv,json}
  - reports/cauchynll_scale_te131.{csv,json}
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
from scipy import stats
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    _delta_fwp_rollout_numba,
    _to_asinh,
)

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

MANIFEST_PATH = ROOT / "reports" / "dataset_manifest_282.csv"
SEEDS: tuple[int, ...] = (42, 123, 456)
PREDICTORS: tuple[str, ...] = ("CA-NeuralBTSP", "NeuralBTSP", "Delta-Rule Control", "Online LOO NLMS")
HEADS: tuple[str, ...] = ("Resolvent_L2", "CoordDamp_CauchyNLL")

SUITE_CFG = {
    "main118": ("Archive-118", ROOT / "reports" / "cauchynll_scale_main118.csv", ROOT / "reports" / "cauchynll_scale_main118.json"),
    "te131": ("Prospective-131", ROOT / "reports" / "cauchynll_scale_te131.csv", ROOT / "reports" / "cauchynll_scale_te131.json"),
}


def _fit_two_heads(res_sel: np.ndarray, res_q: np.ndarray) -> dict[str, Any]:
    """Fit frozen Eq. (5) Resolvent_L2 and CoordDamp_CauchyNLL (nu=1.0) on (sel, q)."""
    wh = _build_whitener_from_residuals([res_sel, res_q], gain_floor=0.0)
    parts = [r[min(16, len(r) // 4) :] for r in (res_sel, res_q) if len(r) > 0]
    cat = np.concatenate(parts, axis=0).astype(np.float64)
    mu_d = wh["mu_d"].astype(np.float64)
    c = cat - mu_d[None, :]
    var_ch = np.mean(c * c, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
    delta_ch = float(max(0.02, 0.05 * med_v))
    w_coord = var_ch / ((var_ch + delta_ch) ** 2)
    return {"mu_d": mu_d, "w_d": wh["w_d"].astype(np.float64), "w_coord": w_coord}


def _apply_head(res: np.ndarray, st: dict[str, Any], head: str) -> np.ndarray:
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    c = res.astype(np.float64) - st["mu_d"][None, :]
    if head == "Resolvent_L2":
        return np.linalg.norm(c @ st["w_d"], axis=1).astype(np.float32)
    if head == "CoordDamp_CauchyNLL":
        return np.sum(np.log1p((c * c) * st["w_coord"][None, :]), axis=1).astype(np.float32)
    raise ValueError(f"Unknown head: {head}")


def _eval_scores(
    cal_r: np.ndarray, hold_r: np.ndarray, te_r: np.ndarray,
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]],
    pos: np.ndarray, nom: np.ndarray,
) -> dict[str, float]:
    cal_s, hold_s, te_s = _to_trailing_points(cal_r, hold_r, te_r, len_va, len_test)
    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    test_fpr = float(np.mean(pred[nom])) if np.any(nom) else float("nan")
    hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    if not segs:
        return {
            "pauc5": float("nan"), "pauc1": float("nan"), "early64": float("nan"),
            "event_rec": float("nan"), "point_f1": f1, "test_fpr": test_fpr, "hold_fpr": hold_fpr,
        }
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    return {
        "pauc5": float(pauc["exact_pauc_05"]),
        "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]),
        "event_rec": float(er),
        "point_f1": f1,
        "test_fpr": test_fpr,
        "hold_fpr": hold_fpr,
    }


def _load_suite_streams(suite: str) -> list[dict[str, Any]]:
    cohort_name = SUITE_CFG[suite][0]
    df = pd.read_csv(MANIFEST_PATH)
    sub = df[df["cohort"] == cohort_name].copy()
    # Sort descending by estimated work so round-robin sharding balances heavy & light streams
    sub["_cost"] = (sub["n_train"] + sub["n_test"]) * sub["k_channels"]
    sub = sub.sort_values("_cost", ascending=False).reset_index(drop=True)
    return sub[["dataset", "channel", "stream", "k_channels"]].to_dict(orient="records")


def run_suite_shard(suite: str, shard_idx: int, num_shards: int) -> None:
    t0 = time.perf_counter()
    _, base_csv, _ = SUITE_CFG[suite]
    out_csv = base_csv if num_shards <= 1 else base_csv.with_name(f"{base_csv.stem}_shard{shard_idx}.csv")
    all_streams = _load_suite_streams(suite)
    streams = [s for i, s in enumerate(all_streams) if i % num_shards == shard_idx] if num_shards > 1 else all_streams

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done_streams = {
        s for s, cnt in pd.Series([r["stream"] for r in rows]).value_counts().items()
        if cnt >= len(SEEDS) * len(PREDICTORS) * len(HEADS)
    } if rows else set()

    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")

    for idx, rec in enumerate(streams, start=1):
        ds, ch, s_key = str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        if s_key in done_streams:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        # 1) Deterministic Online LOO NLMS once per stream (streaming block-by-block)
        nlms = OnlineLOO_NLMS(input_dim=k_ch)
        nlms.fit(tr_w, sel_w, q_w)
        r_sel, _ = nlms._run_residuals(_to_asinh(sel_w[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
        r_q, _ = nlms._run_residuals(_to_asinh(q_w[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
        nlms_st = _fit_two_heads(r_sel, r_q)
        del r_sel, r_q
        nlms_sc: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEADS}
        nlms_mw = 0.0
        for bk, bw in eval_blks.items():
            if len(bw) == 0:
                for h in HEADS:
                    nlms_sc[h][bk] = np.zeros(0, dtype=np.float32)
            else:
                res, mw = nlms._run_residuals(_to_asinh(bw[:, -1, :].astype(np.float32, copy=False), nlms.x_mu_, nlms.x_sd_), nlms.selected_hp_)
                nlms_mw = max(nlms_mw, float(mw))
                for h in HEADS:
                    nlms_sc[h][bk] = _apply_head(res, nlms_st, h)
                del res
        nlms_metrics = {
            h: _eval_scores(nlms_sc[h]["cal"], nlms_sc[h]["hold"], nlms_sc[h]["te"], len_va, len_test, y_tl, segs, pos, nom)
            for h in HEADS
        }
        del nlms, nlms_sc

        # 2) Three seeds of shared Phase-1 -> CA-NeuralBTSP, NeuralBTSP, Delta-Rule Control (shared encodings!)
        stream_rows: list[dict[str, Any]] = []
        for sd in SEEDS:
            for h in HEADS:
                stream_rows.append({
                    "suite": suite, "dataset": ds, "stream": s_key, "k_channels": k_ch,
                    "seed": sd, "predictor": "Online LOO NLMS", "head": h,
                    "max_w": float(nlms_mw), "p1_val_mse": float("nan"), **nlms_metrics[h],
                })

            torch.manual_seed(sd); np.random.seed(sd)
            p1_tmp = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_tmp, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
            p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
            p1_master.load_state_dict({k: v.to(p1_dev) for k, v in p1_state.items()})
            p1_master.x_mu_, p1_master.x_sd_ = x_mu.copy(), x_sd.copy()
            p1_master.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
            for p in p1_master.parameters():
                p.requires_grad_(False)
            p1_master.eval()
            del p1_tmp

            # Fit Phase 2 for all 3 neural predictors on CPU using exact shared p1_master
            ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
            ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)

            nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
            nb.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
            nb.x_mu_, nb.x_sd_ = x_mu.copy(), x_sd.copy()
            nb.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=0, p2_epochs=45, seed=sd, run_phase1=False)

            dlt = NeuralDeltaFWP(input_dim=k_ch)
            dlt.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
            dlt_eta, dlt_rho = dlt._eta_rho_float()

            # Encode (sel, q) ONCE on GPU and fit both scoring heads per predictor
            enc_sel = p1_master._encode_ca3_batched(sel_w[:, -1, :].astype(np.float32, copy=False))
            enc_q = p1_master._encode_ca3_batched(q_w[:, -1, :].astype(np.float32, copy=False))
            sts: dict[str, dict[str, Any]] = {}
            sts["CA-NeuralBTSP"] = _fit_two_heads(ca._rollout_np(*enc_sel, True)[0], ca._rollout_np(*enc_q, True)[0])
            sts["NeuralBTSP"] = _fit_two_heads(nb._rollout_np(*enc_sel, True)[0], nb._rollout_np(*enc_q, True)[0])
            sts["Delta-Rule Control"] = _fit_two_heads(
                _delta_fwp_rollout_numba(*enc_sel, dlt_eta, dlt_rho)[0],
                _delta_fwp_rollout_numba(*enc_q, dlt_eta, dlt_rho)[0],
            )
            del enc_sel, enc_q

            # Stream (cal, hold, te) ONE block at a time, encoding ONCE on GPU for all 3 models!
            neural_names = ("CA-NeuralBTSP", "NeuralBTSP", "Delta-Rule Control")
            sc_buf: dict[str, dict[str, dict[str, np.ndarray]]] = {p: {h: {} for h in HEADS} for p in neural_names}
            mw_buf: dict[str, float] = {p: 0.0 for p in neural_names}

            for bk, bw in eval_blks.items():
                if len(bw) == 0:
                    for p in neural_names:
                        for h in HEADS:
                            sc_buf[p][h][bk] = np.zeros(0, dtype=np.float32)
                    continue
                ye, yb, ph = p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                for p in neural_names:
                    if p == "CA-NeuralBTSP":
                        r_out = ca._rollout_np(ye, yb, ph, True)
                        res, mw = r_out[0], float(r_out[3])
                    elif p == "NeuralBTSP":
                        r_out = nb._rollout_np(ye, yb, ph, True)
                        res, mw = r_out[0], float(r_out[3])
                    else:
                        res, mw = _delta_fwp_rollout_numba(ye, yb, ph, dlt_eta, dlt_rho)
                        mw = float(mw)
                    mw_buf[p] = max(mw_buf[p], mw)
                    for h in HEADS:
                        sc_buf[p][h][bk] = _apply_head(res, sts[p], h)
                    del res
                del ye, yb, ph
                gc.collect()

            for p in neural_names:
                for h in HEADS:
                    m = _eval_scores(sc_buf[p][h]["cal"], sc_buf[p][h]["hold"], sc_buf[p][h]["te"], len_va, len_test, y_tl, segs, pos, nom)
                    stream_rows.append({
                        "suite": suite, "dataset": ds, "stream": s_key, "k_channels": k_ch,
                        "seed": sd, "predictor": p, "head": h,
                        "max_w": float(mw_buf[p]), "p1_val_mse": float(p1_val_mse), **m,
                    })
            del ca, nb, dlt, p1_master, sc_buf, sts
            gc.collect()

        rows.extend(stream_rows)
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[{suite} sh{shard_idx} {idx:02d}/{len(streams):02d}] {s_key:26s} K={k_ch:2d} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if num_shards <= 1:
        merge_suite(suite)


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    mean_d = float(np.mean(diff))
    if len(diff) == 0 or np.all(np.abs(diff) < 1e-12):
        return mean_d, 1.0
    _, p = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return mean_d, float(p)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for rk, ix in enumerate(order):
        run = max(run, min(1.0, float(pvals[ix]) * (m - rk)))
        adj[ix] = run
    return [float(x) for x in adj]


def merge_suite(suite: str) -> None:
    _, base_csv, base_json = SUITE_CFG[suite]
    shards = sorted(base_csv.parent.glob(f"{base_csv.stem}_shard*.csv"))
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True) if shards else pd.read_csv(base_csv)
    df = df.drop_duplicates(subset=["suite", "stream", "seed", "predictor", "head"], keep="last")
    atomic_write_csv(df, base_csv)
    for p in shards:
        p.unlink(missing_ok=True)

    ps = df.groupby(["dataset", "stream", "predictor", "head"], as_index=False)[
        ["pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr", "max_w"]
    ].mean()

    table_rows = []
    for (p, h), g in ps.groupby(["predictor", "head"], sort=False):
        mac = g.groupby("dataset")[["pauc5", "pauc1", "early64", "test_fpr"]].mean().mean()
        table_rows.append({
            "predictor": p, "head": h,
            "pauc5": float(g["pauc5"].mean()), "mac5": float(mac["pauc5"]),
            "pauc1": float(g["pauc1"].mean()), "mac1": float(mac["pauc1"]),
            "early64": float(g["early64"].mean()), "event_rec": float(g["event_rec"].mean()),
            "point_f1": float(g["point_f1"].mean()),
            "test_fpr": float(g["test_fpr"].mean()), "p95_fpr": float(np.nanpercentile(g["test_fpr"], 95)),
            "hold_fpr": float(g["hold_fpr"].mean()), "max_w": float(g["max_w"].mean()),
        })

    per_ds = ps.groupby(["dataset", "predictor", "head"], as_index=False)[
        ["pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr"]
    ].mean().to_dict(orient="records")

    def _v(p: str, h: str, col: str) -> np.ndarray:
        return ps[(ps["predictor"] == p) & (ps["head"] == h)].sort_values("stream")[col].to_numpy(dtype=np.float64)

    head_vs_l2 = []
    for p in PREDICTORS:
        rc: dict[str, Any] = {"predictor": p}
        for col in ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr"):
            d, pv = _paired_wilcoxon(_v(p, "CoordDamp_CauchyNLL", col), _v(p, "Resolvent_L2", col))
            rc[f"d_{col}"], rc[f"p_{col}"] = d, pv
        head_vs_l2.append(rc)

    cross_pred = []
    for h in HEADS:
        for cand in ("CA-NeuralBTSP", "NeuralBTSP"):
            refs = ("Delta-Rule Control", "Online LOO NLMS")
            p_raws = {c: [] for c in ("pauc5", "pauc1", "early64", "point_f1", "test_fpr")}
            tmp = []
            for ref in refs:
                rc = {"head": h, "cand": cand, "ref": ref}
                for c in p_raws:
                    d, pv = _paired_wilcoxon(_v(cand, h, c), _v(ref, h, c))
                    rc[f"d_{c}"], rc[f"p_raw_{c}"] = d, pv
                    p_raws[c].append(pv)
                tmp.append(rc)
            for c in p_raws:
                for rc, pa in zip(tmp, _holm(p_raws[c])):
                    rc[f"p_holm_{c}"] = pa
            cross_pred.extend(tmp)

    payload = {
        "suite": suite,
        "n_streams": int(ps["stream"].nunique()),
        "n_rows": int(len(df)),
        "table": table_rows,
        "head_vs_l2": head_vs_l2,
        "cross_pred": cross_pred,
        "per_dataset": per_ds,
    }
    atomic_write_json(payload, base_json)

    print(f"\n=== UNTOUCHED {suite.upper()} (n={ps['stream'].nunique()} streams, 3 seeds, locked nu=1.0) ===")
    print(pd.DataFrame(table_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n--- {suite.upper()}: CoordDamp_CauchyNLL vs Resolvent_L2 (paired Wilcoxon) ---")
    print(pd.DataFrame(head_vs_l2).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n--- {suite.upper()}: Cross-Predictor under SAME Head (Holm m=2) ---")
    print(pd.DataFrame(cross_pred).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "merge"))
    ap.add_argument("--suite", choices=("main118", "te131"), required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.action == "run":
        run_suite_shard(args.suite, args.shard_idx, args.num_shards)
    else:
        merge_suite(args.suite)


if __name__ == "__main__":
    main()
