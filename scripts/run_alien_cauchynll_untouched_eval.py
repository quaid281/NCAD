#!/usr/bin/env python3
"""Pre-Registered Untouched Generalization Test for Unified Cauchy-NLL (nu=1.0).

Locked strictly from Dev-19 ([INV-FROZEN-DEV-ONLY], zero tuning on evaluation suites):
  - Head A: Resolvent_L2 (canonical Eq. 5 damped filter, F=0)
  - Head B: CoordDamp_CauchyNLL (nu=1.0, O(K), exact scalar resolvent damping
            u_{t,k}^2 = [var_k / (var_k + delta)^2] * (d_{t,k} - mu_{d,k})^2,
            s_t = sum_k log(1 + u_{t,k}^2), delta = max(0.02, 0.05 * median(var_k > 0)))

Evaluates three untouched suites across 9 independent datasets:
  1. Pooled-35 (35 Main-118 streams: Daphnet, Exathlon, GECCO, OPPORTUNITY, PSM, SMD)
  2. Contextual-15 (15 pure contextual Main-118 SMAP/MSL streams, incl. 4 masked failures)
  3. External HAI 22.04 (K=86, 4 test files, 58 pooled attacks, 3 seeds)

Outputs:
  - reports/alien_cauchynll_untouched_m118.{csv,json}
  - reports/alien_cauchynll_untouched_hai.{csv,json}
"""

from __future__ import annotations

import argparse
import gc
import json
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
from src.models.alien_btsp_variants import CauchyGateBTSP
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP,
    OnlineLOO_NLMS,
    OnlineLOO_RLS,
    _delta_fwp_rollout_numba,
    _to_asinh,
)

from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _evaluate_arm_on_tests,
    build_hai_5block_split,
)
from scripts.run_btsp_t3_reruns import _split_p35_streams
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)

OUT_M118_CSV = ROOT / "reports" / "alien_cauchynll_untouched_m118.csv"
OUT_M118_JSON = ROOT / "reports" / "alien_cauchynll_untouched_m118.json"
OUT_HAI_CSV = ROOT / "reports" / "alien_cauchynll_untouched_hai.csv"
OUT_HAI_JSON = ROOT / "reports" / "alien_cauchynll_untouched_hai.json"
NASA_MANIFEST = ROOT / "reports" / "smap_msl_class_manifest.csv"

SEEDS: tuple[int, ...] = (42, 123, 456)
M118_PREDICTORS: tuple[str, ...] = (
    "Online LOO NLMS",
    "Delta-Rule Control",
    "CA-NeuralBTSP",
    "CauchyGateBTSP",
)
HAI_PREDICTORS: tuple[str, ...] = (
    "Online LOO NLMS",
    "Online LOO RLS",
    "Delta-Rule Control",
    "NeuralBTSP",
    "CA-NeuralBTSP",
    "CauchyGateBTSP",
)
HEADS: tuple[str, ...] = ("Resolvent_L2", "CoordDamp_CauchyNLL")
FAILING_CTX_STREAMS = frozenset(("MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3"))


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
    # Scalar resolvent weight: var_k / (var_k + delta)^2 (zero on constant channels; 1/var_k on active)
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


def _extract_residuals(
    pname: str,
    k_ch: int,
    sd: int,
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    blocks: dict[str, np.ndarray],
    p1_master: TwoPopNeuralBTSPModel | None,
    p2_dev: torch.device,
) -> tuple[dict[str, np.ndarray], float]:
    """Fit one predictor using shared Phase-1 and return causal [T, K] residuals + max_w."""
    all_blks = {"sel": sel_w, "q": q_w, **blocks}
    if pname in ("Online LOO NLMS", "Online LOO RLS"):
        cls = OnlineLOO_NLMS if pname == "Online LOO NLMS" else OnlineLOO_RLS
        mdl = cls(input_dim=k_ch)
        mdl.fit(tr_w, sel_w, q_w)
        out, max_w = {}, 0.0
        for bk, bw in all_blks.items():
            if len(bw) == 0:
                out[bk] = np.zeros((0, k_ch), dtype=np.float64)
            else:
                y_s = _to_asinh(bw[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_)
                out[bk], mw = mdl._run_residuals(y_s, mdl.selected_hp_)
                if bk not in ("sel", "q"):
                    max_w = max(max_w, float(mw))
        return out, max_w

    assert p1_master is not None
    if pname == "Delta-Rule Control":
        mdl = NeuralDeltaFWP(input_dim=k_ch)
        mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        eta_v, rho_v = mdl._eta_rho_float()
        out, max_w = {}, 0.0
        for bk, bw in all_blks.items():
            if len(bw) == 0:
                out[bk] = np.zeros((0, k_ch), dtype=np.float64)
            else:
                ye, yb, ph = mdl.backbone._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                out[bk], mw = _delta_fwp_rollout_numba(ye, yb, ph, eta_v, rho_v)
                if bk not in ("sel", "q"):
                    max_w = max(max_w, float(mw))
        return out, max_w

    if pname == "NeuralBTSP":
        mdl = TwoPopNeuralBTSPModel(input_dim=k_ch)
        snap = {k: v.detach().cpu().clone() for k, v in p1_master.state_dict().items()}
        mdl.to(p2_dev)
        mdl.load_state_dict({k: v.to(p2_dev) for k, v in snap.items()})
        mdl.x_mu_, mdl.x_sd_ = p1_master.x_mu_.copy(), p1_master.x_sd_.copy()
        mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=0, p2_epochs=45, seed=sd, run_phase1=False)
        out, max_w = {}, 0.0
        for bk, bw in all_blks.items():
            if len(bw) == 0:
                out[bk] = np.zeros((0, k_ch), dtype=np.float64)
            else:
                ye, yb, ph = mdl._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
                r = mdl._rollout_np(ye, yb, ph, enable_plasticity=True)
                out[bk] = r[0]
                if bk not in ("sel", "q"):
                    max_w = max(max_w, float(r[3]))
        return out, max_w

    cls_map = {"CA-NeuralBTSP": CellAutonomousNeuralBTSPModel, "CauchyGateBTSP": CauchyGateBTSP}
    mdl = cls_map[pname](input_dim=k_ch)
    mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    out, max_w = {}, 0.0
    for bk, bw in all_blks.items():
        if len(bw) == 0:
            out[bk] = np.zeros((0, k_ch), dtype=np.float64)
        else:
            ye, yb, ph = mdl.backbone._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
            r = mdl._rollout_np(ye, yb, ph, enable_plasticity=True)
            out[bk] = r[0]
            mw_idx = 6 if pname == "CauchyGateBTSP" else 3
            if bk not in ("sel", "q"):
                max_w = max(max_w, float(r[mw_idx]))
    return out, max_w


def _load_m118_targets() -> list[dict[str, str]]:
    """Return exact 50 untouched Main-118 streams: Pooled-35 + Contextual-15 (disjoint)."""
    targets: list[dict[str, str]] = []
    for sub, ds, ch in _split_p35_streams():
        targets.append({"suite": "Pooled-35", "subcohort": sub, "dataset": ds, "channel": ch, "stream": f"{ds}:{ch}"})
    nasa = pd.read_csv(NASA_MANIFEST)
    ctx = nasa[nasa["post_warmup_class"] == "contextual"].sort_values("stream")
    for rec in ctx.to_dict(orient="records"):
        targets.append({
            "suite": "Contextual-15",
            "subcohort": "ctx_failing4" if rec["stream"] in FAILING_CTX_STREAMS else "ctx_other11",
            "dataset": str(rec["dataset"]),
            "channel": str(rec["chan_id"]),
            "stream": str(rec["stream"]),
        })
    assert len(targets) == 50, f"Expected 50 streams, got {len(targets)}"
    return targets


def _eval_m118_scores(
    cal_r: np.ndarray, hold_r: np.ndarray, te_r: np.ndarray,
    len_va: int, len_test: int, y_tl: np.ndarray, segs: list[tuple[int, int]],
    pos: np.ndarray, nom: np.ndarray,
) -> dict[str, float]:
    cal_s, hold_s, te_s = _to_trailing_points(cal_r, hold_r, te_r, len_va, len_test)
    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)
    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "pauc5": float(pauc["exact_pauc_05"]),
        "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]),
        "event_rec": float(er),
        "point_f1": f1,
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
    }


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = a - b
    mean_d = float(np.mean(diff))
    if np.all(np.abs(diff) < 1e-12):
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


def run_m118_shard(shard_idx: int, num_shards: int) -> None:
    t0 = time.perf_counter()
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    all_targets = _load_m118_targets()
    targets = [t for i, t in enumerate(all_targets) if i % num_shards == shard_idx] if num_shards > 1 else all_targets
    out_csv = OUT_M118_CSV if num_shards <= 1 else OUT_M118_CSV.with_name(f"{OUT_M118_CSV.stem}_shard{shard_idx}.csv")
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(targets, start=1):
        suite, sub, ds, ch, s_key = rec["suite"], rec["subcohort"], rec["dataset"], rec["channel"], rec["stream"]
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

        nlms_res, nlms_mw = _extract_residuals("Online LOO NLMS", k_ch, 42, tr_w, sel_w, q_w, eval_blks, None, p2_dev)
        nlms_st = _fit_two_heads(nlms_res["sel"], nlms_res["q"])

        for sd in SEEDS:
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

            for pname in M118_PREDICTORS:
                if pname == "Online LOO NLMS":
                    res_map, st_map, mw = nlms_res, nlms_st, nlms_mw
                else:
                    res_map, mw = _extract_residuals(pname, k_ch, sd, tr_w, sel_w, q_w, eval_blks, p1_master, p2_dev)
                    st_map = _fit_two_heads(res_map["sel"], res_map["q"])
                for head in HEADS:
                    m = _eval_m118_scores(
                        _apply_head(res_map["cal"], st_map, head),
                        _apply_head(res_map["hold"], st_map, head),
                        _apply_head(res_map["te"], st_map, head),
                        len_va, len_test, y_tl, segs, pos, nom,
                    )
                    rows.append({
                        "suite": suite, "subcohort": sub, "dataset": ds, "stream": s_key,
                        "seed": sd, "predictor": pname, "head": head,
                        "max_w": float(mw), "p1_val_mse": float(p1_val_mse), **m,
                    })
            del p1_master
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[m118 sh{shard_idx} {idx:02d}/{len(targets):02d}] {suite:13s} {s_key:26s} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if num_shards <= 1:
        merge_m118()


def merge_m118() -> None:
    shards = sorted(OUT_M118_CSV.parent.glob(f"{OUT_M118_CSV.stem}_shard*.csv"))
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True) if shards else pd.read_csv(OUT_M118_CSV)
    df = df.drop_duplicates(subset=["suite", "stream", "seed", "predictor", "head"], keep="last")
    atomic_write_csv(df, OUT_M118_CSV)
    for p in shards:
        p.unlink(missing_ok=True)

    ps = df.groupby(["suite", "subcohort", "dataset", "stream", "predictor", "head"], as_index=False)[
        ["pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr", "max_w"]
    ].mean()

    summary: dict[str, Any] = {}
    for suite_name in ("Pooled-35", "Contextual-15"):
        sub = ps[ps["suite"] == suite_name]
        rows_s = []
        for (p, h), g in sub.groupby(["predictor", "head"], sort=False):
            mac = g.groupby("dataset")[["pauc5", "pauc1", "early64", "test_fpr"]].mean().mean()
            rec = {
                "predictor": p, "head": h,
                "pauc5": float(g["pauc5"].mean()), "mac5": float(mac["pauc5"]),
                "pauc1": float(g["pauc1"].mean()), "mac1": float(mac["pauc1"]),
                "early64": float(g["early64"].mean()), "event_rec": float(g["event_rec"].mean()),
                "point_f1": float(g["point_f1"].mean()),
                "test_fpr": float(g["test_fpr"].mean()), "hold_fpr": float(g["hold_fpr"].mean()),
                "max_w": float(g["max_w"].mean()),
            }
            if suite_name == "Contextual-15":
                f4 = g[g["subcohort"] == "ctx_failing4"]
                o11 = g[g["subcohort"] == "ctx_other11"]
                rec["fail4_pauc5"] = float(f4["pauc5"].mean())
                rec["fail4_pauc1"] = float(f4["pauc1"].mean())
                rec["fail4_er"] = float(f4["event_rec"].mean())
                rec["other11_pauc5"] = float(o11["pauc5"].mean())
            rows_s.append(rec)

        def _v(p: str, h: str, col: str) -> np.ndarray:
            return sub[(sub["predictor"] == p) & (sub["head"] == h)].sort_values("stream")[col].to_numpy(dtype=np.float64)

        head_vs_l2 = []
        for p in M118_PREDICTORS:
            rc: dict[str, Any] = {"predictor": p}
            for col in ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr"):
                d, pv = _paired_wilcoxon(_v(p, "CoordDamp_CauchyNLL", col), _v(p, "Resolvent_L2", col))
                rc[f"d_{col}"], rc[f"p_{col}"] = d, pv
            head_vs_l2.append(rc)

        cross_pred = []
        for h in HEADS:
            for cand in ("CauchyGateBTSP", "CA-NeuralBTSP"):
                refs = [r for r in M118_PREDICTORS if r != cand]
                p_raws = {c: [] for c in ("pauc5", "pauc1", "early64", "test_fpr")}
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

        summary[suite_name] = {"table": rows_s, "head_vs_l2": head_vs_l2, "cross_pred": cross_pred}

    atomic_write_json(summary, OUT_M118_JSON)
    for suite_name in ("Pooled-35", "Contextual-15"):
        print(f"\n=== UNTOUCHED {suite_name} (3 seeds, locked nu=1.0) ===")
        print(pd.DataFrame(summary[suite_name]["table"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"--- {suite_name} CoordDamp_CauchyNLL vs Resolvent_L2 ---")
        print(pd.DataFrame(summary[suite_name]["head_vs_l2"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def _score_hai_predictor_streaming(
    pname: str,
    k_ch: int,
    sd: int,
    tr_w: np.ndarray,
    sel_w: np.ndarray,
    q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray],
    p1_master: TwoPopNeuralBTSPModel | None,
    p2_dev: torch.device,
) -> tuple[dict[str, dict[str, np.ndarray]], float]:
    """Fit predictor once on (tr, sel, q), fit heads on (sel, q), then stream each eval block freeing buffers."""
    if pname in ("Online LOO NLMS", "Online LOO RLS"):
        cls = OnlineLOO_NLMS if pname == "Online LOO NLMS" else OnlineLOO_RLS
        mdl = cls(input_dim=k_ch)
        mdl.fit(tr_w, sel_w, q_w)
        r_sel, _ = mdl._run_residuals(_to_asinh(sel_w[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_), mdl.selected_hp_)
        r_q, _ = mdl._run_residuals(_to_asinh(q_w[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_), mdl.selected_hp_)
        st_map = _fit_two_heads(r_sel, r_q)
        del r_sel, r_q
        scores_by_head: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEADS}
        max_w = 0.0
        for bk, bw in eval_blks.items():
            res, mw = mdl._run_residuals(_to_asinh(bw[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_), mdl.selected_hp_)
            max_w = max(max_w, float(mw))
            for h in HEADS:
                scores_by_head[h][bk] = _apply_head(res, st_map, h)
            del res
            gc.collect()
        return scores_by_head, max_w

    assert p1_master is not None
    if pname == "Delta-Rule Control":
        mdl = NeuralDeltaFWP(input_dim=k_ch)
        mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        eta_v, rho_v = mdl._eta_rho_float()
        enc_fn = mdl.backbone._encode_ca3_batched
        roll_fn = lambda ye, yb, ph: _delta_fwp_rollout_numba(ye, yb, ph, eta_v, rho_v)
    elif pname == "NeuralBTSP":
        mdl = TwoPopNeuralBTSPModel(input_dim=k_ch)
        snap = {k: v.detach().cpu().clone() for k, v in p1_master.state_dict().items()}
        mdl.to(p2_dev)
        mdl.load_state_dict({k: v.to(p2_dev) for k, v in snap.items()})
        mdl.x_mu_, mdl.x_sd_ = p1_master.x_mu_.copy(), p1_master.x_sd_.copy()
        mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=0, p2_epochs=45, seed=sd, run_phase1=False)
        enc_fn = mdl._encode_ca3_batched
        roll_fn = lambda ye, yb, ph: (lambda r: (r[0], r[3]))(mdl._rollout_np(ye, yb, ph, enable_plasticity=True))
    else:
        cls_map = {"CA-NeuralBTSP": CellAutonomousNeuralBTSPModel, "CauchyGateBTSP": CauchyGateBTSP}
        mdl = cls_map[pname](input_dim=k_ch)
        mdl.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
        enc_fn = mdl.backbone._encode_ca3_batched
        mw_idx = 6 if pname == "CauchyGateBTSP" else 3
        roll_fn = lambda ye, yb, ph: (lambda r: (r[0], r[mw_idx]))(mdl._rollout_np(ye, yb, ph, enable_plasticity=True))

    # Fit heads on (sel, q)
    r_sel, _ = roll_fn(*enc_fn(sel_w[:, -1, :].astype(np.float32, copy=False)))
    r_q, _ = roll_fn(*enc_fn(q_w[:, -1, :].astype(np.float32, copy=False)))
    st_map = _fit_two_heads(r_sel, r_q)
    del r_sel, r_q
    gc.collect()

    scores_by_head = {h: {} for h in HEADS}
    max_w = 0.0
    for bk, bw in eval_blks.items():
        ye, yb, ph = enc_fn(bw[:, -1, :].astype(np.float32, copy=False))
        res, mw = roll_fn(ye, yb, ph)
        del ye, yb, ph
        max_w = max(max_w, float(mw))
        for h in HEADS:
            scores_by_head[h][bk] = _apply_head(res, st_map, h)
        del res
        gc.collect()
    return scores_by_head, max_w


def run_hai() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(HAI_DATA_DIR, cfg)
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    k_ch = int(split["k_channels"])
    tr_w, sel_w, q_w = split["tr_w"], split["sel_w"], split["q_w"]
    eval_blks = {"cal": split["cal_w"], "hold": split["hold_w"], **{td["name"]: td["te_w"] for td in split["tests"]}}

    all_rows: list[dict[str, Any]] = []
    # Deterministic classical predictors once (scored & discarded immediately to keep RAM low)
    for pname in ("Online LOO NLMS", "Online LOO RLS"):
        tp = time.perf_counter()
        sc_by_head, mw = _score_hai_predictor_streaming(pname, k_ch, 42, tr_w, sel_w, q_w, eval_blks, None, p2_dev)
        for sd in SEEDS:
            for head in HEADS:
                cal_sc = sc_by_head[head]["cal"]
                hold_sc = sc_by_head[head]["hold"]
                te_scs = {td["name"]: sc_by_head[head][td["name"]] for td in split["tests"]}
                rows_arm = _evaluate_arm_on_tests(f"{pname}__{head}", sd, cal_sc, hold_sc, te_scs, split, {"max_abs_w": float(mw), "p1_val_mse": float("nan")}, gain_floor=0.0)
                for r in rows_arm:
                    r["predictor"], r["head"] = pname, head
                all_rows.extend(rows_arm)
        del sc_by_head
        gc.collect()
        atomic_write_csv(pd.DataFrame(all_rows), OUT_HAI_CSV)
        print(f"[HAI] {pname} done & checkpointed ({time.perf_counter()-tp:.1f}s)", flush=True)

    for sd in SEEDS:
        ts = time.perf_counter()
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
        gc.collect()

        for pname in ("Delta-Rule Control", "NeuralBTSP", "CA-NeuralBTSP", "CauchyGateBTSP"):
            sc_by_head, mw = _score_hai_predictor_streaming(pname, k_ch, sd, tr_w, sel_w, q_w, eval_blks, p1_master, p2_dev)
            for head in HEADS:
                cal_sc = sc_by_head[head]["cal"]
                hold_sc = sc_by_head[head]["hold"]
                te_scs = {td["name"]: sc_by_head[head][td["name"]] for td in split["tests"]}
                rows_arm = _evaluate_arm_on_tests(f"{pname}__{head}", sd, cal_sc, hold_sc, te_scs, split, {"max_abs_w": float(mw), "p1_val_mse": float(p1_val_mse)}, gain_floor=0.0)
                for r in rows_arm:
                    r["predictor"], r["head"] = pname, head
                all_rows.extend(rows_arm)
            del sc_by_head
            gc.collect()
            atomic_write_csv(pd.DataFrame(all_rows), OUT_HAI_CSV)
        del p1_master
        gc.collect()
        print(f"[HAI] seed={sd} done ({time.perf_counter()-ts:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    atomic_write_csv(df, OUT_HAI_CSV)
    p58 = df[df["scope"] == "pooled_58"]
    agg = p58.groupby(["predictor", "head"], as_index=False)[
        ["exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "n_detected", "f1", "test_fpr", "hold_fpr", "mean_delay", "max_abs_w"]
    ].mean()
    atomic_write_json({"elapsed_s": float(time.perf_counter() - t0), "pooled_58": agg.to_dict(orient="records")}, OUT_HAI_JSON)
    print("\n=== UNTOUCHED HAI 22.04 (pooled_58, 3 seeds, locked nu=1.0) ===")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("m118", "merge-m118", "hai"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.task == "m118":
        run_m118_shard(args.shard_idx, args.num_shards)
    elif args.task == "merge-m118":
        merge_m118()
    elif args.task == "hai":
        run_hai()


if __name__ == "__main__":
    main()
