#!/usr/bin/env python3
"""Strict Dev-19 Falsification Ablation for Concept 3: Directed Command-Modulated FiLM BTSP.

Evaluates two neural variants and one input-matched classical control on the exact
19 Dev-19 streams x 3 seeds {42, 123, 456} under [INV-FROZEN-DEV-ONLY], scoring each
model with BOTH canonical Resolvent (F=0) and Coord. Cauchy NLL (nu=1) on the exact
same causal rollout:
  - Arm 3a: FiLM-Cmd-CA-BTSP (Resolvent & CauchyNLL)
  - Arm 3b: Directed-FiLM-CA-BTSP (Resolvent & CauchyNLL)
  - Classical Control: Directed-CmdEMA-NLMS (Resolvent & CauchyNLL)

Outputs:
  - reports/alien_cmd_film_dev19.csv
  - reports/alien_cmd_film_dev19.json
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
import src.models  # noqa: F401
from src.models.alien_command.directed_film_btsp import (
    DirectedCmdEMA_NLMS,
    DirectedFiLMCABTSP,
    FiLMCmdCABTSP,
    apply_scoring_head,
    detect_binary_channels,
)
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import _training_tail

from scripts.run_alien_btsp_dev19_pilot import (
    DEFAULT_P1_CACHE,
    _get_or_fit_phase1,
    _load_dev19_streams,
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

PILOT_CSV = ROOT / "reports" / "alien_btsp_dev19_pilot.csv"
STT_CSV = ROOT / "reports" / "alien_student_t_ablation_dev19.csv"
OUT_CSV = ROOT / "reports" / "alien_cmd_film_dev19.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_film_dev19.json"

SEEDS: tuple[int, ...] = (42, 123, 456)
HEADS: tuple[str, ...] = ("Resolvent", "CauchyNLL")
SPACECRAFT_DATASETS: frozenset[str] = frozenset(("SMAP", "MSL"))
CORE_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr",
)
AUX_METRICS: tuple[str, ...] = (
    "max_w", "fit_s", "score_s", "ms_per_step", "n_params", "param_overhead",
)
ARM_ORDER: tuple[str, ...] = (
    "FiLM-Cmd-CA-BTSP (Resolvent)",
    "FiLM-Cmd-CA-BTSP (CauchyNLL)",
    "Directed-FiLM-CA-BTSP (Resolvent)",
    "Directed-FiLM-CA-BTSP (CauchyNLL)",
    "Directed-CmdEMA-NLMS (Resolvent)",
    "Directed-CmdEMA-NLMS (CauchyNLL)",
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def verify_causality_and_invariants() -> dict[str, Any]:
    """Run strict causality (+100 future shock), zero-self-leakage, identity, and weight-bound checks."""
    rng = np.random.default_rng(42)
    n_steps, k_ch = 200, 7
    x = np.zeros((n_steps, k_ch), dtype=np.float32)
    x[:, :3] = rng.normal(0.0, 1.0, size=(n_steps, 3))
    x[:, 3:6] = rng.integers(0, 2, size=(n_steps, 3)).astype(np.float32)
    x[:, 6] = 0.0
    bm = detect_binary_channels(x)
    assert bm.tolist() == [False, False, False, True, True, True, True]

    # Identity when |B| == 0 or |F| == 0 and at W_film=0, b_film=0 init
    m_nobin = FiLMCmdCABTSP(input_dim=k_ch, d_node=8, d_ca3=12, bin_mask=np.zeros(k_ch, dtype=bool))
    assert not m_nobin.is_film_active and m_nobin.param_overhead() == 0
    m_allbin = DirectedFiLMCABTSP(input_dim=k_ch, d_node=8, d_ca3=12, bin_mask=np.ones(k_ch, dtype=bool))
    assert not m_allbin.is_film_active and m_allbin.param_overhead() == 0

    m_init = FiLMCmdCABTSP(input_dim=k_ch, d_node=8, d_ca3=12, bin_mask=bm)
    x_t = torch.from_numpy(x[:32]).unsqueeze(0)
    _, yb0, ph0 = m_init.backbone.encode_ca3(x_t)
    _, yb1, ph1 = m_init.encode_ca3(x_t)
    init_phi_diff = float(torch.max(torch.abs(ph1 - ph0)).item())
    init_yb_diff = float(torch.max(torch.abs(yb1 - yb0)).item())
    assert init_phi_diff == 0.0 and init_yb_diff == 0.0

    wins = np.stack([x[i : i + 16] for i in range(n_steps - 16)], axis=0)
    tr_w, sel_w, q_w, te_w = wins[:80], wins[80:120], wins[120:150], wins[150:]
    t0 = 15
    te_pert = te_w.copy()
    te_pert[t0 + 1 :, :, :] += 100.0

    report: dict[str, Any] = {
        "init_identity_phi_diff": init_phi_diff,
        "init_identity_yb_diff": init_yb_diff,
        "no_bin_param_overhead": m_nobin.param_overhead(),
        "all_bin_param_overhead": m_allbin.param_overhead(),
        "models": {},
    }

    for label, cls in (("FiLM-Cmd-CA-BTSP", FiLMCmdCABTSP), ("Directed-FiLM-CA-BTSP", DirectedFiLMCABTSP)):
        mdl = cls(input_dim=k_ch, d_node=8, d_ca3=12)
        mdl.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p1_epochs=5, p2_epochs=5, seed=42)
        assert float(torch.max(torch.abs(torch.diag(mdl.backbone.off_diag))).item()) == 0.0

        # Exact Jacobian zero self-leakage, zero future leakage, and Arm 3b F->B isolation
        x_jac = torch.randn(1, 10, k_ch, requires_grad=True)
        _, yb_j, _ = mdl.encode_ca3(x_jac)
        max_self_grad, max_fut_grad, max_f_to_b_grad = 0.0, 0.0, 0.0
        for k in range(k_ch):
            g = torch.autograd.grad(yb_j[0, 5, k], x_jac, retain_graph=True)[0][0]
            max_self_grad = max(max_self_grad, float(g[5, k].abs().item()))
            max_fut_grad = max(max_fut_grad, float(g[6:].abs().max().item()))
            if label == "Directed-FiLM-CA-BTSP" and bm[k]:
                max_f_to_b_grad = max(max_f_to_b_grad, float(g[:, ~bm].abs().max().item()))
        assert max_self_grad == 0.0 and max_fut_grad == 0.0
        if label == "Directed-FiLM-CA-BTSP":
            assert max_f_to_b_grad == 0.0

        sc_base, _ = mdl.score_block_both(te_w, enable_plasticity=True)
        sc_pert, info_p = mdl.score_block_both(te_pert, enable_plasticity=True)
        diffs = {h: float(np.max(np.abs(sc_base[h][: t0 + 1] - sc_pert[h][: t0 + 1]))) for h in HEADS}
        assert all(d == 0.0 for d in diffs.values()), f"Causality failure on {label}: {diffs}"
        assert info_p["max_abs_w"] <= 2.5 + 1e-9, f"Weight bound exceeded: {info_p['max_abs_w']}"
        report["models"][label] = {
            "causality_max_diff": diffs,
            "max_self_grad": max_self_grad,
            "max_future_grad": max_fut_grad,
            "max_f_to_b_grad": max_f_to_b_grad,
            "max_abs_w_under_shock": float(info_p["max_abs_w"]),
            "passed": True,
        }

    nlms = DirectedCmdEMA_NLMS(input_dim=k_ch)
    nlms.fit(tr_w, sel_w, q_w)
    sc_nb, _ = nlms.score_block_both(te_w)
    sc_np, _ = nlms.score_block_both(te_pert)
    nlms_diffs = {h: float(np.max(np.abs(sc_nb[h][: t0 + 1] - sc_np[h][: t0 + 1]))) for h in HEADS}
    assert all(d == 0.0 for d in nlms_diffs.values()), f"Causality failure on NLMS: {nlms_diffs}"
    report["models"]["Directed-CmdEMA-NLMS"] = {"causality_max_diff": nlms_diffs, "passed": True}
    report["all_passed"] = True
    return report


def _score_neural_both_heads(
    model: FiLMCmdCABTSP | DirectedFiLMCABTSP,
    eval_blks: dict[str, np.ndarray],
    score_dev: torch.device,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]]]:
    """Score (cal, hold, te) under Resolvent and CauchyNLL on the exact same causal rollout."""
    model.to(score_dev)
    model.eval()
    raw: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEADS}
    max_w_all, mean_g_te = 0.0, 0.0
    score_s = {h: 0.0 for h in HEADS}
    te_score_s = {h: 0.0 for h in HEADS}
    st = model._dual_pl
    assert st is not None

    with torch.inference_mode():
        for bk in ("cal", "hold", "te"):
            bw = eval_blks[bk]
            if len(bw) == 0:
                for h in HEADS:
                    raw[h][bk] = np.zeros(0, dtype=np.float32)
                continue
            _sync_cuda(score_dev)
            t0 = time.perf_counter()
            x_raw = bw[:, -1, :].astype(np.float32, copy=False)
            ye, yb, ph = model._encode_ca3_batched(x_raw)
            d_eff, _, _, max_w, mean_g = model._rollout_np(ye, yb, ph, enable_plasticity=True)
            _sync_cuda(score_dev)
            dt_roll = time.perf_counter() - t0
            mw = float(max_w)
            max_w_all = max(max_w_all, mw) if np.isfinite(mw) else float("inf")
            if bk == "te":
                mean_g_te = float(mean_g)

            for h in HEADS:
                th0 = time.perf_counter()
                raw[h][bk] = apply_scoring_head(d_eff, st, h)
                dt_tot = dt_roll + (time.perf_counter() - th0)
                score_s[h] += dt_tot
                if bk == "te":
                    te_score_s[h] = dt_tot

    diags = {
        h: {
            "max_w": max_w_all,
            "mean_plat_gate": mean_g_te,
            "score_s": score_s[h],
            "te_score_s": te_score_s[h],
        }
        for h in HEADS
    }
    return raw, diags


def _score_nlms_both_heads(
    model: DirectedCmdEMA_NLMS,
    eval_blks: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]]]:
    """Score (cal, hold, te) under Resolvent and CauchyNLL on the exact same NLMS rollout."""
    raw: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEADS}
    max_w_all = 0.0
    score_s = {h: 0.0 for h in HEADS}
    te_score_s = {h: 0.0 for h in HEADS}
    st = model._dual
    assert st is not None and model.x_mu_ is not None and model.x_sd_ is not None

    from src.models.online_adaptive_baselines import _to_asinh

    for bk in ("cal", "hold", "te"):
        bw = eval_blks[bk]
        if len(bw) == 0:
            for h in HEADS:
                raw[h][bk] = np.zeros(0, dtype=np.float32)
            continue
        t0 = time.perf_counter()
        y_seq = _to_asinh(bw[:, -1, :], model.x_mu_, model.x_sd_)
        res, mw = model._run_residuals(y_seq, model.selected_mu_)
        dt_roll = time.perf_counter() - t0
        max_w_all = max(max_w_all, float(mw))
        for h in HEADS:
            th0 = time.perf_counter()
            raw[h][bk] = apply_scoring_head(res, st, h)
            dt_tot = dt_roll + (time.perf_counter() - th0)
            score_s[h] += dt_tot
            if bk == "te":
                te_score_s[h] = dt_tot

    diags = {
        h: {
            "max_w": max_w_all,
            "mean_plat_gate": 0.0,
            "score_s": score_s[h],
            "te_score_s": te_score_s[h],
        }
        for h in HEADS
    }
    return raw, diags


def _evaluate_arm(
    arm: str,
    model_variant: str,
    head: str,
    raw: dict[str, np.ndarray],
    len_va: int,
    len_test: int,
    n_te_steps: int,
    meta: dict[str, Any],
    y_tl: np.ndarray,
    segs: list[tuple[int, int]],
    pos: np.ndarray,
    nom: np.ndarray,
    diag: dict[str, float],
) -> dict[str, Any]:
    """Compute canonical strictly causal Dev-19 metrics matching run_alien_btsp_dev19_pilot.py."""
    cal_pt, hold_pt, te_pt = _to_trailing_points(raw["cal"], raw["hold"], raw["te"], len_va, len_test)
    all_pts = np.concatenate([cal_pt, hold_pt, te_pt])
    nonfinite = float(np.mean(~np.isfinite(all_pts))) if len(all_pts) else 0.0
    if nonfinite > 0.0:
        cal_s = np.nan_to_num(cal_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        hold_s = np.nan_to_num(hold_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
        te_s = np.nan_to_num(te_pt, nan=0.0, posinf=1.0e6, neginf=0.0)
    else:
        cal_s, hold_s, te_s = cal_pt, hold_pt, te_pt

    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, _ = _fast_event_stats(segs, pred)

    tp = int(np.sum((pred > 0) & pos))
    fp = int(np.sum((pred > 0) & nom))
    fn = int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    point_f1 = float(2 * tp / denom) if denom > 0 else 0.0
    test_fpr = float(np.mean(pred[nom])) if np.any(nom) else 0.0
    hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else 0.0
    ms_per_step = 1000.0 * float(diag["te_score_s"]) / float(max(n_te_steps, 1))

    return {
        **meta,
        "arm": arm,
        "model_variant": model_variant,
        "head": head,
        "pauc5": float(pauc["exact_pauc_05"]),
        "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]),
        "early64_er_op": float(strat["early64_er_op"]),
        "event_rec": float(er),
        "point_f1": point_f1,
        "test_fpr": test_fpr,
        "hold_fpr": hold_fpr,
        "max_w": float(diag["max_w"]),
        "fit_s": float(diag["fit_s"]),
        "score_s": float(diag["score_s"]),
        "te_score_s": float(diag["te_score_s"]),
        "ms_per_step": ms_per_step,
        "p1_val_mse": float(diag["p1_val_mse"]),
        "p2_meta_mse": float(diag["p2_meta_mse"]),
        "learned_eta": float(diag["learned_eta"]),
        "mean_plat_gate": float(diag["mean_plat_gate"]),
        "n_params": float(diag["n_params"]),
        "param_overhead": float(diag["param_overhead"]),
        "nonfinite_rate": nonfinite,
    }


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(np.asarray(pvals, dtype=np.float64), kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, float(pvals[int(idx)]) * float(m - rank))
        adj[int(idx)] = min(1.0, running)
    return [float(x) for x in adj]


def _wilcoxon_with_ci(a: np.ndarray, b: np.ndarray, seed: int = 42) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[ok], b[ok]
    if len(aa) < 2:
        return {
            "n_streams": int(len(aa)), "cand_mean": float("nan"), "base_mean": float("nan"),
            "diff_mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "p_raw": 1.0,
        }
    diff = aa - bb
    p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(2000, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "n_streams": int(len(aa)),
        "cand_mean": float(np.mean(aa)),
        "base_mean": float(np.mean(bb)),
        "diff_mean": float(np.mean(diff)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_raw": p_raw,
    }


def _summarize_slice(s_avg: pd.DataFrame, arm_order: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in arm_order:
        g = s_avg[s_avg["arm"] == arm]
        if g.empty:
            continue
        rec: dict[str, Any] = {"arm": arm, "n_streams": int(len(g))}
        for m in CORE_METRICS:
            rec[m] = float(g[m].mean())
        rec["fpr_p95"] = float(np.percentile(g["test_fpr"].to_numpy(dtype=np.float64), 95.0))
        rec["hold_fpr_p95"] = float(np.percentile(g["hold_fpr"].to_numpy(dtype=np.float64), 95.0))
        for ac in AUX_METRICS:
            if ac in g.columns:
                rec[ac] = float(np.nanmean(g[ac].to_numpy(dtype=np.float64)))
        rows.append(rec)
    return rows


def _load_reference_baselines() -> pd.DataFrame:
    pilot = pd.read_csv(PILOT_CSV)
    stt = pd.read_csv(STT_CSV)
    frames = []
    for arm in ("CA-NeuralBTSP", "Online LOO NLMS"):
        sub = pilot[pilot["arm"] == arm][["stream", "dataset", "seed", *CORE_METRICS]].copy()
        sub["arm"] = arm
        frames.append(sub)
    for pred, label in (("CA-NeuralBTSP", "CA-CauchyNLL"), ("Online LOO NLMS", "NLMS-CauchyNLL")):
        sub = stt[
            (stt["predictor"] == pred) & (stt["head"] == "CoordDamp_StT_Fixed") & np.isclose(stt["nu"], 1.0)
        ][["stream", "dataset", "seed", *CORE_METRICS]].copy()
        sub["arm"] = label
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def build_summary_json(
    df: pd.DataFrame,
    causality_report: dict[str, Any],
    stream_manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build complete Dev-19 summary JSON including slice tables, inactive parity, and Wilcoxon tests."""
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    ref_df = _load_reference_baselines()
    ref_avg = ref_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)

    mixed_streams = {r["stream"] for r in stream_manifest if r["film_active"]}
    inactive_streams = {r["stream"] for r in stream_manifest if not r["film_active"]}

    # Verify inactive streams (|B|==0 or |F|==0) match CA-NeuralBTSP baseline
    ca_ref = ref_avg[ref_avg["arm"] == "CA-NeuralBTSP"].set_index("stream")
    inactive_parity: dict[str, dict[str, float]] = {}
    for arm in ("FiLM-Cmd-CA-BTSP (Resolvent)", "Directed-FiLM-CA-BTSP (Resolvent)"):
        cur = s_avg[(s_avg["arm"] == arm) & (s_avg["stream"].isin(inactive_streams))].set_index("stream")
        common = cur.index.intersection(ca_ref.index)
        inactive_parity[arm] = {
            m: float(np.max(np.abs(cur.loc[common, m].to_numpy() - ca_ref.loc[common, m].to_numpy())))
            for m in CORE_METRICS
        }

    comb_avg = pd.concat([ref_avg, s_avg[ref_avg.columns.intersection(s_avg.columns)]], ignore_index=True)
    ref_order = ["CA-NeuralBTSP", "CA-CauchyNLL", "Online LOO NLMS", "NLMS-CauchyNLL"]
    cand_order = [a for a in ARM_ORDER if a in set(s_avg["arm"].unique())]
    full_order = ref_order + cand_order

    slices_data = {
        "all_dev19": s_avg,
        "smap_msl": s_avg[s_avg["dataset"].isin(SPACECRAFT_DATASETS)],
        "non_spacecraft": s_avg[~s_avg["dataset"].isin(SPACECRAFT_DATASETS)],
        "mixed_streams": s_avg[s_avg["stream"].isin(mixed_streams)],
    }
    ref_slices_data = {
        "all_dev19": comb_avg,
        "smap_msl": comb_avg[comb_avg["dataset"].isin(SPACECRAFT_DATASETS)],
        "non_spacecraft": comb_avg[~comb_avg["dataset"].isin(SPACECRAFT_DATASETS)],
        "mixed_streams": comb_avg[comb_avg["stream"].isin(mixed_streams)],
    }

    slice_tables = {sname: _summarize_slice(sdf, cand_order) for sname, sdf in slices_data.items()}
    ref_tables = {sname: _summarize_slice(sdf, full_order) for sname, sdf in ref_slices_data.items()}

    contrasts: dict[str, list[dict[str, Any]]] = {}
    for sname, sdf in ref_slices_data.items():
        s_rows: list[dict[str, Any]] = []
        for ref_arm in ("CA-NeuralBTSP", "CA-CauchyNLL"):
            ref_s = sdf[sdf["arm"] == ref_arm].set_index("stream")
            for metric in ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr"):
                blk: list[dict[str, Any]] = []
                for cand_arm in cand_order:
                    cand_s = sdf[sdf["arm"] == cand_arm].set_index("stream")
                    common = cand_s.index.intersection(ref_s.index)
                    res = _wilcoxon_with_ci(
                        cand_s.loc[common, metric].to_numpy(dtype=np.float64),
                        ref_s.loc[common, metric].to_numpy(dtype=np.float64),
                    )
                    blk.append({"slice": sname, "cand_arm": cand_arm, "ref_arm": ref_arm, "metric": metric, **res})
                for row, ph in zip(blk, _holm_bonferroni([r["p_raw"] for r in blk])):
                    row["p_holm"] = ph
                s_rows.extend(blk)
        contrasts[sname] = s_rows

    core_arr = df[list(CORE_METRICS)].to_numpy(dtype=np.float64)
    return {
        "audit": {
            "cohort": "Dev-19",
            "cohorts_present": sorted(df["cohort"].unique().tolist()),
            "n_rows": int(len(df)),
            "n_streams": int(df["stream"].nunique()),
            "n_mixed_streams": int(len(mixed_streams)),
            "n_inactive_streams": int(len(inactive_streams)),
            "seeds": sorted(int(s) for s in df["seed"].unique()),
            "arms": cand_order,
            "n_nonfinite_core_cells": int(np.sum(~np.isfinite(core_arr))),
            "inactive_stream_parity_vs_ca_resolvent": inactive_parity,
        },
        "causality_and_invariants": causality_report,
        "binary_channel_manifest": stream_manifest,
        "slices": slice_tables,
        "slices_with_baselines": ref_tables,
        "wilcoxon_vs_baselines": contrasts,
    }


def _print_compact_tables(summary: dict[str, Any]) -> None:
    for title, key in (
        ("All Dev-19 (n=19)", "all_dev19"),
        ("SMAP+MSL (n=10)", "smap_msl"),
        ("Non-Spacecraft (n=9)", "non_spacecraft"),
        ("Mixed |B|>0 & |F|>0 Streams (n=10)", "mixed_streams"),
    ):
        print(f"\n=== {title} ===", flush=True)
        print(
            f"{'Arm':34s} | {'pAUC5':>6s} {'pAUC1':>6s} {'E64':>6s} {'ER':>6s} "
            f"{'F1':>6s} {'tFPR%':>6s} {'hFPR%':>6s} {'p95%':>6s}",
            flush=True,
        )
        for r in summary["slices_with_baselines"][key]:
            print(
                f"{r['arm'][:34]:34s} | {r['pauc5']:.4f} {r['pauc1']:.4f} {r['early64']:.4f} "
                f"{r['event_rec']:.4f} {r['point_f1']:.4f} {100.0 * r['test_fpr']:6.2f} "
                f"{100.0 * r['hold_fpr']:6.2f} {100.0 * r['fpr_p95']:6.2f}",
                flush=True,
            )


def run_dev19_film_ablation(
    seeds: tuple[int, ...] = SEEDS,
    out_csv: Path = OUT_CSV,
    out_json: Path = OUT_JSON,
    p1_cache_dir: Path = DEFAULT_P1_CACHE,
    force_rerun: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Concept 3 Dev-19 falsification ablation with atomic per-stream checkpointing."""
    causality_report = verify_causality_and_invariants()
    print("[CAUSALITY & INVARIANTS] ALL PASSED (max future-perturbation diff == 0.0)", flush=True)

    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")
    score_dev = p1_dev

    streams = _load_dev19_streams()
    rows: list[dict[str, Any]] = (
        [] if (force_rerun or not out_csv.exists()) else pd.read_csv(out_csv).to_dict(orient="records")
    )
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    stream_manifest: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, rec in enumerate(streams, start=1):
        cohort, ds, ch, s_key = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch = int(train.shape[1])
        n_te_steps = int(len(te_w))
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)

        x_tr = _training_tail(tr_w)
        bin_mask = detect_binary_channels(x_tr)
        n_bin = int(np.sum(bin_mask))
        n_cont = int(k_ch - n_bin)
        film_active = (n_bin > 0) and (n_cont > 0)
        base_params = int(CellAutonomousNeuralBTSPModel(input_dim=k_ch).param_count())
        film_overhead = int((n_bin * 24 + 24) if film_active else 0)
        stream_manifest.append({
            "dataset": ds,
            "stream": s_key,
            "k_channels": k_ch,
            "n_bin_channels": n_bin,
            "n_cont_channels": n_cont,
            "film_active": film_active,
            "base_params": base_params,
            "param_overhead": film_overhead,
            "total_params": base_params + film_overhead,
        })

        if not any((s_key, sd, a) not in done_keys for sd in seeds for a in ARM_ORDER):
            continue

        # Fit deterministic classical control Directed-CmdEMA-NLMS once per stream
        nlms_arms = ("Directed-CmdEMA-NLMS (Resolvent)", "Directed-CmdEMA-NLMS (CauchyNLL)")
        nlms_cache: tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]]] | None = None
        if any((s_key, sd, a) not in done_keys for sd in seeds for a in nlms_arms):
            tf = time.perf_counter()
            nlms = DirectedCmdEMA_NLMS(input_dim=k_ch)
            tel_n = nlms.fit(tr_w, sel_w, q_w)
            fit_n = time.perf_counter() - tf
            raw_n, diags_n = _score_nlms_both_heads(nlms, eval_blks)
            n_nlms_params = float(
                (k_ch * (k_ch + n_bin) + k_ch) if film_active else (k_ch * k_ch + k_ch)
            )
            for h in HEADS:
                diags_n[h].update({
                    "fit_s": fit_n,
                    "p1_val_mse": float(tel_n["sel_q_mse"]),
                    "p2_meta_mse": float(tel_n["sel_q_mse"]),
                    "learned_eta": float(tel_n["selected_mu"]),
                    "n_params": n_nlms_params,
                    "param_overhead": float(n_cont * n_bin if film_active else 0),
                })
            nlms_cache = (raw_n, diags_n)
            del nlms

        for sd in seeds:
            meta = {
                "cohort": cohort,
                "dataset": ds,
                "channel": ch,
                "stream": s_key,
                "k_channels": k_ch,
                "n_bin_channels": n_bin,
                "n_cont_channels": n_cont,
                "n_test_steps": n_te_steps,
                "seed": sd,
            }

            # Classical control rows
            if nlms_cache is not None:
                raw_n, diags_n = nlms_cache
                for h in HEADS:
                    arm = f"Directed-CmdEMA-NLMS ({h})"
                    if (s_key, sd, arm) not in done_keys:
                        rows.append(_evaluate_arm(
                            arm, "Directed-CmdEMA-NLMS", h, raw_n[h], len_va, len_test,
                            n_te_steps, meta, y_tl, segs, pos, nom, diags_n[h],
                        ))
                        done_keys.add((s_key, sd, arm))

            # Shared cached Phase-1 ONLY when FiLM is inactive (|B|==0 or |F|==0)
            p1_master, p1_sec = None, 0.0
            if not film_active:
                need_neural = any(
                    (s_key, sd, f"{v} ({h})") not in done_keys
                    for v in ("FiLM-Cmd-CA-BTSP", "Directed-FiLM-CA-BTSP")
                    for h in HEADS
                )
                if need_neural:
                    p1_master, _, _, _, _, p1_sec = _get_or_fit_phase1(
                        s_key, k_ch, sd, tr_w, sel_w, p1_dev, p1_cache_dir
                    )

            for variant_name, cls in (
                ("FiLM-Cmd-CA-BTSP", FiLMCmdCABTSP),
                ("Directed-FiLM-CA-BTSP", DirectedFiLMCABTSP),
            ):
                arm_pair = [f"{variant_name} ({h})" for h in HEADS]
                if all((s_key, sd, a) in done_keys for a in arm_pair):
                    continue

                torch.manual_seed(sd)
                np.random.seed(sd)
                _sync_cuda(p1_dev)
                t_fit = time.perf_counter()
                mdl = cls(input_dim=k_ch)
                tel = mdl.fit_two_phase(
                    tr_w, sel_w, q_w, p2_dev,
                    p1_epochs=30, p2_epochs=45, seed=sd,
                    phase1_source=p1_master if not film_active else None,
                    p1_device=p1_dev,
                )
                _sync_cuda(p1_dev)
                fit_s = (p1_sec if not film_active else 0.0) + (time.perf_counter() - t_fit)

                raw_m, diags_m = _score_neural_both_heads(mdl, eval_blks, score_dev)
                for h in HEADS:
                    arm = f"{variant_name} ({h})"
                    if (s_key, sd, arm) not in done_keys:
                        d_h = {
                            **diags_m[h],
                            "fit_s": fit_s,
                            "p1_val_mse": float(tel["p1_val_mse"]),
                            "p2_meta_mse": float(tel["p2_meta_mse"]),
                            "learned_eta": float(tel["learned_eta"]),
                            "n_params": float(tel["n_params"]),
                            "param_overhead": float(tel["param_overhead"]),
                        }
                        rows.append(_evaluate_arm(
                            arm, variant_name, h, raw_m[h], len_va, len_test,
                            n_te_steps, meta, y_tl, segs, pos, nom, d_h,
                        ))
                        done_keys.add((s_key, sd, arm))
                del mdl

            if p1_master is not None:
                del p1_master
            gc.collect()

        df_out = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
        atomic_write_csv(df_out, out_csv)
        s_sub = df_out[df_out["stream"] == s_key].groupby("arm")["pauc5"].mean()
        tag = f"B={n_bin:2d}/F={n_cont:2d}"
        brief = (
            f"3aR={s_sub.get('FiLM-Cmd-CA-BTSP (Resolvent)', float('nan')):.3f} "
            f"3aC={s_sub.get('FiLM-Cmd-CA-BTSP (CauchyNLL)', float('nan')):.3f} "
            f"3bR={s_sub.get('Directed-FiLM-CA-BTSP (Resolvent)', float('nan')):.3f} "
            f"3bC={s_sub.get('Directed-FiLM-CA-BTSP (CauchyNLL)', float('nan')):.3f}"
        )
        print(f"[FILM {idx:2d}/19] {s_key:22s} K={k_ch:2d} ({tag}) | {brief} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_final = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
    atomic_write_csv(df_final, out_csv)
    summary = build_summary_json(df_final, causality_report, stream_manifest)
    atomic_write_json(summary, out_json)
    _print_compact_tables(summary)
    print(f"\nSaved {out_csv} ({len(df_final)} rows) and {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_final, summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dev-19 Falsification Ablation for Concept 3 (Directed FiLM BTSP).")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--p1-cache-dir", type=Path, default=DEFAULT_P1_CACHE)
    ap.add_argument("--force-rerun", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dev19_film_ablation(
        seeds=tuple(int(s) for s in args.seeds),
        out_csv=args.out_csv,
        out_json=args.out_json,
        p1_cache_dir=args.p1_cache_dir,
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()
