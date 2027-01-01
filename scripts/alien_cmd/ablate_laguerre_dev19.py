#!/usr/bin/env python3
"""Strict Dev-19 Falsification Ablation for Concept 4: Causal 3-Tap Laguerre Lift.

Evaluates two architectural arms on ``CellAutonomousNeuralBTSPModel`` plus a fair
input-matched classical control across all 19 Dev-19 streams x 3 seeds {42, 123, 456}:
  - Arm 4a: ``Laguerre-Peer-CA-BTSP`` (Resolvent F=0 & Coord. Cauchy NLL)
  - Arm 4b: ``Laguerre-SelfLag-CA-BTSP`` (Resolvent F=0 & Coord. Cauchy NLL)
  - Classical Control: ``Laguerre-SelfLag-NLMS`` (Resolvent F=0 & Coord. Cauchy NLL)

Also executes unit checks (discrete orthonormality, strict +100 future causality,
M_kk == 0 zero-self-leakage) and a seed-42 pole-sensitivity check (a in {0.5, 0.7, 0.85}).

Outputs:
  - reports/alien_cmd_laguerre_dev19.csv
  - reports/alien_cmd_laguerre_dev19.json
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

# Import src.models before scripts.tnnls_revision.* to avoid circular imports.
import src.models  # noqa: F401
from src.models.alien_command.laguerre_lift_btsp import (
    LaguerrePeerCABTSP,
    LaguerreSelfLagCABTSP,
    LaguerreSelfLagNLMS,
    ca_btsp_param_count,
    laguerre_lift_causal,
    verify_laguerre_orthonormality,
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
PILOT_CSV = ROOT / "reports" / "alien_btsp_dev19_pilot.csv"
STUDENT_T_CSV = ROOT / "reports" / "alien_student_t_ablation_dev19.csv"
OUT_CSV = ROOT / "reports" / "alien_cmd_laguerre_dev19.csv"
OUT_JSON = ROOT / "reports" / "alien_cmd_laguerre_dev19.json"

SEEDS: tuple[int, ...] = (42, 123, 456)
DEFAULT_POLE: float = 0.7
POLE_GRID: tuple[float, ...] = (0.5, 0.7, 0.85)
SPACECRAFT_DATASETS: frozenset[str] = frozenset(("SMAP", "MSL"))
HEAD_LABELS: dict[str, str] = {"resolvent": "Resolvent", "cauchy_nll": "CauchyNLL"}
ARM_ORDER: tuple[str, ...] = (
    "Laguerre-Peer-CA-BTSP (Resolvent)",
    "Laguerre-Peer-CA-BTSP (CauchyNLL)",
    "Laguerre-SelfLag-CA-BTSP (Resolvent)",
    "Laguerre-SelfLag-CA-BTSP (CauchyNLL)",
    "Laguerre-SelfLag-NLMS (Resolvent)",
    "Laguerre-SelfLag-NLMS (CauchyNLL)",
)
SUMMARY_METRICS: tuple[str, ...] = (
    "pauc5", "pauc1", "early64", "early64_er_op", "event_rec", "point_f1",
    "test_fpr", "hold_fpr", "max_w", "fit_s", "score_s", "ms_per_step",
)
CONTRAST_METRICS: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr", "hold_fpr")


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_dev19_streams() -> list[dict[str, Any]]:
    """Load strictly the 19 Dev-19 streams from the frozen manifest."""
    df = pd.read_csv(MANIFEST_PATH)
    dev = df[df["cohort"] == "Dev-19"].copy()
    if len(dev) != 19 or set(dev["cohort"].unique()) != {"Dev-19"}:
        raise RuntimeError(f"Expected exactly 19 Dev-19 streams, got {len(dev)}.")
    return dev[["cohort", "dataset", "channel", "stream"]].to_dict(orient="records")


def run_unit_checks() -> dict[str, Any]:
    """Verify discrete orthonormality, strict +100 causality, and M_kk == 0 zero-self-leakage."""
    ortho_errs: dict[str, float] = {}
    for a in POLE_GRID:
        err_np, _ = verify_laguerre_orthonormality(pole=a, horizon=512)
        imp_t = torch.zeros(512, dtype=torch.float64)
        imp_t[0] = 1.0
        h_t = laguerre_lift_causal(imp_t, pole=a)
        err_pt = float(torch.max(torch.abs(h_t.T @ h_t - torch.eye(3, dtype=torch.float64))).item())
        ortho_errs[f"a={a:.2f}_np"] = float(err_np)
        ortho_errs[f"a={a:.2f}_torch"] = float(err_pt)
        if err_np >= 1e-5 or err_pt >= 1e-5:
            raise AssertionError(f"Orthonormality failed for a={a}: np={err_np}, torch={err_pt}")

    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 80, 6))
    x_pert = x.copy()
    t0 = 35
    x_pert[:, t0 + 1 :, :] += 100.0
    l0_np = laguerre_lift_causal(x, pole=DEFAULT_POLE)
    l1_np = laguerre_lift_causal(x_pert, pole=DEFAULT_POLE)
    filter_caus_np = float(np.max(np.abs(l1_np[:, : t0 + 1] - l0_np[:, : t0 + 1])))
    l0_pt = laguerre_lift_causal(torch.from_numpy(x), pole=DEFAULT_POLE)
    l1_pt = laguerre_lift_causal(torch.from_numpy(x_pert), pole=DEFAULT_POLE)
    filter_caus_pt = float(torch.max(torch.abs(l1_pt[:, : t0 + 1] - l0_pt[:, : t0 + 1])).item())
    if filter_caus_np != 0.0 or filter_caus_pt != 0.0:
        raise AssertionError(f"Filter causality failed: np={filter_caus_np}, torch={filter_caus_pt}")

    # Autograd M_kk == 0 zero-self-leakage check
    grad_report: dict[str, dict[str, float]] = {}
    for label, cls in (("Laguerre-Peer-CA-BTSP", LaguerrePeerCABTSP), ("Laguerre-SelfLag-CA-BTSP", LaguerreSelfLagCABTSP)):
        mdl = cls(input_dim=6, pole=DEFAULT_POLE)
        xt = torch.randn(1, 20, 6, requires_grad=True)
        _, _, phi = mdl.encode_ca3(xt)
        grad = torch.autograd.grad(phi[0, 12, 3].sum(), xt)[0][0]
        rec = {
            "future_max_grad": float(grad[13:, :].abs().max().item()),
            "present_self_grad": float(grad[12, 3].abs().item()),
            "past_self_max_grad": float(grad[:12, 3].abs().max().item()),
            "peer_max_grad": float(grad[:13, [0, 1, 2, 4, 5]].abs().max().item()),
        }
        grad_report[label] = rec
        if rec["future_max_grad"] != 0.0 or rec["present_self_grad"] != 0.0:
            raise AssertionError(f"Leakage detected in {label}: {rec}")
        if label == "Laguerre-Peer-CA-BTSP" and rec["past_self_max_grad"] != 0.0:
            raise AssertionError(f"Arm 4a leaked self history: {rec}")
        if label == "Laguerre-SelfLag-CA-BTSP" and rec["past_self_max_grad"] <= 0.0:
            raise AssertionError(f"Arm 4b self-lag has zero gradient: {rec}")

    # End-to-end score_block +100 future causality check on all three model families
    s = rng.normal(size=(240, 6)).astype(np.float32)
    wins = np.stack([s[i : i + 32] for i in range(200)], axis=0)
    tr_w, sel_w, q_w, te_w = wins[:70], wins[70:115], wins[115:160], wins[160:]
    te_pert = te_w.copy()
    te_pert[20:, :, :] += 100.0

    e2e_caus: dict[str, dict[str, float]] = {}
    for label, cls in (("Laguerre-Peer-CA-BTSP", LaguerrePeerCABTSP), ("Laguerre-SelfLag-CA-BTSP", LaguerreSelfLagCABTSP)):
        m = cls(input_dim=6, pole=DEFAULT_POLE)
        m.fit_two_phase(tr_w, sel_w, q_w, torch.device("cpu"), p1_epochs=2, p2_epochs=2, seed=42)
        sc1, info1 = m.score_block_both_heads(te_w)
        sc2, _ = m.score_block_both_heads(te_pert)
        d_res = float(np.max(np.abs(sc1["resolvent"][:20] - sc2["resolvent"][:20])))
        d_cau = float(np.max(np.abs(sc1["cauchy_nll"][:20] - sc2["cauchy_nll"][:20])))
        if d_res != 0.0 or d_cau != 0.0 or info1["max_abs_w"] > 2.5 + 1e-9:
            raise AssertionError(f"E2E check failed for {label}: res={d_res}, cau={d_cau}, max_w={info1['max_abs_w']}")
        e2e_caus[label] = {"resolvent_diff": d_res, "cauchy_nll_diff": d_cau, "max_abs_w": float(info1["max_abs_w"])}

    nlms = LaguerreSelfLagNLMS(input_dim=6, pole=DEFAULT_POLE)
    nlms.fit(tr_w, sel_w, q_w)
    ns1, ninfo1 = nlms.score_block_both_heads(te_w)
    ns2, _ = nlms.score_block_both_heads(te_pert)
    nd_res = float(np.max(np.abs(ns1["resolvent"][:20] - ns2["resolvent"][:20])))
    nd_cau = float(np.max(np.abs(ns1["cauchy_nll"][:20] - ns2["cauchy_nll"][:20])))
    if nd_res != 0.0 or nd_cau != 0.0:
        raise AssertionError(f"NLMS causality failed: res={nd_res}, cau={nd_cau}")
    e2e_caus["Laguerre-SelfLag-NLMS"] = {
        "resolvent_diff": nd_res, "cauchy_nll_diff": nd_cau, "max_abs_w": float(ninfo1["max_abs_w"])
    }

    return {
        "passed": True,
        "orthonormality_max_abs_err": ortho_errs,
        "filter_causality_diff": {"numpy": filter_caus_np, "torch": filter_caus_pt},
        "autograd_zero_self_leakage": grad_report,
        "e2e_score_causality": e2e_caus,
    }


def _score_both_heads_blocks(
    model: Any, eval_blks: dict[str, np.ndarray], device: torch.device, is_neural: bool
) -> tuple[dict[str, dict[str, np.ndarray]], float, float, float, float]:
    """Score (cal, hold, te) causally for both heads on one identical rollout."""
    if is_neural:
        model.to(device)
        model.eval()
    raw_by_head: dict[str, dict[str, np.ndarray]] = {"resolvent": {}, "cauchy_nll": {}}
    max_w_all, score_s, te_score_s, mean_g = 0.0, 0.0, 0.0, float("nan")
    with torch.inference_mode():
        for bk in ("cal", "hold", "te"):
            _sync_cuda(device)
            tb = time.perf_counter()
            if is_neural:
                sc_dict, info = model.score_block_both_heads(eval_blks[bk], enable_plasticity=True)
            else:
                sc_dict, info = model.score_block_both_heads(eval_blks[bk])
            _sync_cuda(device)
            dt = time.perf_counter() - tb
            for h_key in ("resolvent", "cauchy_nll"):
                raw_by_head[h_key][bk] = np.asarray(sc_dict[h_key], dtype=np.float32)
            score_s += dt
            mw = float(info.get("max_abs_w", 0.0))
            max_w_all = max(max_w_all, mw) if np.isfinite(mw) else float("inf")
            if bk == "te":
                te_score_s = dt
                if "mean_plat_gate" in info:
                    mean_g = float(info["mean_plat_gate"])
    return raw_by_head, max_w_all, mean_g, score_s, te_score_s


def _evaluate_arm(
    arm: str,
    scoring_head: str,
    pole: float,
    n_params: int,
    param_overhead: int,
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
    """Compute canonical strictly causal Dev-19 metrics from block scores."""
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
    test_fpr = float(np.mean(pred[nom])) if np.any(nom) else float("nan")
    hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
    ms_per_step = 1000.0 * float(diag["te_score_s"]) / float(max(n_te_steps, 1))

    return {
        **meta,
        "arm": arm,
        "pole": float(pole),
        "scoring_head": scoring_head,
        "n_params": int(n_params),
        "param_overhead_vs_ca": int(param_overhead),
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
        "p1_val_mse": float(diag.get("p1_val_mse", float("nan"))),
        "p2_meta_mse": float(diag.get("p2_meta_mse", float("nan"))),
        "learned_eta": float(diag.get("learned_eta", float("nan"))),
        "mean_plat_gate": float(diag.get("mean_plat_gate", float("nan"))),
        "nonfinite_rate": nonfinite,
    }


def _run_dev19_for_pole(
    pole: float,
    seeds: tuple[int, ...],
    out_csv: Path | None,
    p1_dev: torch.device,
    p2_dev: torch.device,
    tag: str,
) -> pd.DataFrame:
    """Evaluate Arm 4a, Arm 4b, and Laguerre-SelfLag-NLMS across Dev-19 x seeds for one pole."""
    streams = _load_dev19_streams()
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv).to_dict(orient="records") if (out_csv is not None and out_csv.exists()) else []
    )
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    t0 = time.perf_counter()

    for idx, rec in enumerate(streams, start=1):
        cohort, ds, ch, s_key = str(rec["cohort"]), str(rec["dataset"]), str(rec["channel"]), str(rec["stream"])
        if not any((s_key, sd, arm) not in done_keys for sd in seeds for arm in ARM_ORDER):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
        sel_w = post_w[max(0, sel_end - 2048) : sel_end]
        q_w = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch, n_te_steps = int(train.shape[1]), int(len(te_w))
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs = _fast_segs(y_tl)
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
        ca_p = ca_btsp_param_count(k_ch)

        # Deterministic classical control Laguerre-SelfLag-NLMS once per stream
        nlms_arms = ("Laguerre-SelfLag-NLMS (Resolvent)", "Laguerre-SelfLag-NLMS (CauchyNLL)")
        nlms_cache: tuple[dict[str, dict[str, np.ndarray]], dict[str, float], int] | None = None
        if any((s_key, sd, arm) not in done_keys for sd in seeds for arm in nlms_arms):
            tf = time.perf_counter()
            nlms = LaguerreSelfLagNLMS(input_dim=k_ch, pole=pole)
            nlms.fit(tr_w, sel_w, q_w)
            fit_s = time.perf_counter() - tf
            raw_h, max_w, mean_g, score_s, te_score_s = _score_both_heads_blocks(nlms, eval_blks, p2_dev, is_neural=False)
            nlms_cache = (
                raw_h,
                {
                    "max_w": max_w, "fit_s": fit_s, "score_s": score_s, "te_score_s": te_score_s,
                    "p1_val_mse": float("nan"), "p2_meta_mse": float("nan"),
                    "learned_eta": float("nan"), "mean_plat_gate": mean_g,
                },
                nlms.param_count(),
            )
            del nlms

        for sd in seeds:
            meta = {
                "cohort": cohort, "dataset": ds, "channel": ch, "stream": s_key,
                "k_channels": k_ch, "n_test_steps": n_te_steps, "seed": sd,
            }
            if nlms_cache is not None:
                raw_h, diag_n, np_n = nlms_cache
                for h_key, h_lbl in HEAD_LABELS.items():
                    arm_name = f"Laguerre-SelfLag-NLMS ({h_lbl})"
                    if (s_key, sd, arm_name) not in done_keys:
                        rows.append(_evaluate_arm(
                            arm_name, h_lbl, pole, np_n, np_n - ca_p, raw_h[h_key],
                            len_va, len_test, n_te_steps, meta, y_tl, segs, pos, nom, diag_n,
                        ))
                        done_keys.add((s_key, sd, arm_name))

            for base_name, cls in (
                ("Laguerre-Peer-CA-BTSP", LaguerrePeerCABTSP),
                ("Laguerre-SelfLag-CA-BTSP", LaguerreSelfLagCABTSP),
            ):
                pair_arms = [f"{base_name} ({h_lbl})" for h_lbl in HEAD_LABELS.values()]
                if not any((s_key, sd, a) not in done_keys for a in pair_arms):
                    continue
                torch.manual_seed(sd)
                np.random.seed(sd)
                _sync_cuda(p1_dev)
                tf = time.perf_counter()
                mdl = cls(input_dim=k_ch, pole=pole)
                tel = mdl.fit_two_phase(
                    tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, p1_device=p1_dev
                )
                _sync_cuda(p1_dev)
                fit_s = time.perf_counter() - tf
                raw_h, max_w, mean_g, score_s, te_score_s = _score_both_heads_blocks(mdl, eval_blks, p1_dev, is_neural=True)
                diag = {
                    "max_w": max_w, "fit_s": fit_s, "score_s": score_s, "te_score_s": te_score_s,
                    "p1_val_mse": float(tel["p1_val_mse"]), "p2_meta_mse": float(tel["p2_meta_mse"]),
                    "learned_eta": float(tel["learned_eta"]), "mean_plat_gate": mean_g,
                }
                np_m, ov_m = mdl.param_count(), mdl.param_overhead_vs_ca()
                for h_key, h_lbl in HEAD_LABELS.items():
                    arm_name = f"{base_name} ({h_lbl})"
                    if (s_key, sd, arm_name) not in done_keys:
                        rows.append(_evaluate_arm(
                            arm_name, h_lbl, pole, np_m, ov_m, raw_h[h_key],
                            len_va, len_test, n_te_steps, meta, y_tl, segs, pos, nom, diag,
                        ))
                        done_keys.add((s_key, sd, arm_name))
                del mdl
            gc.collect()

        df_cur = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
        if out_csv is not None:
            atomic_write_csv(df_cur, out_csv)
        s_sub = df_cur[df_cur["stream"] == s_key].groupby("arm")["pauc5"].mean()
        brief = " ".join(
            f"{lbl}={s_sub[arm]:.3f}"
            for lbl, arm in (
                ("4aR", "Laguerre-Peer-CA-BTSP (Resolvent)"),
                ("4aC", "Laguerre-Peer-CA-BTSP (CauchyNLL)"),
                ("4bR", "Laguerre-SelfLag-CA-BTSP (Resolvent)"),
                ("4bC", "Laguerre-SelfLag-CA-BTSP (CauchyNLL)"),
                ("NLR", "Laguerre-SelfLag-NLMS (Resolvent)"),
            )
            if arm in s_sub.index
        )
        print(f"[{tag} {idx:2d}/{len(streams)}] {s_key:22s} K={k_ch:2d} | {brief} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df_final = pd.DataFrame(rows).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
    if out_csv is not None and not df_final.empty:
        atomic_write_csv(df_final, out_csv)
    return df_final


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
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n_streams": int(len(aa)), "cand_mean": float(np.mean(aa)), "base_mean": float(np.mean(bb)),
        "diff_mean": float(np.mean(diff)), "ci95_lo": float(lo), "ci95_hi": float(hi), "p_raw": p_raw,
    }


def _agg_slice(s_avg: pd.DataFrame, arm_order: list[str], macro: bool = False) -> list[dict[str, Any]]:
    present = [m for m in SUMMARY_METRICS if m in s_avg.columns]
    if macro:
        per_ds = s_avg.groupby(["dataset", "arm"], as_index=False)[present].mean(numeric_only=True)
        tbl = per_ds.groupby("arm", as_index=False).agg(
            n_datasets=("dataset", "count"), **{m: (m, "mean") for m in present}
        )
    else:
        tbl = s_avg.groupby("arm", as_index=False).agg(
            n_streams=("stream", "count"),
            fpr_p95=("test_fpr", lambda x: float(np.quantile(x, 0.95))),
            **{m: (m, "mean") for m in present},
        )
    tbl["arm"] = pd.Categorical(tbl["arm"], categories=arm_order, ordered=True)
    tbl = tbl.sort_values("arm")
    tbl["arm"] = tbl["arm"].astype(str)
    return tbl.to_dict(orient="records")


def _load_canonical_baselines() -> dict[str, pd.DataFrame]:
    """Load canonical Dev-19 stream-level reference arms for paired Wilcoxon tests."""
    refs: dict[str, pd.DataFrame] = {}
    if PILOT_CSV.exists():
        p_df = pd.read_csv(PILOT_CSV)
        for name in ("CA-NeuralBTSP", "Online LOO NLMS"):
            sub = p_df[p_df["arm"] == name]
            if not sub.empty:
                refs[name] = sub.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    if STUDENT_T_CSV.exists():
        st_df = pd.read_csv(STUDENT_T_CSV)
        ca_c = st_df[(st_df["predictor"] == "CA-NeuralBTSP") & (st_df["head"] == "CoordDamp_StT_Fixed") & (st_df["nu"] == 1.0)]
        if not ca_c.empty:
            refs["CA-CauchyNLL"] = ca_c.groupby(["dataset", "stream"], as_index=False).mean(numeric_only=True)
    return refs


def build_summary_json(
    df: pd.DataFrame, unit_checks: dict[str, Any], pole_sens_df: pd.DataFrame | None
) -> dict[str, Any]:
    """Assemble full Dev-19 summary, paired Wilcoxon tests, parameter overhead, and pole sweep."""
    arm_order = [a for a in ARM_ORDER if a in set(df["arm"].unique())]
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    s_sc = s_avg[s_avg["dataset"].isin(SPACECRAFT_DATASETS)]
    s_nsc = s_avg[~s_avg["dataset"].isin(SPACECRAFT_DATASETS)]

    metric_cols = [c for c in SUMMARY_METRICS if c in df.columns]
    n_nonfinite = int(np.sum(~np.isfinite(df[metric_cols].to_numpy(dtype=np.float64))))
    rows_per_arm = {str(a): int(len(df[df["arm"] == a])) for a in arm_order}

    refs = _load_canonical_baselines()
    wilcoxon_rows: list[dict[str, Any]] = []
    for base_name, base_df in refs.items():
        base_idx = base_df.set_index("stream")
        for metric in CONTRAST_METRICS:
            if metric not in base_idx.columns or metric not in s_avg.columns:
                continue
            blk: list[dict[str, Any]] = []
            for cand_arm in arm_order:
                cand_idx = s_avg[s_avg["arm"] == cand_arm].set_index("stream")
                common = cand_idx.index.intersection(base_idx.index)
                res = _wilcoxon_with_ci(
                    cand_idx.loc[common, metric].to_numpy(dtype=np.float64),
                    base_idx.loc[common, metric].to_numpy(dtype=np.float64),
                )
                blk.append({"cand_arm": cand_arm, "base_arm": base_name, "metric": metric, **res})
            for row, ph in zip(blk, _holm_bonferroni([r["p_raw"] for r in blk])):
                row["p_holm"] = ph
            wilcoxon_rows.extend(blk)

    param_tbl = (
        df[["arm", "k_channels", "n_params", "param_overhead_vs_ca"]]
        .drop_duplicates()
        .sort_values(["arm", "k_channels"])
        .to_dict(orient="records")
    )

    pole_summary: dict[str, Any] = {}
    if pole_sens_df is not None and not pole_sens_df.empty:
        for pole_val in POLE_GRID:
            p_sub = pole_sens_df[np.isclose(pole_sens_df["pole"], pole_val)]
            if p_sub.empty:
                continue
            p_avg = p_sub.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
            pole_summary[f"a={pole_val:.2f}"] = {
                "overall_19": _agg_slice(p_avg, arm_order, macro=False),
                "spacecraft_smap_msl_10": _agg_slice(p_avg[p_avg["dataset"].isin(SPACECRAFT_DATASETS)], arm_order, macro=False),
                "non_spacecraft_9": _agg_slice(p_avg[~p_avg["dataset"].isin(SPACECRAFT_DATASETS)], arm_order, macro=False),
            }

    return {
        "audit": {
            "cohorts_present": sorted(df["cohort"].unique().tolist()),
            "n_rows": int(len(df)),
            "n_streams": int(df["stream"].nunique()),
            "n_datasets": int(df["dataset"].nunique()),
            "datasets": sorted(df["dataset"].unique().tolist()),
            "seeds": sorted(int(s) for s in df["seed"].unique()),
            "arms": arm_order,
            "rows_per_arm": rows_per_arm,
            "n_nonfinite_metric_cells": n_nonfinite,
            "default_pole": DEFAULT_POLE,
        },
        "unit_checks": unit_checks,
        "overall_stream_mean": _agg_slice(s_avg, arm_order, macro=False),
        "overall_dataset_macro": _agg_slice(s_avg, arm_order, macro=True),
        "spacecraft_smap_msl_10": _agg_slice(s_sc, arm_order, macro=False),
        "non_spacecraft_9": _agg_slice(s_nsc, arm_order, macro=False),
        "per_dataset_mean": s_avg.groupby(["dataset", "arm"], as_index=False)[metric_cols].mean(numeric_only=True).to_dict(orient="records"),
        "wilcoxon_vs_baselines": wilcoxon_rows,
        "param_overhead": param_tbl,
        "pole_sensitivity_seed42": pole_summary,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    for title, key in (
        ("All Dev-19 (n=19)", "overall_stream_mean"),
        ("SMAP+MSL (n=10)", "spacecraft_smap_msl_10"),
        ("Non-Spacecraft (n=9)", "non_spacecraft_9"),
    ):
        print(f"\n=== {title} ===", flush=True)
        for r in summary[key]:
            print(
                f"  {r['arm']:38s} | pAUC5={r['pauc5']:.4f} pAUC1={r['pauc1']:.4f} "
                f"E64={r['early64']:.4f} ER={r['event_rec']:.4f} F1={r['point_f1']:.4f} "
                f"tFPR={100*r['test_fpr']:.2f}% hFPR={100*r['hold_fpr']:.2f}% p95={100*r['fpr_p95']:.2f}% "
                f"maxW={r['max_w']:.3f} fit={r['fit_s']:.2f}s ms/st={r['ms_per_step']:.4f}",
                flush=True,
            )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dev-19 Falsification Ablation for Concept 4 (Causal Laguerre Lift).")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--skip-pole-sweep", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p2_dev = torch.device("cpu")

    print("[CHECK] Running Laguerre orthonormality, strict causality, and M_kk == 0 checks...", flush=True)
    unit_checks = run_unit_checks()
    print(f"[CHECK PASS] ortho_a0.7={unit_checks['orthonormality_max_abs_err']['a=0.70_np']:.2e}, caus=0.0", flush=True)

    df_main = _run_dev19_for_pole(DEFAULT_POLE, seeds, args.out_csv, p1_dev, p2_dev, tag="DEV19-a0.70")

    pole_sens_df: pd.DataFrame | None = None
    if not args.skip_pole_sweep:
        parts = [df_main[df_main["seed"] == 42].copy()]
        for a in POLE_GRID:
            if abs(a - DEFAULT_POLE) < 1e-9:
                continue
            parts.append(_run_dev19_for_pole(a, (42,), None, p1_dev, p2_dev, tag=f"POLE-a{a:.2f}"))
        pole_sens_df = pd.concat(parts, ignore_index=True)

    summary = build_summary_json(df_main, unit_checks, pole_sens_df)
    atomic_write_json(summary, args.out_json)
    _print_summary(summary)
    print(f"\n[DONE] Wrote {args.out_csv} ({len(df_main)} rows) and {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
