#!/usr/bin/env python3
"""Tier 3 benchmark reruns on patched Tier 1 code (non-destructive outputs).

All outputs are written to ``reports/btsp_t3_*.{csv,json}``; historical CSVs
and JSONs are never overwritten.

Subcommands:
  pooled35  : Shared canonical Phase-1 backbone on Pooled-35 (3 seeds {42,123,456})
              for NeuralBTSP (sigmoid eta), UnboundedLMS (matched gain w_max*drive),
              NeuralDeltaFWP & BoundedDeltaFWP (matched CA Phase-2 schedule).
  scale     : Sigmoid-eta NeuralBTSP_Standalone on Main-118 and TE-131 (3 seeds).
  hai       : Pre-__init__ seeded CA_NeuralBTSP_V2, NeuralBTSP_V1 (sigmoid), and
              NeuralDeltaFWP (matched schedule) on HAI 22.04 (3 seeds).
  switching : Pre-__init__ seeded 10-seed multi-regime switching (aba_4000, abcab_5800).
  summarize : Compute before-vs-after deltas, paired Wilcoxon + Holm-Bonferroni
              p-values, stall counts, row counts, and NaN checks.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models import (
    AblationNeuralBTSPModel,
    BoundedDeltaFWP,
    CellAutonomousNeuralBTSPModel,
    NeuralDeltaFWP,
    TwoPopNeuralBTSPModel,
)
from src.models.neural_btsp_ablations import (
    _p1_parameters,
    fit_phase1_backbone,
    run_phase2_and_whiteners,
)
from scripts.run_btsp_asymet_validation import _load_suite_streams
from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR,
    FROZEN_CFG_PATH as HAI_CFG_PATH,
    _evaluate_arm_on_tests as _hai_eval_arm_on_tests,
    build_hai_5block_split,
)
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_neural_btsp_scale_eval import (
    _eval_arm_row as _scale_eval_arm_row,
    _score_standalone_points,
)
from scripts.run_tnnls_r2_scale_and_regime import run_multiregime_study
from scripts.run_tnnls_reviewer_controls import (
    _eval_arm_row as _p35_eval_arm_row,
    _neural_param_count,
    _score_model_blocks,
)
from scripts.run_two_tier_ablation import ACT11_STREAMS
from scripts.run_unified_btsp_ablation import REM24_STREAMS, _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_segs,
    _split_nominal_5block_post,
)

REPORTS = ROOT / "reports"
SEEDS = (42, 123, 456)
OUT_UNBOUNDED = REPORTS / "btsp_t3_unbounded_matched_pooled35.csv"
OUT_DELTA = REPORTS / "btsp_t3_delta_matched_pooled35.csv"
OUT_NBTSP_P35 = REPORTS / "btsp_t3_nbtsp_sigmoid_pooled35.csv"
OUT_NBTSP_M118 = REPORTS / "btsp_t3_nbtsp_sigmoid_main118.csv"
OUT_NBTSP_TE131 = REPORTS / "btsp_t3_nbtsp_sigmoid_te131.csv"
OUT_HAI = REPORTS / "btsp_t3_hai2204_seeded.csv"
OUT_SWITCH = REPORTS / "btsp_t3_switching_seeded.json"
OUT_SUMMARY = REPORTS / "btsp_t3_rerun_summary.json"


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _split_p35_streams() -> list[tuple[str, str, str]]:
    """Return Pooled-35 list of (cohort, dataset, channel) tuples."""
    return [("act11", d, c) for d, c in ACT11_STREAMS] + [("rem24", d, c) for d, c in REM24_STREAMS]


def _resolve_scale_suite(suite: str) -> list[tuple[str, str]]:
    if suite == "archive118":
        return list(_load_suite_streams("archive118"))
    if suite == "prospective131":
        return list(discover_prospective_streams(("cicids", "MITDB", "SVDB")))
    raise ValueError(f"Unknown suite: {suite}")


def cmd_pooled35(seeds: tuple[int, ...] = SEEDS) -> None:
    """Run NeuralBTSP (sigmoid), UnboundedLMS (matched gain), and Delta controls on Pooled-35."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _split_p35_streams()
    rows_unb: list[dict[str, Any]] = []
    rows_dlt: list[dict[str, Any]] = []
    rows_nb: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, (cohort, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        sel_end = int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)

        etas_nb: list[float] = []
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            _sync_cuda(device)
            t_p1 = time.perf_counter()
            p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch)
            p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(
                p1_master, tr_w, sel_w_blk, device, p1_epochs=30, seed=sd
            )
            _sync_cuda(device)
            p1_sec = time.perf_counter() - t_p1
            p1_master.telemetry_ = {"p1_val_mse": p1_val_mse}
            meta = {"cohort": cohort, "stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}

            for arm_name, variant in (("NeuralBTSP", "Full"), ("UnboundedLMS", "UnboundedLMS")):
                torch.manual_seed(sd)
                np.random.seed(sd)
                _sync_cuda(device)
                t2 = time.perf_counter()
                m = AblationNeuralBTSPModel(input_dim=k_ch, variant=variant)
                m.load_state_dict({k: v.to(device) for k, v in p1_state.items()})
                m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
                for p in _p1_parameters(m):
                    p.requires_grad_(False)
                tel = run_phase2_and_whiteners(
                    m, sel_w_blk, q_w_blk, device, p2_epochs=45, p1_val_mse=p1_val_mse, skip_phase2=False
                )
                _sync_cuda(device)
                fit_sec = p1_sec + (time.perf_counter() - t2)
                cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m, eval_blks, len_va, len_test, device)
                diag = {**tel, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
                        "n_params": float(_neural_param_count(m))}
                row = _p35_eval_arm_row(arm_name, cp, hp, tp, meta, y_tl, segs_real, pos_real, nom_real, diag)
                if arm_name == "NeuralBTSP":
                    rows_nb.append(row)
                    etas_nb.append(float(row.get("learned_eta", float("nan"))))
                else:
                    rows_unb.append(row)
                del m

            for arm_name, m_cls in (("BoundedDeltaFWP", BoundedDeltaFWP), ("NeuralDeltaFWP", NeuralDeltaFWP)):
                torch.manual_seed(sd)
                np.random.seed(sd)
                _sync_cuda(device)
                t2 = time.perf_counter()
                m = m_cls(input_dim=k_ch)
                tel = m.fit_two_phase(
                    tr_w, sel_w_blk, q_w_blk, device, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master
                )
                _sync_cuda(device)
                fit_sec = p1_sec + (time.perf_counter() - t2)
                cp, hp, tp, inf, sc_sec, te_sec = _score_model_blocks(m, eval_blks, len_va, len_test, device)
                diag = {**tel, **inf, "fit_sec": fit_sec, "score_sec": sc_sec, "te_score_sec": te_sec,
                        "n_params": float(_neural_param_count(m))}
                rows_dlt.append(_p35_eval_arm_row(arm_name, cp, hp, tp, meta, y_tl, segs_real, pos_real, nom_real, diag))
                del m

            del p1_master

        if idx % 5 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows_nb), OUT_NBTSP_P35)
            atomic_write_csv(pd.DataFrame(rows_unb), OUT_UNBOUNDED)
            atomic_write_csv(pd.DataFrame(rows_dlt), OUT_DELTA)
        print(
            f"[T3-P35 {idx:2d}/{len(streams)}] {s_key:26s} eta_nb={[round(e, 3) for e in etas_nb]} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    atomic_write_csv(pd.DataFrame(rows_nb), OUT_NBTSP_P35)
    atomic_write_csv(pd.DataFrame(rows_unb), OUT_UNBOUNDED)
    atomic_write_csv(pd.DataFrame(rows_dlt), OUT_DELTA)
    print(f"[T3-P35 DONE] nb={len(rows_nb)} unb={len(rows_unb)} dlt={len(rows_dlt)} ({time.perf_counter() - t0:.1f}s)", flush=True)


def cmd_scale(suite: str, seeds: tuple[int, ...] = SEEDS) -> None:
    """Run sigmoid-eta NeuralBTSP_Standalone on archive118 or prospective131."""
    out_csv = OUT_NBTSP_M118 if suite == "archive118" else OUT_NBTSP_TE131
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = _resolve_scale_suite(suite)
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}
    t0 = time.perf_counter()
    arm = "NeuralBTSP_Standalone"

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, arm) not in done_keys for sd in seeds):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        sel_end = int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        eval_blks = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}
        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)
        etas: list[float] = []

        for sd in seeds:
            if (s_key, sd, arm) in done_keys:
                continue
            torch.manual_seed(sd)
            np.random.seed(sd)
            nbtsp = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
            n_params = int(sum(p.numel() for p in nbtsp.parameters()))
            _sync_cuda(device)
            t_fit = time.perf_counter()
            tel = nbtsp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd)
            _sync_cuda(device)
            fit_sec = time.perf_counter() - t_fit

            _sync_cuda(device)
            t_sc = time.perf_counter()
            cb, hb, tb, info = _score_standalone_points(nbtsp, eval_blks, len_va, len_test, True)
            _sync_cuda(device)
            score_sec = time.perf_counter() - t_sc

            tau = max(float(_rate_threshold(cb, 0.005)), 1e-6)
            meta = {"stream": s_key, "dataset": ds, "channel": ch, "k_channels": k_ch, "seed": sd}
            diag: dict[str, float | int] = {
                "learned_eta": float(tel["learned_eta"]),
                "learned_theta": float(tel["learned_theta"]),
                "w_skill_r2": float(tel["w_skill_r2"]),
                "max_abs_w": float(info["max_abs_w"]),
                "mean_plat_gate": float(info["mean_plat_gate"]),
                "fit_sec": float(fit_sec),
                "score_sec": float(score_sec),
                "n_params": n_params,
            }
            rows.append(_scale_eval_arm_row(arm, cb / tau, hb / tau, tb / tau, meta, y_tl, segs_real, pos_real, nom_real, diag))
            done_keys.add((s_key, sd, arm))
            etas.append(float(tel["learned_eta"]))
            del nbtsp

        if idx % 10 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(
                f"[T3-SCALE {suite} {idx:3d}/{len(streams)}] {s_key:26s} "
                f"eta={[round(e, 3) for e in etas]} rows={len(rows)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    atomic_write_csv(pd.DataFrame(rows), out_csv)
    print(f"[T3-SCALE {suite} DONE] rows={len(rows)} ({time.perf_counter() - t0:.1f}s)", flush=True)


def cmd_hai(seeds: tuple[int, ...] = SEEDS) -> None:
    """Run pre-__init__ seeded CA_NeuralBTSP_V2, NeuralBTSP_V1, and NeuralDeltaFWP on HAI 22.04."""
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    gain_floor = float(cfg["model_defaults"]["gain_floor"])
    ep1 = int(cfg["model_defaults"]["p1_epochs"])
    ep2 = int(cfg["model_defaults"]["p2_epochs"])
    split = build_hai_5block_split(HAI_DATA_DIR, cfg, win_c=C, win_s=S)
    k_ch = int(split["k_channels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for sd in seeds:
        tf1 = time.perf_counter()
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
        tel_v1 = m_v1.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p1_epochs=ep1, p2_epochs=ep2, seed=sd)
        fit_v1 = time.perf_counter() - tf1
        ts = time.perf_counter()
        cal_r, _ = m_v1.score_block(split["cal_w"], enable_plasticity=True)
        hold_r, _ = m_v1.score_block(split["hold_w"], enable_plasticity=True)
        te_map = {td["name"]: m_v1.score_block(td["te_w"], enable_plasticity=True)[0] for td in split["tests"]}
        sc_s = time.perf_counter() - ts
        rows.extend(_hai_eval_arm_on_tests("NeuralBTSP_V1", sd, cal_r, hold_r, te_map, split, {**tel_v1, "fit_sec": fit_v1, "score_sec": sc_s}, gain_floor))
        print(f"[T3-HAI] seed={sd} NeuralBTSP_V1    eta={tel_v1['learned_eta']:.4f} fit={fit_v1:.1f}s score={sc_s:.1f}s", flush=True)

        tf2 = time.perf_counter()
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
        tel_v2 = m_v2.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=ep2, seed=sd, phase1_source=m_v1)
        fit_v2 = fit_v1 + (time.perf_counter() - tf2)
        ts = time.perf_counter()
        cal_r, _ = m_v2.score_block(split["cal_w"], enable_plasticity=True)
        hold_r, _ = m_v2.score_block(split["hold_w"], enable_plasticity=True)
        te_map = {td["name"]: m_v2.score_block(td["te_w"], enable_plasticity=True)[0] for td in split["tests"]}
        sc_s = time.perf_counter() - ts
        rows.extend(_hai_eval_arm_on_tests("CA_NeuralBTSP_V2", sd, cal_r, hold_r, te_map, split, {**tel_v2, "fit_sec": fit_v2, "score_sec": sc_s}, gain_floor))
        print(f"[T3-HAI] seed={sd} CA_NeuralBTSP_V2 eta={tel_v2['learned_eta']:.4f} fit={fit_v2:.1f}s score={sc_s:.1f}s", flush=True)
        del m_v2

        tfd = time.perf_counter()
        torch.manual_seed(sd)
        np.random.seed(sd)
        dfwp = NeuralDeltaFWP(input_dim=k_ch, gain_floor=gain_floor).to(device)
        tel_d = dfwp.fit_two_phase(split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=ep2, seed=sd, phase1_source=m_v1)
        fit_d = fit_v1 + (time.perf_counter() - tfd)
        ts = time.perf_counter()
        cal_r, _ = dfwp.score_block(split["cal_w"])
        hold_r, _ = dfwp.score_block(split["hold_w"])
        te_map = {td["name"]: dfwp.score_block(td["te_w"])[0] for td in split["tests"]}
        sc_s = time.perf_counter() - ts
        rows.extend(_hai_eval_arm_on_tests("NeuralDeltaFWP", sd, cal_r, hold_r, te_map, split, {**tel_d, "fit_sec": fit_d, "score_sec": sc_s}, gain_floor))
        print(f"[T3-HAI] seed={sd} NeuralDeltaFWP   eta={tel_d.get('learned_eta', float('nan')):.4f} fit={fit_d:.1f}s score={sc_s:.1f}s", flush=True)
        del dfwp, m_v1
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), OUT_HAI)

    print(f"[T3-HAI DONE] total_rows={len(rows)} ({time.perf_counter() - t0:.1f}s)", flush=True)


def cmd_switching(n_seeds: int = 10) -> None:
    """Run pre-__init__ seeded 10-seed multi-regime switching benchmark."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = run_multiregime_study(device, n_seeds=n_seeds)
    atomic_write_json(payload, OUT_SWITCH)
    print(f"[T3-SWITCH DONE] saved {OUT_SWITCH} (n_seeds={n_seeds})", flush=True)


def _stream_means(df: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    return df.groupby("stream", as_index=True)[list(metrics)].mean(numeric_only=True)


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(a) & np.isfinite(b)
    av, bv = a[valid], b[valid]
    if len(av) < 2:
        return {"n": int(len(av)), "diff": float("nan"), "p_raw": 1.0, "ci_lo": float("nan"), "ci_hi": float("nan")}
    diff = av - bv
    p_raw = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(2025)
    boots = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(2000)]
    return {
        "n": int(len(av)),
        "mean_a": float(np.mean(av)),
        "mean_b": float(np.mean(bv)),
        "diff": float(np.mean(diff)),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
        "p_raw": p_raw,
    }


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running = max(running, adj)
        out[k] = running
    return out


def cmd_summarize() -> None:
    """Compute exact before-vs-after tables, Wilcoxon+Holm stats, stall & NaN checks."""
    metrics = ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "early64_pauc_05")
    old_p35 = pd.read_csv(REPORTS / "tnnls_rev_pooled35_canonical_real.csv")
    old_m118 = pd.read_csv(REPORTS / "nbtsp_scale_archive118_real.csv")
    old_te131 = pd.read_csv(REPORTS / "nbtsp_scale_prospective131_real.csv")
    old_hai = pd.read_csv(REPORTS / "btsp_hai2204_eval.csv")
    old_sw = json.loads((REPORTS / "tnnls_r2_multiregime.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(REPORTS / "smap_msl_class_manifest.csv")

    new_nb_p35 = pd.read_csv(OUT_NBTSP_P35)
    new_unb = pd.read_csv(OUT_UNBOUNDED)
    new_dlt = pd.read_csv(OUT_DELTA)
    new_m118 = pd.read_csv(OUT_NBTSP_M118)
    new_te131 = pd.read_csv(OUT_NBTSP_TE131)
    new_hai = pd.read_csv(OUT_HAI)
    new_sw = json.loads(OUT_SWITCH.read_text(encoding="utf-8"))

    # Verification checks
    hai_p58 = new_hai[new_hai["scope"] == "pooled_58"]
    checks = {
        "row_counts": {
            "pooled35_nbtsp": int(len(new_nb_p35)),
            "pooled35_unbounded": int(len(new_unb)),
            "pooled35_delta_total": int(len(new_dlt)),
            "pooled35_delta_per_arm": {k: int(v) for k, v in new_dlt["arm"].value_counts().items()},
            "main118_nbtsp": int(len(new_m118)),
            "te131_nbtsp": int(len(new_te131)),
            "hai2204_pooled58": int(len(hai_p58)),
            "hai2204_all_rows": int(len(new_hai)),
            "switching_seeds_aba": int(len(new_sw["aba_4000"]["per_seed_rows"]) // len(new_sw["models_evaluated"])),
            "switching_seeds_abcab": int(len(new_sw["abcab_5800"]["per_seed_rows"]) // len(new_sw["models_evaluated"])),
        },
        "stall_counts_eta_zero": {
            "pooled35_nbtsp": f"{int((new_nb_p35['learned_eta'] <= 0).sum())}/{len(new_nb_p35)}",
            "main118_nbtsp": f"{int((new_m118['learned_eta'] <= 0).sum())}/{len(new_m118)}",
            "te131_nbtsp": f"{int((new_te131['learned_eta'] <= 0).sum())}/{len(new_te131)}",
            "hai2204_all_pooled58": f"{int((hai_p58['learned_eta'].fillna(1.0) <= 0).sum())}/{len(hai_p58)}",
            "hai2204_nbtsp_v1": f"{int((hai_p58[hai_p58['arm']=='NeuralBTSP_V1']['learned_eta'] <= 0).sum())}/3",
            "hai2204_ca_v2": f"{int((hai_p58[hai_p58['arm']=='CA_NeuralBTSP_V2']['learned_eta'] <= 0).sum())}/3",
        },
        "nan_counts_core_metrics": {
            name: {c: int(df[c].isna().sum()) for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr")}
            for name, df in (
                ("pooled35_nbtsp", new_nb_p35),
                ("pooled35_unbounded", new_unb),
                ("pooled35_delta", new_dlt),
                ("main118_nbtsp", new_m118),
                ("te131_nbtsp", new_te131),
                ("hai2204_pooled58", hai_p58),
            )
        },
        "eta_ranges": {
            "pooled35_nbtsp": [float(new_nb_p35["learned_eta"].min()), float(new_nb_p35["learned_eta"].median()), float(new_nb_p35["learned_eta"].max())],
            "main118_nbtsp": [float(new_m118["learned_eta"].min()), float(new_m118["learned_eta"].median()), float(new_m118["learned_eta"].max())],
            "te131_nbtsp": [float(new_te131["learned_eta"].min()), float(new_te131["learned_eta"].median()), float(new_te131["learned_eta"].max())],
        },
    }

    def _agg(df: pd.DataFrame) -> dict[str, float]:
        sm = _stream_means(df, metrics)
        out = {c: float(sm[c].mean()) for c in metrics}
        if "max_abs_w" in df.columns:
            out["max_abs_w"] = float(df.groupby("stream")["max_abs_w"].mean().mean())
        if "learned_eta" in df.columns and df["learned_eta"].notna().any():
            out["learned_eta_mean"] = float(df["learned_eta"].mean())
        return out

    # Table II (Main-118 & TE-131 NeuralBTSP)
    old_m118_nb = old_m118[old_m118["arm"] == "NeuralBTSP_Standalone"]
    old_te131_nb = old_te131[old_te131["arm"] == "NeuralBTSP_Standalone"]
    table2 = {
        "main118_NeuralBTSP": {"before": _agg(old_m118_nb), "after": _agg(new_m118)},
        "te131_NeuralBTSP": {"before": _agg(old_te131_nb), "after": _agg(new_te131)},
    }

    # Paired Wilcoxon for Table II NeuralBTSP before vs after
    t2_stats: dict[str, Any] = {}
    for lbl, old_df, new_df in (("main118", old_m118_nb, new_m118), ("te131", old_te131_nb, new_te131)):
        sm_a = _stream_means(new_df, metrics)
        sm_b = _stream_means(old_df, metrics)
        idx = sm_a.index.intersection(sm_b.index)
        p_map: dict[str, float] = {}
        d_res: dict[str, Any] = {}
        for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"):
            r = _paired_wilcoxon(sm_a.loc[idx, c].to_numpy(), sm_b.loc[idx, c].to_numpy())
            d_res[c] = r
            p_map[c] = r["p_raw"]
        adj = _holm(p_map)
        for c in adj:
            d_res[c]["p_holm"] = adj[c]
        t2_stats[f"{lbl}_after_vs_before"] = d_res

    # Table III(a) (Pooled-35 Delta controls) & Table IV (Pooled-35 ablations)
    table3a_4: dict[str, Any] = {}
    for arm, new_df in (
        ("NeuralBTSP", new_nb_p35),
        ("UnboundedLMS", new_unb),
        ("BoundedDeltaFWP", new_dlt[new_dlt["arm"] == "BoundedDeltaFWP"]),
        ("NeuralDeltaFWP", new_dlt[new_dlt["arm"] == "NeuralDeltaFWP"]),
    ):
        old_df = old_p35[old_p35["arm"] == arm]
        table3a_4[arm] = {"before": _agg(old_df), "after": _agg(new_df)}

    # Key Pooled-35 paired contrasts (after vs CA_NeuralBTSP & after vs new NeuralBTSP)
    ca_p35 = _stream_means(old_p35[old_p35["arm"] == "CA_NeuralBTSP"], metrics)
    nb_p35_sm = _stream_means(new_nb_p35, metrics)
    p35_contrasts: dict[str, Any] = {}
    for label, a_df, b_df in (
        ("UnboundedLMS_after_vs_before", _stream_means(new_unb, metrics), _stream_means(old_p35[old_p35["arm"] == "UnboundedLMS"], metrics)),
        ("UnboundedLMS_after_vs_NeuralBTSP_after", _stream_means(new_unb, metrics), nb_p35_sm),
        ("NeuralBTSP_after_vs_before", nb_p35_sm, _stream_means(old_p35[old_p35["arm"] == "NeuralBTSP"], metrics)),
        ("NeuralBTSP_after_vs_CA", nb_p35_sm, ca_p35),
        ("NeuralDeltaFWP_after_vs_before", _stream_means(new_dlt[new_dlt["arm"] == "NeuralDeltaFWP"], metrics), _stream_means(old_p35[old_p35["arm"] == "NeuralDeltaFWP"], metrics)),
        ("NeuralDeltaFWP_after_vs_CA", _stream_means(new_dlt[new_dlt["arm"] == "NeuralDeltaFWP"], metrics), ca_p35),
        ("BoundedDeltaFWP_after_vs_before", _stream_means(new_dlt[new_dlt["arm"] == "BoundedDeltaFWP"], metrics), _stream_means(old_p35[old_p35["arm"] == "BoundedDeltaFWP"], metrics)),
        ("BoundedDeltaFWP_after_vs_CA", _stream_means(new_dlt[new_dlt["arm"] == "BoundedDeltaFWP"], metrics), ca_p35),
        ("NeuralBTSP_after_vs_TrueSinglePop", nb_p35_sm, _stream_means(old_p35[old_p35["arm"] == "TrueSinglePop"], metrics)),
        ("NeuralBTSP_after_vs_NoPlast", nb_p35_sm, _stream_means(old_p35[old_p35["arm"] == "NoPlast"], metrics)),
    ):
        idx = a_df.index.intersection(b_df.index)
        p_map = {}
        d_res = {}
        for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "early64_pauc_05"):
            r = _paired_wilcoxon(a_df.loc[idx, c].to_numpy(), b_df.loc[idx, c].to_numpy())
            d_res[c] = r
            p_map[c] = r["p_raw"]
        adj = _holm(p_map)
        for c in adj:
            d_res[c]["p_holm"] = adj[c]
        p35_contrasts[label] = d_res

    # Table III(b) (HAI 22.04 pooled_58)
    old_hai_p58 = old_hai[old_hai["scope"] == "pooled_58"]
    table3b_hai: dict[str, Any] = {}
    for arm in ("NeuralBTSP_V1", "CA_NeuralBTSP_V2", "NeuralDeltaFWP"):
        o = old_hai_p58[old_hai_p58["arm"] == arm]
        n = hai_p58[hai_p58["arm"] == arm]
        table3b_hai[arm] = {
            "before": {c: float(o[c].mean()) for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "learned_eta")},
            "after": {c: float(n[c].mean()) for c in ("exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "learned_eta")},
        }

    # Table VI (SMAP+MSL point n=36 & contextual n=15 for NeuralBTSP)
    cls_map = manifest.set_index("stream")["post_warmup_class"].to_dict()
    table6: dict[str, Any] = {}
    for lbl, df in (("before", old_m118_nb), ("after", new_m118)):
        sub = df[df["dataset"].isin(["SMAP", "MSL"])].copy()
        sub["cls"] = sub["stream"].map(cls_map)
        table6[lbl] = {}
        for cls_name in ("point", "contextual", "mixed"):
            g = sub[sub["cls"] == cls_name]
            sm = _stream_means(g, metrics)
            table6[lbl][cls_name] = {
                "n_streams": int(len(sm)),
                **{c: float(sm[c].mean()) for c in metrics},
            }

    # Multi-regime switching summary (before vs after)
    sw_summary: dict[str, Any] = {}
    for seq in ("aba_4000", "abcab_5800"):
        sw_summary[seq] = {}
        for m in ("CA_NeuralBTSP", "NeuralBTSP", "BoundedDeltaFWP", "BoundedRefNLMS", "OnlineLOO_NLMS"):
            if m in old_sw[seq]["aggregate_stats"] and m in new_sw[seq]["aggregate_stats"]:
                sw_summary[seq][m] = {
                    "before": old_sw[seq]["aggregate_stats"][m],
                    "after": new_sw[seq]["aggregate_stats"][m],
                }

    summary = {
        "checks": checks,
        "table2_main118_te131": table2,
        "table2_paired_stats": t2_stats,
        "table3a_table4_pooled35": table3a_4,
        "pooled35_paired_contrasts": p35_contrasts,
        "table3b_hai2204_pooled58": table3b_hai,
        "table6_smap_msl_point_vs_contextual": table6,
        "switching_before_vs_after": sw_summary,
    }
    atomic_write_json(summary, OUT_SUMMARY)
    print(f"[T3-SUMMARIZE DONE] saved {OUT_SUMMARY}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 3 BTSP audit benchmark reruns.")
    parser.add_argument("task", choices=("pooled35", "scale-m118", "scale-te131", "hai", "switching", "summarize", "all"))
    args = parser.parse_args()
    if args.task == "pooled35":
        cmd_pooled35()
    elif args.task == "scale-m118":
        cmd_scale("archive118")
    elif args.task == "scale-te131":
        cmd_scale("prospective131")
    elif args.task == "hai":
        cmd_hai()
    elif args.task == "switching":
        cmd_switching()
    elif args.task == "summarize":
        cmd_summarize()
    elif args.task == "all":
        cmd_pooled35()
        cmd_scale("archive118")
        cmd_scale("prospective131")
        cmd_hai()
        cmd_switching()
        cmd_summarize()


if __name__ == "__main__":
    main()
