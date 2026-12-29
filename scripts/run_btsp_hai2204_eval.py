#!/usr/bin/env python3
"""Experiment #9: Frozen-Config BTSP Evaluation on Untouched HAI 22.04 (86 ch, 4 test files, 58 attacks).

Reads the pre-registered configuration in ``reports/btsp_hai2204_frozen_config.json`` and
evaluates the six canonical BTSP/online-adaptive arms under strictly causal file-level
5-block splitting (``train1..3`` -> X_tr, ``train4`` -> X_sel/X_q with S=64 gap,
``train5`` -> X_cal p99.5, ``train6`` -> X_hold, ``test1..4`` -> independent attack runs).
HAIEnd 23.05 is excluded because it shares the same ICS testbed (G=1).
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import C, S, W
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs
from src.data.data_loader import DataLoader
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS, OnlineLOO_RLS
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.laminar_panel import aggregate_vector_stream

FROZEN_CFG_PATH = ROOT / "reports" / "btsp_hai2204_frozen_config.json"
DEFAULT_DATA_DIR = ROOT / "mTSBench_data" / "HAI_22_04" / "hai-22.04"
OUT_CSV = ROOT / "reports" / "btsp_hai2204_eval.csv"
OUT_JSON = ROOT / "reports" / "btsp_hai2204_eval_summary.json"
META_COLS = {"timestamp", "time", "attack", "Attack", "label", "is_anomaly", "attack_P1", "attack_P2", "attack_P3"}


def load_hai_csv(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one HAI 22.04 CSV returning ``(X_float32, y_int8, feature_cols)``."""
    df = pd.read_csv(path)
    feat_cols = [c for c in df.columns if c not in META_COLS]
    label_col = next((c for c in ("Attack", "attack", "label", "is_anomaly") if c in df.columns), None)
    x = df[feat_cols].to_numpy(dtype=np.float32, copy=True)
    y = df[label_col].to_numpy(dtype=np.int8, copy=True) if label_col is not None else np.zeros(len(df), dtype=np.int8)
    del df
    return x, y, feat_cols


def build_hai_5block_split(
    data_dir: Path,
    cfg: dict[str, Any],
    win_c: int = C,
    win_s: int = S,
    max_tail: int | None = None,
) -> dict[str, Any]:
    """Construct the zero-boundary-leakage file-level 5-block split for HAI 22.04."""
    sp_cfg = cfg["split_protocol"]
    win_w = win_c + win_s
    tr_stride = int(sp_cfg["tr_stride"])
    tail_cap = int(sp_cfg["X_sel_q_tail_windows"]) if max_tail is None else int(max_tail)

    tr_arrays: list[np.ndarray] = []
    feat_cols: list[str] | None = None
    for fname in sp_cfg["X_tr_files"]:
        x, y, cols = load_hai_csv(data_dir / fname)
        if np.any(y > 0):
            raise ValueError(f"Training file {fname} unexpectedly contains attack labels.")
        if not np.isfinite(x).all():
            raise ValueError(f"Training file {fname} contains non-finite values.")
        if feat_cols is None:
            feat_cols = cols
        elif cols != feat_cols:
            raise ValueError(f"Column mismatch in {fname}.")
        tr_arrays.append(x)

    assert feat_cols is not None
    x_tr_cat = np.concatenate(tr_arrays, axis=0)
    mu = x_tr_cat.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_raw = x_tr_cat.std(axis=0, dtype=np.float64).astype(np.float32)
    n_const = int(np.sum(sd_raw < float(sp_cfg["standardizer_sd_floor"])))
    sd = np.where(sd_raw < float(sp_cfg["standardizer_sd_floor"]), 1.0, sd_raw).astype(np.float32)
    del x_tr_cat

    def _std(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray((arr - mu) / sd, dtype=np.float32)

    tr_w = np.concatenate(
        [DataLoader.create_windows(_std(a), win_w, step=tr_stride, copy=True) for a in tr_arrays],
        axis=0,
    )
    del tr_arrays

    x_sq, y_sq, cols_sq = load_hai_csv(data_dir / sp_cfg["X_sel_q_file"])
    if cols_sq != feat_cols or np.any(y_sq > 0) or not np.isfinite(x_sq).all():
        raise ValueError("Invalid X_sel/X_q file schema or labels.")
    sq_w = DataLoader.create_windows(_std(x_sq), win_w, step=1, copy=False)
    half_sq = len(sq_w) // 2
    gap = int(sp_cfg["X_sel_q_gap_steps"])
    sel_w = np.ascontiguousarray(sq_w[max(0, half_sq - tail_cap) : half_sq], dtype=np.float32)
    q_start_min = min(len(sq_w), half_sq + gap)
    q_w = np.ascontiguousarray(sq_w[max(q_start_min, len(sq_w) - tail_cap) :], dtype=np.float32)
    del x_sq, sq_w

    x_cal, y_cal, cols_cal = load_hai_csv(data_dir / sp_cfg["X_cal_file"])
    x_hold, y_hold, cols_hold = load_hai_csv(data_dir / sp_cfg["X_hold_file"])
    if cols_cal != feat_cols or cols_hold != feat_cols or np.any(y_cal > 0) or np.any(y_hold > 0):
        raise ValueError("Invalid X_cal or X_hold schema or labels.")
    cal_s, hold_s = _std(x_cal), _std(x_hold)
    del x_cal, x_hold

    tests: list[dict[str, Any]] = []
    total_attacks = 0
    for fname in sp_cfg["X_test_files"]:
        x_te, y_te, cols_te = load_hai_csv(data_dir / fname)
        if cols_te != feat_cols:
            raise ValueError(f"Column mismatch in {fname}.")
        te_s = _std(x_te)
        y_tl = y_te[win_w - 1 :] if len(y_te) > win_w - 1 else y_te
        segs = _fast_segs(y_tl)
        total_attacks += len(segs)
        tests.append(
            {
                "name": Path(fname).stem,
                "te_w": DataLoader.create_windows(te_s, win_w, step=1, copy=False),
                "len_test": int(len(te_s)),
                "y_tl": y_tl,
                "segs": segs,
                "n_events": int(len(segs)),
            }
        )
        del x_te

    return {
        "k_channels": int(len(feat_cols)),
        "n_const_train_channels": n_const,
        "total_test_attacks": int(total_attacks),
        "tr_w": tr_w,
        "sel_w": sel_w,
        "q_w": q_w,
        "cal_w": DataLoader.create_windows(cal_s, win_w, step=1, copy=False),
        "hold_w": DataLoader.create_windows(hold_s, win_w, step=1, copy=False),
        "len_cal": int(len(cal_s)),
        "len_hold": int(len(hold_s)),
        "tests": tests,
        "win_c": win_c,
        "win_s": win_s,
    }


def _to_trailing_1d(raw: np.ndarray, seq_len: int, win_c: int, win_s: int) -> np.ndarray:
    clean = np.nan_to_num(raw, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float32, copy=False)
    pts, mask = aggregate_vector_stream(clean[:, None], seq_len, win_c, win_s, "trailing")
    return pts[mask, 0].astype(np.float64, copy=False)


def _evaluate_arm_on_tests(
    arm: str,
    seed: int,
    cal_raw: np.ndarray,
    hold_raw: np.ndarray,
    test_scores: dict[str, np.ndarray],
    split: dict[str, Any],
    diag: dict[str, float],
    gain_floor: float,
) -> list[dict[str, Any]]:
    wc, ws = int(split["win_c"]), int(split["win_s"])
    cal_pt = _to_trailing_1d(cal_raw, split["len_cal"], wc, ws)
    hold_pt = _to_trailing_1d(hold_raw, split["len_hold"], wc, ws)
    th = float(_rate_threshold(cal_pt, 0.005))
    hold_fpr = float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan")
    cal_kurt = float(compute_excess_kurtosis(cal_pt)) if len(cal_pt) > 10 else 0.0

    rows: list[dict[str, Any]] = []
    pooled_scores, pooled_y, pooled_segs, offset = [], [], [], 0
    for td in split["tests"]:
        tname = td["name"]
        raw_t = test_scores[tname]
        nonfinite = float(np.mean(~np.isfinite(raw_t))) if len(raw_t) else 0.0
        te_pt = _to_trailing_1d(raw_t, td["len_test"], wc, ws)
        y_tl, segs = td["y_tl"], td["segs"]
        pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
        pred = (te_pt > th).astype(np.int8)

        pauc = exact_pauc_er(te_pt, y_tl, segs, max_fprs=(0.05, 0.01))
        es = early_and_stratified_er(te_pt, y_tl, segs, th, early_windows=(64, 128))
        tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
        denom = 2 * tp + fp + fn
        er, dl = _fast_event_stats(segs, pred)
        n_det = sum(1 for gs, ge in segs if np.any(pred[gs:ge] > 0))
        rows.append(
            {
                "stream": f"HAI_22_04:{tname}",
                "scope": "per_file",
                "dataset": "HAI_22_04",
                "test_file": tname,
                "k_channels": int(split["k_channels"]),
                "n_const_train_channels": int(split["n_const_train_channels"]),
                "seed": int(seed),
                "arm": arm,
                "gain_floor": float(gain_floor),
                "n_events": int(len(segs)),
                "n_detected": int(n_det),
                "n_missed": int(len(segs) - n_det),
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er),
                "f1": float(2 * tp / denom) if denom > 0 else 0.0,
                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                "hold_fpr": hold_fpr,
                "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
                "cal_kurtosis": cal_kurt,
                "nonfinite_rate": nonfinite,
                **{k: float(v) for k, v in es.items()},
                **diag,
            }
        )
        pooled_scores.append(te_pt)
        pooled_y.append(y_tl)
        pooled_segs.extend([(gs + offset, ge + offset) for gs, ge in segs])
        offset += len(te_pt)

    all_s = np.concatenate(pooled_scores, axis=0)
    all_y = np.concatenate(pooled_y, axis=0)
    pos, nom = all_y > 0.5, ~(all_y > 0.5)
    pred = (all_s > th).astype(np.int8)
    pauc = exact_pauc_er(all_s, all_y, pooled_segs, max_fprs=(0.05, 0.01))
    es = early_and_stratified_er(all_s, all_y, pooled_segs, th, early_windows=(64, 128))
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    denom = 2 * tp + fp + fn
    er, dl = _fast_event_stats(pooled_segs, pred)
    n_det = sum(1 for gs, ge in pooled_segs if np.any(pred[gs:ge] > 0))
    rows.append(
        {
            "stream": "HAI_22_04:pooled_58",
            "scope": "pooled_58",
            "dataset": "HAI_22_04",
            "test_file": "pooled_58",
            "k_channels": int(split["k_channels"]),
            "n_const_train_channels": int(split["n_const_train_channels"]),
            "seed": int(seed),
            "arm": arm,
            "gain_floor": float(gain_floor),
            "n_events": int(len(pooled_segs)),
            "n_detected": int(n_det),
            "n_missed": int(len(pooled_segs) - n_det),
            "exact_pauc_05": float(pauc["exact_pauc_05"]),
            "exact_pauc_01": float(pauc["exact_pauc_01"]),
            "event_recall": float(er),
            "f1": float(2 * tp / denom) if denom > 0 else 0.0,
            "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
            "hold_fpr": hold_fpr,
            "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
            "cal_kurtosis": cal_kurt,
            "nonfinite_rate": 0.0,
            **{k: float(v) for k, v in es.items()},
            **diag,
        }
    )
    return rows


def summarize_hai(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Build per-file and pooled-58 summaries across seeds."""
    metrics = [
        "exact_pauc_05", "exact_pauc_01", "event_recall", "n_detected", "n_missed",
        "f1", "test_fpr", "hold_fpr", "mean_delay", "early64_er_op", "early64_pauc_05",
        "early128_pauc_05", "fit_sec", "score_sec",
    ]
    present = [m for m in metrics if m in df.columns]
    per_file = (
        df[df["scope"] == "per_file"]
        .groupby(["test_file", "arm"], as_index=False)[present]
        .mean(numeric_only=True)
        .to_dict("records")
    )
    mean_of_4 = (
        df[df["scope"] == "per_file"]
        .groupby(["test_file", "arm"], as_index=False)[present]
        .mean(numeric_only=True)
        .groupby("arm", as_index=False)[present]
        .mean(numeric_only=True)
        .to_dict("records")
    )
    pooled_58 = (
        df[df["scope"] == "pooled_58"]
        .groupby("arm", as_index=False)[present]
        .mean(numeric_only=True)
        .to_dict("records")
    )
    return {
        "frozen_config": cfg,
        "n_rows": int(len(df)),
        "k_channels": int(df["k_channels"].iloc[0]) if not df.empty else 0,
        "n_const_train_channels": int(df["n_const_train_channels"].iloc[0]) if not df.empty else 0,
        "pooled_58_summary": pooled_58,
        "mean_of_4_files_summary": mean_of_4,
        "per_file_summary": per_file,
    }


def run_hai_evaluation(
    data_dir: Path,
    cfg: dict[str, Any],
    out_csv: Path,
    out_json: Path,
    *,
    win_c: int = C,
    win_s: int = S,
    p1_epochs: int | None = None,
    p2_epochs: int | None = None,
    seeds: list[int] | None = None,
    arms: list[str] | None = None,
    max_tail: int | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Execute the frozen HAI 22.04 evaluation and checkpoint after every (seed, arm)."""
    md = cfg["model_defaults"]
    gain_floor = float(md["gain_floor"])
    run_seeds = list(md["seeds"]) if seeds is None else list(seeds)
    run_arms = list(md["arms"]) if arms is None else list(arms)
    ep1 = int(md["p1_epochs"]) if p1_epochs is None else int(p1_epochs)
    ep2 = int(md["p2_epochs"]) if p2_epochs is None else int(p2_epochs)

    split = build_hai_5block_split(data_dir, cfg, win_c=win_c, win_s=win_s, max_tail=max_tail)
    k_ch = split["k_channels"]
    print(
        f"[HAI 22.04] Loaded K={k_ch} ({split['n_const_train_channels']} const in X_tr), "
        f"tr_w={len(split['tr_w'])}, cal={split['len_cal']}, hold={split['len_hold']}, "
        f"total_attacks={split['total_test_attacks']}",
        flush=True,
    )

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(int(r["seed"]), str(r["arm"])) for r in rows if r.get("scope") == "pooled_58"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Deterministic classical online baselines fit once and replicated across seeds for table parity
    for arm_name, cls in (("OnlineLOO_NLMS", OnlineLOO_NLMS), ("OnlineLOO_RLS", OnlineLOO_RLS)):
        if arm_name not in run_arms or all((sd, arm_name) in done for sd in run_seeds):
            continue
        t0 = time.perf_counter()
        obj = cls(input_dim=k_ch, gain_floor=gain_floor)
        tel = obj.fit(split["tr_w"], split["sel_w"], split["q_w"])
        fit_s = time.perf_counter() - t0
        ts = time.perf_counter()
        cal_r, _ = obj.score_block(split["cal_w"])
        hold_r, _ = obj.score_block(split["hold_w"])
        te_map = {td["name"]: obj.score_block(td["te_w"])[0] for td in split["tests"]}
        sc_s = time.perf_counter() - ts
        diag = {**tel, "fit_sec": fit_s, "score_sec": sc_s}
        for sd in run_seeds:
            if (sd, arm_name) in done:
                continue
            rows.extend(_evaluate_arm_on_tests(arm_name, sd, cal_r, hold_r, te_map, split, diag, gain_floor))
            done.add((sd, arm_name))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[HAI 22.04] {arm_name:24s} fit={fit_s:.1f}s score={sc_s:.1f}s", flush=True)
        del obj, cal_r, hold_r, te_map
        gc.collect()

    neural_arms = [a for a in run_arms if a not in ("OnlineLOO_NLMS", "OnlineLOO_RLS")]
    for sd in run_seeds:
        if not any((sd, a) not in done for a in neural_arms):
            continue
        tf1 = time.perf_counter()
        torch.manual_seed(sd)
        np.random.seed(sd)
        m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
        p2_v1 = ep2 if "NeuralBTSP_V1" in neural_arms else 1
        tel_v1 = m_v1.fit_two_phase(
            split["tr_w"], split["sel_w"], split["q_w"], device, p1_epochs=ep1, p2_epochs=p2_v1, seed=sd
        )
        fit_v1 = time.perf_counter() - tf1

        if "NeuralBTSP_V1" in neural_arms and (sd, "NeuralBTSP_V1") not in done:
            ts = time.perf_counter()
            cal_r, _ = m_v1.score_block(split["cal_w"], enable_plasticity=True)
            hold_r, _ = m_v1.score_block(split["hold_w"], enable_plasticity=True)
            te_map = {td["name"]: m_v1.score_block(td["te_w"], enable_plasticity=True)[0] for td in split["tests"]}
            sc_s = time.perf_counter() - ts
            rows.extend(
                _evaluate_arm_on_tests(
                    "NeuralBTSP_V1", sd, cal_r, hold_r, te_map, split, {**tel_v1, "fit_sec": fit_v1, "score_sec": sc_s}, gain_floor
                )
            )
            done.add((sd, "NeuralBTSP_V1"))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[HAI 22.04] seed={sd} NeuralBTSP_V1            fit={fit_v1:.1f}s score={sc_s:.1f}s", flush=True)

        if any(a in neural_arms and (sd, a) not in done for a in ("CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast")):
            tf2 = time.perf_counter()
            torch.manual_seed(sd)
            np.random.seed(sd)
            m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
            tel_v2 = m_v2.fit_two_phase(
                split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=ep2, seed=sd, phase1_source=m_v1
            )
            fit_v2 = fit_v1 + (time.perf_counter() - tf2)
            for arm, pl in (("CA_NeuralBTSP_V2", True), ("CA_NeuralBTSP_V2_NoPlast", False)):
                if arm not in neural_arms or (sd, arm) in done:
                    continue
                ts = time.perf_counter()
                cal_r, _ = m_v2.score_block(split["cal_w"], enable_plasticity=pl)
                hold_r, _ = m_v2.score_block(split["hold_w"], enable_plasticity=pl)
                te_map = {td["name"]: m_v2.score_block(td["te_w"], enable_plasticity=pl)[0] for td in split["tests"]}
                sc_s = time.perf_counter() - ts
                diag = {**tel_v2, "learned_eta": tel_v2["learned_eta"] if pl else 0.0, "fit_sec": fit_v2, "score_sec": sc_s}
                rows.extend(_evaluate_arm_on_tests(arm, sd, cal_r, hold_r, te_map, split, diag, gain_floor))
                done.add((sd, arm))
                atomic_write_csv(pd.DataFrame(rows), out_csv)
                print(f"[HAI 22.04] seed={sd} {arm:24s} fit={fit_v2:.1f}s score={sc_s:.1f}s", flush=True)
            del m_v2

        if "NeuralDeltaFWP" in neural_arms and (sd, "NeuralDeltaFWP") not in done:
            tfd = time.perf_counter()
            torch.manual_seed(sd)
            np.random.seed(sd)
            dfwp = NeuralDeltaFWP(input_dim=k_ch, gain_floor=gain_floor).to(device)
            tel_d = dfwp.fit_two_phase(
                split["tr_w"], split["sel_w"], split["q_w"], device, p2_epochs=ep2, seed=sd, phase1_source=m_v1
            )
            fit_d = fit_v1 + (time.perf_counter() - tfd)
            ts = time.perf_counter()
            cal_r, _ = dfwp.score_block(split["cal_w"])
            hold_r, _ = dfwp.score_block(split["hold_w"])
            te_map = {td["name"]: dfwp.score_block(td["te_w"])[0] for td in split["tests"]}
            sc_s = time.perf_counter() - ts
            rows.extend(
                _evaluate_arm_on_tests(
                    "NeuralDeltaFWP", sd, cal_r, hold_r, te_map, split, {**tel_d, "fit_sec": fit_d, "score_sec": sc_s}, gain_floor
                )
            )
            done.add((sd, "NeuralDeltaFWP"))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[HAI 22.04] seed={sd} NeuralDeltaFWP           fit={fit_d:.1f}s score={sc_s:.1f}s", flush=True)
            del dfwp

        del m_v1
        gc.collect()

    df = pd.DataFrame(rows)
    atomic_write_csv(df, out_csv)
    atomic_write_json(summarize_hai(df, cfg), out_json)
    print(f"[HAI 22.04] Saved summary -> {out_json.name}", flush=True)
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Frozen-config BTSP evaluation on untouched HAI 22.04.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--frozen-config", type=Path, default=FROZEN_CFG_PATH)
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    if not args.frozen_config.exists():
        raise SystemExit(f"Frozen config missing: {args.frozen_config}; freeze settings before scoring HAI 22.04.")
    cfg = json.loads(args.frozen_config.read_text(encoding="utf-8"))
    run_hai_evaluation(args.data_dir, cfg, args.out_csv, args.out_json, resume=not args.no_resume)


if __name__ == "__main__":
    main()
