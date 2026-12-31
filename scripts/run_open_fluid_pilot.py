#!/usr/bin/env python3
"""1-Seed Kill-Fast Head-to-Head Pilot: Crouzeix-MZ-FDT & BGK-Permanence-AD vs. Strip-the-Physics Controls.

Strictly [INV-FROZEN-DEV-ONLY] (hard quarantine blocking Main-118, Holdout-131, HAI test2..4, GHL 21..48):
Runs 7 matched arms (seed=42) on 24 dev streams (Dev-19 + HAI_22_04:test1 + GHL-dev4) with
identical causal splits, identical cal0.005 + SPOT thresholds, and identical per-channel aggregation:
  1. CrouzeixMZ_FDT                   : Maxwell frontend + Crouzeix LHP + Passive Prony-MZ + 2nd-FDT score
  2. CrouzeixMZ_FDT_Boxcar            : Ablation stripping Maxwell frontend -> rigid W=64 boxcar
  3. HeteroscedasticConv_StripPhysics : Equal-param unconstrained hetero conv + identical 2-sided FDT score
  4. BGK_Permanence                   : Maxwell frontend + D1Q5 Hermite MRT-BGK + #149 permanence + H-div
  5. CategoricalBinnedConv_StripPhys  : Equal-param D1Q5 binned conv (NO Hermite MRT collision) + H-div
  6. UnconstrainedMSE_Maxwell         : Equal-param deterministic 1-step MSE conv + Maxwell frontend
  7. ZeroPred_Maxwell                 : 0-param input-matched classical control on Maxwell frontend
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.open_fluid import OpenFluidDetector

from scripts._quotient_vus_calib import compute_delay_summary, compute_vus_metrics
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR as HAI_DATA_DIR, load_hai_csv
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.run_quotient_r3_core_controls import _pauc_er_11
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json, load_streams_19
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

FORBIDDEN_HAI_FILES: tuple[str, ...] = ("test2.csv", "test3.csv", "test4.csv")
ALLOWED_GHL_DEV_STREAMS: tuple[str, ...] = (
    "17_Lev_fault_Temp_corr_seed_57_vars_23",
    "18_Lev_fault_Temp_corr_seed_59_vars_23",
    "19_Lev_fault_Temp_corr_seed_62_vars_23",
    "20_Lev_fault_Temp_corr_seed_67_vars_23",
)
HAI_TEST1_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A101", ("P1_PCV01D",)),
    ("A102", ("P1_LCV01D",)),
    ("A103", ("P1_FCV03D", "P1_FT03")),
    ("A104", ("P3_LCV01D",)),
    ("A105", ("P1_B3004",)),
    ("A106", ("P1_PP04",)),
    ("A107", ("P1_FCV01D",)),
)

REPORTS = ROOT / "reports"
OUT_CSV = REPORTS / "open_fluid_pilot_results.csv"
OUT_LOC_CSV = REPORTS / "open_fluid_pilot_hai_loc.csv"
OUT_JSON = REPORTS / "open_fluid_pilot_summary.json"
WIN_VUS: int = 64

ARMS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("CrouzeixMZ_FDT", {"mode": "crouzeix_mz_fdt", "frontend_mode": "maxwell"}),
    ("CrouzeixMZ_FDT_Boxcar", {"mode": "crouzeix_mz_fdt", "frontend_mode": "boxcar"}),
    ("HeteroscedasticConv_StripPhysics", {"mode": "hetero_conv", "frontend_mode": "maxwell"}),
    ("BGK_Permanence", {"mode": "bgk_permanence", "frontend_mode": "maxwell"}),
    ("CategoricalBinnedConv_StripPhys", {"mode": "cat_binned_conv", "frontend_mode": "maxwell"}),
    ("UnconstrainedMSE_Maxwell", {"mode": "mse_conv", "frontend_mode": "maxwell"}),
    ("ZeroPred_Maxwell", {"mode": "zero_pred_maxwell", "frontend_mode": "maxwell"}),
)


def _load_dev19_spec(ds: str, ch: str) -> dict[str, Any]:
    train, test, y_full = load_stream(ds, ch)
    n_tot = len(train)
    n_val = int(n_tot * 0.35)
    n_tr = n_tot - n_val
    offset_va = max(416, int(n_tot * 0.22))
    n_fit = n_tr - offset_va
    x_fit = np.ascontiguousarray(train[:n_fit], dtype=np.float64)
    x_va = np.ascontiguousarray(train[-n_val:], dtype=np.float64)
    x_te = np.ascontiguousarray(test, dtype=np.float64)
    align_slice = W - 1  # 319 -> exact alignment with Dev-19 QuotientZCA & Step-2 knockout
    y_tl = (y_full[align_slice:] > 0).astype(np.int8)
    return {
        "cohort": "Dev-19",
        "stream": f"{ds}:{ch}",
        "dataset": ds,
        "channel": ch,
        "k_channels": int(train.shape[1]),
        "x_fit_segments": [x_fit],
        "x_va_raw": x_va,
        "x_cal_raw": None,
        "x_hold_raw": None,
        "x_te_raw": x_te,
        "align_slice": align_slice,
        "h_s": (len(x_va) - align_slice) // 2,
        "y_tl": y_tl,
        "segs": _fast_segs(y_tl),
        "feat_cols": [f"c{i}" for i in range(train.shape[1])],
    }


def _load_hai_test1_spec() -> dict[str, Any]:
    """Load HAI_22_04 file-level causal split using test1.csv ONLY (strictly quarantines test2..4)."""
    fit_segs: list[np.ndarray] = []
    feat_cols: list[str] | None = None
    for fname in ("train1.csv", "train2.csv", "train3.csv", "train4.csv"):
        x, y, cols = load_hai_csv(HAI_DATA_DIR / fname)
        assert not np.any(y > 0), f"Unexpected attack rows in {fname}"
        feat_cols = cols if feat_cols is None else feat_cols
        fit_segs.append(np.ascontiguousarray(x, dtype=np.float64))
    x_cal, y_cal, _ = load_hai_csv(HAI_DATA_DIR / "train5.csv")
    x_hold, y_hold, _ = load_hai_csv(HAI_DATA_DIR / "train6.csv")
    assert not np.any(y_cal > 0) and not np.any(y_hold > 0)
    test_file = "test1.csv"
    assert test_file not in FORBIDDEN_HAI_FILES
    x_te, y_te, _ = load_hai_csv(HAI_DATA_DIR / test_file)
    sl_h = W - 1  # 319
    y_h = (y_te[sl_h:] > 0).astype(np.int8)
    assert feat_cols is not None
    return {
        "cohort": "HAI-dev1",
        "stream": "HAI_22_04:test1",
        "dataset": "HAI_22_04",
        "channel": "test1",
        "k_channels": int(x_te.shape[1]),
        "x_fit_segments": fit_segs,
        "x_va_raw": None,
        "x_cal_raw": np.ascontiguousarray(x_cal, dtype=np.float64),
        "x_hold_raw": np.ascontiguousarray(x_hold, dtype=np.float64),
        "x_te_raw": np.ascontiguousarray(x_te, dtype=np.float64),
        "align_slice": sl_h,
        "h_s": 0,
        "y_tl": y_h,
        "segs": _fast_segs(y_h),
        "feat_cols": list(feat_cols),
    }


def _compute_hai_test1_localization(
    arm: str, seed: int, per_sensor: np.ndarray, feat_cols: list[str], segs: list[tuple[int, int]]
) -> list[dict[str, Any]]:
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}
    rows: list[dict[str, Any]] = []
    for (st, en), (atk_id, targets) in zip(segs, HAI_TEST1_TARGETS):
        seg_scores = per_sensor[st : en + 1]
        peak_vec = np.max(seg_scores, axis=0)
        order = np.argsort(-peak_vec)
        rank_map = {int(c): r + 1 for r, c in enumerate(order)}
        t_ranks = [rank_map[col_to_idx[t]] for t in targets if t in col_to_idx]
        best_r = min(t_ranks) if t_ranks else len(feat_cols)
        rows.append({
            "arm": arm,
            "seed": int(seed),
            "attack_id": atk_id,
            "targets": ",".join(targets),
            "best_rank_peak": int(best_r),
            "top1_hit": float(best_r <= 1),
            "top3_hit": float(best_r <= 3),
            "top5_hit": float(best_r <= 5),
            "mrr": float(1.0 / best_r),
            "top3_pred": ",".join(feat_cols[int(i)] for i in order[:3]),
        })
    return rows


def _build_dev_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    # 1. Dev-19 (19 streams)
    for ds, ch in load_streams_19():
        specs.append(_load_dev19_spec(ds, ch))

    # 2. HAI_22_04:test1 ONLY (strictly quarantines test2..4)
    specs.append(_load_hai_test1_spec())

    # 3. GHL-dev4 ONLY (strictly quarantines the other 10 GHL streams)
    for ch in ALLOWED_GHL_DEV_STREAMS:
        g = _load_dev19_spec("GHL", ch)
        g["cohort"] = "GHL-dev4"
        specs.append(g)
    return specs


def _score_splits(spec: dict[str, Any], det: OpenFluidDetector) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    sl = int(spec["align_slice"])
    if spec["x_va_raw"] is not None:
        h_s = int(spec["h_s"])
        va_sc = det.score(spec["x_va_raw"])[sl:]
        te_c = det.score_components(spec["x_te_raw"])
        return va_sc[:h_s], va_sc[h_s + S :], te_c["score"][sl:], te_c
    cal_sc = det.score(spec["x_cal_raw"])[sl:]
    hold_sc = det.score(spec["x_hold_raw"])[sl:]
    te_c = det.score_components(spec["x_te_raw"])
    return cal_sc, hold_sc, te_c["score"][sl:], te_c


def _eval_arm(
    spec: dict[str, Any],
    seed: int,
    arm: str,
    cal_s: np.ndarray,
    hold_s: np.ndarray,
    te_s: np.ndarray,
    extra: dict[str, Any],
) -> list[dict[str, Any]]:
    cal_s = np.nan_to_num(cal_s.astype(np.float64), nan=1e6, posinf=1e6, neginf=0.0)
    hold_s = np.nan_to_num(hold_s.astype(np.float64), nan=1e6, posinf=1e6, neginf=0.0)
    te_s = np.nan_to_num(te_s.astype(np.float64), nan=1e6, posinf=1e6, neginf=0.0)
    y_tl, segs = spec["y_tl"], spec["segs"]
    pos, nom = y_tl > 0, y_tl == 0
    has_both = bool(np.any(pos) and np.any(nom))

    pa5, pa1 = _pauc_er_11(te_s, y_tl, segs)
    ex5 = float(exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05,))["exact_pauc_05"]) if (has_both and segs) else float("nan")
    vus = compute_vus_metrics(y_tl, te_s, window_size=WIN_VUS) if (has_both and segs) else {"vus_pr": float("nan"), "vus_roc": float("nan")}
    auroc = float(roc_auc_score(y_tl, te_s)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_tl, te_s)) if has_both else float("nan")

    tau_cal = float(_rate_threshold(cal_s, 0.005))
    tau_spot = float(thresholds(cal_s)[0]["SPOT"])
    out: list[dict[str, Any]] = []
    for rule, tau in (("cal0.005", tau_cal), ("SPOT", tau_spot)):
        pred = (te_s > tau).astype(np.int8)
        tp = int(np.sum((pred > 0) & pos))
        fp = int(np.sum((pred > 0) & nom))
        fn = int(np.sum((pred == 0) & pos))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
        dly = compute_delay_summary(segs, pred)
        out.append({
            "cohort": spec["cohort"],
            "stream": spec["stream"],
            "dataset": spec["dataset"],
            "k_channels": int(spec["k_channels"]),
            "seed": int(seed),
            "arm": arm,
            "rule": rule,
            "tau": tau,
            "vus_pr": float(vus["vus_pr"]),
            "vus_roc": float(vus["vus_roc"]),
            "auroc": auroc,
            "pr_auc": pr_auc,
            "pA@5": float(pa5),
            "pA@1": float(pa1),
            "exact_pauc_05": ex5,
            "event_recall": float(dly["event_recall"]),
            "f1": float(f1),
            "hold_fpr": float(np.mean(hold_s > tau)) if len(hold_s) else float("nan"),
            "test_fpr": float(np.mean(pred[nom] > 0)) if np.any(nom) else float("nan"),
            **extra,
        })
    return out


def _paired_summary(df_dev: pd.DataFrame, arm_a: str, arm_b: str) -> dict[str, Any]:
    pa = df_dev[df_dev["arm"] == arm_a].set_index("stream")
    pb = df_dev[df_dev["arm"] == arm_b].set_index("stream")
    common = sorted(set(pa.index) & set(pb.index))
    res: dict[str, Any] = {"arm_a": arm_a, "arm_b": arm_b, "n": len(common), "metrics": {}}
    rng = np.random.default_rng(42)
    for m in ("vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr"):
        diff = (pa.loc[common, m] - pb.loc[common, m]).to_numpy(dtype=np.float64)
        diff = diff[np.isfinite(diff)]
        if len(diff) == 0:
            continue
        boots = rng.choice(diff, size=(2000, len(diff)), replace=True).mean(axis=1)
        nz = diff[np.abs(diff) > 1e-12]
        pval = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan")
        res["metrics"][m] = {
            "mean_diff": float(np.mean(diff)),
            "median_diff": float(np.median(diff)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "wins": int(np.sum(diff > 1e-9)),
            "losses": int(np.sum(diff < -1e-9)),
            "wilcoxon_p": pval,
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[open_fluid_pilot] device={device}, seed={args.seed}, epochs={args.epochs}", flush=True)
    specs = _build_dev_specs()
    print(f"[open_fluid_pilot] Loaded {len(specs)} quarantined dev streams (19 Dev-19 + 1 HAI-dev1 + 4 GHL-dev4)", flush=True)

    t_all = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        t_s = time.perf_counter()
        sl = int(spec["align_slice"])
        fit_segs = spec["x_fit_segments"]
        stream_tag = f"[{idx:02d}/{len(specs)}] {spec['cohort']:8s} {spec['stream']} (K={spec['k_channels']})"
        arm_briefs = []
        for arm_name, kw in ARMS:
            t0 = time.perf_counter()
            det = OpenFluidDetector(seed=args.seed, epochs=args.epochs, device=device, **kw).fit(fit_segs)
            dt = float(time.perf_counter() - t0)
            cal_s, hold_s, te_s, te_c = _score_splits(spec, det)
            extra = {
                "n_params": det.n_params,
                "best_epoch": int(det.best_epoch_),
                "val_loss_init": float(det.val_loss_init_),
                "val_loss_best": float(det.val_loss_best_),
                "fit_sec": dt,
            }
            ev = _eval_arm(spec, args.seed, arm_name, cal_s, hold_s, te_s, extra)
            all_rows.extend(ev)
            cal_row = ev[0]
            arm_briefs.append(f"{arm_name[:9]}={cal_row['vus_pr']:.3f}(fpr={cal_row['test_fpr']:.3f})")
            if spec["dataset"] == "HAI_22_04":
                loc_rows.extend(
                    _compute_hai_test1_localization(
                        arm_name, args.seed, te_c["state_per_sensor"][sl:], spec["feat_cols"], spec["segs"]
                    )
                )
            del det
        atomic_write_csv(pd.DataFrame(all_rows), OUT_CSV)
        if loc_rows:
            atomic_write_csv(pd.DataFrame(loc_rows), OUT_LOC_CSV)
        print(f"{stream_tag} ({time.perf_counter()-t_s:.1f}s): " + " | ".join(arm_briefs), flush=True)
        gc.collect()

    df = pd.DataFrame(all_rows)
    elapsed = float(time.perf_counter() - t_all)

    summary: dict[str, Any] = {
        "n_streams": len(specs),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "elapsed_sec": elapsed,
        "quarantine": {
            "forbidden_hai_files": list(FORBIDDEN_HAI_FILES),
            "allowed_ghl_dev": list(ALLOWED_GHL_DEV_STREAMS),
        },
        "cohorts": {},
        "paired_dev19": {},
    }

    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        summary["cohorts"][cohort] = {}
        for rule in ("cal0.005", "SPOT"):
            sub = df[(df["cohort"] == cohort) & (df["rule"] == rule)]
            grp = (
                sub.groupby("arm")[["vus_pr", "vus_roc", "auroc", "pA@5", "event_recall", "f1", "test_fpr", "hold_fpr", "n_params", "fit_sec"]]
                .mean()
                .reset_index()
                .sort_values("vus_pr", ascending=False)
            )
            summary["cohorts"][cohort][rule] = grp.to_dict(orient="records")

    df_dev_cal = df[(df["cohort"] == "Dev-19") & (df["rule"] == "cal0.005")]
    pairs = [
        ("CrouzeixMZ_FDT", "HeteroscedasticConv_StripPhysics"),
        ("CrouzeixMZ_FDT", "CrouzeixMZ_FDT_Boxcar"),
        ("CrouzeixMZ_FDT", "UnconstrainedMSE_Maxwell"),
        ("CrouzeixMZ_FDT", "ZeroPred_Maxwell"),
        ("BGK_Permanence", "CategoricalBinnedConv_StripPhys"),
        ("BGK_Permanence", "HeteroscedasticConv_StripPhysics"),
        ("BGK_Permanence", "UnconstrainedMSE_Maxwell"),
        ("BGK_Permanence", "ZeroPred_Maxwell"),
        ("CrouzeixMZ_FDT", "BGK_Permanence"),
    ]
    summary["paired_dev19"]["cal0.005"] = [_paired_summary(df_dev_cal, a, b) for a, b in pairs]

    if loc_rows:
        df_loc = pd.DataFrame(loc_rows)
        summary["hai_localization"] = (
            df_loc.groupby("arm")[["top1_hit", "top3_hit", "top5_hit", "mrr"]]
            .mean()
            .reset_index()
            .sort_values("top3_hit", ascending=False)
            .to_dict(orient="records")
        )

    atomic_write_json(_sanitize_json(summary), OUT_JSON)
    print(f"\n[open_fluid_pilot] COMPLETE in {elapsed:.1f}s -> {OUT_JSON}", flush=True)
    for cohort in ("Dev-19", "HAI-dev1", "GHL-dev4"):
        print(f"\n=== {cohort} (cal0.005) ===")
        for r in summary["cohorts"][cohort]["cal0.005"]:
            print(
                f"  {r['arm']:34s} VUS-PR={r['vus_pr']:.4f}  VUS-ROC={r['vus_roc']:.4f}  "
                f"pA@5={r['pA@5']:.4f}  ER={r['event_recall']:.4f}  F1={r['f1']:.4f}  "
                f"tFPR={r['test_fpr']:.4f}  params={int(r['n_params'])}"
            )


if __name__ == "__main__":
    main()
