#!/usr/bin/env python3
"""Galilean Experiments #6 (VUS-PR & Detection Delay) & #7 (Calibration-Length Block Bootstrap).

Trains ONE shared VICReg encoder per (stream, seed) across ``dev19``, ``archive118``, and
``holdout131`` (3 seeds), evaluates both ``QuotientZCA`` (Resolvent, u=1e-3) and ``Ridge_Fixed``
(Ridge, u=1e-3) for:
  - Exp #6: Exact ``TheDatumOrg/VUS`` VUS-PR & VUS-ROC (window_size=64, thre=250) plus
    missed-event-aware detection delay summaries under both ``cal0.005`` and ``SPOT``.
  - Exp #7: Calibration-length block bootstrap on ``QuotientZCA`` separating finite sample size
    (IID->cal), serial dependence (MBB->cal), nominal inter-block drift (MBB->hold), and
    train-to-test shift (MBB->test_nom), reporting median, Q75, P95, and worst-stream FPR.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.invariant_attractor import DEFAULT_WIN_LEN

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    encode_pre_sphere_std,
    fit_scale_norm_resolvent,
    fit_shared_vicreg_encoder,
    lift_dict,
)
from scripts._quotient_vus_calib import (
    calibration_length_bootstrap,
    compute_delay_summary,
    compute_vus_metrics,
)
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, SUITE_N
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SUITES: tuple[str, ...] = ("dev19", "archive118", "holdout131")
ARMS: tuple[tuple[str, str], ...] = (("QuotientZCA", "fixed"), ("Ridge_Fixed", "ridge:fixed"))
CAL_LENGTHS: tuple[int, ...] = (250, 500, 1000, 2000, 4000)


def _summarize_vus_delay(df: pd.DataFrame) -> dict[str, Any]:
    cols = [
        "vus_roc", "vus_pr", "range_auc_roc_w", "range_auc_pr_w", "point_auc_roc", "point_auc_pr",
        "event_recall", "miss_rate", "n_events", "n_detected", "n_missed",
        "cond_delay_mean", "cond_delay_median", "cond_rel_delay_mean",
        "censored_delay_mean", "censored_rel_delay_mean", "det_le16", "det_le64", "det_le128",
        "test_fpr", "hold_fpr",
    ]
    out: dict[str, Any] = {"n_streams": int(df["stream"].nunique()), "rules": {}}
    for rule in ("cal0.005", "SPOT"):
        sub = df[df["rule"] == rule]
        s_avg = sub.groupby(["model", "dataset", "stream"], as_index=False)[[c for c in cols if c in sub.columns]].mean()
        rows_o, rows_m = [], []
        for m, g in s_avg.groupby("model"):
            rec = {"model": m, "n_streams": int(len(g)), "n_streams_with_events": int(g["vus_pr"].notna().sum())}
            for c in cols:
                if c in g.columns:
                    rec[c] = float(g[c].mean(skipna=True))
            # Aggregate total event-weighted miss rate (across seed-averaged event counts)
            tot_ev = float(g["n_events"].sum())
            tot_miss = float(g["n_missed"].sum())
            rec["pooled_event_miss_rate"] = tot_miss / tot_ev if tot_ev > 0 else float("nan")
            rows_o.append(rec)
        for m, g in s_avg.groupby(["model", "dataset"]).mean(numeric_only=True).groupby(level=0):
            rec_m = {"model": m, "n_datasets": int(len(g))}
            for c in ("vus_roc", "vus_pr", "event_recall", "miss_rate", "cond_delay_mean", "censored_delay_mean", "censored_rel_delay_mean", "det_le64", "test_fpr"):
                if c in g.columns:
                    rec_m[c] = float(g[c].mean(skipna=True))
            rows_m.append(rec_m)
        out["rules"][rule] = {"overall": rows_o, "dataset_macro": rows_m}
    return out


def _summarize_calib_bootstrap(df: pd.DataFrame) -> dict[str, Any]:
    regimes = (
        "iid_to_cal_fpr",
        "mbb_to_cal_fpr",
        "mbb_to_hold_fpr",
        "mbb_to_test_nom_fpr",
        "chrono_to_hold_fpr",
        "chrono_to_test_nom_fpr",
    )
    s_avg = df.groupby(["cal_len_label", "dataset", "stream"], as_index=False)[
        list(regimes) + ["cal_len_target", "cal_len_actual", "tau_iid_std", "tau_mbb_std"]
    ].mean()
    rows: list[dict[str, Any]] = []
    for lbl, g in s_avg.groupby("cal_len_label"):
        tgt_val = -1 if str(lbl) == "full" else int(round(float(g["cal_len_target"].iloc[0])))
        rec: dict[str, Any] = {
            "cal_len_label": str(lbl),
            "cal_len_target": tgt_val,
            "n_streams": int(len(g)),
            "median_actual_cal_len": float(np.median(g["cal_len_actual"])),
            "tau_iid_std_mean": float(g["tau_iid_std"].mean()),
            "tau_mbb_std_mean": float(g["tau_mbb_std"].mean()),
        }
        for reg in regimes:
            v = g[reg].dropna().to_numpy(dtype=np.float64)
            if len(v) == 0:
                continue
            rec[f"{reg}_mean"] = float(np.mean(v))
            rec[f"{reg}_median"] = float(np.median(v))
            rec[f"{reg}_q75"] = float(np.percentile(v, 75.0))
            rec[f"{reg}_p95"] = float(np.percentile(v, 95.0))
            rec[f"{reg}_max"] = float(np.max(v))
        rows.append(rec)
    rows.sort(key=lambda r: (r["cal_len_target"] < 0, r["cal_len_target"]))
    return {"n_streams": int(s_avg["stream"].nunique()), "by_cal_length": rows}


def run_suite(
    suite: str,
    vus_csv: Path,
    cal_csv: Path,
    seeds: tuple[int, ...],
    device: torch.device,
    *,
    window_size: int = 64,
    n_boot: int = 200,
    resume: bool = True,
    max_streams: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]

    vus_rows = pd.read_csv(vus_csv).to_dict("records") if (resume and vus_csv.exists()) else []
    cal_rows = pd.read_csv(cal_csv).to_dict("records") if (resume and cal_csv.exists()) else []
    done_vus = {(str(r["stream"]), int(r["seed"]), str(r["model"])) for r in vus_rows if r.get("rule") == "cal0.005"}
    done_cal = {(str(r["stream"]), int(r["seed"])) for r in cal_rows}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo_seeds = [
            int(sd) for sd in seeds
            if (s_key, int(sd)) not in done_cal or any((s_key, int(sd), a) not in done_vus for a, _ in ARMS)
        ]
        if not todo_seeds:
            continue

        train, test, y = load_stream(ds, ch)
        sp, tr64 = _split_nominal_5block_post(train, test), make_tr64_windows(train)
        va_w, k_ch = sp["post_w"][int(sp["offset_va"]) :], int(train.shape[1])
        len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
        del train, test

        for sd in todo_seeds:
            model, _ = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN)
            tr_lat = lift_dict(encode_pre_sphere_std(model, tr64, device))["QuotSphere"]
            va_lat = lift_dict(encode_pre_sphere_std(model, va_w, device))["QuotSphere"]
            te_lat = lift_dict(encode_pre_sphere_std(model, sp["te_w"], device))["QuotSphere"]
            del model

            for arm_name, mode in ARMS:
                need_v = (s_key, sd, arm_name) not in done_vus
                need_c = (arm_name == "QuotientZCA") and ((s_key, sd) not in done_cal)
                if not (need_v or need_c):
                    continue
                mem, _ = fit_scale_norm_resolvent(tr_lat, mode=mode, u_or_alpha=DEFAULT_U)
                va_s, te_s = mem.score_latents(va_lat), mem.score_latents(te_lat)
                v_pt, t_pt, tm = _series((va_s, te_s), len_va, len_test, "trailing")
                h = len(v_pt) // 2
                cal_pt, hold_pt = v_pt[:h], v_pt[h + S :]
                y_tl = y[tm]
                segs = _fast_segs(y_tl)
                nom = ~(y_tl > 0.5)

                if need_v:
                    vus_m = compute_vus_metrics(y_tl, t_pt, window_size=window_size, thre=250)
                    th_cal = float(_rate_threshold(cal_pt, 0.005))
                    th_spot = float(thresholds(cal_pt)[0]["SPOT"])
                    for rule_name, th in (("cal0.005", th_cal), ("SPOT", th_spot)):
                        pred = (t_pt > th).astype(np.int8)
                        dsum = compute_delay_summary(segs, pred)
                        vus_rows.append(
                            {
                                "suite": suite, "dataset": ds, "channel": ch, "stream": s_key,
                                "k_channels": k_ch, "seed": sd, "model": arm_name, "rule": rule_name,
                                "len_test": int(len(t_pt)),
                                **vus_m, **dsum,
                                "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
                                "hold_fpr": float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan"),
                            }
                        )
                    done_vus.add((s_key, sd, arm_name))

                if need_c:
                    boot_rows = calibration_length_bootstrap(
                        cal_pt, hold_pt, t_pt[nom], lengths=CAL_LENGTHS, block_len=DEFAULT_WIN_LEN, n_boot=n_boot, seed=sd * 1000 + idx
                    )
                    for br in boot_rows:
                        cal_rows.append({"suite": suite, "dataset": ds, "channel": ch, "stream": s_key, "seed": sd, **br})
                    done_cal.add((s_key, sd))
                del mem
            del tr_lat, va_lat, te_lat

        del sp, tr64, va_w, y
        gc.collect()
        atomic_write_csv(pd.DataFrame(vus_rows), vus_csv)
        atomic_write_csv(pd.DataFrame(cal_rows), cal_csv)
        last_vp = vus_rows[-2]["vus_pr"] if len(vus_rows) >= 2 else float("nan")
        print(f"[VUS+CAL {suite.upper()} {idx:3d}/{len(streams)}] {s_key:26s} VUS-PR={last_vp:.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return pd.DataFrame(vus_rows), pd.DataFrame(cal_rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Galilean Experiments #6 (VUS-PR/Delay) & #7 (Calibration Bootstrap).")
    ap.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    suf = "_smoke" if args.max_streams else ""
    vus_summary: dict[str, Any] = {"seeds": list(seeds), "window_size": args.window_size, "suites": {}}
    cal_summary: dict[str, Any] = {"seeds": list(seeds), "block_len": DEFAULT_WIN_LEN, "n_boot": args.n_boot, "suites": {}}

    for suite in args.suites:
        v_csv = REPORTS / f"quotient_vus_delay_{suite}{suf}.csv"
        c_csv = REPORTS / f"quotient_calib_bootstrap_{suite}{suf}.csv"
        v_df, c_df = run_suite(
            suite, v_csv, c_csv, seeds, device,
            window_size=args.window_size, n_boot=args.n_boot, resume=not args.no_resume, max_streams=args.max_streams,
        )
        if args.max_streams is None:
            vus_summary["suites"][suite] = _summarize_vus_delay(v_df)
            cal_summary["suites"][suite] = _summarize_calib_bootstrap(c_df)

    if args.max_streams is None:
        atomic_write_json(_sanitize_json(vus_summary), REPORTS / "quotient_vus_delay_summary.json")
        atomic_write_json(_sanitize_json(cal_summary), REPORTS / "quotient_calib_bootstrap_summary.json")
        print("[VUS+CAL] Saved summaries -> quotient_vus_delay_summary.json, quotient_calib_bootstrap_summary.json", flush=True)


if __name__ == "__main__":
    main()
