#!/usr/bin/env python3
"""Canonical Multi-Suite Benchmark for CellAutonomousNeuralBTSPModel (V2).

Evaluates ``CA_NeuralBTSP_V2`` (plus matched online-adaptive & fast-weight arms)
under exact 5-block causal trailing + X_cal p99.5 protocol parity, sharing one
frozen Phase-1 LOO CA3 backbone across neural fast-weight arms per (stream, seed).

``--gain-floor`` applies one score-filter floor to every arm. Choose it on Dev-19 only: run
``--suite dev19 --gain-floor F`` for each candidate F (including 0), then
``--suite dev19 --select-gain-floor F1 F2 ...`` freezes the winner. Other suites reject a
nonzero floor that differs from the frozen one.
"""

from __future__ import annotations

import argparse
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

# Import run_laminar_paired_benchmarks first to avoid circular scoring init
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_btsp_asymet_validation import _load_suite_streams
from scripts.run_btsp_crosswin_ablation import _clustered_inference
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.online_adaptive_baselines import NeuralDeltaFWP, OnlineLOO_NLMS, OnlineLOO_RLS
from src.scoring.evt_calibrator import compute_excess_kurtosis

ALL_ARMS = (
    "CA_NeuralBTSP_V2",
    "CA_NeuralBTSP_V2_NoPlast",
    "NeuralBTSP_V1",
    "NeuralDeltaFWP",
    "OnlineLOO_NLMS",
    "OnlineLOO_RLS",
)
SUMMARY_METRICS = [
    "exact_pauc_05",
    "exact_pauc_01",
    "event_recall",
    "f1",
    "test_fpr",
    "hold_fpr",
    "mean_delay",
    "early64_er_op",
    "early64_pauc_05",
    "early128_er_op",
    "early128_pauc_05",
    "dur_short_pauc_05",
    "dur_med_pauc_05",
    "dur_long_pauc_05",
    "max_abs_w",
    "nonfinite_rate",
    "fit_sec",
    "score_sec",
]


def _resolve_suite(suite: str) -> list[tuple[str, str]]:
    if suite in ("dev19", "act11", "rem24", "ghl14"):
        return _resolve_unified_streams(suite, None)
    if suite == "archive118":
        return _load_suite_streams("archive118")
    if suite == "prospective131":
        return discover_prospective_streams(("cicids", "MITDB", "SVDB"))
    raise ValueError(f"Unknown suite: {suite}")


GAIN_FLOOR_JSON = ROOT / "reports" / "ca_neural_btsp_v2_gain_floor_frozen.json"


def _default_prefix(suite: str, gain_floor: float) -> str:
    return f"reports/ca_neural_btsp_v2_{suite}" + (f"_gf{gain_floor:g}" if gain_floor > 0.0 else "")


def select_gain_floor(floors: list[float]) -> dict[str, Any]:
    """Freeze the Dev-19 floor with the highest CA pA@5; ties within 1e-6 go to the lower tFPR."""
    n_dev, table = len(_resolve_suite("dev19")), []
    for floor in sorted(set(floors)):
        path = ROOT / f"{_default_prefix('dev19', floor)}_real.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run --suite dev19 --gain-floor {floor:g} first.")
        df = pd.read_csv(path)
        ca = df[df["arm"] == "CA_NeuralBTSP_V2"].groupby("stream")[["exact_pauc_05", "test_fpr", "hold_fpr", "event_recall"]].mean()
        if len(ca) != n_dev:
            raise RuntimeError(f"{path.name} covers {len(ca)} of {n_dev} Dev-19 streams; finish that run first.")
        table.append({"gain_floor": floor, **ca.mean().to_dict()})
    best = max(r["exact_pauc_05"] for r in table)
    chosen = min((r for r in table if best - r["exact_pauc_05"] <= 1e-6), key=lambda r: r["test_fpr"])
    frozen = {"gain_floor": chosen["gain_floor"], "rule": "Dev-19 max CA pA@5, tie-break lower tFPR", "sweep": table}
    atomic_write_json(frozen, GAIN_FLOOR_JSON)
    return frozen


def _check_gain_floor_is_frozen(suite: str, gain_floor: float) -> None:
    """Refuse to evaluate a floor that Dev-19 did not select."""
    if suite == "dev19" or gain_floor == 0.0:
        return
    frozen = json.loads(GAIN_FLOOR_JSON.read_text(encoding="utf-8"))["gain_floor"] if GAIN_FLOOR_JSON.exists() else None
    if frozen is None or abs(float(frozen) - gain_floor) > 1e-12:
        raise SystemExit(f"--gain-floor {gain_floor:g} is not the Dev-19 frozen value ({frozen}); run --select-gain-floor first.")


def _score_and_eval(
    arm: str,
    cal_raw: np.ndarray,
    hold_raw: np.ndarray,
    te_raw: np.ndarray,
    len_va: int,
    len_test: int,
    meta: dict[str, Any],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    diag: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    nonfinite = float(np.mean(~np.isfinite(te_raw))) if len(te_raw) else 0.0
    cal_c = np.nan_to_num(cal_raw, nan=0.0, posinf=1e6, neginf=0.0)
    hold_c = np.nan_to_num(hold_raw, nan=0.0, posinf=1e6, neginf=0.0)
    te_c = np.nan_to_num(te_raw, nan=0.0, posinf=1e6, neginf=0.0)

    cal_pt, hold_pt, te_pt = _to_trailing_points(cal_c, hold_c, te_c, len_va, len_test)
    th = float(_rate_threshold(cal_pt, 0.005))
    hold_fpr = float(np.mean(hold_pt > th)) if len(hold_pt) else float("nan")
    kurt = float(compute_excess_kurtosis(cal_pt)) if len(cal_pt) > 10 else 0.0
    pred = (te_pt > th).astype(np.int8)

    pauc = exact_pauc_er(te_pt, y_tl, segs_real, max_fprs=(0.05, 0.01))
    es = early_and_stratified_er(te_pt, y_tl, segs_real, th, early_windows=(64, 128))
    tp = int(np.sum((pred > 0) & pos_real))
    fp = int(np.sum((pred > 0) & nom_real))
    fn = int(np.sum((pred == 0) & pos_real))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom > 0 else 0.0
    er, dl = _fast_event_stats(segs_real, pred)

    real_row = {
        **meta,
        "arm": arm,
        "exact_pauc_05": float(pauc["exact_pauc_05"]),
        "exact_pauc_01": float(pauc["exact_pauc_01"]),
        "event_recall": float(er),
        "f1": f1,
        "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
        "hold_fpr": hold_fpr,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        "nonfinite_rate": nonfinite,
        **{k: float(v) for k, v in es.items()},
        **diag,
    }
    repr_row = {**meta, "arm": arm, "cal_kurtosis": kurt, "nonfinite_rate": nonfinite, **diag}
    return real_row, repr_row


def _paired_contrasts(df: pd.DataFrame, arms: list[str]) -> list[dict[str, Any]]:
    if df.empty or "CA_NeuralBTSP_V2" not in arms:
        return []
    s_avg = df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
    cand = s_avg[s_avg["arm"] == "CA_NeuralBTSP_V2"].set_index("stream")
    rows: list[dict[str, Any]] = []
    for base_arm in arms:
        if base_arm == "CA_NeuralBTSP_V2":
            continue
        base = s_avg[s_avg["arm"] == base_arm].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        for col in SUMMARY_METRICS:
            if col not in cand.columns or col not in base.columns:
                continue
            a = cand.loc[common, col].to_numpy(dtype=np.float64)
            b = base.loc[common, col].to_numpy(dtype=np.float64)
            ds_col = cand.loc[common, "dataset"].to_numpy()
            valid = np.isfinite(a) & np.isfinite(b)
            a, b, ds_v = a[valid], b[valid], ds_col[valid]
            if len(a) < 2:
                continue
            diff = a - b
            pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            ds_means = pd.Series(diff).groupby(ds_v).mean().to_numpy(dtype=np.float64)
            p_c, ci_lo, ci_hi = _clustered_inference(ds_means)
            rows.append(
                {
                    "comparison": f"CA_NeuralBTSP_V2 vs {base_arm}",
                    "metric": col,
                    "n_streams": int(len(a)),
                    "n_datasets": int(len(ds_means)),
                    "cand_mean": float(np.mean(a)),
                    "base_mean": float(np.mean(b)),
                    "diff_mean": float(np.mean(diff)),
                    "p_wilcoxon": pval,
                    "p_clustered": p_c,
                    "ci95_lo": ci_lo,
                    "ci95_hi": ci_hi,
                }
            )
    return rows


def _build_summary(real_df: pd.DataFrame, repr_df: pd.DataFrame) -> dict[str, Any]:
    overall_real, per_ds_real, arms = [], [], []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        arms = sorted(s_r["arm"].unique().tolist())
        present = [m for m in SUMMARY_METRICS if m in s_r.columns]
        agg = {"n_streams": ("stream", "count"), **{m: (m, "mean") for m in present}}
        overall_real = s_r.groupby(["arm"], as_index=False).agg(**agg).to_dict("records")
        per_ds_real = s_r.groupby(["dataset", "arm"], as_index=False).agg(**agg).to_dict("records")
    overall_repr = (
        repr_df.groupby(["arm", "dataset", "stream"], as_index=False)
        .mean(numeric_only=True)
        .groupby("arm", as_index=False)
        .mean(numeric_only=True)
        .to_dict("records")
        if not repr_df.empty
        else []
    )
    return {
        "overall_real": overall_real,
        "overall_repr": overall_repr,
        "per_dataset_real": per_ds_real,
        "contrasts_real": _paired_contrasts(real_df, arms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CellAutonomousNeuralBTSPModel (V2).")
    parser.add_argument(
        "--suite", choices=("dev19", "act11", "rem24", "ghl14", "archive118", "prospective131"), required=True
    )
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--out-prefix", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gain-floor", type=float, default=0.0, help="Score-filter gain floor in [0, 1] for every arm.")
    parser.add_argument("--select-gain-floor", nargs="+", type=float, default=None, help="Freeze the best of these finished Dev-19 floors.")
    args = parser.parse_args()

    if args.select_gain_floor is not None:
        if args.suite != "dev19":
            parser.error("--select-gain-floor requires --suite dev19")
        print(f"Frozen gain floor {select_gain_floor(args.select_gain_floor)['gain_floor']:g} -> {GAIN_FLOOR_JSON}", flush=True)
        return
    gain_floor = float(args.gain_floor)
    _check_gain_floor_is_frozen(args.suite, gain_floor)
    out_prefix = ROOT / (args.out_prefix if args.out_prefix else _default_prefix(args.suite, gain_floor))
    out_real = Path(f"{out_prefix}_real.csv")
    out_repr = Path(f"{out_prefix}_repr.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    if args.merge_shards:
        real_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_real.csv"))
        repr_parts = sorted(out_prefix.parent.glob(f"{out_prefix.name}_shard*_repr.csv"))
        real_df = pd.concat([pd.read_csv(p) for p in real_parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        repr_df = pd.concat([pd.read_csv(p) for p in repr_parts], ignore_index=True).drop_duplicates(
            subset=["stream", "seed", "arm"], keep="last"
        )
        atomic_write_csv(real_df, out_real)
        atomic_write_csv(repr_df, out_repr)
        atomic_write_json(_build_summary(real_df, repr_df), out_json)
        print(f"Merged {len(real_parts)} shards -> real={len(real_df)}, repr={len(repr_df)}", flush=True)
        return

    if args.num_shards > 1:
        out_real = Path(f"{out_prefix}_shard{args.shard_idx}_real.csv")
        out_repr = Path(f"{out_prefix}_shard{args.shard_idx}_repr.csv")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    repr_rows: list[dict[str, Any]] = pd.read_csv(out_repr).to_dict("records") if out_repr.exists() else []
    # Rows written before the floor existed carry no value, which means a floor of 0.
    if any(float(np.nan_to_num(r.get("gain_floor", 0.0))) != gain_floor for r in real_rows):
        raise SystemExit(f"{out_real} holds rows for a different gain floor; use another --out-prefix.")
    done_keys = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = list(args.arms)
    streams = _resolve_suite(args.suite)
    if args.limit > 0:
        streams = streams[: args.limit]
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]

    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if not any((s_key, sd, a) not in done_keys for sd in args.seeds for a in arms):
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test = sp["len_va"], sp["len_test"]
        n_cal_w = len(va_w) // 2
        sel_end = int(sp["n_sel_w"])
        sel_w_blk = post_w[max(0, sel_end - 2048) : sel_end]
        q_w_blk = post_w[sp["q_start"] : sp["q_end"]]
        cal_w_blk, hold_w_blk = va_w[:n_cal_w], va_w[n_cal_w:]

        k_ch = int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real, nom_real = y_tl > 0.5, ~(y_tl > 0.5)

        # Deterministic classical online baselines fit once per stream
        classical_res: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]] = {}
        for arm_name, cls in (("OnlineLOO_NLMS", OnlineLOO_NLMS), ("OnlineLOO_RLS", OnlineLOO_RLS)):
            if arm_name in arms and any((s_key, sd, arm_name) not in done_keys for sd in args.seeds):
                tf = time.perf_counter()
                obj = cls(input_dim=k_ch, gain_floor=gain_floor)
                tel_c = obj.fit(tr_w, sel_w_blk, q_w_blk)
                fit_c = time.perf_counter() - tf
                ts = time.perf_counter()
                cc, _ = obj.score_block(cal_w_blk)
                hc, _ = obj.score_block(hold_w_blk)
                tc, inf_c = obj.score_block(te_w)
                sc_c = time.perf_counter() - ts
                classical_res[arm_name] = (cc, hc, tc, {**tel_c, **inf_c, "fit_sec": fit_c, "score_sec": sc_c})

        last_v2_pauc = float("nan")
        neural_arms = [a for a in arms if a not in ("OnlineLOO_NLMS", "OnlineLOO_RLS")]
        for sd in args.seeds:
            if not any((s_key, sd, a) not in done_keys for a in arms):
                continue
            meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd, "gain_floor": gain_floor}

            if any((s_key, sd, a) not in done_keys for a in neural_arms):
                tf1 = time.perf_counter()
                torch.manual_seed(sd)
                np.random.seed(sd)
                m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
                p2_v1 = 45 if "NeuralBTSP_V1" in arms else 1
                tel_v1 = m_v1.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, p1_epochs=30, p2_epochs=p2_v1, seed=sd)
                fit_v1 = time.perf_counter() - tf1

                if "NeuralBTSP_V1" in arms and (s_key, sd, "NeuralBTSP_V1") not in done_keys:
                    ts = time.perf_counter()
                    c1, _ = m_v1.score_block(cal_w_blk, enable_plasticity=True)
                    h1, _ = m_v1.score_block(hold_w_blk, enable_plasticity=True)
                    t1, inf1 = m_v1.score_block(te_w, enable_plasticity=True)
                    sc1 = time.perf_counter() - ts
                    r_row, rp_row = _score_and_eval(
                        "NeuralBTSP_V1", c1, h1, t1, len_va, len_test, meta, y_tl, segs_real, pos_real, nom_real,
                        {**tel_v1, **inf1, "fit_sec": fit_v1, "score_sec": sc1},
                    )
                    real_rows.append(r_row)
                    repr_rows.append(rp_row)
                    done_keys.add((s_key, sd, "NeuralBTSP_V1"))

                if any(a in arms and (s_key, sd, a) not in done_keys for a in ("CA_NeuralBTSP_V2", "CA_NeuralBTSP_V2_NoPlast")):
                    tf2 = time.perf_counter()
                    torch.manual_seed(sd)
                    np.random.seed(sd)
                    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=gain_floor).to(device)
                    tel_v2 = m_v2.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd, phase1_source=m_v1)
                    fit_v2 = fit_v1 + (time.perf_counter() - tf2)
                    for arm, pl in (("CA_NeuralBTSP_V2", True), ("CA_NeuralBTSP_V2_NoPlast", False)):
                        if arm not in arms or (s_key, sd, arm) in done_keys:
                            continue
                        ts = time.perf_counter()
                        c2, _ = m_v2.score_block(cal_w_blk, enable_plasticity=pl)
                        h2, _ = m_v2.score_block(hold_w_blk, enable_plasticity=pl)
                        t2, inf2 = m_v2.score_block(te_w, enable_plasticity=pl)
                        sc2 = time.perf_counter() - ts
                        diag = {
                            **tel_v2,
                            **inf2,
                            "learned_eta": tel_v2["learned_eta"] if pl else 0.0,
                            "fit_sec": fit_v2,
                            "score_sec": sc2,
                        }
                        r_row, rp_row = _score_and_eval(
                            arm, c2, h2, t2, len_va, len_test, meta, y_tl, segs_real, pos_real, nom_real, diag
                        )
                        real_rows.append(r_row)
                        repr_rows.append(rp_row)
                        done_keys.add((s_key, sd, arm))
                        if arm == "CA_NeuralBTSP_V2":
                            last_v2_pauc = r_row["exact_pauc_05"]
                    del m_v2

                if "NeuralDeltaFWP" in arms and (s_key, sd, "NeuralDeltaFWP") not in done_keys:
                    tfd = time.perf_counter()
                    torch.manual_seed(sd)
                    np.random.seed(sd)
                    dfwp = NeuralDeltaFWP(input_dim=k_ch, gain_floor=gain_floor).to(device)
                    tel_d = dfwp.fit_two_phase(tr_w, sel_w_blk, q_w_blk, device, seed=sd, phase1_source=m_v1)
                    fit_d = fit_v1 + (time.perf_counter() - tfd)
                    ts = time.perf_counter()
                    cd, _ = dfwp.score_block(cal_w_blk)
                    hd, _ = dfwp.score_block(hold_w_blk)
                    td, infd = dfwp.score_block(te_w)
                    scd = time.perf_counter() - ts
                    r_row, rp_row = _score_and_eval(
                        "NeuralDeltaFWP", cd, hd, td, len_va, len_test, meta, y_tl, segs_real, pos_real, nom_real,
                        {**tel_d, **infd, "fit_sec": fit_d, "score_sec": scd},
                    )
                    real_rows.append(r_row)
                    repr_rows.append(rp_row)
                    done_keys.add((s_key, sd, "NeuralDeltaFWP"))
                    del dfwp
                del m_v1

            for arm_name, res_pack in classical_res.items():
                if (s_key, sd, arm_name) in done_keys:
                    continue
                cs, hs, ts_a, diag = res_pack
                r_row, rp_row = _score_and_eval(
                    arm_name, cs, hs, ts_a, len_va, len_test, meta, y_tl, segs_real, pos_real, nom_real, diag
                )
                real_rows.append(r_row)
                repr_rows.append(rp_row)
                done_keys.add((s_key, sd, arm_name))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        print(
            f"[CA-V2 {args.suite} S{args.shard_idx} {idx:3d}/{len(streams)}] {s_key} (K={k_ch}) "
            f"V2_pAUC05={last_v2_pauc:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    if args.num_shards <= 1:
        atomic_write_json(_build_summary(pd.DataFrame(real_rows), pd.DataFrame(repr_rows)), out_json)
        print(f"Saved summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
