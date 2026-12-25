#!/usr/bin/env python3
"""Seven-statistic multiscale pooling ablation for Quotient-ZCA (Archive-118, Holdout-131, HAI 22.04).

Evaluates the three ablated pooling subsets ``("no_tail_tv", "deep_only", "last_only")`` with
frozen Quotient-ZCA defaults (6 VICReg epochs, W=64, float64 window centering, anchored S^31
lift, resolvent u=1e-3, seeds {42, 123, 456}) across Archive-118, Holdout-131, and HAI 22.04,
and computes paired Wilcoxon/Holm + dataset-clustered 95% CIs against the bitwise-verified
saved ``full7`` Quotient-ZCA baselines on disk. Does not alter frozen defaults.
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
from src.models.invariant_attractor import DEFAULT_WIN_LEN

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    encode_pre_sphere_std,
    fit_scale_norm_resolvent,
    fit_shared_vicreg_encoder,
    hier_cluster_stats,
    lift_dict,
)
from scripts._quotient_rev_models import ENC_BATCH, PrecisionMemory
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_galilean_ljepa_frozen_eval import SEEDS, _holm
from scripts.run_invariant_attractor_frozen_eval import make_tr64_windows
from scripts.run_laminar_paired_benchmarks import load_stream
from scripts.run_quotient_hai2204_eval import (
    FROZEN_CFG_PATH,
    SCORE_BATCH,
    _record_arm_across_files,
    _score_mem_in_chunks,
    build_hai_quotient_split,
)
from scripts.run_quotient_r3_core_controls import _eval_stream_scores
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

ABLATED_MODES: tuple[str, ...] = ("no_tail_tv", "deep_only", "last_only")
SUITE_MCOLS: tuple[str, ...] = (
    "pauc_er_05", "pauc_er_01", "hold_fpr", "test_fpr", "clean_context_fpr", "event_recall",
)
HAI_MCOLS: tuple[str, ...] = (
    "pA@5", "pA@1", "exact_pauc_05", "exact_pauc_01", "vus_pr", "vus_roc",
    "event_recall", "f1", "hold_fpr", "test_fpr", "clean_context_fpr", "max_score_test",
)


def _load_saved_full7_suite(suite: str, seeds: tuple[int, ...]) -> pd.DataFrame:
    ref = pd.read_csv(REPORTS / f"quotient_r3_core_{suite}.csv")
    ref = ref[(ref["arm"] == "Quotient_ZCA") & (ref["seed"].isin(seeds))].copy()
    ref["arm"] = "Pool_full7"
    ref["pool_mode"] = "full7"
    return ref


def _load_saved_full7_hai(seeds: tuple[int, ...]) -> pd.DataFrame:
    ref = pd.read_csv(REPORTS / "quotient_hai2204_eval.csv")
    ref = ref[(ref["arm"] == "Quotient_ZCA") & (ref["seed"].isin(seeds))].copy()
    ref["arm"] = "Pool_full7"
    return ref


def _paired_vs_full7(per_str: pd.DataFrame) -> list[dict[str, Any]]:
    """Stream-paired Wilcoxon, Holm-adjusted p, and dataset-clustered CIs vs Pool_full7."""
    base = per_str[per_str["arm"] == "Pool_full7"].set_index("stream")
    rows: list[dict[str, Any]] = []
    for mode in ABLATED_MODES:
        arm = f"Pool_{mode}"
        cand = per_str[per_str["arm"] == arm].set_index("stream")
        common = base.index.intersection(cand.index)
        if len(common) < 2:
            continue
        for metric in ("pauc_er_05", "pauc_er_01", "test_fpr"):
            a = cand.loc[common, metric].to_numpy(dtype=np.float64)
            b = base.loc[common, metric].to_numpy(dtype=np.float64)
            ds = cand.loc[common, "dataset"].to_numpy(dtype=str)
            ok = np.isfinite(a) & np.isfinite(b)
            if int(ok.sum()) < 2:
                continue
            diff = a[ok] - b[ok]
            p_w = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            rec: dict[str, Any] = {
                "arm": arm, "baseline": "Pool_full7", "metric": metric,
                "n_streams": int(ok.sum()),
                "cand_mean": float(np.mean(a[ok])), "base_mean": float(np.mean(b[ok])),
                "diff_mean": float(np.mean(diff)), "p_wilcoxon": p_w,
            }
            rec.update(hier_cluster_stats(diff, ds[ok]))
            rows.append(rec)
    for metric in ("pauc_er_05", "pauc_er_01", "test_fpr"):
        grp = [r for r in rows if r["metric"] == metric]
        for r, ph in zip(grp, _holm([float(g["p_wilcoxon"]) for g in grp])):
            r["p_holm"] = float(ph)
            r["family_size"] = len(grp)
    return rows


def _summarize_suite(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rule in ("cal0.005", "SPOT"):
        sub = df[df["rule"] == rule]
        cols = [c for c in (*SUITE_MCOLS, "n_params", "fit_sec") if c in sub.columns]
        per_str = sub.groupby(["arm", "dataset", "stream"], as_index=False)[cols].mean()
        overall = per_str.groupby("arm", as_index=False)[cols].mean()
        macro = (
            per_str.groupby(["arm", "dataset"], as_index=False)[["pauc_er_05", "pauc_er_01", "test_fpr"]]
            .mean()
            .groupby("arm", as_index=False)[["pauc_er_05", "pauc_er_01", "test_fpr"]]
            .mean()
            .rename(columns={"pauc_er_05": "macro_pauc_05", "pauc_er_01": "macro_pauc_01", "test_fpr": "macro_test_fpr"})
        )
        out[rule] = {
            "summary": overall.merge(macro, on="arm", how="left").to_dict("records"),
            "contrasts_vs_full7": _paired_vs_full7(per_str),
        }
    return out


def _summarize_hai(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rule in ("cal0.005", "SPOT"):
        sub = df[df["rule"] == rule]
        p58 = sub[sub["file"] == "POOLED_58"]
        mean_df = p58.groupby("arm", as_index=False)[list(HAI_MCOLS)].mean()
        sd_df = (
            p58.groupby("arm", as_index=False)[["pA@5", "exact_pauc_05", "vus_pr", "test_fpr"]]
            .std(ddof=1)
            .rename(columns={"pA@5": "pA@5_sd", "exact_pauc_05": "exact_pauc_05_sd", "vus_pr": "vus_pr_sd", "test_fpr": "test_fpr_sd"})
        )
        per_file = (
            sub[sub["file"] != "POOLED_58"]
            .groupby(["arm", "file"], as_index=False)[list(HAI_MCOLS)].mean()
            .groupby("arm", as_index=False)[list(HAI_MCOLS)].mean()
        )
        out[rule] = {
            "pooled_58": mean_df.merge(sd_df, on="arm", how="left").to_dict("records"),
            "four_file_mean": per_file.to_dict("records"),
        }
    return out


def run_suite_pooling(
    suite: str, out_csv: Path, seeds: tuple[int, ...], device: torch.device,
    *, resume: bool = True, max_streams: int | None = None, shard_idx: int = 0, num_shards: int = 1,
) -> None:
    streams = _discover_suite_streams(suite)
    if max_streams is not None:
        streams = streams[:max_streams]
    if num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % num_shards == shard_idx]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows if str(r["rule"]) == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        todo = [(int(sd), m) for sd in seeds for m in ABLATED_MODES if (s_key, int(sd), f"Pool_{m}") not in done]
        if not todo:
            continue
        train, test, y_full = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        k_ch = int(train.shape[1])
        va_w, te_w = sp["va_w"], sp["te_w"]
        del train, test

        for sd, mode in todo:
            arm = f"Pool_{mode}"
            model, fit_sec = fit_shared_vicreg_encoder(
                tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=6, center=True, pool_mode=mode
            )
            n_params = int(model.encoder_params)
            z_tr = lift_dict(encode_pre_sphere_std(model, tr64, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            z_va = lift_dict(encode_pre_sphere_std(model, va_w, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            z_te = lift_dict(encode_pre_sphere_std(model, te_w, device, batch_size=ENC_BATCH, center=True))["QuotSphere"]
            del model
            mem = PrecisionMemory("resolvent", DEFAULT_U).fit_latents(z_tr)
            rows.extend(_eval_stream_scores(
                suite, ds, ch, sd, arm, mem.score_latents(z_va), mem.score_latents(z_te),
                sp, y_full, compute_vus=False,
                extra={"pool_mode": mode, "n_params": n_params, "fit_sec": fit_sec},
            ))
            done.add((s_key, int(sd), arm))
            del z_tr, z_va, z_te, mem

        del sp, tr64, va_w, te_w, y_full
        gc.collect()
        if idx % 10 == 0 or idx == len(streams):
            atomic_write_csv(pd.DataFrame(rows), out_csv)
            print(f"[POOL {suite} S{shard_idx} {idx:3d}/{len(streams)}] ({time.perf_counter() - t0:.1f}s)", flush=True)

    atomic_write_csv(pd.DataFrame(rows), out_csv)


def run_hai_pooling(
    data_dir: Path, cfg_path: Path, out_csv: Path, seeds: tuple[int, ...], device: torch.device, *, resume: bool = True
) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fd = cfg["frozen_defaults"]
    split = build_hai_quotient_split(data_dir, cfg)
    k_ch = int(split["k_channels"])
    tr64, cal64, hold64, tests = split["tr64"], split["cal64"], split["hold64"], split["tests"]
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(int(r["seed"]), str(r["arm"])) for r in rows if str(r["file"]) == "POOLED_58" and str(r["rule"]) == "cal0.005"}
    t0 = time.perf_counter()

    for sd in seeds:
        for mode in ABLATED_MODES:
            arm = f"Pool_{mode}"
            if (int(sd), arm) in done:
                continue
            model, fit_sec = fit_shared_vicreg_encoder(
                tr64, k_ch, int(sd), device, win_len=DEFAULT_WIN_LEN,
                vicreg_epochs=int(fd["vicreg_epochs"]), center=True, pool_mode=mode,
            )
            t_s = time.perf_counter()
            z_tr = lift_dict(encode_pre_sphere_std(model, tr64, device, batch_size=SCORE_BATCH, center=True))["QuotSphere"]
            mem, _ = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=float(fd["resolvent_u"]))
            cal_s = _score_mem_in_chunks(model, mem, cal64, device, "QuotSphere", True)
            hold_s = _score_mem_in_chunks(model, mem, hold64, device, "QuotSphere", True)
            te_s = [_score_mem_in_chunks(model, mem, t["windows"], device, "QuotSphere", True) for t in tests]
            score_sec = float(time.perf_counter() - t_s)
            _record_arm_across_files(arm, int(sd), cal_s, hold_s, te_s, tests, fit_sec, score_sec, rows)
            done.add((int(sd), arm))
            print(f"[POOL HAI sd={sd}] {arm:18s} fit={fit_sec:.1f}s score={score_sec:.1f}s ({time.perf_counter() - t0:.1f}s)", flush=True)
            del model, z_tr, mem
            gc.collect()
            atomic_write_csv(pd.DataFrame(rows), out_csv)

    atomic_write_csv(pd.DataFrame(rows), out_csv)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suites", nargs="+", default=["archive118", "holdout131"])
    ap.add_argument("--skip-hai", action="store_true")
    ap.add_argument("--hai-only", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-json", type=Path, default=REPORTS / "quotient_pooling_ablation_summary.json")
    args = ap.parse_args(argv)

    seeds = tuple(int(s) for s in args.seeds)
    if args.merge_shards:
        summary: dict[str, Any] = {"modes": ["full7", *ABLATED_MODES], "seeds": list(seeds), "suites": {}}
        for suite in args.suites:
            parts = sorted(REPORTS.glob(f"quotient_pooling_ablation_{suite}_shard*.csv"))
            base_csv = REPORTS / f"quotient_pooling_ablation_{suite}.csv"
            abl_df = (
                pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
                if parts else pd.read_csv(base_csv)
            ).drop_duplicates(subset=["stream", "seed", "arm", "rule"], keep="last")
            full_df = pd.concat([_load_saved_full7_suite(suite, seeds), abl_df], ignore_index=True)
            atomic_write_csv(full_df, base_csv)
            summary["suites"][suite] = _summarize_suite(full_df)
        hai_csv = REPORTS / "quotient_pooling_ablation_hai2204.csv"
        if hai_csv.exists():
            hai_abl = pd.read_csv(hai_csv)
            hai_abl = hai_abl[hai_abl["arm"] != "Pool_full7"]
            hai_full = pd.concat([_load_saved_full7_hai(seeds), hai_abl], ignore_index=True)
            atomic_write_csv(hai_full, hai_csv)
            summary["hai2204"] = _summarize_hai(hai_full)
        atomic_write_json(_sanitize_json(summary), args.out_json)
        print(f"\n[POOL MERGE] Complete -> {args.out_json}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = int(args.max_streams) if int(args.max_streams) > 0 else None
    if not args.hai_only:
        for suite in args.suites:
            out_csv = REPORTS / (
                f"quotient_pooling_ablation_{suite}_shard{args.shard_idx}.csv"
                if args.num_shards > 1 else f"quotient_pooling_ablation_{suite}.csv"
            )
            run_suite_pooling(
                suite, out_csv, seeds, device,
                resume=not args.no_resume, max_streams=ms, shard_idx=args.shard_idx, num_shards=args.num_shards,
            )
    if (not args.skip_hai) and (args.num_shards <= 1 or args.hai_only):
        run_hai_pooling(
            DEFAULT_DATA_DIR, FROZEN_CFG_PATH, REPORTS / "quotient_pooling_ablation_hai2204.csv",
            seeds, device, resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
