#!/usr/bin/env python3
"""Phase 2A GPU Experiment: Exact Main-118 65-Stream Guard Parity (Reviewer §3.1).

Strictly read-only with respect to SHA-256-locked ``src/models/incompressible_flow/`` and
``configs/incomp_quantile_mh_frozen.json``:
  1. Scans all 118 canonical Main-118 streams to identify the exact 65 triggered streams
     where ``s_const > 0`` in cal, hold, or test after ``align_slice=319``, asserting the
     remaining 53 streams have exact ``s_const == 0`` identically.
  2. For each triggered stream (seed=42, atomic CSV checkpointing + ``--resume``): fits
     frozen ``IncompQuantileMHSuite`` ONCE, asserts within-fit ``ORIG`` matches
     ``suite.score_all_arms`` to ``0.00e+00`` and ``init_NLL`` matches reference CSV to
     ``< 1e-12``, and scores all 6 arms simultaneously under ``ORIG``, ``ALL``, and ``NONE``.
  3. Merges the 65 triggered rows for ``ALL`` and ``NONE`` (plus ``ORIG_refit65``) with the
     exact 53 untouched rows from ``reports/incomp_quantile_mh_main118_results.csv`` to build
     100% exact 118-stream summaries: overall, Macro9, width strata, paired Wilcoxon + 95%
     bootstrap CIs + Holm-Bonferroni + 9-dataset cluster bootstrap CIs & exact sign-flip tests.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.incompressible_flow.mh_suite import IncompQuantileMHSuite
from src.models.open_fluid.visco_frontend import sanitize_carry_forward_f64
from src.models.resolvent_ftle.backbone import CausalStateSplitter

from scripts._tnnls_r1_ablation_helpers import (
    GUARD_MODES,
    assemble_guard_scores,
    assert_within_fit_orig_parity,
    extract_suite_components,
)
from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG,
    DEFAULT_OUT_DIR,
    KEY_PAIRS,
    _eval_arm_clean,
    build_suite_from_config,
    dedupe_rows,
    load_and_verify_config,
    load_main118_streams,
    sha256_file,
    summarize_main118,
)
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

INIT_NLL_COLS = ("incomp_q_nll_init", "nice_q_nll_init", "incomp_raw_nll_init", "strip_q_init", "strip_m_init")
PARITY_COLS = ("tau", "vus_pr", "vus_roc", "auroc", "pr_auc", "pA@5", "pA@1", "exact_pauc_05", "event_recall", "f1", "hold_fpr", "test_fpr")
GRID_METRICS = ("vus_pr", "pA@5", "pA@1", "hold_fpr", "f1")
TABLE4_MAIN118_CONTRASTS: tuple[tuple[str, str, str, str, tuple[int, int] | None], ...] = (
    ("FQ_vs_FM_vus_pr", "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "vus_pr", None),
    ("IQ_vs_NICE_vus_pr", "IncompQuantile_MH", "AdditiveNICE_Quantile_MH", "vus_pr", None),
    ("IQ_vs_NICE_f1", "IncompQuantile_MH", "AdditiveNICE_Quantile_MH", "f1", None),
    ("IQ_vs_FQ_hold_fpr", "IncompQuantile_MH", "UnconstrainedQuantileConv", "hold_fpr", None),
    ("NICE_vs_FQ_pA5", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "pA@5", None),
    ("IR_vs_FQ_pA5", "IncompRaw_MH", "UnconstrainedQuantileConv", "pA@5", None),
    ("IQ_vs_RS_midK_vus_pr", "IncompQuantile_MH", "UnconstrainedConv_ResOnly", "vus_pr", (11, 35)),
)


def _verify_locked_sources(cfg: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel, exp in cfg["source_sha256"].items():
        act = sha256_file(ROOT / rel)
        if act != str(exp).lower():
            raise RuntimeError(f"SHA-256 lock broken on {rel}: {act} != {exp}")
        out[rel] = act
    return out


def _split_main118_stream(ds: str, ch: str, sl: int) -> dict[str, Any]:
    """Exact Main-118 causal split matching ``run_incomp_quantile_mh_main118.py``."""
    train, test, y_full = load_stream(ds, ch)
    n_tot = len(train)
    n_val = int(n_tot * 0.35)
    n_fit = (n_tot - n_val) - max(416, int(n_tot * 0.22))
    x_fit = np.ascontiguousarray(train[:n_fit], dtype=np.float64)
    x_va = np.ascontiguousarray(train[-n_val:], dtype=np.float64)
    x_te = np.ascontiguousarray(test, dtype=np.float64)
    h_s = (len(x_va) - sl) // 2
    y_tl = (y_full[sl:] > 0).astype(np.int8)
    spec = {
        "cohort": "Main-118", "stream": f"{ds}:{ch}", "dataset": ds,
        "k_channels": int(train.shape[1]), "y_tl": y_tl, "segs": _fast_segs(y_tl),
    }
    return {"x_fit": x_fit, "x_va": x_va, "x_te": x_te, "h_s": h_s, "spec": spec}


def scan_main118_guard_triggers(cfg: dict[str, Any]) -> dict[str, Any]:
    """CPU-only exact scan of all 118 Main-118 streams for ``s_const > 0`` in cal/hold/test after ``sl``."""
    sl = int(cfg["protocol"]["align_slice"])
    center_win = int(cfg["model_hyperparameters"]["center_win"])
    sd_floor = float(cfg["model_hyperparameters"]["const_sd_floor"])
    streams = load_main118_streams(cfg)
    triggered: list[dict[str, Any]] = []
    untouched: list[dict[str, Any]] = []

    for ds, ch in streams:
        sname = f"{ds}:{ch}"
        pkt = _split_main118_stream(ds, ch, sl)
        x_fit, x_va, x_te, h_s = pkt["x_fit"], pkt["x_va"], pkt["x_te"], int(pkt["h_s"])
        sp = CausalStateSplitter(center_win=center_win).fit([x_fit])
        assert sp.fallback_ is not None and sp.valid_cols_ is not None
        clean_fit, _ = sanitize_carry_forward_f64(x_fit, sp.fallback_, valid_cols=sp.valid_cols_)
        cm = sp.valid_cols_ & (np.std(clean_fit, axis=0) <= 1e-8)
        n_const = int(np.sum(cm))
        if n_const == 0:
            m_cal, m_hold, m_te = 0.0, 0.0, 0.0
        else:
            def _sc(arr: np.ndarray) -> np.ndarray:
                xc, _ = sanitize_carry_forward_f64(arr, sp.fallback_, valid_cols=sp.valid_cols_)
                cc = xc[:, cm]
                return np.max(np.abs(cc - cc[0:1, :]), axis=1) / sd_floor

            sc_va = _sc(x_va)[sl:]
            sc_cal, sc_hold = sc_va[:h_s], sc_va[h_s + S :]
            sc_te = _sc(x_te)[sl:]
            m_cal = float(np.max(sc_cal)) if len(sc_cal) else 0.0
            m_hold = float(np.max(sc_hold)) if len(sc_hold) else 0.0
            m_te = float(np.max(sc_te)) if len(sc_te) else 0.0
        rec = {
            "dataset": ds, "channel": ch, "stream": sname, "k_channels": int(pkt["spec"]["k_channels"]),
            "k_s": int(sp.k_s), "k_u": int(sp.k_u), "n_const": n_const,
            "max_s_const_cal": m_cal, "max_s_const_hold": m_hold, "max_s_const_test": m_te,
        }
        if max(m_cal, m_hold, m_te) > 0.0:
            triggered.append(rec)
        else:
            untouched.append(rec)

    if len(triggered) + len(untouched) != 118:
        raise RuntimeError(f"Expected 118 total Main-118 streams, got {len(triggered) + len(untouched)}")
    if any(max(r["max_s_const_cal"], r["max_s_const_hold"], r["max_s_const_test"]) != 0.0 for r in untouched):
        raise AssertionError("Untouched stream has nonzero s_const!")
    by_ds: dict[str, int] = {}
    for r in triggered:
        by_ds[r["dataset"]] = by_ds.get(r["dataset"], 0) + 1
    return {
        "n_total": 118, "n_triggered": len(triggered), "n_untouched": len(untouched),
        "triggered_by_dataset": by_ds, "triggered": triggered, "untouched": untouched,
    }


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving NaNs."""
    n = len(pvals)
    adj = [float("nan")] * n
    valid = [(i, float(p)) for i, p in enumerate(pvals) if np.isfinite(p)]
    m = len(valid)
    if m == 0:
        return adj
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        val = min(1.0, max(running_max, p * float(m - rank)))
        running_max = val
        adj[idx] = val
    return adj


def _exact_sign_flip_p(vals: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^G sign assignments (G <= 15)."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    g = len(v)
    if g == 0:
        return float("nan")
    obs = abs(float(np.mean(v)))
    if obs <= 1e-15:
        return 1.0
    bits = ((np.arange(1 << g, dtype=np.int64)[:, None] >> np.arange(g, dtype=np.int64)) & 1) * 2 - 1
    means = np.abs((bits @ v) / float(g))
    return float(np.mean(means >= obs - 1e-15))


def _paired_contrast_full(
    df_rule: pd.DataFrame, arm_a: str, arm_b: str, metric: str,
    *, n_boot: int = 4000, n_cboot: int = 10000, boot_seed: int = 42,
) -> dict[str, Any]:
    """Compute stream-level Wilcoxon/boot CI + dataset-level cluster boot CIs & exact sign-flip test."""
    pa = df_rule[df_rule["arm"] == arm_a].set_index("stream")
    pb = df_rule[df_rule["arm"] == arm_b].set_index("stream")
    common = sorted(set(pa.index) & set(pb.index))
    da = pa.loc[common, metric].to_numpy(dtype=np.float64)
    db = pb.loc[common, metric].to_numpy(dtype=np.float64)
    ds_arr = pa.loc[common, "dataset"].astype(str).to_numpy()
    diff = da - db
    ok = np.isfinite(diff)
    diff, ds_arr = diff[ok], ds_arr[ok]
    if len(diff) == 0:
        return {"n_streams": 0, "n_datasets": 0, "wilcoxon_p": float("nan")}

    rng = np.random.default_rng(boot_seed)
    s_boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    nz = diff[np.abs(diff) > 1e-12]
    wilc_p = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan")

    # Dataset-level (9-dataset cluster) means, exact sign-flip, Macro-G & stream-weighted cluster bootstraps
    uniq_ds = sorted(set(ds_arr.tolist()))
    ds_means = np.array([float(np.mean(diff[ds_arr == d])) for d in uniq_ds], dtype=np.float64)
    ds_counts = np.array([int(np.sum(ds_arr == d)) for d in uniq_ds], dtype=np.float64)
    g = len(uniq_ds)
    c_idx = rng.integers(0, g, size=(n_cboot, g))
    macro_boots = ds_means[c_idx].mean(axis=1)
    w_num = (ds_means[c_idx] * ds_counts[c_idx]).sum(axis=1)
    w_den = np.maximum(ds_counts[c_idx].sum(axis=1), 1.0)
    sw_boots = w_num / w_den

    return {
        "arm_a": arm_a, "arm_b": arm_b, "metric": metric,
        "n_streams": int(len(diff)), "mean_diff": float(np.mean(diff)), "median_diff": float(np.median(diff)),
        "stream_ci95": [float(np.quantile(s_boots, 0.025)), float(np.quantile(s_boots, 0.975))],
        "wins": int(np.sum(diff > 1e-9)), "losses": int(np.sum(diff < -1e-9)),
        "wilcoxon_p": wilc_p,
        "n_datasets": int(g),
        "dataset_macro_mean_diff": float(np.mean(ds_means)),
        "dataset_wins": int(np.sum(ds_means > 1e-9)), "dataset_losses": int(np.sum(ds_means < -1e-9)),
        "dataset_exact_signflip_p": _exact_sign_flip_p(ds_means),
        "cluster_macro_ci95": [float(np.quantile(macro_boots, 0.025)), float(np.quantile(macro_boots, 0.975))],
        "cluster_stream_weighted_ci95": [float(np.quantile(sw_boots, 0.025)), float(np.quantile(sw_boots, 0.975))],
        "per_dataset_mean_diff": {d: float(m) for d, m in zip(uniq_ds, ds_means)},
    }


def _compute_advanced_stats(df_118: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute Table IV Holm-7, full 13x5 Holm-65, 9-dataset cluster CIs, and calibration drift ratios."""
    sub = df_118[df_118["rule"] == "cal0.005"].copy()
    n_boot, b_seed = int(cfg["protocol"]["bootstrap_resamples"]), int(cfg["protocol"]["bootstrap_seed"])

    # 1. Table IV Main-118 7 contrasts with Holm-7 + cluster CIs
    t4_list: list[dict[str, Any]] = []
    for cid, a, b, met, k_rng in TABLE4_MAIN118_CONTRASTS:
        df_c = sub if k_rng is None else sub[(sub["k_channels"] >= k_rng[0]) & (sub["k_channels"] <= k_rng[1])]
        rec = _paired_contrast_full(df_c, a, b, met, n_boot=n_boot, boot_seed=b_seed)
        rec["contrast_id"] = cid
        rec["stratum"] = "all_118" if k_rng is None else f"{k_rng[0]}<=K<={k_rng[1]}"
        t4_list.append(rec)
    holm7 = _holm_bonferroni([r["wilcoxon_p"] for r in t4_list])
    for r, ph in zip(t4_list, holm7):
        r["holm7_p"] = ph

    # 2. Full 13 KEY_PAIRS x 5 metrics (65 contrasts) with Holm-65 + cluster CIs
    grid_list: list[dict[str, Any]] = []
    for a, b in KEY_PAIRS:
        for met in GRID_METRICS:
            grid_list.append(_paired_contrast_full(sub, a, b, met, n_boot=n_boot, boot_seed=b_seed))
    holm65 = _holm_bonferroni([r["wilcoxon_p"] for r in grid_list])
    for r, ph in zip(grid_list, holm65):
        r["holm65_p"] = ph

    # 3. Calibration drift ratios (FPR / 0.005) per arm
    drift: dict[str, Any] = {}
    for arm, grp in sub.groupby("arm"):
        hf, tf = grp["hold_fpr"].to_numpy(dtype=np.float64), grp["test_fpr"].to_numpy(dtype=np.float64)
        drift[str(arm)] = {
            "hold_fpr_mean": float(np.nanmean(hf)), "hold_fpr_median": float(np.nanmedian(hf)),
            "hold_drift_ratio_mean": float(np.nanmean(hf) / 0.005), "hold_drift_ratio_median": float(np.nanmedian(hf) / 0.005),
            "test_fpr_mean": float(np.nanmean(tf)), "test_fpr_median": float(np.nanmedian(tf)),
            "test_drift_ratio_mean": float(np.nanmean(tf) / 0.005), "test_drift_ratio_median": float(np.nanmedian(tf) / 0.005),
        }
    return {
        "table4_main118_7_contrasts": t4_list,
        "grid_13x5_holm65": {
            "n_raw_lt_005": int(sum(np.isfinite(r["wilcoxon_p"]) and r["wilcoxon_p"] < 0.05 for r in grid_list)),
            "n_holm65_lt_005": int(sum(np.isfinite(r["holm65_p"]) and r["holm65_p"] < 0.05 for r in grid_list)),
            "contrasts": grid_list,
        },
        "calibration_drift_cal005": drift,
    }


def _load_triggered_resume(csv_path: Path, expected_per_stream: int = 36) -> tuple[list[dict[str, Any]], set[str]]:
    if not csv_path.exists():
        return [], set()
    df = pd.read_csv(csv_path, dtype={"guard_mode": str, "stream": str, "dataset": str, "arm": str, "rule": str})
    rows = dedupe_rows(df.to_dict("records"), ("guard_mode", "stream", "seed", "arm", "rule"))
    cnts: dict[str, int] = {}
    for r in rows:
        if np.isfinite(float(r.get("tau", float("nan")))):
            s = str(r["stream"])
            cnts[s] = cnts.get(s, 0) + 1
    done = {s for s, n in cnts.items() if n == expected_per_stream}
    return [r for r in rows if str(r["stream"]) in done], done


def run_main118_guard_parity(
    cfg: dict[str, Any], device: torch.device, out_dir: Path, *, resume: bool = True, dry_run_manifest: bool = False
) -> dict[str, Any]:
    """Scan Main-118 for exact 65 guard-triggered streams; run GPU guard parity & build exact 118-stream tables."""
    t_all = time.perf_counter()
    digests = _verify_locked_sources(cfg)
    scan = scan_main118_guard_triggers(cfg)
    print(
        f"[Main-118 Guard Parity] Triggered={scan['n_triggered']} | Untouched={scan['n_untouched']} | "
        f"by_dataset={scan['triggered_by_dataset']}",
        flush=True,
    )
    if scan["n_triggered"] != 65 or scan["n_untouched"] != 53:
        raise AssertionError(f"Expected 65 triggered + 53 untouched, got {scan['n_triggered']} + {scan['n_untouched']}")

    ref_csv = out_dir / "incomp_quantile_mh_main118_results.csv"
    df_ref = pd.read_csv(ref_csv, dtype={"stream": str, "dataset": str, "arm": str, "rule": str})
    assert len(df_ref) == 118 * 12 and df_ref["stream"].nunique() == 118
    untouched_set = {r["stream"] for r in scan["untouched"]}
    df_base_53 = df_ref[df_ref["stream"].isin(untouched_set)].copy()
    assert len(df_base_53) == 53 * 12 and df_base_53["stream"].nunique() == 53

    if dry_run_manifest:
        print("[Main-118 Guard Parity] DRY-RUN MANIFEST PASS (CPU-only, zero GPU touched).", flush=True)
        return scan

    trig_csv = out_dir / "tnnls_r1_main118_guard_parity_triggered65.csv"
    all_csv = out_dir / "tnnls_r1_main118_guard_parity_all_118.csv"
    none_csv = out_dir / "tnnls_r1_main118_guard_parity_none_118.csv"
    sum_json = out_dir / "tnnls_r1_main118_guard_parity_summary.json"

    rows, done = _load_triggered_resume(trig_csv) if resume else ([], set())
    sl = int(cfg["protocol"]["align_slice"])
    ref_init_by_stream = (
        df_ref[df_ref["rule"] == "cal0.005"].drop_duplicates("stream").set_index("stream")[list(INIT_NLL_COLS)].to_dict("index")
    )
    within_diffs: dict[str, float] = {}
    init_diffs: dict[str, float] = {}
    print(f"[Main-118 Guard Parity] Running {len(scan['triggered'])} triggered streams on {device} (resumed={len(done)})", flush=True)

    for idx, rec in enumerate(scan["triggered"], start=1):
        sname, ds, ch = rec["stream"], rec["dataset"], rec["channel"]
        if sname in done:
            continue
        t0 = time.perf_counter()
        pkt = _split_main118_stream(ds, ch, sl)
        x_fit, x_va, x_te, h_s, spec = pkt["x_fit"], pkt["x_va"], pkt["x_te"], int(pkt["h_s"]), pkt["spec"]

        suite = build_suite_from_config(cfg, seed=42, device=device).fit([x_fit])
        dt_fit, p_counts = float(time.perf_counter() - t0), suite.arm_param_counts
        va_comp, te_comp = extract_suite_components(suite, x_va), extract_suite_components(suite, x_te)
        w_d = max(assert_within_fit_orig_parity(suite, x_va, va_comp), assert_within_fit_orig_parity(suite, x_te, te_comp))
        within_diffs[sname] = w_d

        i_d = max(abs(float(suite.metrics_fit_[k]) - float(ref_init_by_stream[sname][k])) for k in INIT_NLL_COLS)
        init_diffs[sname] = i_d
        if i_d >= 1e-12:
            raise AssertionError(f"{sname} init_NLL mismatch vs ref CSV: {i_d:.3e}")

        brief: dict[str, dict[str, float]] = {}
        for gm in GUARD_MODES:
            va_arms, te_arms = assemble_guard_scores(va_comp, gm), assemble_guard_scores(te_comp, gm)
            brief[gm] = {}
            for arm in IncompQuantileMHSuite.ARM_NAMES:
                extra = {
                    "guard_mode": gm, "n_params": int(p_counts[arm]), "fit_sec": dt_fit,
                    **{k: float(v) for k, v in suite.metrics_fit_.items()},
                }
                ev = _eval_arm_clean(spec, 42, arm, va_arms[arm][sl:][:h_s], va_arms[arm][sl:][h_s + S :], te_arms[arm][sl:], extra)
                rows.extend(ev)
                brief[gm][arm] = float(ev[0]["vus_pr"])

        rows = dedupe_rows(rows, ("guard_mode", "stream", "seed", "arm", "rule"))
        done.add(sname)
        atomic_write_csv(pd.DataFrame(rows), trig_csv)
        print(
            f"[{idx:02d}/65] {sname:26s} (K={spec['k_channels']:2d}, nc={rec['n_const']:2d}, {time.perf_counter()-t0:.1f}s, wd={w_d:.1e}) "
            f"IQ(O/N)={brief['ORIG']['IncompQuantile_MH']:.3f}/{brief['NONE']['IncompQuantile_MH']:.3f} "
            f"FQ(O/A)={brief['ORIG']['UnconstrainedQuantileConv']:.3f}/{brief['ALL']['UnconstrainedQuantileConv']:.3f} "
            f"RS(O/A)={brief['ORIG']['UnconstrainedConv_ResOnly']:.3f}/{brief['ALL']['UnconstrainedConv_ResOnly']:.3f}",
            flush=True,
        )
        del suite, va_comp, te_comp, pkt, x_fit, x_va, x_te
        gc.collect()

    df_trig = pd.DataFrame(rows)
    assert len(df_trig) == 65 * 36 and df_trig["stream"].nunique() == 65
    ref_cols = list(df_ref.columns)
    df_orig_refit65 = pd.concat([df_base_53, df_trig[df_trig["guard_mode"] == "ORIG"][ref_cols]], ignore_index=True)
    df_all_118 = pd.concat([df_base_53, df_trig[df_trig["guard_mode"] == "ALL"][ref_cols]], ignore_index=True)
    df_none_118 = pd.concat([df_base_53, df_trig[df_trig["guard_mode"] == "NONE"][ref_cols]], ignore_index=True)
    for tag, df_m in (("ORIG_refit65", df_orig_refit65), ("ALL", df_all_118), ("NONE", df_none_118)):
        assert len(df_m) == 1416 and df_m["stream"].nunique() == 118, f"Bad 118 merge for {tag}: {len(df_m)}"

    # Exact triggered-65 within-fit guard delta table (ALL - ORIG and NONE - ORIG per arm under cal0.005)
    t_orig = df_trig[(df_trig["guard_mode"] == "ORIG") & (df_trig["rule"] == "cal0.005")].set_index(["stream", "arm"])
    t_all_g = df_trig[(df_trig["guard_mode"] == "ALL") & (df_trig["rule"] == "cal0.005")].set_index(["stream", "arm"])
    t_none_g = df_trig[(df_trig["guard_mode"] == "NONE") & (df_trig["rule"] == "cal0.005")].set_index(["stream", "arm"])
    trig65_deltas: dict[str, Any] = {}
    for arm in IncompQuantileMHSuite.ARM_NAMES:
        trig65_deltas[arm] = {
            f"{lbl}_{c}": float(np.nanmean(df_tgt.xs(arm, level="arm")[c] - t_orig.xs(arm, level="arm")[c]))
            for lbl, df_tgt in (("ALL_minus_ORIG", t_all_g), ("NONE_minus_ORIG", t_none_g))
            for c in ("vus_pr", "vus_roc", "pA@5", "pA@1", "event_recall", "f1", "hold_fpr", "test_fpr")
        }

    elapsed = float(time.perf_counter() - t_all)
    full_118: dict[str, Any] = {}
    for tag, df_m in (("ORIG_ref", df_ref), ("ORIG_refit65", df_orig_refit65), ("ALL", df_all_118), ("NONE", df_none_118)):
        full_118[tag] = {
            "standard_summary": summarize_main118(df_m, cfg, elapsed),
            "advanced_stats": _compute_advanced_stats(df_m, cfg),
        }

    summary = {
        "experiment": "phase2a_main118_65stream_guard_parity",
        "sha256_verified": _verify_locked_sources(cfg),
        "elapsed_sec": elapsed,
        "manifest_scan": {
            "n_total": 118, "n_triggered": 65, "n_untouched": 53,
            "triggered_by_dataset": scan["triggered_by_dataset"],
            "triggered_streams": [r["stream"] for r in scan["triggered"]],
            "untouched_streams": [r["stream"] for r in scan["untouched"]],
        },
        "parity_checks": {
            "within_fit_orig_max_diff": float(max(within_diffs.values())) if within_diffs else 0.0,
            "init_nll_max_diff": float(max(init_diffs.values())) if init_diffs else 0.0,
            "n_checked_fresh": len(within_diffs),
            "n_untouched_rows_merged": int(len(df_base_53)),
        },
        "triggered65_within_fit_mean_deltas_cal005": trig65_deltas,
        "full_118_cohorts": full_118,
    }
    atomic_write_csv(df_all_118, all_csv)
    atomic_write_csv(df_none_118, none_csv)
    atomic_write_json(_sanitize_json(summary), sum_json)
    print(f"[Main-118 Guard Parity] DONE in {elapsed:.1f}s -> {sum_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Main-118 Exact 65-Stream Guard Parity Runner.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cuda", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run-manifest", action="store_true", help="CPU-only scan verifying 65 triggered + 53 untouched.")
    args = ap.parse_args(argv)

    cfg = load_and_verify_config(args.config)
    device = torch.device("cpu") if args.dry_run_manifest else (
        torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    )
    run_main118_guard_parity(cfg, device, args.out_dir, resume=args.resume, dry_run_manifest=args.dry_run_manifest)


if __name__ == "__main__":
    main()
