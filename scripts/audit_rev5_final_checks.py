#!/usr/bin/env python3
"""CPU-only Rev-5 final checks: zero-seam 39 vs 28 reconciliation, strict < vs <= timestamps,
Holm family reconciliation, ScaleNorm selection audit, HW/latency protocol, Lipschitz/S3 bounds,
and repo/BibTeX verification. Atomically writes `reports/quotient_rev5_final_checks.json`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json, math, platform, re, subprocess, sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np, pandas as pd, scipy, torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_rev4_temporal_and_stats import (
    _apply_holm, _atomic_write_json, _audit_single_stream, _load_csv,
    _paired_contrast, _parse_ts_col, _stream_paths, _subset_table,
)
from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _stream_rule_table
from scripts.run_galilean_ljepa_frozen_eval import _holm
from scripts.run_quotient_memory_complete import _load_merged_suite

assert not torch.cuda.is_available(), "Rev-5 audit must run strictly CPU-only."

REPORTS = ROOT / "reports"
OUT_JSON = REPORTS / "quotient_rev5_final_checks.json"
BIB_PATH = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "export.bib"

CHECK1_MODELS = (
    "Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc",
    "NoSphere_ScaleNorm", "NoSphere_TraceNorm", "NoSphere_SharedAlpha",
    "Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "NCAD", "Centered_CATCH",
)
REV4_COMPS_STD = (
    "Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow",
    "NCAD", "Centered_CATCH", "NoSphere_ScaleNorm", "NoSphere_SharedAlpha",
)
REV3_M9_COMPS = (
    "NoSphere_Fixed1e3", "NoSphere_Matched31e3", "NoSphere_ScaleNorm", "NoSphere_SharedAlpha",
    "NoSphere_TraceNorm", "UnitSphere_Fixed1e3", "UnitSphere_ScaleNorm", "UnitSphere_SharedAlpha",
    "QuotSphere_ScaleNorm",
)
REV4_M5_COMPS = ("NoSphere_Fixed1e3", "NoSphere_ScaleNorm", "NoSphere_TraceNorm", "NoSphere_SharedAlpha", "NoSphere_Matched31e3")
CANONICAL_M10_COMPS = (*REV3_M9_COMPS, "QuotSphere_SharedAlpha")


def _check1_zero_seam(recs: list[dict[str, Any]], rev4: dict[str, Any]) -> dict[str, Any]:
    cur_r = [r for r in recs if r["cohort"] in ("Archive-118", "Holdout-131") and not r["is_official_separate"]]
    rby = {r["stream"]: r for r in cur_r}
    s25 = sorted(r["stream"] for r in cur_r if r["seams"] and r["seams"]["m2p5"]["train"]["n_seams_total"] == 0)
    s15 = sorted(r["stream"] for r in cur_r if r["seams"] and r["seams"]["m1p5"]["train"]["n_seams_total"] == 0)
    diff11 = sorted(set(s25) - set(s15))

    sa_m = pd.concat([_stream_rule_table(_load_merged_suite(s)[0], "cal0.005") for s in ("archive118", "holdout131")], ignore_index=True)
    sa_s = pd.concat([_stream_rule_table(_load_csv(REPORTS / f"quotient_rev3_scale_sphere_{t}.csv"), "cal0.005") for t in ("arch118", "holdout131")], ignore_index=True)
    scale_need = ("NoSphere_ScaleNorm", "NoSphere_TraceNorm", "NoSphere_SharedAlpha")
    sa_all = pd.concat([sa_m[sa_m["model"].isin(CHECK1_MODELS)], sa_s[sa_s["model"].isin(scale_need)]], ignore_index=True)

    qz = sa_all[sa_all["model"] == "Control_QuotientGaussian"].set_index("stream")
    comps10 = [m for m in CHECK1_MODELS if m != "Control_QuotientGaussian"]
    mets = ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr")

    def _run_sub(slist: list[str]) -> dict[str, Any]:
        sub = sa_all[sa_all["stream"].isin(slist)]
        return {
            "n_streams": len(slist),
            "n_ranking_streams": len(slist) - sum(1 for s in slist if pd.isna(qz.loc[s, "pauc_er_05"])),
            "dataset_counts": dict(sorted(Counter(rby[s]["dataset"] for s in slist).items())),
            "cohort_counts": dict(sorted(Counter(rby[s]["cohort"] for s in slist).items())),
            "table_cal005": _subset_table(sa_all, set(slist), CHECK1_MODELS),
            "paired_m10_vs_quotient_zca": _apply_holm([_paired_contrast(sub, "Control_QuotientGaussian", c, m) for m in mets for c in comps10]),
            "paired_m7_rev4_family": _apply_holm([_paired_contrast(sub, "Control_QuotientGaussian", c, m) for m in ("pauc_er_05", "pauc_er_01", "test_fpr") for c in REV4_COMPS_STD]),
        }

    res25, res15 = _run_sub(s25), _run_sub(s15)
    rev4_15 = {r["raw_model"]: r for r in rev4["audit_3_sensitivity"]["tables_cal005"]["curated_zero_seams_train_1p5x"]}
    pdiffs = [abs(float(r[k]) - float(rev4_15[r["raw_model"]][k])) for r in res15["table_cal005"] if r["raw_model"] in rev4_15 for k in mets]
    diff11_det = [
        {
            "stream": s, "dataset": rby[s]["dataset"], "cohort": rby[s]["cohort"], "dt_med_used": rby[s]["seams"]["dt_med_used"],
            "n_seams_train_1p5x": rby[s]["seams"]["m1p5"]["train"]["n_seams_total"], "n_seams_train_2p5x": rby[s]["seams"]["m2p5"]["train"]["n_seams_total"],
            "n_seams_test_1p5x": rby[s]["seams"]["m1p5"]["test"]["n_seams_total"], "n_seams_test_2p5x": rby[s]["seams"]["m2p5"]["test"]["n_seams_total"],
            "max_gap_mult_train": rby[s]["seams"]["m1p5"]["train"]["max_gap_mult"], "max_gap_mult_test": rby[s]["seams"]["m1p5"]["test"]["max_gap_mult"],
        }
        for s in diff11
    ]
    return {
        "streams_zero_seam_2p5x_39": s25, "streams_zero_seam_1p5x_28": s15,
        "nan_ranking_streams_2p5x": sorted(s for s in s25 if pd.isna(qz.loc[s, "pauc_er_05"])),
        "nan_ranking_streams_1p5x": sorted(s for s in s15 if pd.isna(qz.loc[s, "pauc_er_05"])),
        "diff_39_minus_28_count": len(diff11), "diff_39_minus_28_dataset_counts": dict(sorted(Counter(rby[s]["dataset"] for s in diff11).items())),
        "diff_39_minus_28_details": diff11_det, "sensitivity_39_gt2p5x": res25, "sensitivity_28_gt1p5x": res15,
        "parity_28_vs_rev4_max_abs_diff": max(pdiffs) if pdiffs else float("nan"),
    }


def _check2_strict_ordering(recs: list[dict[str, Any]]) -> dict[str, Any]:
    cur = [r for r in recs if not r["is_official_separate"]]
    strict_lt, exact_eq, gt_inv, by_cohort = [], [], [], {}
    for r in cur:
        c_lbl, tr_max, te_min = r["cohort"], float(r["chronology"]["train_max_ts"]), float(r["chronology"]["test_min_ts"])
        by_cohort.setdefault(c_lbl, Counter())
        if tr_max < te_min:
            strict_lt.append(r["stream"]); by_cohort[c_lbl]["strict_lt"] += 1
        elif tr_max == te_min:
            exact_eq.append(r); by_cohort[c_lbl]["exact_eq"] += 1
        else:
            gt_inv.append({"stream": r["stream"], "cohort": c_lbl, "train_max_ts": tr_max, "test_min_ts": te_min})
            by_cohort[c_lbl]["gt_inverted_or_overlap"] += 1

    eq_det = []
    for r in exact_eq:
        tr_p, te_p, _ = _stream_paths(r["dataset"], r["channel"])
        tr_df, te_df = pd.read_csv(tr_p, low_memory=False), pd.read_csv(te_p, low_memory=False)
        tr_ts, _, _ = _parse_ts_col(tr_df["timestamp"])
        te_ts, _, _ = _parse_ts_col(te_df["timestamp"])
        assert tr_ts is not None and te_ts is not None
        b_ts = float(r["chronology"]["train_max_ts"])
        tr_m, te_m = (np.asarray(tr_ts, float) == b_ts), (np.asarray(te_ts, float) == b_ts)
        fcols = [c for c in tr_df.columns if c in te_df.columns and c not in ("timestamp", "is_anomaly", "label", "labels")]
        tr_b, te_b = tr_df.loc[tr_m, fcols].to_numpy(float), te_df.loc[te_m, fcols].to_numpy(float)
        dmat = np.linalg.norm(tr_b[:, None, :] - te_b[None, :, :], axis=-1) if (len(tr_b) and len(te_b) and fcols) else np.empty((0, 0))
        eq_det.append({
            "stream": r["stream"], "dataset": r["dataset"], "cohort": r["cohort"], "boundary_ts_s": b_ts,
            "n_train_rows_at_boundary": int(tr_m.sum()), "n_test_rows_at_boundary": int(te_m.sum()),
            "n_exact_duplicate_feature_pairs": int(np.sum(dmat == 0.0)) if dmat.size else 0,
            "min_l2_feature_diff_at_boundary": float(dmat.min()) if dmat.size else None,
        })
    return {
        "n_curated_total": len(cur), "n_strict_lt": len(strict_lt), "n_exact_eq": len(exact_eq), "n_gt_inverted_or_overlap": len(gt_inv),
        "by_cohort": {k: dict(v) for k, v in sorted(by_cohort.items())},
        "eval_177_counts": {k: by_cohort["Archive-118"][k] + by_cohort["Holdout-131"][k] for k in ("strict_lt", "exact_eq", "gt_inverted_or_overlap")},
        "exact_eq_streams": eq_det, "gt_inverted_or_overlap_streams": gt_inv,
    }


def _check3_holm_reconciliation(rev3: dict[str, Any], rev4: dict[str, Any]) -> dict[str, Any]:
    mets, suites_out = ("pauc_er_05", "pauc_er_01", "event_recall", "test_fpr"), {}
    for su, fn in (("archive118", "quotient_rev3_scale_sphere_arch118.csv"), ("holdout131", "quotient_rev3_scale_sphere_holdout131.csv")):
        sa = _stream_rule_table(_load_csv(REPORTS / fn), "cal0.005")
        c3 = {(r["comparator"], r["metric"]): r for r in rev3["exp_a_scale_controlled_sphere"][su]["rules"]["cal0.005"]["contrasts"] if r["focal"] == "QuotSphere_Fixed1e3"}
        c4 = {(r["comparator_raw"], r["metric"]): r for r in rev4["audit_4_scale_controlled_geometry"]["suites"][su]["contrasts"] if r["focal_raw"] == "QuotSphere_Fixed1e3"}
        by_met, md9, md5 = {}, 0.0, 0.0
        for met in mets:
            br = {c: _paired_contrast(sa, "QuotSphere_Fixed1e3", c, met) for c in CANONICAL_M10_COMPS}
            h10 = dict(zip(CANONICAL_M10_COMPS, _holm([br[c]["p_wilcoxon"] for c in CANONICAL_M10_COMPS])))
            h9 = dict(zip(REV3_M9_COMPS, _holm([br[c]["p_wilcoxon"] for c in REV3_M9_COMPS])))
            h5 = dict(zip(REV4_M5_COMPS, _holm([br[c]["p_wilcoxon"] for c in REV4_M5_COMPS])))
            rows = []
            for c in CANONICAL_M10_COMPS:
                r, p9, p5 = br[c], (float(h9[c]) if c in h9 else None), (float(h5[c]) if c in h5 else None)
                if (c, met) in c3 and p9 is not None:
                    md9 = max(md9, abs(p9 - float(c3[(c, met)]["p_holm"])))
                if (c, met) in c4 and p5 is not None:
                    md5 = max(md5, abs(p5 - float(c4[(c, met)]["p_holm"])))
                rows.append({
                    "comparator": c, "n_streams": r["n_streams"], "mean_focal": r["mean_focal"], "mean_comp": r["mean_comp"],
                    "mean_diff": r["mean_diff"], "boot_ci95": r["boot_ci95"], "hier_boot_unw_ci95": r["hier_boot_unw_ci95"],
                    "p_cluster_signflip": r["p_cluster_signflip"], "p_wilcoxon": r["p_wilcoxon"],
                    "p_holm_m10_all_arms": float(h10[c]), "p_holm_m9_rev3": p9, "p_holm_m5_rev4_nosphere": p5,
                })
            by_met[met] = sorted(rows, key=lambda x: x["p_wilcoxon"])
        suites_out[su] = {"parity_max_abs_diff_vs_rev3_m9": md9, "parity_max_abs_diff_vs_rev4_m5": md5, "by_metric": by_met}

    return {
        "family_definitions": {
            "rev3_m9": {"m": 9, "source": "scripts/run_quotient_rev3_controls.py:359-361", "comparators": list(REV3_M9_COMPS), "omitted_arm": "QuotSphere_SharedAlpha"},
            "rev4_m5": {"m": 5, "source": "scripts/audit_rev4_temporal_and_stats.py:53-58", "comparators": list(REV4_M5_COMPS), "omitted_arms": ["UnitSphere_* (3)", "QuotSphere_ScaleNorm", "QuotSphere_SharedAlpha"]},
            "canonical_m10": {"m": 10, "source": "Complete all-arms family vs QuotSphere_Fixed1e3", "comparators": list(CANONICAL_M10_COMPS)},
        },
        "reconciliation_explanation": (
            "In rev3 (m=9), QuotSphere_Fixed1e3 is contrasted against all 8 non-QuotSphere arms plus QuotSphere_ScaleNorm. "
            "In rev4 (m=5), only the 5 NoSphere arms were included. On test_fpr, NoSphere_ScaleNorm sits at rank 2 (Arch-118, mult 8 vs 4: 0.0968 vs 0.0484) "
            "and rank 3 vs 2 (Holdout-131, mult 7 vs 4: 4.495e-6 vs 2.568e-6). On pauc_er_05, all 4 extra arms have strictly smaller raw p than all 5 NoSphere arms on both suites, "
            "so the 5 NoSphere arms receive identical step-down multipliers (5,4,3,2,1) under m=9 and m=5."
        ),
        "suites": suites_out,
    }


def _check4_scalenorm_selection(rev3: dict[str, Any]) -> dict[str, Any]:
    dsel = rev3["exp_a_scale_controlled_sphere"]["dev19_selection"]
    sa = _stream_rule_table(_load_csv(REPORTS / "quotient_rev3_scale_sphere_dev19.csv"), "cal0.005")
    by_m = {str(r["model"]): r for r in sa.groupby("model", as_index=False)[["pauc_er_05", "test_fpr"]].mean().to_dict("records")}
    grid = [(1e-3, "1e-3"), (3e-3, "3e-3"), (1e-2, "1e-2"), (3e-2, "3e-2"), (1e-1, "1e-1"), (3e-1, "3e-1"), (1.0, "1")]
    recomp = {}
    for g in ("QuotSphere", "NoSphere", "UnitSphere"):
        cands = sorted([{"alpha": a, "pauc_er_05": float(by_m[f"{g}_Alpha_{lbl}"]["pauc_er_05"]), "test_fpr": float(by_m[f"{g}_Alpha_{lbl}"]["test_fpr"])} for a, lbl in grid], key=lambda x: (-x["pauc_er_05"], x["test_fpr"]))
        tied = [c for c in cands if abs(c["pauc_er_05"] - cands[0]["pauc_er_05"]) <= 1e-6]
        ch = min(tied, key=lambda c: c["test_fpr"])
        recomp[g] = {
            "alpha_star": ch["alpha"], "matches_rev3_json": bool(ch["alpha"] == dsel["alpha_star"][g]),
            "best_pauc_er_05": ch["pauc_er_05"], "runner_up_alpha": cands[1]["alpha"],
            "runner_up_pauc_er_05": cands[1]["pauc_er_05"], "gap_to_runner_up": ch["pauc_er_05"] - cands[1]["pauc_er_05"],
            "tie_break_triggered": bool(len(tied) > 1),
        }
    return {
        "code_references": {
            "alpha_grid": "scripts/run_quotient_rev3_controls.py:69", "selection_fn": "scripts/run_quotient_rev3_controls.py:165-200",
            "objective_and_tiebreak_lines": "scripts/run_quotient_rev3_controls.py:192-194",
            "shared_alpha_line": "scripts/run_quotient_rev3_controls.py:182", "u_eff_formulas": "scripts/_quotient_rev3_helpers.py:67-91",
        },
        "selection_rule": dsel["selection_rule"], "alpha_grid": dsel["alpha_grid"], "alpha_star": dsel["alpha_star"],
        "alpha_shared": dsel["alpha_shared"], "dev19_trace_stats": dsel["dev19_trace_stats"], "recomputed_verification": recomp,
    }


def _check5_hardware_protocol() -> dict[str, Any]:
    ps = subprocess.run(
        ["pwsh", "-NoProfile", "-Command",
         "$p=Get-CimInstance Win32_Processor|Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors;"
         "$m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
         "@{cpu_name=$p.Name;cores=$p.NumberOfCores;logical_processors=$p.NumberOfLogicalProcessors;ram_bytes=$m}|ConvertTo-Json"],
        capture_output=True, text=True, check=True,
    )
    hw = json.loads(ps.stdout)
    hw["ram_gib"] = round(float(hw["ram_bytes"]) / (1024 ** 3), 2)
    lat = json.loads((REPORTS / "quotient_memory_probes_latency.json").read_text(encoding="utf-8"))["latency_memory_k9"]
    qz = {r["model"]: r for r in lat["quotient_models"]}["Control_QuotientGaussian"]
    tn = {r["model"]: r for r in lat["imported_reference_models"]}["Centered-TimesNet"]
    return {
        "hardware": {**hw, "gpu": lat["device"], "os": platform.platform()},
        "software": {"python": sys.version.split()[0], "pytorch": torch.__version__, "cuda_compiled": str(torch.version.cuda), "numpy": np.__version__, "scipy": scipy.__version__},
        "profiling_protocol": {
            "sources": ["scripts/run_quotient_memory_complete.py:277-323", "scripts/run_centered_sota_factorial.py:60-90,254-345", "src/models/invariant_attractor/quotient_score.py:30-40,131-133,326-332"],
            "stream": "GECCO:water_quality", "k_channels": 9, "batch_size": 1, "window_lengths": {"quotient_multilag_ae": 64, "gljepa_catch_timesnet": 320},
            "precision": "float32 inputs/weights/activations; float64 causal within-window centering cast back to float32; float64 CPU ZCA scoring for Quotient-ZCA",
            "centering_included_in_timed_step": True,
            "gpu_timing": {"warmup": 50, "n_mean": 300, "n_dist": 200, "cuda_sync": True, "inference_mode": True},
            "cpu_timing": {"threads": 1, "set_num_threads_1": True, "warmup": 15, "n_mean": 60, "n_dist": 40, "inference_mode": True},
        },
        "speedup_quotient_zca_vs_centered_timesnet": {
            "quot_zca_cpu_1t_mean_ms": qz["cpu_1t_mean_ms"], "timesnet_cpu_1t_mean_ms": tn["cpu_1t_mean_ms"],
            "cpu_1t_mean_speedup_unrounded": float(tn["cpu_1t_mean_ms"] / qz["cpu_1t_mean_ms"]),
            "cpu_1t_mean_speedup_from_2dec": float(round(tn["cpu_1t_mean_ms"], 2) / round(qz["cpu_1t_mean_ms"], 2)),
            "quot_zca_cpu_1t_median_ms": qz["cpu_1t_median_ms"], "timesnet_cpu_1t_median_ms": tn["cpu_1t_median_ms"],
            "cpu_1t_median_speedup": float(tn["cpu_1t_median_ms"] / qz["cpu_1t_median_ms"]),
            "quot_zca_gpu_mean_ms": qz["gpu_mean_ms"], "timesnet_gpu_mean_ms": tn["gpu_mean_ms"],
            "gpu_mean_speedup": float(tn["gpu_mean_ms"] / qz["gpu_mean_ms"]),
        },
    }


def _check6_lipschitz_and_s3() -> dict[str, Any]:
    u, delta = 1e-3, 0.08
    lip = 1.0 / (2.0 * math.sqrt(u))
    s3 = json.loads((REPORTS / "quotient_reviewer_ablations.json").read_text(encoding="utf-8"))["suite3_synthetic_probes"]["S3_subspace_precision"]
    spec = {r["model"]: r for r in s3["spectrum_and_weights"]}
    lam31 = float(spec["Resolvent_ZCA"]["lambda_31"])
    cf = {"Resolvent_ZCA": lam31 / ((lam31 + u) ** 2), "Ridge_Mahalanobis": 1.0 / (lam31 + u), "Euclidean": 1.0, "Truncated_Pinv": 0.0 if lam31 < u else 1.0 / lam31}
    axis = {}
    for m in ("Resolvent_ZCA", "Ridge_Mahalanobis", "Ledoit_Wolf", "Truncated_Pinv", "Euclidean"):
        w31 = float(spec[m]["w_31"])
        rec: dict[str, Any] = {"lambda_31_3seed_mean": lam31, "w_31_3seed_mean": w31, "sqrt_w_31_3seed": math.sqrt(w31), "bound_delta0p08_from_3seed_w31": delta * math.sqrt(w31)}
        if m in cf:
            rec.update({"w_31_closed_form_at_mean_lam31": cf[m], "sqrt_w_31_closed_form": math.sqrt(cf[m]), "bound_delta0p08_closed_form": delta * math.sqrt(cf[m])})
        if spec[m].get("lw_shrinkage") is not None:
            rec["lw_shrinkage_3seed_mean"] = float(spec[m]["lw_shrinkage"])
        axis[m] = rec
    s3c = {(r["scenario"], r["model"]): r for r in s3["rules"]["cal0.005"]}
    return {
        "u": u, "delta": delta, "global_latent_lipschitz_1_over_2sqrt_u": lip,
        "global_max_score_change_delta_0p08": lip * delta, "global_unit_sphere_score_ceiling_1_over_sqrt_u": 1.0 / math.sqrt(u),
        "probe_s3_v31_axis_bounds": axis,
        "ratios_vs_resolvent_v31_bound": {
            "ridge_over_resolvent": axis["Ridge_Mahalanobis"]["bound_delta0p08_from_3seed_w31"] / axis["Resolvent_ZCA"]["bound_delta0p08_from_3seed_w31"],
            "ledoit_wolf_over_resolvent": axis["Ledoit_Wolf"]["bound_delta0p08_from_3seed_w31"] / axis["Resolvent_ZCA"]["bound_delta0p08_from_3seed_w31"],
        },
        "probe_s3_empirical_s3c_s3e_cal005": {
            sc: {m: {k: float(s3c[(sc, m)][k]) for k in ("pauc_er_05", "event_recall", "test_fpr")} for m in axis}
            for sc in ("S3c_NullEig_v31_0p08", "S3e_NullDrift_v31_0p08_plus_v10")
        },
    }


def _check7_repo_and_bib() -> dict[str, Any]:
    remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    keys = re.findall(r"@\w+\{([^,]+),", BIB_PATH.read_text(encoding="utf-8"))
    return {
        "git_remote_origin": remote, "canonical_github_url": remote[:-4] if remote.endswith(".git") else remote,
        "export_bib_path": str(BIB_PATH.relative_to(ROOT)).replace("\\", "/"),
        "export_bib_total_entries": len(keys), "tikhonov1977solutions_present": "tikhonov1977solutions" in keys,
        "tikhonov_metadata": {
            "key": "tikhonov1977solutions", "authors": "A. N. Tikhonov and V. Y. Arsenin", "title": "Solutions of Ill-Posed Problems",
            "series": "Scripta Series in Mathematics", "publisher": "V. H. Winston & Sons", "address": "Washington, DC", "year": 1977, "isbn": "978-0-470-99124-4",
        },
    }


def main() -> None:
    recs = [_audit_single_stream(ds, ch, lbl) for lbl, key in (("Dev-19", "dev19"), ("Archive-118", "archive118"), ("Holdout-131", "holdout131")) for ds, ch in _discover_suite_streams(key)]
    assert len(recs) == 268, f"Expected 268 streams, got {len(recs)}"
    rev3 = json.loads((REPORTS / "quotient_rev3_controls.json").read_text(encoding="utf-8"))
    rev4 = json.loads((REPORTS / "quotient_rev4_temporal_audit.json").read_text(encoding="utf-8"))
    payload = {
        "meta": {"script": "scripts/audit_rev5_final_checks.py", "cpu_only": True, "n_streams_audited": len(recs)},
        "check_1_zero_seam_reconciliation": _check1_zero_seam(recs, rev4),
        "check_2_strict_vs_le_ordering": _check2_strict_ordering(recs),
        "check_3_holm_family_reconciliation": _check3_holm_reconciliation(rev3, rev4),
        "check_4_scalenorm_selection_objective": _check4_scalenorm_selection(rev3),
        "check_5_hardware_and_profiling_protocol": _check5_hardware_protocol(),
        "check_6_lipschitz_and_probe_s3_bounds": _check6_lipschitz_and_s3(),
        "check_7_repo_and_tikhonov_bib": _check7_repo_and_bib(),
    }
    _atomic_write_json(payload, OUT_JSON)
    print(f"Wrote {OUT_JSON} cleanly.")


if __name__ == "__main__":
    main()
