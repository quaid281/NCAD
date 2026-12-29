#!/usr/bin/env python3
"""Third-pass IEEE TNNLS code, mathematical, and empirical audit checks for NeuralBTSP / CA-NeuralBTSP.

Verifies Checklist #1, #3, #6, #8, #9 + Section 8 code checks and saves
`reports/btsp_pass3_audit_checks.json`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.data.data_loader import DataLoader
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _fit_standardizer, _training_tail
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR as HAI_DATA_DIR, FROZEN_CFG_PATH as HAI_CFG_PATH, load_hai_csv
from scripts.run_laminar_paired_benchmarks import W, _standardize_arrays, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
OUT_JSON = REP / "btsp_pass3_audit_checks.json"
MANIFEST_53 = REP / "smap_msl_class_manifest.csv"
PASS2_CSV, PASS2_JSON = REP / "btsp_pass2_raw_norm_audit.csv", REP / "btsp_pass2_audit_checks.json"
NULL_CSV, NULL_JSON = REP / "btsp_r3_null_pauc_baselines.csv", REP / "btsp_r3_null_pauc_summary.json"
R4_DISP_JSON = REP / "btsp_r4_model_specific_null_dispersion.json"
HAI_EVAL_CSV, POOLED35_CSV = REP / "btsp_hai2204_eval.csv", REP / "tnnls_rev_pooled35_canonical_real.csv"

OUTLIERS_3 = ("SMAP:R-1", "SMAP:D-5", "SMAP:B-1")
MODELS_5 = ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS")


def _find_line(path: Path, needle: str) -> int:
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return lineno
    raise RuntimeError(f"Needle {needle!r} not found in {path}")


def _ana_rand(segs: list[tuple[int, int]], alpha: float, early_h: int | None = None) -> float:
    if not segs:
        return float("nan")
    lens = np.array([max(1, int(b - a)) for a, b in segs], dtype=np.float64)
    if early_h is not None:
        lens = np.minimum(lens, float(early_h))
    return float(np.mean(1.0 - (1.0 - (1.0 - alpha) ** (lens + 1.0)) / (alpha * (lens + 1.0))))


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff, n = av - bv, int(np.sum(ok))
    wins, losses = int(np.sum(diff > tol)), int(np.sum(diff < -tol))
    p_val = float("nan") if n < 2 else (1.0 if np.all(np.abs(diff) <= tol) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue))
    return {
        "n": n, "cand_mean": float(np.mean(av)) if n else float("nan"), "base_mean": float(np.mean(bv)) if n else float("nan"),
        "cand_median": float(np.median(av)) if n else float("nan"), "base_median": float(np.median(bv)) if n else float("nan"),
        "diff_mean": float(np.mean(diff)) if n else float("nan"), "diff_median": float(np.median(diff)) if n else float("nan"),
        "wins_cand_gt_base": wins, "ties": n - wins - losses, "losses_cand_lt_base": losses, "p_raw": p_val,
    }


def _audit_two_stage_standardization() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Checklist #1: Exact two-stage standardization & affine-cancellation across all 53 SMAP+MSL streams."""
    p_lam = ROOT / "scripts" / "run_laminar_paired_benchmarks.py"
    p_r4 = ROOT / "scripts" / "tnnls_revision" / "run_r4_audit_experiments.py"
    p_nb, p_ca = ROOT / "src" / "models" / "neural_btsp.py", ROOT / "src" / "models" / "ca_neural_btsp.py"
    p_on = ROOT / "src" / "models" / "online_adaptive_baselines.py"

    code_refs = {
        "stage1_standardize_arrays": {
            "file": "scripts/run_laminar_paired_benchmarks.py",
            "def_line": _find_line(p_lam, "def _standardize_arrays("),
            "scale_line": _find_line(p_lam, "sc = np.where(sd_arr < 1e-8, 1.0, np.maximum(sd_arr, 0.01))"),
            "formula": "mu_1 = train[:n_fit].mean(0) [f64]; a_1 = 1.0 if sd_1 < 1e-8 else max(sd_1, 0.01); z^(1) = ((x - mu_1)/a_1).astype(f32)",
        },
        "stage1_split_caller": {
            "file": "scripts/tnnls_revision/run_r4_audit_experiments.py",
            "def_line": _find_line(p_r4, "def _split_nominal_5block_post("),
            "call_line": _find_line(p_r4, "_standardize_arrays(train[:n_fit]"),
            "tr_w_line": _find_line(p_r4, "tr_w = DataLoader.create_windows(tr_s, W, step=16"),
            "chronological_block": "train[0:n_fit], n_val=int(0.35*N), offset_va=max(416, int(0.22*N)), n_fit=N-n_val-offset_va",
        },
        "stage2_fit_standardizer_and_tail": {
            "file": "src/models/neural_btsp.py",
            "fit_standardizer_line": _find_line(p_nb, "def _fit_standardizer("),
            "training_tail_line": _find_line(p_nb, "def _training_tail("),
            "phase1_call_line": _find_line(p_nb, "model.x_mu_, model.x_sd_ = _fit_standardizer(x_tr)"),
            "standardize_line": _find_line(p_nb, "def _standardize("),
            "online_baselines_line": _find_line(p_on, "def _extract_tr_moments("),
            "ca_reuse_line": _find_line(p_ca, "self.backbone.x_mu_ = phase1_source.x_mu_.copy()"),
            "critical_code_clarification": (
                "_training_tail(tr_wins) flattens tr_wins[:, -16:, :] into (16*N_w, K), tiling tr_s[304 : 304 + 16*N_w] "
                "contiguously at stride 1 (NOT sparse stride-16 single trailing points tr_wins[:, -1, :]). Both are reported."
            ),
            "algebraic_effective_divisor": (
                "a_1 * a_2 = max(sd_S2_raw, 1e-4 * a_1): when sd_fit==0 (a_1=1.0), a_1*a_2 = 1e-4 (10^4x amplification); "
                "when 1e-8 <= sd_fit < 0.01 (a_1=0.01) and sd_S2_raw > 1e-6 (sd_2 > 1e-4), Stage 2 algebraically CANCELS "
                "Stage 1's 0.01 floor, giving a_1*a_2 = sd_S2_raw."
            ),
        },
    }

    manifest = pd.read_csv(MANIFEST_53).sort_values(["dataset", "stream"]).reset_index(drop=True)
    stream_rows: list[dict[str, Any]] = []
    stream_meta_map: dict[str, dict[str, Any]] = {}
    all_ch = {"total_channels": 0, "sd_fit_lt_1e8": 0, "sd_fit_1e8_to_1e4": 0, "sd_fit_1e4_to_001": 0, "sd_s2_lt_1e4": 0}

    for rec in manifest.to_dict(orient="records"):
        ds, ch, st, cls = str(rec["dataset"]), str(rec["chan_id"]), str(rec["stream"]), str(rec["post_warmup_class"])
        train, test, _ = load_stream(ds, ch)
        n_tot = len(train)
        n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
        tr_fit64 = train[:n_fit].astype(np.float64)
        mu1_all, sd1_all = tr_fit64.mean(axis=0), tr_fit64.std(axis=0)
        a1_all = np.where(sd1_all < 1e-8, 1.0, np.maximum(sd1_all, 0.01))

        sp = _split_nominal_5block_post(train, test)
        tr_w, va_w, te_w = sp["tr_w"], sp["va_w"], sp["te_w"]
        tr_s_exact, te_s_exact = _standardize_arrays(train[:n_fit], test)
        tail_s1 = _training_tail(tr_w)
        s2_start, s2_end = W - 16, W - 16 + 16 * len(tr_w)
        assert np.array_equal(tail_s1, tr_s_exact[s2_start:s2_end]), f"_training_tail mismatch on {st}"
        mu2_all, a2_all = _fit_standardizer(tail_s1)
        sd2_all = tail_s1.std(axis=0).astype(np.float64)

        all_ch["total_channels"] += int(train.shape[1])
        all_ch["sd_fit_lt_1e8"] += int(np.sum(sd1_all < 1e-8))
        all_ch["sd_fit_1e8_to_1e4"] += int(np.sum((sd1_all >= 1e-8) & (sd1_all < 1e-4)))
        all_ch["sd_fit_1e4_to_001"] += int(np.sum((sd1_all >= 1e-4) & (sd1_all < 0.01)))
        all_ch["sd_s2_lt_1e4"] += int(np.sum(sd2_all < 1e-4))

        x_te_raw = test[W - 1 :, 0].astype(np.float64)
        te_s1_ch0 = te_w[:, -1, 0].astype(np.float32)
        assert np.array_equal(te_s1_ch0, te_s_exact[W - 1 :, 0])
        x_te_2s = ((te_s1_ch0 - mu2_all[0]) / a2_all[0]).astype(np.float32).astype(np.float64)
        raw_tail = train[s2_start:s2_end, 0].astype(np.float64)
        mu_tr, sd_tr = float(raw_tail.mean()), float(raw_tail.std())

        x_1s_f1e4 = (x_te_raw - mu_tr) / max(sd_tr, 1e-4)
        x_1s_unfl = (x_te_raw - mu_tr) / sd_tr if sd_tr > 0 else None
        x_1s_fit = (x_te_raw - float(mu1_all[0])) / max(float(sd1_all[0]), 1e-4)

        sd1, a1, sd2, a2 = float(sd1_all[0]), float(a1_all[0]), float(sd2_all[0]), float(a2_all[0])
        eff_div = a1 * a2
        group = "constant_in_train_10" if sd1 < 1e-8 else ("low_var_nonconst_5" if sd1 < 0.01 else "unaffected_sd_ge_001")
        row = {
            "stream": st, "dataset": ds, "class": cls, "k_channels": int(train.shape[1]),
            "n_tot": int(n_tot), "n_fit": int(n_fit), "n_tr_w": int(len(tr_w)),
            "s2_slice": [int(s2_start), int(s2_end)], "n_cal": int(len(va_w) // 2), "group": group,
            "sd_fit_raw_ch0": sd1, "a1_stage1_div_ch0": a1, "sd_tail_raw_ch0": sd_tr,
            "sd2_post_stage1_tail_ch0": sd2, "sd2_post_stage1_stride16_ch0": float(tr_w[:, -1, 0].std()),
            "sd_stride16_raw_ch0": float(train[W - 1 : W - 1 + 16 * len(tr_w) : 16, 0].std()),
            "a2_stage2_div_ch0": a2, "a1_times_a2_eff_div_ch0": eff_div,
            "eff_div_vs_sd_tail_raw_rel_err": abs(eff_div - sd_tr) / sd_tr if sd_tr > 0 else float("nan"),
            "stage1_hit_001_floor": bool(1e-8 <= sd1 < 0.01), "stage2_hit_1e4_floor": bool(sd2 < 1e-4),
            "stage2_cancels_stage1_001_floor": bool(1e-8 <= sd1 < 0.01 and sd2 >= 1e-4),
            "max_abs_diff_vs_1stage_tail_f1e4": float(np.max(np.abs(x_te_2s - x_1s_f1e4))),
            "max_abs_diff_asinh_vs_1stage_tail_f1e4": float(np.max(np.abs(np.arcsinh(x_te_2s) - np.arcsinh(x_1s_f1e4)))),
            "max_abs_diff_vs_1stage_tail_unfloored": float(np.max(np.abs(x_te_2s - x_1s_unfl))) if x_1s_unfl is not None else float("nan"),
            "max_abs_diff_asinh_vs_1stage_tail_unfloored": float(np.max(np.abs(np.arcsinh(x_te_2s) - np.arcsinh(x_1s_unfl)))) if x_1s_unfl is not None else float("nan"),
            "max_abs_diff_vs_1stage_full_trfit_f1e4": float(np.max(np.abs(x_te_2s - x_1s_fit))),
            "max_abs_diff_asinh_vs_1stage_full_trfit_f1e4": float(np.max(np.abs(np.arcsinh(x_te_2s) - np.arcsinh(x_1s_fit)))),
            "max_abs_diff_2stage_vs_stage1_only": float(np.max(np.abs(x_te_2s - te_s1_ch0.astype(np.float64)))),
            "max_abs_x_te_stage1_only": float(np.max(np.abs(te_s1_ch0))), "max_abs_x_te_2stage": float(np.max(np.abs(x_te_2s))),
        }
        stream_rows.append(row)
        stream_meta_map[st] = row

    df_s = pd.DataFrame(stream_rows)
    const10 = df_s[df_s["group"] == "constant_in_train_10"].sort_values("stream")
    lowvar5 = df_s[df_s["group"] == "low_var_nonconst_5"].sort_values("sd_fit_raw_ch0")
    unaff21 = df_s[(df_s["class"] == "point") & (df_s["group"] == "unaffected_sd_ge_001")].sort_values("stream")
    assert len(const10) == 10 and len(lowvar5) == 5 and len(unaff21) == 21
    assert all(const10["stage2_hit_1e4_floor"]) and all(lowvar5["stage2_cancels_stage1_001_floor"])
    assert int(np.sum((df_s["sd2_post_stage1_stride16_ch0"] < 1e-4) != df_s["stage2_hit_1e4_floor"])) == 0

    lv4 = lowvar5[lowvar5["sd_tail_raw_ch0"] >= 1e-4]
    part = {
        "total_streams": 53, "point_total": 36, "contextual_total": 15, "mixed_total": 2,
        "point_constant_in_train_10": {
            "n": 10, "streams": const10["stream"].tolist(), "a1_all": 1.0, "sd2_all": 0.0, "a2_all": 1e-4, "eff_div_all": 1e-4,
            "max_abs_diff_vs_1stage_tail_f1e4": float(const10["max_abs_diff_vs_1stage_tail_f1e4"].max()),
            "max_abs_diff_asinh_vs_1stage_tail_f1e4": float(const10["max_abs_diff_asinh_vs_1stage_tail_f1e4"].max()),
            "max_abs_x_te_stage1_only_range": [float(const10["max_abs_x_te_stage1_only"].min()), float(const10["max_abs_x_te_stage1_only"].max())],
            "max_abs_x_te_2stage_range": [float(const10["max_abs_x_te_2stage"].min()), float(const10["max_abs_x_te_2stage"].max())],
        },
        "point_low_var_nonconst_5": {
            "n": 5, "streams": lowvar5["stream"].tolist(), "all_5_cancel_stage1_001_floor": True,
            "max_eff_div_rel_err_vs_sd_tail_raw": float(lowvar5["eff_div_vs_sd_tail_raw_rel_err"].max()),
            "max_abs_diff_vs_1stage_tail_unfloored_all5": float(lowvar5["max_abs_diff_vs_1stage_tail_unfloored"].max()),
            "max_abs_diff_asinh_vs_1stage_tail_unfloored_all5": float(lowvar5["max_abs_diff_asinh_vs_1stage_tail_unfloored"].max()),
            "four_streams_sd_ge_1e4": {
                "streams": lv4["stream"].tolist(),
                "max_abs_diff_vs_1stage_tail_f1e4": float(lv4["max_abs_diff_vs_1stage_tail_f1e4"].max()),
                "max_abs_diff_asinh_vs_1stage_tail_f1e4": float(lv4["max_abs_diff_asinh_vs_1stage_tail_f1e4"].max()),
            },
            "msl_p14_sub_1e4_nuance": lowvar5[lowvar5["stream"] == "MSL:P-14"].iloc[0].to_dict(),
        },
        "point_unaffected_21": {
            "n": 21, "min_sd_fit_raw_ch0": float(unaff21["sd_fit_raw_ch0"].min()),
            "max_abs_diff_vs_1stage_tail_f1e4": float(unaff21["max_abs_diff_vs_1stage_tail_f1e4"].max()),
            "max_abs_diff_asinh_vs_1stage_tail_f1e4": float(unaff21["max_abs_diff_asinh_vs_1stage_tail_f1e4"].max()),
        },
        "contextual_15_and_mixed_2_all_unaffected": {
            "n": 17, "min_sd_fit_raw_ch0": float(df_s[df_s["class"] != "point"]["sd_fit_raw_ch0"].min()),
            "max_abs_diff_vs_1stage_tail_f1e4": float(df_s[df_s["class"] != "point"]["max_abs_diff_vs_1stage_tail_f1e4"].max()),
            "max_abs_diff_asinh_vs_1stage_tail_f1e4": float(df_s[df_s["class"] != "point"]["max_abs_diff_asinh_vs_1stage_tail_f1e4"].max()),
        },
    }
    return {
        "code_references": code_refs, "all_channels_across_53_streams": all_ch, "partition_summary_ch0": part,
        "stage1_affected_15_detail": df_s[df_s["group"] != "unaffected_sd_ge_001"].sort_values(["group", "sd_fit_raw_ch0", "stream"]).to_dict(orient="records"),
        "all_53_streams_ch0": stream_rows,
    }, stream_meta_map


def _audit_point_anomaly_fpr_breakdown(stream_meta_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Checklist #9: Section 4.3 point-anomaly (n=36) FPR breakdown for CA-NeuralBTSP vs. Delta-Rule Control."""
    pt = pd.read_csv(PASS2_CSV)
    pt = pt[pt["post_warmup_class"] == "point"]
    s_avg = pt.groupby(["model", "scoring_rule", "stream"], as_index=False)[
        ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
    ].mean(numeric_only=True)

    ca42, r2 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv"), pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2a = r2[(r2["suite"] == "archive118") & (r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    ca_all = pd.concat([ca42, r2a], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
    nb_all = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv")
    w_piv = pd.concat([ca_all[["stream", "seed", "arm", "max_abs_w"]], nb_all[["stream", "seed", "arm", "max_abs_w"]]]).groupby(
        ["arm", "stream"], as_index=False
    )["max_abs_w"].mean().pivot(index="stream", columns="arm", values="max_abs_w")

    const10 = {st for st, m in stream_meta_map.items() if m["group"] == "constant_in_train_10"}
    lowvar5 = {st for st, m in stream_meta_map.items() if m["group"] == "low_var_nonconst_5"}
    safe15 = const10 | lowvar5
    unaff21 = {st for st, m in stream_meta_map.items() if m["class"] == "point" and m["group"] == "unaffected_sd_ge_001"}
    out3 = set(OUTLIERS_3)
    subsets = {
        "all_36_point": safe15 | unaff21, "outliers_3_short_cal_smap": out3, "remaining_33_point": (safe15 | unaff21) - out3,
        "const_ch0_10_stage2_floored": const10, "low_var_5_stage1_only": lowvar5, "safeguarded_15_stage1_total": safe15,
        "unaffected_21": unaff21, "safeguarded_12_non_outlier": safe15 - out3,
    }

    by_rule: dict[str, Any] = {}
    for rule in ("joint", "ch0_only", "raw_l2"):
        sub_r, rule_out = s_avg[s_avg["scoring_rule"] == rule], {}
        for sname, sset in subsets.items():
            g_sub = sub_r[sub_r["stream"].isin(sset)]
            models_tbl = {}
            for m in MODELS_5:
                gm = g_sub[g_sub["model"] == m]
                models_tbl[m] = {
                    "n_streams": int(len(gm)), "test_fpr_pct_mean": float(100.0 * gm["test_fpr"].mean()),
                    "test_fpr_pct_median": float(100.0 * gm["test_fpr"].median()), "test_fpr_pct_max": float(100.0 * gm["test_fpr"].max()),
                    "hold_fpr_pct_mean": float(100.0 * gm["hold_fpr"].mean()), "pauc_05_mean": float(gm["exact_pauc_05"].mean()),
                    "pauc_01_mean": float(gm["exact_pauc_01"].mean()), "event_recall_mean": float(gm["event_recall"].mean()),
                }
            ca_df = g_sub[g_sub["model"] == "CA_NeuralBTSP_V2"].set_index("stream").sort_index()
            dr_df = g_sub[g_sub["model"] == "NeuralDeltaFWP"].set_index("stream").reindex(ca_df.index)
            rule_out[sname] = {
                "n_streams": int(len(sset)), "models": models_tbl,
                "ca_vs_delta_test_fpr_pct_paired": _paired_wilcoxon(100.0 * ca_df["test_fpr"].to_numpy(float), 100.0 * dr_df["test_fpr"].to_numpy(float)),
            }
        by_rule[rule] = rule_out

    detail: list[dict[str, Any]] = []
    for st in sorted(safe15 | unaff21):
        m = stream_meta_map[st]
        rec: dict[str, Any] = {
            "stream": st, "group": m["group"], "is_outlier_3": bool(st in out3), "n_cal": int(m["n_cal"]),
            "sd_fit_raw_ch0": float(m["sd_fit_raw_ch0"]), "a1_times_a2": float(m["a1_times_a2_eff_div_ch0"]),
            "ca_max_abs_w_3seed": float(w_piv.loc[st, "CA_NeuralBTSP_V2"]), "delta_max_abs_w_3seed": float(w_piv.loc[st, "NeuralDeltaFWP"]),
        }
        for rule in ("joint", "ch0_only"):
            for tag, mdl in (("ca", "CA_NeuralBTSP_V2"), ("delta", "NeuralDeltaFWP"), ("nb", "NeuralBTSP_Standalone")):
                g = s_avg[(s_avg["stream"] == st) & (s_avg["scoring_rule"] == rule) & (s_avg["model"] == mdl)].iloc[0]
                rec[f"{tag}_{rule}_tfpr_pct"] = float(100.0 * g["test_fpr"])
                rec[f"{tag}_{rule}_hfpr_pct"] = float(100.0 * g["hold_fpr"])
                rec[f"{tag}_{rule}_p05"] = float(g["exact_pauc_05"])
        detail.append(rec)

    return {
        "by_scoring_rule": by_rule,
        "outliers_3_detail": [r for r in detail if r["is_outlier_3"]],
        "top8_point_by_ca_joint_fpr": sorted(detail, key=lambda r: r["ca_joint_tfpr_pct"], reverse=True)[:8],
        "top8_point_by_ca_ch0_fpr": sorted(detail, key=lambda r: r["ca_ch0_only_tfpr_pct"], reverse=True)[:8],
    }


def _audit_ca_sigma_floor_and_param_constraints() -> dict[str, Any]:
    """Checklist #6 & Section 8 Page 3: Exact code audit + live constant-channel sigma_nom test."""
    p_nb, p_ca = ROOT / "src" / "models" / "neural_btsp.py", ROOT / "src" / "models" / "ca_neural_btsp.py"
    p_on, p_ac = ROOT / "src" / "models" / "online_adaptive_baselines.py", ROOT / "src" / "models" / "btsp_audit_controls.py"
    sig = lambda z: float(1.0 / (1.0 + math.exp(-z)))

    code_audit = {
        "ca_sigma_nom_k": {
            "file": "src/models/ca_neural_btsp.py",
            "formula_line": _find_line(p_ca, "sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4)"),
            "theta_rollout_line": _find_line(p_ca, "theta = (F.softplus(self.raw_theta) * self.sig_nom)"),
            "theta_bptt_line": _find_line(p_ca, "theta_t = F.softplus(self.raw_theta) * self.sig_nom"),
            "plateau_gate_jit_line": _find_line(p_ca, "vd_mag = torch.sqrt(vd * vd + 1e-6)"),
            "single_pop_ctrl_line": _find_line(p_ac, "sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4)"),
            "exact_formula": "sigma_{nom,k} = sqrt(mean_{t >= warm_s}((y_{t,k} - y_base_{t,k})^2) + 1e-4) on X_sel",
            "hard_lower_bound": 0.01, "can_hit_zero": False,
        },
        "global_neural_btsp_constraints": {
            "file": "src/models/neural_btsp.py",
            "init_line_start": _find_line(p_nb, "self.logit_lam_d = nn.Parameter"),
            "numpy_line_start": _find_line(p_nb, "def _btsp_params_numpy("),
            "bptt_line_start": _find_line(p_nb, "torch.sigmoid(self.logit_lam_d)"),
            "parameters": {
                "lam_d": {"formula": "sigmoid(logit_lam_d)", "range": "(0, 1)", "shape": "(K,)", "init_raw": 2.4, "init_val": sig(2.4)},
                "lam_p": {"formula": "sigmoid(logit_lam_p)", "range": "(0, 1)", "shape": "scalar", "init_raw": 2.6, "init_val": sig(2.6)},
                "lam_e": {"formula": "sigmoid(logit_lam_e)", "range": "(0, 1)", "shape": "(24,)", "init_raw": 1.6, "init_val": sig(1.6)},
                "lam_uni_K1_only": {"formula": "sigmoid(logit_lam_uni)", "range": "(0, 1)^2", "shape": "(2,)", "init_raw": [0.5, 2.6], "init_val": [sig(0.5), sig(2.6)]},
                "eta": {"formula": "ReLU(raw_eta)", "range": "[0, +inf) (unbounded above; dead-ReLU stall possible)", "shape": "scalar", "init_raw": 0.08, "init_val": 0.08},
                "theta": {"formula": "softplus(raw_theta)", "range": "(0, +inf)", "shape": "scalar", "init_raw": -0.3, "init_val": float(math.log1p(math.exp(-0.3)))},
                "rho": {"formula": "0.02 * sigmoid(raw_rho)", "range": "(0, 0.02)", "shape": "scalar", "init_raw": -4.5, "init_val": 0.02 * sig(-4.5)},
            },
        },
        "ca_neural_btsp_constraints": {
            "file": "src/models/ca_neural_btsp.py",
            "init_line_start": _find_line(p_ca, "self.logit_lam_d = nn.Parameter"),
            "numpy_line_start": _find_line(p_ca, "def _btsp_params_numpy("),
            "bptt_line_start": _find_line(p_ca, "eta_t = 0.95 * torch.sigmoid(self.raw_eta)"),
            "parameters": {
                "lam_d": {"formula": "sigmoid(logit_lam_d)", "range": "(0, 1)", "shape": "(K,)", "init_raw": 0.4, "init_val": sig(0.4)},
                "lam_p": {"formula": "sigmoid(logit_lam_p)", "range": "(0, 1)", "shape": "scalar", "init_raw": 0.0, "init_val": 0.5},
                "lam_e": {"formula": "sigmoid(logit_lam_e)", "range": "(0, 1)", "shape": "(24,)", "init_raw": 0.0, "init_val": 0.5},
                "eta_k": {"formula": "0.95 * sigmoid(raw_eta)", "range": "(0, 0.95) (strictly positive; never stalls)", "shape": "(K,)", "init_raw": -1.2, "init_val": 0.95 * sig(-1.2)},
                "theta_k": {"formula": "softplus(raw_theta) * sig_nom", "range": "(0, +inf), sig_nom >= 0.01", "shape": "(K,)", "init_raw": -0.5, "init_softplus": float(math.log1p(math.exp(-0.5)))},
                "rho": {"formula": "0.02 * sigmoid(raw_rho)", "range": "(0, 0.02)", "shape": "scalar", "init_raw": -4.5, "init_val": 0.02 * sig(-4.5)},
            },
        },
        "delta_rule_control_constraints": {
            "file": "src/models/online_adaptive_baselines.py",
            "line": _find_line(p_on, "def _eta_rho_float("),
            "eta": {"formula": "0.95 * sigmoid(raw_eta)", "range": "(0, 0.95)", "init_raw": -2.0, "init_val": 0.95 * sig(-2.0)},
            "rho": {"formula": "0.02 * sigmoid(raw_rho)", "range": "(0, 0.02)", "init_raw": -4.5, "init_val": 0.02 * sig(-4.5)},
        },
        "mutable_online_state_per_sensor": {
            "scalars_per_sensor_Kge2": 51, "breakdown": {"w_pl_mat_row": 24, "b_btsp": 1, "e_row": 24, "vd": 1, "q": 1},
            "k1_extra_uni_ema_traces": 2, "kib_float64_at_K72": round(72 * 51 * 8 / 1024.0, 4), "kib_float64_at_K86": round(86 * 51 * 8 / 1024.0, 4),
        },
    }

    param_checks = []
    for k_ch in (1, 2, 25, 55, 72, 86):
        nb_a = int(sum(p.numel() for p in TwoPopNeuralBTSPModel(input_dim=k_ch).parameters()))
        ca_a = int(CellAutonomousNeuralBTSPModel(input_dim=k_ch).param_count())
        assert nb_a == (k_ch * k_ch + 42 * k_ch + 3348) + (50 if k_ch == 1 else 0)
        assert ca_a == (k_ch * k_ch + 44 * k_ch + 3346) + (50 if k_ch == 1 else 0)
        param_checks.append({"K": k_ch, "NeuralBTSP": nb_a, "CA_NeuralBTSP": ca_a, "diff_2Km1": ca_a - nb_a})

    # Live constant-channel empirical tests (synthetic + real SMAP:B-1)
    rng, t_ax = np.random.default_rng(42), np.linspace(0.0, 20.0 * np.pi, 600)
    x_syn = np.stack([np.ones(600), np.full(600, -3.5), np.sin(t_ax) + 0.05 * rng.normal(size=600), np.cos(t_ax) + 0.05 * rng.normal(size=600)], axis=1).astype(np.float32)
    dev_cpu = torch.device("cpu")
    ca_syn = CellAutonomousNeuralBTSPModel(input_dim=4).to(dev_cpu)
    ca_syn.fit_two_phase(DataLoader.create_windows(x_syn[:380], 32, 16, True), DataLoader.create_windows(x_syn[380:490], 32, 1, True), DataLoader.create_windows(x_syn[490:], 32, 1, True), dev_cpu, 15, 15, 42)
    sig_syn = ca_syn.sig_nom.detach().cpu().numpy().tolist()
    _, _, _, eta_syn, th_syn, _ = ca_syn._btsp_params_numpy()
    assert min(sig_syn) >= 0.01 - 1e-7

    train_b1, test_b1, _ = load_stream("SMAP", "B-1")
    sp_b1 = _split_nominal_5block_post(train_b1, test_b1)
    sel_end = int(sp_b1["n_sel_w"])
    sel_b1, q_b1 = sp_b1["post_w"][max(0, sel_end - 2048) : sel_end], sp_b1["post_w"][sp_b1["q_start"] : sp_b1["q_end"]]
    ca_b1 = CellAutonomousNeuralBTSPModel(input_dim=train_b1.shape[1]).to(dev_cpu)
    ca_b1.fit_two_phase(sp_b1["tr_w"], sel_b1, q_b1, dev_cpu, 30, 45, 42)
    sig_b1 = ca_b1.sig_nom.detach().cpu().numpy()
    _, _, _, eta_b1, th_b1, _ = ca_b1._btsp_params_numpy()
    assert float(sig_b1.min()) >= 0.01 - 1e-7
    ys_b1, ybs_b1, _ = ca_b1.backbone._encode_ca3_batched(sel_b1[:, -1, :].astype(np.float32))
    raw_rms_b1 = np.sqrt(np.mean((ys_b1[min(16, max(0, len(ys_b1) // 4)) :] - ybs_b1[min(16, max(0, len(ys_b1) // 4)) :]) ** 2, axis=0))

    return {
        "code_audit": code_audit, "parameter_count_verification": param_checks,
        "constant_channel_empirical_tests": {
            "synthetic_4ch_const_ch0_ch1": {
                "sig_nom": [float(v) for v in sig_syn], "min_sig_nom": float(min(sig_syn)),
                "theta_k": [float(v) for v in th_syn], "eta_k": [float(v) for v in eta_syn], "floor_respected_ge_001": True,
            },
            "real_smap_b1_seed42": {
                "k_channels": int(train_b1.shape[1]), "ch0_raw_sel_rms": float(raw_rms_b1[0]), "ch0_sig_nom": float(sig_b1[0]),
                "ch0_theta": float(th_b1[0]), "ch0_eta": float(eta_b1[0]), "min_raw_sel_rms_across_K": float(raw_rms_b1.min()),
                "min_sig_nom_across_K": float(sig_b1.min()), "min_theta_across_K": float(th_b1.min()),
                "n_channels_raw_rms_lt_001": int(np.sum(raw_rms_b1 < 0.01)), "floor_respected_ge_001": True,
            },
        },
    }


def _audit_early64_and_late_anomaly_handling() -> dict[str, Any]:
    """Checklist #3 & Section 6.2: Late-anomaly exclusion proof + exact analytical Early-64 vs all models."""
    p_m9 = ROOT / "scripts" / "tnnls_revision" / "r9_revision" / "metrics_r9.py"
    late_code: dict[str, Any] = {
        "file": "scripts/tnnls_revision/r9_revision/metrics_r9.py",
        "early_and_stratified_er_line": _find_line(p_m9, "def early_and_stratified_er("),
        "nom_denominator_line": _find_line(p_m9, "nom = scores[y_tl == 0] if np.any(y_tl == 0)"),
        "segment_truncation_line": _find_line(p_m9, "segs_e = [(gs, min(ge, gs + int(w_e))) for gs, ge in segs]"),
        "exact_pauc_er_nom_line": _find_line(p_m9, "    nom = scores[y_tl == 0]"),
        "fpr_grid_10pt_up_to_05": [float(f) for f in FPR_GRID if f <= 0.05 + 1e-12],
        "late_steps_gt_64_handling": (
            "Steps beyond offset 64 ([gs+64, ge)) keep y_tl==1 and are EXCLUDED from the healthy FPR denominator "
            "nom = scores[y_tl == 0] (NOT relabeled as normal) AND excluded from max(scores[gs : min(ge, gs+64)])."
        ),
    }

    # Live perturbation invariance check on [gs+64, ge)
    y_t = np.zeros(1000, dtype=np.int8)
    y_t[200:450] = 1
    y_t[600:820] = 1
    segs_t = _fast_segs(y_t)
    segs_e = [(a, min(b, a + 64)) for a, b in segs_t]
    sc0 = np.random.default_rng(7).random(1000)
    sc_hi, sc_lo = sc0.copy(), sc0.copy()
    for a, b in segs_t:
        sc_hi[a + 64 : b], sc_lo[a + 64 : b] = 1e6, -1e6
    th_t = float(np.quantile(sc0[y_t == 0], 0.995))
    bg, pg, mg = [early_and_stratified_er(s, y_t, segs_t, th_t, (64,)) for s in (sc0, sc_hi, sc_lo)]
    be, pe, me = [exact_pauc_er(s, y_t, segs_e, (0.05, 0.01)) for s in (sc0, sc_hi, sc_lo)]
    delta = max(
        [abs(bg[k] - alt[k]) for alt in (pg, mg) for k in ("early64_pauc_05", "early64_pauc_01", "early64_er_op")]
        + [abs(be[k] - alt[k]) for alt in (pe, me) for k in ("exact_pauc_05", "exact_pauc_01")]
    )
    assert delta == 0.0, f"Late-anomaly invariance failed: {delta}"
    late_code["live_perturbation_invariance_max_delta"] = float(delta)

    # Raw-label recomputation across all 249 mTSBench streams + HAI 22.04
    df_null = pd.read_csv(NULL_CSV)
    max_err, e64_01_list = 0.0, []
    for rec in df_null.to_dict(orient="records"):
        ds, st = str(rec["dataset"]), str(rec["stream"])
        _, _, y = load_stream(ds, st.split(":", 1)[1])
        segs = _fast_segs(y[W - 1 :] if len(y) > W - 1 else y)
        a05, a01 = _ana_rand(segs, 0.05, 64), _ana_rand(segs, 0.01, 64)
        e64_01_list.append(a01)
        if np.isfinite(a05):
            max_err = max(max_err, abs(a05 - float(rec["ana_rand_e64"])), abs(_ana_rand(segs, 0.05) - float(rec["ana_rand_05"])))
    assert max_err < 1e-14
    df_null["ana_rand_e64_01"] = e64_01_list

    hai_cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    hai_segs, hai_file_e64, off = [], {}, 0
    for fn in hai_cfg["split_protocol"]["X_test_files"]:
        _, y_te, _ = load_hai_csv(HAI_DATA_DIR / fn)
        y_tl = y_te[W - 1 :] if len(y_te) > W - 1 else y_te
        sf = _fast_segs(y_tl)
        hai_file_e64[Path(fn).stem] = _ana_rand(sf, 0.05, 64)
        hai_segs.extend([(off + a, off + b) for a, b in sf])
        off += len(y_tl)
    hai_ana05, hai_ana01 = _ana_rand(hai_segs, 0.05, 64), _ana_rand(hai_segs, 0.01, 64)
    r3_null = json.loads(NULL_JSON.read_text(encoding="utf-8"))
    assert abs(hai_ana05 - float(r3_null["HAI_22.04"]["ana_rand_e64"])) < 1e-14

    def _agg_scale(suite: str, ca_f: str, nb_f: str) -> dict[str, Any]:
        r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
        r2s = r2[r2["suite"] == suite]
        comb_ca = pd.concat([pd.read_csv(REP / ca_f), r2s[r2s["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"])]], ignore_index=True).drop_duplicates(["stream", "seed", "arm"], keep="last")
        comb = pd.concat([comb_ca, pd.read_csv(REP / nb_f)], ignore_index=True)
        n_sub = df_null[(df_null["cohort"] == ("Archive-118" if suite == "archive118" else "Tuning-Excluded-131")) & (df_null["n_events"] > 0)]
        ana_st, ana_mac = float(n_sub["ana_rand_e64"].mean()), float(n_sub.groupby("dataset")["ana_rand_e64"].mean().mean())
        sh_st, sh_mac = float(n_sub["nlms_circ_e64"].mean()), float(n_sub.groupby("dataset")["nlms_circ_e64"].mean().mean())
        m3, m42 = {}, {}
        for arm in MODELS_5:
            g3 = comb[comb["arm"] == arm].groupby(["dataset", "stream"], as_index=False)["early64_pauc_05"].mean().dropna()
            st_m, mac_m = float(g3["early64_pauc_05"].mean()), float(g3.groupby("dataset")["early64_pauc_05"].mean().mean())
            m3[arm] = {
                "n_streams": int(len(g3)), "early64_grid10_stream": st_m, "delta_vs_ana_stream": st_m - ana_st,
                "beats_ana_stream": bool(st_m > ana_st), "delta_vs_nlms_shift_stream": st_m - sh_st, "beats_nlms_shift_stream": bool(st_m > sh_st),
                "early64_grid10_macro": mac_m, "delta_vs_ana_macro": mac_m - ana_mac, "beats_ana_macro": bool(mac_m > ana_mac),
                "by_dataset": {str(k): float(v) for k, v in g3.groupby("dataset")["early64_pauc_05"].mean().items()},
            }
            g42 = comb[(comb["arm"] == arm) & (comb["seed"] == 42)].dropna(subset=["early64_pauc_05"])
            m42[arm] = {"early64_grid10_stream": float(g42["early64_pauc_05"].mean()), "early64_grid10_macro": float(g42.groupby("dataset")["early64_pauc_05"].mean().mean())}
        return {
            "n_valid_streams": int(len(n_sub)), "n_datasets": int(n_sub["dataset"].nunique()),
            "analytical_random_e64_05_stream": ana_st, "analytical_random_e64_05_macro": ana_mac,
            "analytical_random_e64_01_stream": float(n_sub["ana_rand_e64_01"].mean()),
            "empirical_iid_e64_05_stream": float(n_sub["iid_rand_e64"].mean()),
            "empirical_iid_e64_05_macro": float(n_sub.groupby("dataset")["iid_rand_e64"].mean().mean()),
            "nlms_circular_shift_e64_05_stream": sh_st, "nlms_circular_shift_e64_05_macro": sh_mac,
            "nlms_exact_all_thresh_e64_05_stream": float(n_sub["nlms_e64"].mean()),
            "nlms_exact_all_thresh_e64_05_macro": float(n_sub.groupby("dataset")["nlms_e64"].mean().mean()),
            "analytical_e64_05_by_dataset": {str(k): float(v) for k, v in n_sub.groupby("dataset")["ana_rand_e64"].mean().items()},
            "nlms_shift_e64_05_by_dataset": {str(k): float(v) for k, v in n_sub.groupby("dataset")["nlms_circ_e64"].mean().items()},
            "models_3seed_grid10": m3, "models_seed42_grid10_table2_note_check": m42,
        }

    p35_null = df_null[df_null["is_pooled35"] == 1]
    p35_ana_st, p35_ana_mac = float(p35_null["ana_rand_e64"].mean()), float(p35_null.groupby("dataset")["ana_rand_e64"].mean().mean())
    df_p35, r4_disp = pd.read_csv(POOLED35_CSV), json.loads(R4_DISP_JSON.read_text(encoding="utf-8"))
    p35_grid = {}
    for arm in ("CA_NeuralBTSP", "NeuralBTSP", "BoundedDeltaFWP", "NeuralDeltaFWP", "BoundedRefNLMS", "OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA"):
        g = df_p35[df_p35["arm"] == arm].groupby(["dataset", "stream"], as_index=False)["early64_pauc_05"].mean()
        sm, mm = float(g["early64_pauc_05"].mean()), float(g.groupby("dataset")["early64_pauc_05"].mean().mean())
        p35_grid[arm] = {"early64_grid10_stream": sm, "delta_vs_ana_stream": sm - p35_ana_st, "beats_ana_stream": bool(sm > p35_ana_st),
                         "early64_grid10_macro": mm, "delta_vs_ana_macro": mm - p35_ana_mac, "beats_ana_macro": bool(mm > p35_ana_mac)}
    p35_ex = {
        m: {"early64_exact_seed42": float(d["obs_e64"]), "own_circ_shift_e64": float(d["circ_e64_mean"]),
            "delta_vs_ana_stream": float(d["obs_e64"]) - p35_ana_st, "beats_ana_stream": bool(float(d["obs_e64"]) > p35_ana_st),
            "delta_vs_own_shift": float(d["obs_e64"]) - float(d["circ_e64_mean"]), "beats_own_shift": bool(float(d["obs_e64"]) > float(d["circ_e64_mean"]))}
        for m, d in r4_disp["Pooled35_seed42_50shifts"].items()
    }

    hai_p58 = pd.read_csv(HAI_EVAL_CSV)
    hai_p58 = hai_p58[hai_p58["scope"] == "pooled_58"].groupby("arm", as_index=False)["early64_pauc_05"].mean()
    hai_grid = {str(r["arm"]): {"early64_grid10_3seed": float(r["early64_pauc_05"]), "delta_vs_ana_pooled58": float(r["early64_pauc_05"]) - hai_ana05, "beats_ana_pooled58": bool(float(r["early64_pauc_05"]) > hai_ana05)} for r in hai_p58.to_dict(orient="records")}
    hai_ex = {
        m: {"early64_exact_seed42": float(d["obs_e64"]), "own_circ_shift_e64": float(d["circ_e64_mean"]),
            "delta_vs_ana_pooled58": float(d["obs_e64"]) - hai_ana05, "beats_ana_pooled58": bool(float(d["obs_e64"]) > hai_ana05),
            "delta_vs_own_shift": float(d["obs_e64"]) - float(d["circ_e64_mean"]), "beats_own_shift": bool(float(d["obs_e64"]) > float(d["circ_e64_mean"]))}
        for m, d in r4_disp["HAI_22.04_seed42_50shifts"].items()
    }

    p2_s = pd.read_csv(PASS2_CSV).groupby(["model", "scoring_rule", "stream", "post_warmup_class"], as_index=False)[
        ["early64_pauc_05_exact", "early64_pauc_05_grid10"]
    ].mean(numeric_only=True).merge(df_null[["stream", "ana_rand_e64", "nlms_circ_e64"]], on="stream", how="left")
    smap_e64: dict[str, Any] = {}
    for cls in ("point", "contextual", "mixed", "all"):
        sub = p2_s if cls == "all" else p2_s[p2_s["post_warmup_class"] == cls]
        ref = sub[(sub["model"] == MODELS_5[0]) & (sub["scoring_rule"] == "joint")]
        ana_c = float(ref["ana_rand_e64"].mean())
        smap_e64[cls] = {
            "n_streams": int(len(ref)), "analytical_random_e64_05": ana_c, "nlms_circular_shift_e64_05": float(ref["nlms_circ_e64"].mean()),
            "models": [
                {"model": m, "scoring_rule": rule, "early64_exact": float(g["early64_pauc_05_exact"].mean()),
                 "early64_grid10": float(g["early64_pauc_05_grid10"].mean()), "delta_exact_vs_ana": float(g["early64_pauc_05_exact"].mean()) - ana_c,
                 "beats_ana_exact": bool(float(g["early64_pauc_05_exact"].mean()) > ana_c)}
                for m in MODELS_5 for rule in ("joint", "raw_l2", "ch0_only")
                for g in [sub[(sub["model"] == m) & (sub["scoring_rule"] == rule)]]
            ],
        }

    return {
        "late_anomaly_code_audit": late_code, "recomputation_max_err_vs_btsp_r3_null_csv": float(max_err),
        "Main_118": _agg_scale("archive118", "ca_neural_btsp_v2_archive118_real.csv", "nbtsp_scale_archive118_real.csv"),
        "Tuning_Excluded_131": _agg_scale("prospective131", "ca_neural_btsp_v2_prospective131_real.csv", "nbtsp_scale_prospective131_real.csv"),
        "Pooled_35": {
            "n_streams": int(len(p35_null)), "n_datasets": int(p35_null["dataset"].nunique()),
            "analytical_random_e64_05_stream": p35_ana_st, "analytical_random_e64_05_macro": p35_ana_mac,
            "empirical_iid_e64_05_stream": float(p35_null["iid_rand_e64"].mean()),
            "models_3seed_grid10_table3a": p35_grid, "models_seed42_exact_table3c": p35_ex,
        },
        "HAI_22_04": {
            "n_attacks_pooled": len(hai_segs), "analytical_random_e64_05_pooled58": hai_ana05, "analytical_random_e64_01_pooled58": hai_ana01,
            "analytical_random_e64_05_mean_of_4_files": float(np.mean(list(hai_file_e64.values()))), "analytical_random_e64_05_per_file": hai_file_e64,
            "empirical_iid_e64_05_pooled58": float(r3_null["HAI_22.04"]["iid_rand_e64"]),
            "models_3seed_grid10_table3b": hai_grid, "models_seed42_exact_table3c": hai_ex,
        },
        "SMAP_MSL_53": smap_e64,
    }


def _extract_reproducibility_3way_spacecraft_table() -> dict[str, Any]:
    """Checklist #8: Clean 3-rule x 5-model x 4-strata spacecraft scoring table for REPRODUCIBILITY.md."""
    p2 = json.loads(PASS2_JSON.read_text(encoding="utf-8"))
    tel = json.loads((REP / "btsp_smap_msl_telemetry_target_audit.json").read_text(encoding="utf-8"))
    strata = {}
    for st in ("point", "contextual", "mixed", "all", "failing_4", "remaining_2"):
        rows = p2["checklist_11_three_rule_summary"][st]
        entry: dict[str, Any] = {"n_streams": int(rows[0]["n_streams"]), "rows": rows}
        if st in tel["stratified_summary"]:
            for k in ("null_iid_05", "null_iid_01", "null_iid_e64"):
                entry[k] = float(tel["stratified_summary"][st][k])
        strata[st] = entry
    return {
        "source": "reports/btsp_pass2_audit_checks.json", "metadata": p2["metadata"],
        "strata_tables": strata, "paired_wilcoxon_holm_tests": p2["checklist_11_paired_tests"],
    }


def main() -> None:
    c1_std, smap_meta = _audit_two_stage_standardization()
    c9_fpr = _audit_point_anomaly_fpr_breakdown(smap_meta)
    c6_code = _audit_ca_sigma_floor_and_param_constraints()
    c3_e64 = _audit_early64_and_late_anomaly_handling()
    c8_repro = _extract_reproducibility_3way_spacecraft_table()
    payload = {
        "checklist_1_two_stage_standardization": c1_std,
        "checklist_9_point_anomaly_fpr_breakdown": c9_fpr,
        "checklist_6_ca_sigma_floor_and_constraints": c6_code,
        "checklist_3_early64_analytical_and_late_exclusion": c3_e64,
        "checklist_8_reproducibility_3way_spacecraft_table": c8_repro,
    }
    atomic_write_json(payload, OUT_JSON)
    print(f"[DONE] Saved {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
