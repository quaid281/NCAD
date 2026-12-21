#!/usr/bin/env python3
"""CPU-only operational FPR reliability, Holdout-131 Macro3, runtime boundary, and manuscript audit."""

from __future__ import annotations

import argparse, glob, json, math, os, re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SECTIONS_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "sections"
PDF_PATH = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "Galilean_LJEPA_TNNLS.pdf"

REF_FILTERS: dict[str, dict[str, tuple[str, ...]]] = {
    "archive118": {
        "reports/fluid_sota_arch118_shard*.csv": ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel"),
        "reports/option_a_arch118.csv": ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"),
        "reports/spectralns_round2_arch118.csv": ("Centered_ZeroPred",),
        "reports/fluid_ad_arch118.csv": ("SpectralNS_ShockOnly",),
        "reports/r6_external_shard*.csv": ("TimesNet", "TranAD", "AnomalyTransformer", "NCAD", "PCA-LinPred-LN"),
        "reports/r7_recent_ext_shard*.csv": ("CATCH", "DCdetector"),
    },
    "holdout131": {
        "reports/fluid_sota_holdout131_shard*.csv": ("FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax", "FluidFlow_RePanel"),
        "reports/option_a_holdout131.csv": ("Centered_MultiLagDiff_ZeroPred", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"),
        "reports/spectralns_round2_holdout131.csv": ("Centered_ZeroPred",),
        "reports/fluid_ad_holdout131.csv": ("SpectralNS_ShockOnly",),
        "reports/r8_prospective_ext_shard*.csv": ("CATCH", "NCAD", "PCA-LinPred-LN"),
    },
}
DISPLAY_NAMES: dict[str, str] = {
    "Galilean_LJEPA_Base_ZCA": "Galilean-LJEPA", "Galilean_LJEPA_Untrained_Rand": "Galilean-LJEPA-Rand",
    "Centered_MultiLagDiff_ZeroPred": "Centered-MultiLag", "Unwhitened_MultiLagDiff_ZeroPred": "Unwhitened-MultiLag",
    "FluidFlow_RelTrans": "FluidFlow-RelTrans", "FluidFlow_ZCA_Softmax": "FluidFlow-ZCA",
    "Centered_AE": "Centered-AE", "Centered_HelmholtzFluid": "Centered-Helmholtz",
    "Centered_BrenierFlow": "Centered-Brenier", "SpectralNS_ShockOnly": "SpectralNS",
    "NCAD": "NCAD", "CATCH": "CATCH", "TimesNet": "TimesNet", "PCA-LinPred-LN": "PCA-LinPred-LN",
}
FOCUS_11 = (
    "Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "Centered_MultiLagDiff_ZeroPred",
    "Unwhitened_MultiLagDiff_ZeroPred", "FluidFlow_RelTrans", "FluidFlow_ZCA_Softmax",
    "Centered_AE", "SpectralNS_ShockOnly", "NCAD", "CATCH", "TimesNet",
)
HOLDOUT_13 = (
    *FOCUS_11[:7], "Centered_HelmholtzFluid", "Centered_BrenierFlow", "SpectralNS_ShockOnly",
    "NCAD", "CATCH", "PCA-LinPred-LN",
)
MACRO3_DATASETS = ("MITDB", "SVDB", "cicids")


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    """Write JSON atomically via PID-scoped sibling temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(payload, indent=2, allow_nan=False)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def load_suite_frame(suite: str, frozen: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Load focal + referenced baseline CSVs for a suite and build verified stream -> n_cal map."""
    focal = REPORTS / ("galilean_ljepa_arch118.csv" if suite == "archive118" else "galilean_ljepa_holdout131.csv")
    df_new = pd.read_csv(focal, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"] + ":" + df_new["channel"]
    streams, new_models, frames = set(df_new["stream"].unique()), set(df_new["model"].unique()), [df_new]
    for pat in frozen[suite]["meta"]["loaded_refs"]:
        paths = sorted(glob.glob(str(ROOT / pat)))
        if not paths:
            raise FileNotFoundError(f"Referenced CSV pattern matched zero files: {pat}")
        ref = pd.concat([pd.read_csv(p, dtype={"dataset": str, "channel": str}) for p in paths], ignore_index=True)
        ref["stream"] = ref["dataset"] + ":" + ref["channel"]
        sub = ref[ref["model"].isin(REF_FILTERS[suite][pat]) & ref["stream"].isin(streams) & (~ref["model"].isin(new_models))].copy()
        if sub.empty:
            raise RuntimeError(f"Empty filtered ref frame from {pat}")
        frames.append(sub)
    full = pd.concat(frames, ignore_index=True)
    nc_ser = full.dropna(subset=["n_cal"]).groupby("stream")["n_cal"]
    if int(nc_ser.nunique().max()) != 1 or len(nc_ser) != len(streams):
        raise RuntimeError(f"Inconsistent or incomplete n_cal mapping in {suite}.")
    return full, {str(k): float(v) for k, v in nc_ser.first().to_dict().items()}


def stream_rule_table(df: pd.DataFrame, rule: str, ncal_map: dict[str, float]) -> pd.DataFrame:
    """Average per-seed rows within stream after merging PR-AUC from SPOT rows (matches frozen eval)."""
    sub = df[df["rule"] == rule].copy()
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    out = sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)
    out["n_cal"] = out["stream"].map(ncal_map)
    return out


def compute_ops_fpr_metrics(s_avg: pd.DataFrame, models: tuple[str, ...]) -> list[dict[str, Any]]:
    """Compute tFPR quantiles, target compliance rates, and Spearman(n_cal, tFPR) per model."""
    rows, present = [], set(s_avg["model"].unique())
    for m in models:
        if m not in present:
            continue
        sub = s_avg[s_avg["model"] == m]
        fpr, ncal = sub["test_fpr"].to_numpy(dtype=np.float64), sub["n_cal"].to_numpy(dtype=np.float64)
        n = int(len(fpr))
        q25, p50, q75, p90, p95 = [float(x) for x in np.percentile(fpr * 100.0, [25, 50, 75, 90, 95])]
        sp = stats.spearmanr(ncal, fpr)
        c05, c10, c50 = int(np.sum(fpr <= 0.005)), int(np.sum(fpr <= 0.010)), int(np.sum(fpr <= 0.050))
        rho, pval = float(sp.statistic), float(sp.pvalue)
        rows.append({
            "model": m, "display_name": DISPLAY_NAMES.get(m, m), "n_streams": n,
            "mean_fpr_pct": float(np.mean(fpr) * 100.0), "q25_fpr_pct": q25, "median_fpr_pct": p50,
            "q75_fpr_pct": q75, "iqr_fpr_pct": q75 - q25, "p90_fpr_pct": p90, "p95_fpr_pct": p95,
            "max_fpr_pct": float(np.max(fpr) * 100.0), "pct_le_0p5": 100.0 * c05 / n, "count_le_0p5": c05,
            "pct_le_1p0": 100.0 * c10 / n, "count_le_1p0": c10, "pct_le_5p0": 100.0 * c50 / n,
            "count_le_5p0": c50, "count_gt_5p0": n - c50,
            "spearman_ncal_tfpr_rho": rho if math.isfinite(rho) else None,
            "spearman_ncal_tfpr_p": pval if math.isfinite(pval) else None,
        })
    return rows


def compute_holdout131_macro3(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute unweighted Macro3 (mean of MITDB, SVDB, CICIDS dataset means) for all 13 Holdout-131 models."""
    cols = ["pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr"]
    ds_means = s_avg[s_avg["model"].isin(HOLDOUT_13)].groupby(["model", "dataset"], as_index=False)[cols].mean()
    out: list[dict[str, Any]] = []
    for m in HOLDOUT_13:
        sub = ds_means[ds_means["model"] == m].set_index("dataset")
        if set(sub.index) != set(MACRO3_DATASETS):
            raise RuntimeError(f"Holdout-131 dataset mismatch for {m}: {set(sub.index)}")
        per_ds = {
            ds: {"pA5": float(sub.loc[ds, "pauc_er_05"]), "pA1": float(sub.loc[ds, "pauc_er_01"]), "PR_AUC": float(sub.loc[ds, "pr_auc"]),
                 "ER": float(sub.loc[ds, "event_recall"]), "Exc_ER": float(sub.loc[ds, "er_excess_perm"]),
                 "Pt_F1": float(sub.loc[ds, "f1"]), "tFPR_pct": float(sub.loc[ds, "test_fpr"] * 100.0)}
            for ds in MACRO3_DATASETS
        }
        out.append({
            "model": m, "display_name": DISPLAY_NAMES[m], "Macro3_pA5": float(sub["pauc_er_05"].mean()),
            "Macro3_pA1": float(sub["pauc_er_01"].mean()), "Macro3_PR_AUC": float(sub["pr_auc"].mean()),
            "Macro3_ER": float(sub["event_recall"].mean()), "Macro3_Exc_ER": float(sub["er_excess_perm"].mean()),
            "Macro3_Pt_F1": float(sub["f1"].mean()), "Macro3_tFPR_pct": float(sub["test_fpr"].mean() * 100.0),
            "per_dataset": per_ds,
        })
    return out


def audit_runtimes(df_a: pd.DataFrame, df_h: pd.DataFrame) -> dict[str, Any]:
    """Recompute per-seed runtime distributions and document code-verified stage boundaries."""
    df_d = pd.read_csv(REPORTS / "galilean_ljepa_dev19.csv", dtype={"dataset": str, "channel": str})
    df_d["stream"] = df_d["dataset"] + ":" + df_d["channel"]
    by_suite: dict[str, dict[str, Any]] = {}
    for suite, df in (("dev19", df_d), ("archive118", df_a), ("holdout131", df_h)):
        sub = df[df["rule"] == "cal0.005"].dropna(subset=["seed_time_s"])
        by_suite[suite] = {}
        for m, grp in sub.groupby("model"):
            st, pm = grp.groupby("stream")["seed_time_s"].mean(), grp.groupby("stream")["n_params"].mean()
            by_suite[suite][str(m)] = {
                "n_streams": int(len(st)), "mean_seed_time_s": float(st.mean()), "median_seed_time_s": float(st.median()),
                "min_seed_time_s": float(st.min()), "max_seed_time_s": float(st.max()), "mean_n_params": float(pm.mean()),
            }
    return {
        "recomputed_seed_times": by_suite,
        "galilean_ljepa_timer_scope": {
            "source_file": "scripts/run_galilean_ljepa_frozen_eval.py",
            "timer_lines": "L215-L218 (GalileanScorer + score_windows(te_w)); L203-L206 (ControlScorer)",
            "included_stages": [
                "GPU model instantiation (build_galilean_ljepa)",
                "Per-stream training (<=12 AdamW epochs + X_sel checkpointing) OR 0-epoch X_tr centroid pass",
                "Resolvent ZCA precision fitting on X_tr (batch_size=512)",
                "Batched residual extraction on full post_w (X_sel + X_q + X_cal + X_hold, batch_size=2048)",
                "X_q variance-stabilizer fitting and X_cal+X_hold saliency scoring",
                "Batched residual extraction and stabilized ZCA saliency scoring over full test stream te_w (batch_size=2048)",
            ],
            "excluded_stages": [
                "CSV disk I/O (load_stream, L197) and float64 5-block window slicing (_split_nominal_5block_post, L198)",
                "Trailing alignment, cal0.005/static-SPOT threshold fitting, exact_pauc_er, and 200-shift Exc.ER (_record_scores, L219)",
            ],
            "cuda_sync_note": "No explicit torch.cuda.synchronize(); implicit sync via .cpu().numpy() inside extract_raw_and_whitened_residuals.",
        },
        "comparator_timer_scopes": {
            "option_a_centered_multilag": "run_option_a_verification.py L387-L395: fits whiteners + scores sel/q/va/te for 3 controls in 1 pass, /3 (0.036s Arch-118, 0.316s Hold-131); excludes I/O, windowing, TailMatchedUnion, calibration.",
            "option_a_centered_ae": "run_option_a_verification.py L409-L415: trains 64-step ConvMLPAE (capped) + extracts Centered_AE & CompFlux (not /2; 0.515s Arch-118, 1.351s Hold-131); excludes TailMatchedUnion, calibration.",
            "fluid_sota_and_r6_r7_r8": "fluid_sota_benchmark.py and r6/r7/r8 external runners do not record per-seed seed_time_s in CSVs.",
        },
    }


def _collect_pdf_text(page: Any) -> list[tuple[float, float, str]]:
    out, h = [], float(page.mediabox.height)
    def _vis(text: str, cm: list[float], tm: list[float], _fd: Any, _fs: float) -> None:
        t = text.strip()
        if t:
            x, y = cm[0] * tm[4] + cm[2] * tm[5] + cm[4], cm[1] * tm[4] + cm[3] * tm[5] + cm[5]
            if 44.0 <= y <= h - 46.0:
                out.append((x, y, t))
    page.extract_text(visitor_text=_vis)
    return out


def audit_pdf_and_manuscript() -> dict[str, Any]:
    """Scan all 15 .tex files for SPOT/step/count consistency and measure exact PDF headroom."""
    spot_hits, step_hits, count_hits = [], [], []
    for tex in sorted(SECTIONS_DIR.glob("*.tex")):
        for ln_no, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"causal SPOT|Streaming Peaks-Over-Threshold", line, re.I):
                spot_hits.append({"file": tex.name, "line": ln_no, "snippet": line.strip()[:150]})
            if re.search(r"settles below|Step Recov|45\.3|264\.0|2\.0 versus 4\.7|indistinguishable", line):
                step_hits.append({"file": tex.name, "line": ln_no, "snippet": line.strip()[:150]})
            if re.search(r"16 external|11 additional|eleven specialized|12 audited|12-architecture|247k parameters", line, re.I):
                count_hits.append({"file": tex.name, "line": ln_no, "snippet": line.strip()[:150]})

    reader = PdfReader(str(PDF_PATH))
    w13 = float(reader.pages[12].mediabox.width)
    min_y_p12_l = min(y for x, y, _ in _collect_pdf_text(reader.pages[11]) if x < w13 / 2.0 - 10.0)
    min_y_p13_r = min(y for x, y, _ in _collect_pdf_text(reader.pages[12]) if x >= w13 / 2.0 - 10.0)
    headroom_pt = min_y_p13_r - 46.0
    widows: list[dict[str, Any]] = []
    for pno in range(1, 13):
        pg = reader.pages[pno - 1]
        mid, body = float(pg.mediabox.width) / 2.0, _collect_pdf_text(pg)
        for col_name, cond in (("L", lambda x: x < mid - 10.0), ("R", lambda x: x >= mid - 10.0)):
            lines: list[list[Any]] = []
            for y, _, t in sorted([(y, x, t) for x, y, t in body if cond(x)], key=lambda z: (-round(z[0], 1), z[1])):
                lines.append([y, [t]]) if (not lines or abs(lines[-1][0] - y) > 3.5) else lines[-1][1].append(t)
            for idx, (y, toks) in enumerate(lines):
                txt, prev = " ".join(toks).strip(), (" ".join(lines[idx - 1][1]).strip() if idx > 0 else "")
                if txt.endswith(".") and 3 <= len(txt) <= 22 and len(prev) > 30 and not txt.startswith(("Fig.", "TABLE", "[")):
                    widows.append({"page": pno, "col": col_name, "y_pt": round(float(y), 1), "trailing_line": txt})

    probes = json.loads((REPORTS / "galilean_ljepa_probes.json").read_text(encoding="utf-8"))
    b1_m = pd.DataFrame(probes["ProbeB_Offset15"]["per_seed"]).groupby("model")[["fpr_nominal", "fpr_post_shift15"]].mean().to_dict("index")
    return {
        "spot_wording_flags": spot_hits, "step_response_lines": step_hits, "model_and_param_count_flags": count_hits,
        "probe_b1_3seed_mean_vs_max": {
            "table_v_reports_worst_seed_max": True,
            "per_model_3seed_mean_fpr_pct": {m: {"nominal_pct": 100.0 * v["fpr_nominal"], "shifted_pct": 100.0 * v["fpr_post_shift15"]} for m, v in b1_m.items()},
        },
        "probe_b2_exact_agg": probes["ProbeB_Step"]["agg"],
        "pdf_headroom": {
            "num_pages": len(reader.pages), "p12_left_min_y_pt": round(float(min_y_p12_l), 1),
            "p13_right_min_y_pt": round(float(min_y_p13_r), 1), "p13_bottom_margin_y_pt": 46.0,
            "p13_remaining_headroom_pt": round(float(headroom_pt), 1),
            "approx_body_lines_remaining": round(float(headroom_pt / 12.0), 2),
            "approx_bib_lines_remaining": round(float(headroom_pt / 8.4), 2),
            "widow_trim_candidates_count": len(widows), "widow_trim_candidates": widows,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPORTS / "galilean_ljepa_ops_audit.json")
    args = ap.parse_args()
    frozen = json.loads((REPORTS / "galilean_ljepa_frozen_summary.json").read_text(encoding="utf-8"))
    df_a, ncal_a = load_suite_frame("archive118", frozen)
    df_h, ncal_h = load_suite_frame("holdout131", frozen)
    sa_ac, sa_as = stream_rule_table(df_a, "cal0.005", ncal_a), stream_rule_table(df_a, "SPOT", ncal_a)
    sa_hc, sa_hs = stream_rule_table(df_h, "cal0.005", ncal_h), stream_rule_table(df_h, "SPOT", ncal_h)
    f10 = tuple(m for m in FOCUS_11 if m != "TimesNet")
    payload: dict[str, Any] = {
        "meta": {
            "script": "scripts/audit_ops_and_macro_stats.py",
            "archive118_loaded_refs": frozen["archive118"]["meta"]["loaded_refs"],
            "holdout131_loaded_refs": frozen["holdout131"]["meta"]["loaded_refs"],
            "archive118_n_streams": int(sa_ac["stream"].nunique()),
            "archive118_n_ranking_streams": int(sa_ac[sa_ac["model"] == "Galilean_LJEPA_Base_ZCA"]["pauc_er_05"].notna().sum()),
            "holdout131_n_streams": int(sa_hc["stream"].nunique()),
        },
        "ops_fpr_reliability": {
            "archive118": {"cal0.005": compute_ops_fpr_metrics(sa_ac, FOCUS_11), "SPOT": compute_ops_fpr_metrics(sa_as, FOCUS_11)},
            "holdout131": {"cal0.005": compute_ops_fpr_metrics(sa_hc, f10), "SPOT": compute_ops_fpr_metrics(sa_hs, f10)},
            "pooled_249": {"cal0.005": compute_ops_fpr_metrics(pd.concat([sa_ac, sa_hc], ignore_index=True), f10),
                           "SPOT": compute_ops_fpr_metrics(pd.concat([sa_as, sa_hs], ignore_index=True), f10)},
        },
        "holdout131_macro3": {"cal0.005": compute_holdout131_macro3(sa_hc), "SPOT": compute_holdout131_macro3(sa_hs)},
        "runtime_boundary_audit": audit_runtimes(df_a, df_h),
        "manuscript_audit": audit_pdf_and_manuscript(),
    }
    atomic_write_json(payload, args.out)
    print(f"Wrote verified ops audit -> {args.out} (Arch-118 n=118, Hold-131 n=131)")


if __name__ == "__main__":
    main()
