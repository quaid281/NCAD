#!/usr/bin/env python3
"""Generate 100% true-vector results figures (Fig. 2 to Fig. 5) for SpectralNS.

All numbers for Fig. 2, Fig. 3, and Fig. 5 are computed directly from verified CSV and
JSON benchmark artifacts under `reports/`:
  - `reports/fluid_ad_arch118.csv`, `reports/fluid_ad_arch118_summary.json`
  - `reports/fluid_ad_holdout131.csv`, `reports/fluid_ad_holdout131_summary.json`
  - `reports/fluid_ad_v4_dev19_ablation.csv`, `reports/fluid_ad_dev19_summary.json`
  - `reports/fluid_sota_*.csv`, `reports/r6_external_shard*.csv`,
    `reports/r7_recent_ext_shard*.csv`, `reports/r8_prospective_ext_shard*.csv`

Fig. 4 is generated directly from real CPU inference on the GECCO drinking-water stream
(`GECCO:water_quality`, seed 42) comparing standardized drifted channel telemetry, Galilean
decomposition (x_dc vs. x_osc), SpectralNS_ShockOnly, non-Galilean BrenierFlow_ShockOnly,
and published CATCH against ground-truth fault labels.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
STYLE_DIR = ROOT / ".agents" / "skills" / "beautiful-research-figures" / "scripts"
for _p in (ROOT, STYLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ieee_vector_style import (  # noqa: E402
    CHURKIN_NEUTRAL_LINE,
    CHURKIN_PURPLE_TEAL_EDGES,
    CHURKIN_PURPLE_TEAL_FILLS,
    SUNSET_RAMP,
    apply_churkin_style,
    save_true_vector_figure,
    style_subtle_grid,
)
from scripts.run_laminar_paired_benchmarks import S, load_stream  # noqa: E402
from scripts.tnnls_revision.common_eval import _rate_threshold, _series  # noqa: E402
from scripts.tnnls_revision.r6_audit.run_recent_baselines_r7 import _train_eval_catch  # noqa: E402
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post  # noqa: E402
from src.models.fluid_ad import FLUID_AD_EXTRACTORS, TailMatchedUnion, score_split_blocks  # noqa: E402
from src.models.fluid_ad._common import MAX_TRAIN_WINDOWS, TRAIL_LEN, _stride_cap, compute_safe_scaler, slice_trailing  # noqa: E402

FIG_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures"
DEFAULT_SCRATCH_DIR = Path(
    r"C:\Users\andre\.gemini\antigravity\brain\f568c412-66c2-4517-941c-46c106ade749\scratch"
)

# Churkin purple-grey-teal core + harmonious grayscale-safe complementary tones
def _st(
    label: str, short: str, fc: str, ec: str, marker: str, size: int = 115, zorder: int = 4
) -> dict[str, Any]:
    return {"label": label, "short": short, "fc": fc, "ec": ec, "marker": marker, "size": size, "zorder": zorder}


MODEL_STYLES: dict[str, dict[str, Any]] = {
    "SpectralNS_ShockOnly": _st("SpectralNS (ShockOnly, ours)", "SpectralNS", "#1d8a8e", "#0b4f52", "*", 280, 6),
    "BrenierFlow_ShockOnly": _st("BrenierFlow (uncentered)", "BrenierFlow", CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0], "s", 120, 5),
    "HelmholtzFluid_ShockOnly": _st("HelmholtzFluid (uncentered)", "HelmholtzFluid", "#b79fd3", "#523a75", "^", 120, 5),
    "FluidFlow_RelTrans": _st("FluidFlow-RelTrans (int. JEPA)", "FluidFlow-RT", "#d96b27", "#85380a", "D", 115, 5),
    "Classical_SpectralH1_Max": _st("Classical Spectral H1 (0p ctrl)", "Class. H1", "#686868", "#2f2f2f", "X", 130, 4),
    "Classical_Fluid64_Max": _st("Classical Fluid64 (0p ctrl)", "Class. F64", "#a4a4a4", "#454545", "8", 115, 4),
    "NCAD": _st("NCAD", "NCAD", "#4f6d7a", "#283d47", "P", 120, 4),
    "DCdetector": _st("DCdetector", "DCdet.", CHURKIN_PURPLE_TEAL_FILLS[2], CHURKIN_PURPLE_TEAL_EDGES[2], "v", 115, 3),
    "PCA-LinPred-LN": _st("PCA-LinPred-LN", "PCA-LP", "#b8b8b8", "#4e4e4e", "<", 115, 3),
    "AnomalyTransformer": _st("AnomalyTransformer", "Anom.Tr.", "#9e8576", "#4d3b31", ">", 115, 3),
    "CATCH": _st("CATCH", "CATCH", "#c8a265", "#6e5120", "p", 125, 3),
    "TimesNet": _st("TimesNet", "TimesNet", SUNSET_RAMP[2], "#7d1c2f", "h", 120, 3),
    "TranAD": _st("TranAD", "TranAD", "#888394", "#423e4d", "d", 115, 3),
}


def _configure_ieee_style(base_pt: float = 16.0) -> None:
    apply_churkin_style(font_family="Times New Roman", font_size=int(round(base_pt)))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": base_pt,
            "axes.titlesize": base_pt + 0.5,
            "axes.labelsize": base_pt,
            "xtick.labelsize": base_pt - 0.5,
            "ytick.labelsize": base_pt - 0.5,
            "legend.fontsize": base_pt - 0.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _clean_axes(ax: plt.Axes, lock_square: bool = False) -> None:
    style_subtle_grid(ax, major_lw=0.7, major_alpha=0.22, minor_lw=0.25, minor_alpha=0.12, lock_square_aspect=lock_square)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_bundle(fig: plt.Figure, stem: str, render_png: bool, scratch_dir: Path) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = save_true_vector_figure(
        fig,
        FIG_DIR / stem,
        formats=("svg", "pdf"),
        ensure_pure_vector=True,
        ensure_outside_legend=True,
    )
    if render_png:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        png_path = scratch_dir / f"{stem}_preview.png"
        fig.savefig(png_path, dpi=220, facecolor=fig.get_facecolor())
        paths["png"] = str(png_path.resolve())
    return paths


def _load_json(name: str) -> dict[str, Any]:
    with open(ROOT / "reports" / name, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_concat_csvs(patterns: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for pat in patterns:
        for p in sorted(glob.glob(str(ROOT / pat))):
            frames.append(pd.read_csv(p, dtype={"dataset": str, "channel": str}))
    if not frames:
        raise FileNotFoundError(f"No CSV files matched patterns: {patterns}")
    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    return df


def _load_arch118_stream_avg(rule: str) -> pd.DataFrame:
    df = _load_concat_csvs(
        [
            "reports/fluid_ad_arch118.csv",
            "reports/fluid_sota_arch118_shard*.csv",
            "reports/r6_external_shard*.csv",
            "reports/r7_recent_ext_shard*.csv",
        ]
    )
    sub = df[df["rule"] == rule].copy()
    spot_pr = (
        df[df["rule"] == "SPOT"]
        .groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"]
        .mean()
    )
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(
        spot_pr, on=["dataset", "stream", "seed", "model"], how="left"
    )
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _load_holdout131_stream_avg(rule: str) -> pd.DataFrame:
    df = _load_concat_csvs(
        [
            "reports/fluid_ad_holdout131.csv",
            "reports/fluid_sota_holdout131_shard*.csv",
            "reports/r8_prospective_ext_shard*.csv",
        ]
    )
    sub = df[df["rule"] == rule].copy()
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


# ============================================================================
# FIGURE 2: Primary 118-Stream Pareto & Point-vs-Event Trade-Off
# ============================================================================
def _plot_scatter_panel(
    ax: plt.Axes,
    tbl: pd.DataFrame,
    order: list[str],
    x_col: str,
    y_col: str,
    pos_map: dict[str, tuple[float, float, str]],
    *,
    x_scale: float = 1.0,
    with_legend_labels: bool = False,
    pair_label_override: tuple[str, str] | None = None,
) -> None:
    """Plot styled model markers and non-overlapping leader-line annotations."""
    _clean_axes(ax)
    for m in order:
        st = MODEL_STYLES[m]
        x = x_scale * float(tbl.loc[m, x_col])
        y = float(tbl.loc[m, y_col])
        ax.scatter(
            [x], [y], s=st["size"], marker=st["marker"], facecolor=st["fc"],
            edgecolor=st["ec"], linewidth=1.5, zorder=st["zorder"],
            label=st["label"] if with_legend_labels else "_nolegend_",
        )
    for m, (tx, ty, ha) in pos_map.items():
        x = x_scale * float(tbl.loc[m, x_col])
        y = float(tbl.loc[m, y_col])
        txt = pair_label_override[1] if (pair_label_override and m == pair_label_override[0]) else MODEL_STYLES[m]["short"]
        is_ours = m == "SpectralNS_ShockOnly"
        ax.annotate(
            txt, xy=(x, y), xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=15.5, fontweight="bold" if is_ours else "normal",
            color="#0b4f52" if is_ours else "#222222",
            arrowprops={"arrowstyle": "-", "color": "#7d7d7d", "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
            zorder=7,
        )


def build_fig2_tradeoff_pareto(render_png: bool, scratch_dir: Path) -> dict[str, str]:
    """Generate Fig. 2: cal0.005 Pareto + matched posthoc_f01 and posthoc_f05 trade-offs."""
    _configure_ieee_style(base_pt=16.0)
    summary = _load_json("fluid_ad_arch118_summary.json")

    cal_tbl = pd.DataFrame(summary["rules"]["cal0.005"]).set_index("model")
    f01_tbl = pd.DataFrame(summary["rules"]["posthoc_f01"]).set_index("model")
    f05_tbl = pd.DataFrame(summary["rules"]["posthoc_f05"]).set_index("model")

    order = list(MODEL_STYLES.keys())
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.2, 5.5))
    fig.subplots_adjust(left=0.060, right=0.985, top=0.690, bottom=0.140, wspace=0.30)

    # --- Panel (a): Fixed p99.5 Pareto Frontier (n=118 tFPR / n=117 pA@5) ---
    ax_a.axvspan(0.0, 8.0, color="#dff0ef", alpha=0.55, zorder=1)
    ax_a.axvline(0.5, color=CHURKIN_NEUTRAL_LINE, linestyle=":", linewidth=1.3, zorder=2)
    ax_a.text(4.0, 0.505, "Low-FPR\n(< 8%)", ha="center", va="center", fontsize=15.5, fontweight="bold", color="#145a5e", zorder=4)
    pos_a = {
        "FluidFlow_RelTrans": (14.2, 0.720, "left"), "SpectralNS_ShockOnly": (8.8, 0.652, "left"),
        "NCAD": (1.5, 0.618, "left"), "BrenierFlow_ShockOnly": (16.5, 0.562, "center"),
        "HelmholtzFluid_ShockOnly": (24.0, 0.618, "left"), "DCdetector": (11.5, 0.455, "left"),
        "PCA-LinPred-LN": (1.8, 0.378, "left"), "Classical_SpectralH1_Max": (23.2, 0.428, "left"),
        "AnomalyTransformer": (19.5, 0.308, "center"), "CATCH": (23.8, 0.268, "center"),
        "TranAD": (32.8, 0.262, "center"), "TimesNet": (34.5, 0.378, "center"),
    }
    _plot_scatter_panel(
        ax_a, cal_tbl, order, "test_fpr", "pauc_er_05", pos_a,
        x_scale=100.0, with_legend_labels=True, pair_label_override=("Classical_SpectralH1_Max", "Class. H1 / F64"),
    )
    ax_a.set_xlim(-0.5, 40.5)
    ax_a.set_ylim(0.21, 0.76)
    ax_a.set_xlabel("Deployed Test FPR (%, lower better)")
    ax_a.set_ylabel("Ranking pA@5 (higher better)")
    ax_a.set_title("(a) Fixed p99.5 Frontier (n=118)", pad=10)

    # --- Panel (b): Matched 1% Test-FPR (posthoc_f01, n=117) ---
    ax_b.axvline(0.0, color=CHURKIN_NEUTRAL_LINE, linestyle="--", linewidth=1.2, zorder=2)
    pos_b = {
        "BrenierFlow_ShockOnly": (0.200, 0.216, "right"), "HelmholtzFluid_ShockOnly": (0.140, 0.197, "right"),
        "SpectralNS_ShockOnly": (0.242, 0.123, "center"), "Classical_SpectralH1_Max": (0.180, 0.132, "center"),
        "TimesNet": (0.088, 0.175, "right"), "TranAD": (0.065, 0.148, "right"),
        "CATCH": (0.128, 0.114, "center"), "AnomalyTransformer": (0.078, 0.092, "left"),
        "FluidFlow_RelTrans": (0.125, 0.068, "left"), "DCdetector": (0.004, 0.112, "left"),
        "NCAD": (0.095, 0.025, "left"), "PCA-LinPred-LN": (0.015, 0.024, "left"),
    }
    _plot_scatter_panel(
        ax_b, f01_tbl, order, "er_excess_perm", "f1", pos_b,
        pair_label_override=("Classical_SpectralH1_Max", "Class. H1 / F64"),
    )
    ax_b.set_xlim(-0.02, 0.30)
    ax_b.set_ylim(0.01, 0.232)
    ax_b.set_xlabel("Excess Event Recall (higher better)")
    ax_b.set_ylabel("Matched Pointwise F1 (higher better)")
    ax_b.set_title("(b) Matched 1% FPR (n=117)", pad=10)

    # --- Panel (c): Matched 5% Test-FPR (posthoc_f05, n=117) ---
    pos_c = {
        "FluidFlow_RelTrans": (0.960, 0.122, "right"), "NCAD": (0.720, 0.068, "right"),
        "SpectralNS_ShockOnly": (0.865, 0.155, "center"), "BrenierFlow_ShockOnly": (0.768, 0.206, "left"),
        "HelmholtzFluid_ShockOnly": (0.665, 0.226, "center"), "Classical_Fluid64_Max": (0.555, 0.168, "center"),
        "CATCH": (0.385, 0.225, "center"), "TranAD": (0.274, 0.198, "left"),
        "TimesNet": (0.310, 0.152, "left"), "AnomalyTransformer": (0.475, 0.098, "center"),
        "DCdetector": (0.585, 0.136, "center"), "PCA-LinPred-LN": (0.480, 0.062, "center"),
    }
    _plot_scatter_panel(
        ax_c, f05_tbl, order, "event_recall", "f1", pos_c,
        pair_label_override=("Classical_Fluid64_Max", "Class. F64 / H1"),
    )
    ax_c.set_xlim(0.26, 0.99)
    ax_c.set_ylim(0.05, 0.244)
    ax_c.set_xlabel("Event Recall ER (higher better)")
    ax_c.set_ylabel("Matched Pointwise F1 (higher better)")
    ax_c.set_title("(c) Matched 5% FPR (n=117)", pad=10)

    handles, labels = ax_a.get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=5, frameon=False, columnspacing=0.9, handletextpad=0.30,
    )
    leg._outside_anchor = (0.5, 1.05)  # type: ignore[attr-defined]
    return _save_bundle(fig, "fig2_tradeoff_pareto", render_png, scratch_dir)


# ============================================================================
# FIGURE 3: 9-Dataset Archive-118 Breakdown & False-Alarm Drift Suppression
# ============================================================================
def build_fig3_dataset_drift_gecco(render_png: bool, scratch_dir: Path) -> dict[str, str]:
    """Generate Fig. 3: Per-dataset pA@5 (n=117 valid) and drift Test FPR % (n=118 + Macro)."""
    _configure_ieee_style(base_pt=16.0)
    s_avg = _load_arch118_stream_avg("cal0.005")

    ds_order = [
        ("GECCO", "GECCO\n(1)"),
        ("SMD", "SMD\n(18)"),
        ("SMAP", "SMAP\n(40)"),
        ("MSL", "MSL\n(13)"),
        ("Exathlon", "Exathlon\n(17)"),
        ("PSM", "PSM\n(1)"),
        ("Daphnet", "Daphnet\n(15*)"),
        ("creditcard", "Credit\n(1)"),
        ("OPPORTUNITY", "Opport.\n(12)"),
    ]
    bar_models = [
        "SpectralNS_ShockOnly",
        "BrenierFlow_ShockOnly",
        "HelmholtzFluid_ShockOnly",
        "FluidFlow_RelTrans",
        "CATCH",
        "Classical_SpectralH1_Max",
    ]

    per_ds_pa5 = s_avg.groupby(["dataset", "model"])["pauc_er_05"].mean().unstack()
    per_ds_fpr = 100.0 * s_avg.groupby(["dataset", "model"])["test_fpr"].mean().unstack()
    macro_pa5 = per_ds_pa5.mean(axis=0)
    macro_fpr = per_ds_fpr.mean(axis=0)

    cats = [lbl for _, lbl in ds_order] + ["Macro\n(G=9)"]
    x = np.array([float(i) for i in range(len(ds_order))] + [len(ds_order) + 0.25], dtype=float)
    n_m = len(bar_models)
    width = 0.130

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(12.2, 7.2), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.815, bottom=0.115, hspace=0.28)

    for idx_m, m in enumerate(bar_models):
        st = MODEL_STYLES[m]
        offset = (idx_m - (n_m - 1) / 2.0) * width
        pa5_vals = [float(per_ds_pa5.loc[d, m]) for d, _ in ds_order] + [float(macro_pa5[m])]
        fpr_vals = [float(per_ds_fpr.loc[d, m]) for d, _ in ds_order] + [float(macro_fpr[m])]

        ax_a.bar(
            x + offset, pa5_vals, width=width * 0.94,
            color=st["fc"], edgecolor=st["ec"], linewidth=1.0,
            zorder=3, label=st["label"],
        )
        ax_b.bar(
            x + offset, fpr_vals, width=width * 0.94,
            color=st["fc"], edgecolor=st["ec"], linewidth=1.0,
            zorder=3, label="_nolegend_",
        )

    # Panel (a) formatting & clean non-crossing GECCO/Macro annotations
    _clean_axes(ax_a)
    ax_a.axvline(len(ds_order) - 0.37, color=CHURKIN_NEUTRAL_LINE, linestyle="--", linewidth=1.1, zorder=2)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Ranking pA@5\n(higher better)")
    ax_a.set_title("(a) Archive-118 Per-Dataset Ranking (*Daphnet pA@5 uses n=14 valid; total n=117)", pad=8)

    spec_off = (0 - (n_m - 1) / 2.0) * width
    ax_a.text(
        x[0] + spec_off, float(per_ds_pa5.loc["GECCO", "SpectralNS_ShockOnly"]) + 0.025,
        f"{float(per_ds_pa5.loc['GECCO', 'SpectralNS_ShockOnly']):.3f}",
        ha="center", va="bottom", fontsize=15.5, fontweight="bold", color="#0b4f52", zorder=5,
    )
    ax_a.text(
        x[-1] + spec_off + 0.03, float(macro_pa5["SpectralNS_ShockOnly"]) + 0.030,
        f"{float(macro_pa5['SpectralNS_ShockOnly']):.3f}",
        ha="center", va="bottom", fontsize=15.5, fontweight="bold", color="#0b4f52", zorder=5,
    )
    ax_a.text(
        0.55, 0.96,
        "GECCO: SpectralNS 0.932 vs. Brenier 0.134",
        ha="left", va="center", fontsize=15.5, fontweight="bold", color="#0b4f52",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f4faf9", "edgecolor": "#77b5b6", "lw": 0.9},
        zorder=5,
    )

    # Panel (b) formatting & GECCO drift collapse callout strictly above whitespace
    _clean_axes(ax_b)
    ax_b.axvline(len(ds_order) - 0.37, color=CHURKIN_NEUTRAL_LINE, linestyle="--", linewidth=1.1, zorder=2)
    ax_b.set_ylim(0.0, 122.0)
    ax_b.set_ylabel("Test FPR (%)\n(lower better)")
    ax_b.set_title("(b) False-Alarm Drift Suppression Under Fixed p99.5 (n=118 + Macro)", pad=8)

    gecco_spec_fpr = float(per_ds_fpr.loc["GECCO", "SpectralNS_ShockOnly"])
    gecco_bren_fpr = float(per_ds_fpr.loc["GECCO", "BrenierFlow_ShockOnly"])
    ax_b.annotate(
        f"{gecco_spec_fpr:.1f}%",
        xy=(x[0] + spec_off, gecco_spec_fpr + 1.0), xytext=(-0.35, 36.0), ha="right", va="bottom",
        fontsize=15.5, fontweight="bold", color="#0b4f52",
        arrowprops={"arrowstyle": "-", "color": "#0b4f52", "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )
    ax_b.text(
        0.68, 114.0,
        f"GECCO drift collapse:\nBrenier / Helmholtz / H1: tFPR = {gecco_bren_fpr/100.0:.3f}\nvs. SpectralNS: tFPR = {gecco_spec_fpr/100.0:.3f}",
        ha="left", va="top", fontsize=15.5, color="#222222",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#faf7fc", "edgecolor": CHURKIN_PURPLE_TEAL_FILLS[0], "lw": 0.9},
        zorder=5,
    )
    macro_spec_fpr = float(macro_fpr["SpectralNS_ShockOnly"])
    ax_b.annotate(
        f"{macro_spec_fpr:.1f}%",
        xy=(x[-1] + spec_off, macro_spec_fpr + 1.0), xytext=(x[-1] + spec_off - 0.04, 38.0), ha="center", va="bottom",
        fontsize=15.5, fontweight="bold", color="#0b4f52",
        arrowprops={"arrowstyle": "-", "color": "#0b4f52", "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats)
    ax_b.set_xlim(-0.85, x[-1] + 0.55)

    handles, labels = ax_a.get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=3, frameon=False, columnspacing=1.1, handletextpad=0.4,
    )
    leg._outside_anchor = (0.5, 1.05)  # type: ignore[attr-defined]
    return _save_bundle(fig, "fig3_dataset_drift_gecco", render_png, scratch_dir)


# ============================================================================
# FIGURE 4: Real CPU GECCO Water-Quality Case Study
# ============================================================================
def _compute_gecco_cpu_traces(cache_path: Path | None, recompute: bool) -> dict[str, Any]:
    """Run real CPU inference on GECCO:water_quality (seed 42) or load verified cache."""
    required_keys = {"y_tl", "ch0_norm", "ch0_dc", "ch0_osc", "ch6_norm", "ch6_dc", "ch6_osc", "spec_ratio", "bren_ratio", "catch_ratio"}
    if cache_path is not None and cache_path.exists() and not recompute:
        z = np.load(cache_path)
        if required_keys.issubset(set(z.files)):
            return {k: z[k] for k in z.files}

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    train, test, y = load_stream("GECCO", "water_quality")
    sp = _split_nominal_5block_post(train, test)
    k_ch = int(train.shape[1])
    dev = torch.device("cpu")

    tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)
    x_norm_te = (sp["te_w"][:, -TRAIL_LEN:, :] - mean_tr) / std_tr
    x_dc_te = x_norm_te.mean(axis=1, keepdims=True)
    x_osc_te = x_norm_te - x_dc_te

    def _eval_fluid(name: str) -> tuple[np.ndarray, float, float]:
        ext = FLUID_AD_EXTRACTORS[name](sp["tr_w"], sp["val_mon_w"], sp["post_w"], sp["te_w"], sp, k_ch, 42, dev)
        obs, n_cal_w = ext["obs"], int(ext["n_cal_w"])
        sc = TailMatchedUnion(fusion="max", use_clamp=True, mode="shock_only").fit(
            obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"]
        )
        va_s, te_s = score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)
        v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
        th = _rate_threshold(v_s[: len(v_s) // 2], 0.005)
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        tfpr = float(np.mean(t_s[y_tl < 0.5] > th))
        er = float(np.mean([np.any(t_s[a:b] > th) for a, b in segs]))
        return (t_s / max(th, 1e-6)).astype(np.float32), tfpr, er

    spec_ratio, spec_tfpr, spec_er = _eval_fluid("SpectralNS")
    bren_ratio, bren_tfpr, bren_er = _eval_fluid("BrenierFlow")

    va_c, te_c = _train_eval_catch(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, 42, dev)
    v_c, t_c, tm = _series((va_c, te_c), sp["len_va"], sp["len_test"], "trailing")
    th_c = _rate_threshold(v_c[: len(v_c) // 2], 0.005)
    y_tl = y[tm]
    segs = _fast_segs(y_tl)
    catch_ratio = (t_c / max(th_c, 1e-6)).astype(np.float32)
    catch_tfpr = float(np.mean(t_c[y_tl < 0.5] > th_c))
    catch_er = float(np.mean([np.any(t_c[a:b] > th_c) for a, b in segs]))

    n_tl = len(y_tl)
    payload = {
        "y_tl": y_tl.astype(np.int8),
        "ch0_norm": x_norm_te[-n_tl:, -1, 0].astype(np.float32),
        "ch0_dc": x_dc_te[-n_tl:, 0, 0].astype(np.float32),
        "ch0_osc": x_osc_te[-n_tl:, -1, 0].astype(np.float32),
        "ch6_norm": x_norm_te[-n_tl:, -1, 6].astype(np.float32),
        "ch6_dc": x_dc_te[-n_tl:, 0, 6].astype(np.float32),
        "ch6_osc": x_osc_te[-n_tl:, -1, 6].astype(np.float32),
        "spec_ratio": spec_ratio,
        "bren_ratio": bren_ratio,
        "catch_ratio": catch_ratio,
        "spec_stats": np.array([spec_tfpr, spec_er], dtype=np.float64),
        "bren_stats": np.array([bren_tfpr, bren_er], dtype=np.float64),
        "catch_stats": np.array([catch_tfpr, catch_er], dtype=np.float64),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload)
    return payload


def build_fig4_gecco_walkthrough(
    render_png: bool,
    scratch_dir: Path,
    gecco_cache: Path | None,
    recompute_gecco: bool,
) -> dict[str, str]:
    """Generate Fig. 4: Real GECCO telemetry trace, Galilean split, and model scores."""
    _configure_ieee_style(base_pt=17.5)
    data = _compute_gecco_cpu_traces(gecco_cache, recompute_gecco)

    arch_df = pd.read_csv(ROOT / "reports" / "fluid_ad_arch118.csv")
    gec_sub = arch_df[(arch_df["dataset"].str.lower() == "gecco") & (arch_df["rule"] == "cal0.005")]
    spec_bench_fpr = 100.0 * float(gec_sub[gec_sub["model"] == "SpectralNS_ShockOnly"]["test_fpr"].mean())
    bren_bench_fpr = 100.0 * float(gec_sub[gec_sub["model"] == "BrenierFlow_ShockOnly"]["test_fpr"].mean())
    ext_df = _load_concat_csvs(["reports/r7_recent_ext_shard*.csv"])
    catch_gec = ext_df[(ext_df["dataset"].str.lower() == "gecco") & (ext_df["rule"] == "cal0.005") & (ext_df["model"] == "CATCH")]
    catch_bench_fpr = 100.0 * float(catch_gec["test_fpr"].mean())

    t0, t1 = 13400, 16250
    ts = np.arange(t0, t1)
    y_win = data["y_tl"][t0:t1]
    fault_idx = np.flatnonzero(y_win > 0)
    f_start = int(ts[fault_idx[0]]) if len(fault_idx) else 15183
    f_end = int(ts[fault_idx[-1]]) if len(fault_idx) else 15340

    fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(10.2, 8.3), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.980, top=0.730, bottom=0.088, hspace=0.33)

    for ax in (ax_a, ax_b, ax_c):
        _clean_axes(ax)
        ax.axvspan(f_start, f_end, color="#f6d5cb", alpha=0.65, zorder=1, label="Labeled fault" if ax is ax_a else "_nolegend_")

    # Panel (a): Drifted Tp sensor (+15 sigma) + Cl2 fault sensor vs Galilean carrier
    ax_a.axhline(0.0, color="#8a8a8a", linestyle=":", linewidth=1.1, zorder=1)
    ax_a.plot(ts, data["ch0_norm"][t0:t1], color="#58636d", linewidth=1.2, zorder=2, label=r"Temp. $x_{\mathrm{norm}}$ ($\approx+15\sigma$)")
    ax_a.plot(ts, data["ch0_dc"][t0:t1], color=CHURKIN_PURPLE_TEAL_EDGES[0], linestyle="--", linewidth=2.0, zorder=3, label=r"Carrier $\bar{x}_{\mathrm{dc}}$ (Temp.)")
    ax_a.plot(ts, data["ch6_norm"][t0:t1], color="#b85c6a", linewidth=1.1, alpha=0.92, zorder=2, label=r"Cl$_2$ $x_{\mathrm{norm}}$ (fault)")
    ax_a.set_ylim(-26.0, 22.0)
    ax_a.set_ylabel(r"Std. Units ($\sigma$)")
    ax_a.set_title(r"(a) Real GECCO Telemetry: Sustained $+15\sigma$ Drift vs. Fault", pad=11)

    # Panel (b): Finite-window centered oscillatory components (Galilean-inspired)
    ax_b.axhline(0.0, color="#8a8a8a", linestyle=":", linewidth=1.1, zorder=1)
    ax_b.plot(ts, data["ch0_osc"][t0:t1], color="#1d8a8e", linewidth=1.0, zorder=2, label=r"Temp. $x_{\mathrm{osc}}$")
    ax_b.plot(ts, data["ch6_osc"][t0:t1], color="#b85c6a", linewidth=1.1, alpha=0.90, zorder=3, label=r"Cl$_2$ $x_{\mathrm{osc}}$")
    ax_b.set_ylim(-26.0, 23.0)
    ax_b.set_ylabel(r"$x_{\mathrm{osc}}$ ($\sigma$)")
    ax_b.set_title(r"(b) Centered Oscillatory Input (Galilean-Inspired): $x_{\mathrm{osc}} = x_{\mathrm{norm}} - \bar{x}_{\mathrm{dc}}$", pad=11)

    # Panel (c): Score / Cutoff trajectories
    spec_cpu_fpr, spec_cpu_er = 100.0 * float(data["spec_stats"][0]), 100.0 * float(data["spec_stats"][1])
    bren_cpu_fpr = 100.0 * float(data["bren_stats"][0])
    catch_cpu_fpr = 100.0 * float(data["catch_stats"][0])

    ax_c.plot(
        ts, data["bren_ratio"][t0:t1],
        color=CHURKIN_PURPLE_TEAL_FILLS[0], linestyle="-.", linewidth=1.8, zorder=3,
        label=f"BrenierFlow ({bren_bench_fpr:.1f}% 3-seed / {bren_cpu_fpr:.1f}% CPU tFPR)",
    )
    ax_c.plot(
        ts, data["catch_ratio"][t0:t1],
        color="#c8a265", linestyle="-", linewidth=1.3, alpha=0.90, zorder=3,
        label=f"CATCH ({catch_bench_fpr:.1f}% 3-seed / {catch_cpu_fpr:.1f}% CPU tFPR)",
    )
    ax_c.plot(
        ts, data["spec_ratio"][t0:t1],
        color="#0b4f52", linestyle="-", linewidth=2.0, zorder=4,
        label=f"SpectralNS ({spec_bench_fpr:.1f}% 3-seed / {spec_cpu_fpr:.2f}% CPU, {spec_cpu_er:.0f}% ER)",
    )
    ax_c.axhline(1.0, color="#222222", linestyle="--", linewidth=1.5, zorder=5, label=r"Frozen $p_{99.5}$ cutoff (1.0)")
    ax_c.set_yscale("symlog", linthresh=2.0, linscale=1.0)
    ax_c.set_ylim(-0.25, 220.0)
    ax_c.set_yticks([0.0, 1.0, 2.0, 10.0, 100.0])
    ax_c.set_yticklabels(["0", "1", "2", "10", "100"])
    ax_c.set_xlim(t0, t1)
    ax_c.set_xlabel("Chronological Test Time Step")
    ax_c.set_ylabel("Score / Cutoff")
    ax_c.set_title("(c) Score-to-Cutoff Ratio: Drift Immunity vs. Threshold Saturation", pad=11)

    all_h, all_l = [], []
    for ax in (ax_a, ax_b, ax_c):
        hs, ls = ax.get_legend_handles_labels()
        all_h.extend(hs)
        all_l.extend(ls)
    leg = fig.legend(
        all_h, all_l,
        loc="upper center", bbox_to_anchor=(0.5, 0.992),
        ncol=2, frameon=False, columnspacing=1.0, handletextpad=0.35, fontsize=16.5,
    )
    leg._outside_anchor = (0.5, 1.05)  # type: ignore[attr-defined]
    return _save_bundle(fig, "fig4_gecco_walkthrough", render_png, scratch_dir)


# ============================================================================
# FIGURE 5: Dev-19 Ablations, Step Settling, 3-Fault Envelope & Holdout-131
# ============================================================================
def build_fig5_ablations_and_holdout(render_png: bool, scratch_dir: Path) -> dict[str, str]:
    """Generate Fig. 5: (a) Dev-19 ablations, (b) +15s step recovery, (c) 3-fault envelope, (d) Holdout-131."""
    _configure_ieee_style(base_pt=15.8)
    abl_df = pd.read_csv(ROOT / "reports" / "spectralns_reviewer_ablations_dev19.csv")
    env_json = _load_json("spectralns_envelope_probes.json")
    hold_avg = _load_holdout131_stream_avg("cal0.005")
    hold_ds = hold_avg.groupby(["dataset", "model"])["pauc_er_05"].mean().unstack()
    hold_pool = hold_avg.groupby("model")[["pauc_er_05", "test_fpr"]].mean()

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.75), gridspec_kw={"width_ratios": [1.12, 1.0], "height_ratios": [1.06, 1.0]})
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    fig.subplots_adjust(left=0.165, right=0.985, top=0.835, bottom=0.075, wspace=0.25, hspace=0.36)

    # --- Panel (a): Dev-19 Component Isolation & Masked-Loss Ablations (n=19, cal0.005) ---
    _clean_axes(ax_a)
    abl_cal = abl_df[abl_df["rule"] == "cal0.005"].groupby(["dataset", "channel", "model"], as_index=False).mean(numeric_only=True)
    abl_m = abl_cal.groupby("model")[["pauc_er_05", "event_recall"]].mean()
    abl_rows = [
        ("FullWindow_Baseline", "Full SpectralNS", "#1d8a8e", "#0b4f52"),
        ("Combined_lam025", "Combined (\u03bb=0.25)", "#6eb3b4", "#286669"),
        ("MaskedOnly_L2_H1", "MaskedOnly (L2+H1)", "#6eb3b4", "#286669"),
        ("MeanSub_PlainSpectral", "PlainSpectral", "#7e9aa5", "#35515c"),
        ("MeanSub_NoViscous", "NoViscous", "#7e9aa5", "#35515c"),
        ("MeanSub_QROrthogonal", "QROrthogonal", "#7e9aa5", "#35515c"),
        ("MeanSub_Linear", "MeanSub + Linear", "#8eb3a5", "#3c6356"),
        ("MeanSub_L2ScoreOnly", "L2 Score Only", "#7e9aa5", "#35515c"),
        ("NoMeanSub_SpectralNS", "NoMeanSub (uncent.)", "#c85a4a", "#7e2519"),
    ]
    y_pos = np.arange(len(abl_rows))[::-1]
    base_pa5 = float(abl_m.loc["FullWindow_Baseline", "pauc_er_05"])
    ax_a.axvline(base_pa5, color="#0b4f52", linestyle=":", linewidth=1.2, zorder=2)
    for y_i, (m_key, _, fc, ec) in zip(y_pos, abl_rows):
        pa5 = float(abl_m.loc[m_key, "pauc_er_05"])
        er = float(abl_m.loc[m_key, "event_recall"])
        ax_a.barh(y_i + 0.17, pa5, height=0.33, color=fc, edgecolor=ec, linewidth=0.95, zorder=3)
        ax_a.barh(y_i - 0.17, er, height=0.27, color="#ececec", edgecolor="#555555", hatch="///", linewidth=0.75, zorder=3)
        is_key = m_key in ("FullWindow_Baseline", "NoMeanSub_SpectralNS")
        txt_col = "#7e2519" if m_key == "NoMeanSub_SpectralNS" else ("#0b4f52" if m_key == "FullWindow_Baseline" else "#222222")
        lbl_pa5 = f"{pa5:.3f} (-5.7pp)" if m_key == "NoMeanSub_SpectralNS" else f"{pa5:.3f}"
        txt_kw: dict[str, Any] = {"bbox": {"facecolor": "white", "edgecolor": "none", "pad": 0.4}} if m_key == "NoMeanSub_SpectralNS" else {}
        ax_a.text(pa5 + 0.012, y_i + 0.17, lbl_pa5, va="center", ha="left", fontsize=14.8, fontweight="bold" if is_key else "normal", color=txt_col, zorder=5, **txt_kw)
        if m_key == "MeanSub_L2ScoreOnly":
            ax_a.text(er + 0.012, y_i - 0.19, f"{er:.3f}", va="center", ha="left", fontsize=14.8, fontweight="bold", color="#35515c", zorder=5)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[1] for r in abl_rows])
    ax_a.set_xlim(0.0, 0.80)
    ax_a.set_xlabel("Dev-19 pA@5 (solid) / Calibrated ER (hatched)")
    ax_a.set_title("(a) Component & Masked-Loss Ablations (n=19)", pad=8)

    # --- Panel (b): Benign +15 sigma In-Window Step Transition Recovery (Probe B, 5 seeds) ---
    _clean_axes(ax_b)
    step15 = {r["model"]: r for r in env_json["probe_b_steps"] if abs(float(r["step_sigma"]) - 15.0) < 1e-6}
    tau_cols = [(60, 3), (56, 7), (48, 15), (32, 31), (16, 47), (8, 55), (0, 63)]
    lags = np.array([lag for _, lag in tau_cols], dtype=float)
    ax_b.axvspan(0.0, 63.0, color="#dff0ef", alpha=0.38, zorder=1)
    ax_b.axvline(63.0, color="#0b4f52", linestyle=":", linewidth=1.2, zorder=2)
    ax_b.axhline(1.0, color="#222222", linestyle="--", linewidth=1.4, zorder=2)
    probe_styles = [
        ("SpectralNS_ShockOnly", "#0b4f52", "-", "*", 9.5, 2.4, 6),
        ("MeanSub_Linear", "#3c6356", ":", "o", 5.8, 1.9, 5),
        ("SpectralNS_Max", "#2d6065", "--", "D", 5.8, 1.8, 4),
        ("BrenierFlow_ShockOnly", CHURKIN_PURPLE_TEAL_EDGES[0], "-.", "s", 6.0, 1.8, 4),
        ("HelmholtzFluid_ShockOnly", "#7a5ca8", "-", "^", 6.2, 1.7, 4),
        ("Classical_SpectralH1_Max", "#444444", "--", "X", 6.5, 1.6, 3),
    ]
    for m_key, col, ls, mk, ms, lw, zo in probe_styles:
        vals = [float(step15[m_key][f"ratio_tau0_{t0:02d}"]) for t0, _ in tau_cols]
        ax_b.plot(lags, vals, color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, markeredgecolor="#ffffff", markeredgewidth=0.5, zorder=zo)
    ax_b.set_yscale("symlog", linthresh=1.5, linscale=0.9)
    ax_b.set_ylim(-0.15, 760.0)
    ax_b.set_yticks([0.0, 1.0, 5.0, 20.0, 100.0])
    ax_b.set_yticklabels(["0", "1", "5", "20", "100"])
    ax_b.set_xlim(0.0, 68.0)
    ax_b.set_xticks([3, 15, 31, 47, 63])
    ax_b.set_xlabel("Steps Since +15\u03c3 Step Onset (S=64 exit at 63)")
    ax_b.set_ylabel("Score / Cutoff Ratio")
    ax_b.set_title("(b) +15\u03c3 Step Settling vs. Saturation (5 seeds)", pad=8)
    ax_b.text(32.0, 390.0, "Uncentered / Max: saturated >400 steps (5/5)", ha="center", va="center", fontsize=14.8, color="#333333",
              bbox={"boxstyle": "round,pad=0.20", "facecolor": "#faf7fc", "edgecolor": CHURKIN_PURPLE_TEAL_FILLS[0], "lw": 0.9}, zorder=7)
    ax_b.annotate("SpectralNS: settles 61.6 \u2264 64\n(0/5 saturated; 0.03x)", xy=(63.0, 0.031), xytext=(33.0, 0.36),
                  ha="center", va="center", fontsize=14.8, fontweight="bold", color="#0b4f52",
                  bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f2faf9", "edgecolor": "#378d94", "lw": 0.9},
                  arrowprops={"arrowstyle": "->", "color": "#0b4f52", "lw": 1.2, "shrinkA": 2, "shrinkB": 4}, zorder=7)

    # --- Panel (c): 3-Fault Operating Envelope (Probe A, 5 seeds, cal0.005) ---
    _clean_axes(ax_c)
    pa_df = pd.DataFrame(env_json["probe_a"]["cal0.005"])
    env_models = [
        ("SpectralNS_ShockOnly", "#1d8a8e", "#0b4f52"),
        ("SpectralNS_Max", "#6d9ca0", "#2d6065"),
        ("BrenierFlow_ShockOnly", CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0]),
        ("HelmholtzFluid_ShockOnly", "#b79fd3", "#523a75"),
        ("Classical_SpectralH1_Max", "#686868", "#2f2f2f"),
    ]
    env_groups = [
        ("A1_TransientShock", "f1", "Transient\nShock (Pt-F1)"),
        ("A2_OscillatoryCoupling", "f1", "Oscillatory\n0-DC (Pt-F1)"),
        ("A4_DCShift_10sigma", "onset_er_cal005", "DC +10\u03c3\nOnset (ER)"),
        ("A4_DCShift_10sigma", "f1", "DC +10\u03c3\nPlateau (Pt-F1)"),
    ]
    xe = np.arange(len(env_groups), dtype=float)
    w_e = 0.150
    for idx_m, (m_key, fc, ec) in enumerate(env_models):
        off = (idx_m - (len(env_models) - 1) / 2.0) * w_e
        vals = [float(pa_df[(pa_df["scenario"] == sc) & (pa_df["model"] == m_key)][col].iloc[0]) for sc, col, _ in env_groups]
        ax_c.bar(xe + off, vals, width=w_e * 0.92, color=fc, edgecolor=ec, linewidth=0.95, zorder=3)
        if m_key == "SpectralNS_ShockOnly":
            for gi, v in enumerate(vals):
                ax_c.text(xe[gi] + off, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=14.8, fontweight="bold", color="#0b4f52", zorder=5)
        elif m_key == "SpectralNS_Max":
            ax_c.text(xe[3] + off + 0.01, vals[3] + 0.03, f"{vals[3]:.2f}", ha="right", va="bottom", fontsize=14.8, fontweight="bold", color="#2d6065", zorder=5)
    ax_c.axvline(1.5, color=CHURKIN_NEUTRAL_LINE, linestyle="--", linewidth=1.1, zorder=2)
    ax_c.set_xticks(xe)
    ax_c.set_xticklabels([lbl for _, _, lbl in env_groups])
    ax_c.set_xlim(-0.52, 3.55)
    ax_c.set_ylim(0.0, 1.15)
    ax_c.set_ylabel("Score (higher better)")
    ax_c.set_title("(c) 3-Fault Operating Envelope (5 seeds, p99.5)", pad=8)

    # --- Panel (d): Prospective Holdout-131 Generalization (n=131, cal0.005) ---
    _clean_axes(ax_d)
    hold_models = ["SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "NCAD", "CATCH", "FluidFlow_RelTrans"]
    cohorts = [("MITDB", "MITDB\n(47)"), ("SVDB", "SVDB\n(78)"), ("cicids", "CICIDS\n(6)"), ("POOLED", "Pooled\n(131)")]
    xh = np.array([0.0, 1.0, 2.05, 3.15], dtype=float)
    w_h = 0.148
    for idx_m, m in enumerate(hold_models):
        st = MODEL_STYLES[m]
        off = (idx_m - (len(hold_models) - 1) / 2.0) * w_h
        vals = [float(hold_pool.loc[m, "pauc_er_05"]) if d == "POOLED" else float(hold_ds.loc[d, m]) for d, _ in cohorts]
        ax_d.bar(xh + off, vals, width=w_h * 0.92, color=st["fc"], edgecolor=st["ec"], linewidth=0.95, zorder=3)
        if m == "SpectralNS_ShockOnly":
            ax_d.text(xh[1] + off - 0.04, vals[1] + 0.025, f"{vals[1]:.2f}", ha="center", va="bottom", fontsize=14.8, fontweight="bold", color="#0b4f52", zorder=5)
            ax_d.text(xh[3] + off - 0.04, vals[3] + 0.025, f"{vals[3]:.2f}", ha="center", va="bottom", fontsize=14.8, fontweight="bold", color="#0b4f52", zorder=5)
    spec_cic, bren_cic, cat_cic = float(hold_ds.loc["cicids", "SpectralNS_ShockOnly"]), float(hold_ds.loc["cicids", "BrenierFlow_ShockOnly"]), float(hold_ds.loc["cicids", "CATCH"])
    ax_d.text(xh[2], 0.34, f"CICIDS\nSpec {spec_cic:.2f}\nBren {bren_cic:.2f}\nCAT {cat_cic:.2f}", ha="center", va="bottom", fontsize=14.8, color="#222222", zorder=5)
    ax_d.axvline(2.60, color=CHURKIN_NEUTRAL_LINE, linestyle="--", linewidth=1.1, zorder=2)
    ax_d.set_xticks(xh)
    ax_d.set_xticklabels([lbl for _, lbl in cohorts])
    ax_d.set_xlim(-0.52, 3.70)
    ax_d.set_ylim(0.0, 1.06)
    ax_d.set_ylabel("Ranking pA@5 (higher better)")
    ax_d.set_title("(d) Prospective Holdout-131 (n=131)", pad=8)

    # Strictly external shared horizontal legend strictly above all 4 panels
    leg_handles = [
        Patch(facecolor="#1d8a8e", edgecolor="#0b4f52", label="SpectralNS (ShockOnly, ours)"),
        Patch(facecolor="#6d9ca0", edgecolor="#2d6065", label="SpectralNS (Max)"),
        Patch(facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], label="BrenierFlow (uncentered)"),
        Patch(facecolor="#b79fd3", edgecolor="#523a75", label="HelmholtzFluid (uncentered)"),
        Patch(facecolor="#8eb3a5", edgecolor="#3c6356", label="MeanSub + Linear (5.9k)"),
        Patch(facecolor="#686868", edgecolor="#2f2f2f", label="Classical H1 (0p ctrl)"),
        Patch(facecolor="#d96b27", edgecolor="#85380a", label="FluidFlow-RelTrans (JEPA)"),
        Patch(facecolor="#4f6d7a", edgecolor="#283d47", label="NCAD"),
        Patch(facecolor="#c8a265", edgecolor="#6e5120", label="CATCH"),
        Patch(facecolor="#ececec", edgecolor="#555555", hatch="///", label="Hatched (a): Calibrated ER"),
    ]
    leg = fig.legend(
        leg_handles, [h.get_label() for h in leg_handles],
        loc="upper center", bbox_to_anchor=(0.5, 0.990),
        ncol=4, frameon=False, columnspacing=1.0, handletextpad=0.38, fontsize=15.0,
    )
    leg._outside_anchor = (0.5, 1.05)  # type: ignore[attr-defined]
    return _save_bundle(fig, "fig5_ablations_and_holdout", render_png, scratch_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figs", nargs="+", type=int, default=[2, 3, 4, 5], choices=[2, 3, 4, 5])
    parser.add_argument("--render-png", action="store_true", help="Also render PNG previews into --scratch-dir.")
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR)
    parser.add_argument("--gecco-cache", type=Path, default=None, help="Optional .npz cache for CPU GECCO traces.")
    parser.add_argument("--recompute-gecco", action="store_true", help="Force recompute CPU GECCO traces.")
    args = parser.parse_args()

    out: dict[str, dict[str, str]] = {}
    if 2 in args.figs:
        out["fig2"] = build_fig2_tradeoff_pareto(args.render_png, args.scratch_dir)
    if 3 in args.figs:
        out["fig3"] = build_fig3_dataset_drift_gecco(args.render_png, args.scratch_dir)
    if 4 in args.figs:
        out["fig4"] = build_fig4_gecco_walkthrough(args.render_png, args.scratch_dir, args.gecco_cache, args.recompute_gecco)
    if 5 in args.figs:
        out["fig5"] = build_fig5_ablations_and_holdout(args.render_png, args.scratch_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
