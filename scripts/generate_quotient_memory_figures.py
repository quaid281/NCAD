#!/usr/bin/env python3
"""Generate pure-vector IEEE TNNLS figures for Quotient Normal-Memory.

Exports tight, zero-side-whitespace figures:
  - Fig. 1 (full-width 7.16 in): `fig1_quotient_memory_arch.{svg,pdf}`
  - Fig. 2 (single-column 3.50 in): `fig2a_pareto_arch118.{svg,pdf}`
  - Fig. 3 (single-column 3.50 in): `fig2b_pareto_hold131.{svg,pdf}`
  - Fig. 4 (single-column 3.50 in): `fig3a_ablation_bars.{svg,pdf}`
  - Fig. 5 (single-column 3.50 in): `fig3b_precision_s3.{svg,pdf}`
  - Fig. 6 (single-column 3.50 in): `fig5a_calibration_split.{svg,pdf}`
  - Fig. 7 (single-column 3.50 in): `fig5b_event_length.{svg,pdf}`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _quotient_fig_helpers import (  # noqa: E402
    IEEE_COL_W,
    PAL,
    REPORTS,
    arrow,
    build_fig1_architecture,
    by_model,
    clean_stale_figures,
    load_json,
    save_vector_pair,
    setup_ieee_style,
    style_axes,
)


PARETO_META: Dict[str, Tuple[str, str, str, int, str, str]] = {
    "Control_QuotientGaussian": ("Quotient-ZCA", "zca", "*", 155, PAL["zca_fill"], PAL["zca"]),
    "Gem1_QuotientScoreAttractor": ("Quotient-DSM", "dsm", "D", 54, PAL["dsm_fill"], PAL["dsm"]),
    "Control_QuotientGaussian_FrozenEnc": ("Quotient-ZCA-Rand", "zcarand", "o", 48, PAL["zcarand_fill"], PAL["zcarand"]),
    "Gem1_FrozenEnc": ("Quotient-FrozenDSM", "fdsm", "v", 48, PAL["fdsm_fill"], PAL["fdsm"]),
    "Gem1_Untrained_DSM": ("DSM-Rand", "centered", "d", 36, "#dcdcdc", "#555555"),
    "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", "multilag", "^", 52, PAL["multilag_fill"], PAL["multilag_dark"]),
    "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhit.-MultiLag", "multilag", "P", 38, PAL["multilag_fill"], PAL["multilag"]),
    "Centered_AE": ("Centered-AE", "centered", "h", 40, "#bdbdbd", "#555555"),
    "Centered_BrenierFlow": ("Centered-Brenier", "centered", "H", 38, "#cfcfcf", "#555555"),
    "Centered_HelmholtzFluid": ("Cent.-Helmholtz", "centered", "8", 34, "#dadada", "#666666"),
    "NCAD": ("NCAD", "sota", "X", 44, PAL["sota_fill"], PAL["sota"]),
    "DCdetector": ("DCdetector", "sota", "d", 36, "#d89aa7", PAL["sota"]),
    "PCA-LinPred-LN": ("PCA-LinPred", "sota", "o", 34, "#cccccc", "#666666"),
    "AnomalyTransformer": ("AT", "sota", "s", 36, PAL["sota_fill"], PAL["sota"]),
    "TimesNet": ("TimesNet", "sota", "s", 42, PAL["sota_fill"], PAL["sota"]),
    "CATCH": ("CATCH", "sota", "X", 42, PAL["sota_fill"], PAL["sota"]),
    "TranAD": ("TranAD", "sota", "d", 36, PAL["sota_fill"], PAL["sota"]),
    "Centered_TimesNet": ("Centered-TimesNet", "csota", "s", 46, "white", PAL["sota"]),
    "Centered_CATCH": ("Centered-CATCH", "csota", "X", 46, "white", PAL["sota"]),
}


def _pareto_legend_handles() -> List[Line2D]:
    return [
        Line2D([0], [0], marker="*", color="w", mfc=PAL["zca_fill"], mec=PAL["zca"], ms=9.0, label="Quotient-ZCA"),
        Line2D([0], [0], marker="D", color="w", mfc=PAL["dsm_fill"], mec=PAL["dsm"], ms=5.0, label="Quotient-DSM"),
        Line2D([0], [0], marker="o", color="w", mfc=PAL["zcarand_fill"], mec=PAL["zcarand"], ms=5.0, label="ZCA-Rand"),
        Line2D([0], [0], marker="^", color="w", mfc=PAL["multilag_fill"], mec=PAL["multilag_dark"], ms=5.2, label="MultiLag"),
        Line2D([0], [0], marker="s", color="w", mfc=PAL["sota_fill"], mec=PAL["sota"], ms=5.0, label="SOTA (hollow=Cent.)"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", label="Pareto frontier"),
    ]


def _plot_pareto_points(
    ax: plt.Axes,
    data: Dict[str, Dict[str, Any]],
    labels_cfg: Dict[str, Tuple[str, Tuple[int, int], str]],
    bold_k: set[str],
    halo_k: set[str],
) -> None:
    style_axes(ax, grid_axis="both", minor=False)
    ax.set_xscale("log")
    pts = sorted((100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"]) for k in PARETO_META if k in data)
    pareto, best_y = [], -1.0
    for x, y in pts:
        if y > best_y:
            pareto.append((x, y))
            best_y = y
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color="#555555", lw=1.0, ls="--", zorder=2)

    for k, (_, fam, mk, sz, fc, ec) in PARETO_META.items():
        if k in data:
            ax.scatter(
                100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"], s=sz, marker=mk,
                facecolor=fc, edgecolor=ec, lw=1.25 if fam == "csota" else (1.15 if fam == "zca" else 0.90),
                zorder=7 if fam == "zca" else (6 if fam in ("dsm", "zcarand", "fdsm") else 4),
            )
    halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88)
    for k, (txt, (dx, dy), ha) in labels_cfg.items():
        if k not in data:
            continue
        x, y = 100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"]
        fw = "bold" if k in bold_k else "normal"
        ax.annotate(
            txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.7,
            fontweight=fw, color=PARETO_META[k][5] if fw == "bold" else "#2a2a2a",
            ha=ha, va="center", zorder=8, bbox=halo if k in halo_k else None,
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3.0)
            if (abs(dy) > 8 or abs(dx) > 10) else None,
        )


def build_fig2a_pareto_arch118(gt: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 2a: Archive-118 Pareto frontier (n=118, 19 models)."""
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.16))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.165, top=0.805)
    arch = by_model(gt["archive118"]["rules"]["cal0.005"]["overall"])

    ax.axvspan(15.0, 56.0, color=PAL["sota_tint"], alpha=0.62, zorder=0)
    ax.axvline(15.0, color=PAL["sota"], lw=0.75, ls=":", alpha=0.75, zorder=1)
    ax.text(34.5, 0.72, "Drift collapse\n(>15% tFPR)", ha="center", va="top",
            fontsize=6.9, color=PAL["sota"], fontweight="bold")
    arrow(ax, (100.0 * arch["TimesNet"]["test_fpr"], arch["TimesNet"]["pauc_er_05"]),
          (100.0 * arch["Centered_TimesNet"]["test_fpr"], arch["Centered_TimesNet"]["pauc_er_05"]),
          PAL["sota"], lw=0.80, ls=":", rad=0.20, z=3, hl=2.8, hw=1.6)
    labels_a = {
        "Gem1_QuotientScoreAttractor": (f"Quotient-DSM ({arch['Gem1_QuotientScoreAttractor']['pauc_er_05']:.3f})", (14, 11), "left"),
        "Control_QuotientGaussian": (f"Quotient-ZCA ({arch['Control_QuotientGaussian']['pauc_er_05']:.3f})", (-14, 14), "center"),
        "Control_QuotientGaussian_FrozenEnc": ("ZCA-Rand", (-12, 1), "right"),
        "Gem1_FrozenEnc": ("FrozenDSM", (8, 3), "left"),
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", (9, 1), "left"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (-9, -1), "right"),
        "Centered_AE": ("Centered-AE", (8, -2), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (8, -9), "left"),
        "NCAD": ("NCAD", (-2, -15), "center"),
        "DCdetector": ("DCdetector", (-3, -14), "center"),
        "PCA-LinPred-LN": ("PCA-LinPred", (-7, -11), "right"),
        "Centered_TimesNet": ("Cent.-TimesNet", (-6, 19), "center"),
        "AnomalyTransformer": ("AT", (-11, -9), "right"),
        "Centered_CATCH": ("Cent.-CATCH", (-6, -15), "right"),
        "CATCH": ("CATCH", (-9, 16), "center"),
        "TranAD": ("TranAD", (7, -12), "left"),
        "TimesNet": ("TimesNet", (10, 16), "center"),
    }
    _plot_pareto_points(
        ax, arch, labels_a,
        {"Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc"},
        {"Centered_MultiLagDiff_ZeroPred", "Gem1_FrozenEnc", "Centered_BrenierFlow", "Control_QuotientGaussian"},
    )
    ax.set_xlim(1.85, 58.0); ax.set_ylim(0.18, 0.94)
    ax.set_xticks([2, 3, 5, 10, 20, 40]); ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel("Mean Test FPR, tFPR (%, log; lower better)")
    ax.set_ylabel("pA@5 (higher better)")
    fig.legend(handles=_pareto_legend_handles(), loc="upper center", bbox_to_anchor=(0.52, 0.998),
               ncol=3, frameon=False, fontsize=6.6, columnspacing=0.62, handletextpad=0.22)
    return save_vector_pair(fig, "fig2a_pareto_arch118")


def build_fig2b_pareto_hold131(gt: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 2b: Holdout-131 Pareto frontier (n=131, 14 models)."""
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.02))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.170, top=0.800)
    hold = by_model(gt["holdout131"]["rules"]["cal0.005"]["overall"])

    ax.axvline(0.5, color="#333333", lw=0.8, ls=":", alpha=0.8, zorder=1)
    ax.text(0.54, 0.485, "0.5%\ntarget", ha="left", va="bottom",
            fontsize=6.9, color="#333333", fontweight="bold")
    labels_b = {
        "Control_QuotientGaussian": (f"Quotient-ZCA ({hold['Control_QuotientGaussian']['pauc_er_05']:.3f})", (10, 11), "left"),
        "Control_QuotientGaussian_FrozenEnc": ("ZCA-Rand", (10, 5), "left"),
        "Gem1_FrozenEnc": ("FrozenDSM", (10, -1), "left"),
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM", (-12, 11), "right"),
        "Centered_AE": ("Centered-AE", (12, -14), "left"),
        "Centered_HelmholtzFluid": ("Cent.-\nHelmholtz", (-8, 5), "right"),
        "Centered_MultiLagDiff_ZeroPred": ("Cent.-\nMultiLag", (-8, -11), "right"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (12, -7), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (9, -12), "left"),
        "NCAD": ("NCAD", (-7, -11), "right"),
        "PCA-LinPred-LN": ("PCA-LinPred", (-8, 4), "right"),
        "Centered_CATCH": ("Cent.-CATCH", (-9, 12), "right"),
        "CATCH": ("CATCH", (-9, -12), "right"),
    }
    _plot_pareto_points(
        ax, hold, labels_b,
        {"Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc"},
        {"Control_QuotientGaussian", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"},
    )
    ax.set_xlim(0.34, 16.0); ax.set_ylim(0.46, 0.94)
    ax.set_xticks([0.5, 1, 2, 5, 10]); ax.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Mean Test FPR, tFPR (%, log; lower better)")
    ax.set_ylabel("pA@5 (higher better)")
    fig.legend(handles=_pareto_legend_handles(), loc="upper center", bbox_to_anchor=(0.52, 0.998),
               ncol=3, frameon=False, fontsize=6.6, columnspacing=0.62, handletextpad=0.22)
    return save_vector_pair(fig, "fig2b_pareto_hold131")


def build_fig3a_ablation_bars(ab: Dict[str, Any], ctrl: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 3a: Representation & geometry attribution bars."""
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.20))
    fig.subplots_adjust(left=0.355, right=0.985, bottom=0.155, top=0.885)

    s1_a = by_model(ab["suite1_geometry_precision"]["archive118"]["rules"]["cal0.005"]["overall"])
    s1_h = by_model(ab["suite1_geometry_precision"]["holdout131"]["rules"]["cal0.005"]["overall"])
    s2_a = by_model(ab["suite2_classical_controls"]["archive118"]["rules"]["cal0.005"]["overall"])
    s2_h = by_model(ab["suite2_classical_controls"]["holdout131"]["rules"]["cal0.005"]["overall"])
    ea_a = by_model(ctrl["exp_a_scale_controlled_sphere"]["archive118"]["rules"]["cal0.005"]["overall"])
    ea_h = by_model(ctrl["exp_a_scale_controlled_sphere"]["holdout131"]["rules"]["cal0.005"]["overall"])
    m_a, m_h = {**s2_a, **s1_a, **ea_a}, {**s2_h, **s1_h, **ea_h}

    style_axes(ax, grid_axis="x", minor=False)
    arms_a = [
        ("Centered-Raw-PCA-ZCA", "Ctrl_CenteredRawPCA_ZCA"),
        ("ROCKET-RandConv-ZCA", "Ctrl_ROCKET_RandConv_ZCA"),
        ("Handcrafted-7Stat-ZCA", "Ctrl_Handcrafted7Stat_ZCA"),
        ("Unit-Sphere (u=1e-3)", "UnitSphere_Fixed1e3"),
        ("No-Sphere (u=1e-3)", "NoSphere_Fixed1e3"),
        ("No-Sphere (TraceNorm)", "NoSphere_TraceNorm"),
        ("No-Sphere (ScaleNorm)", "NoSphere_ScaleNorm"),
        ("Quotient-ZCA-Rand", "Control_QuotientGaussian_FrozenEnc"),
        ("Quotient-ZCA (Ref.)", "QuotSphere_Fixed1e3"),
    ]
    y_pos = np.array([0.0, 1.18, 2.36, 4.66, 5.84, 7.08, 8.26, 10.03, 11.21])
    ax.axhspan(y_pos[-1] - 0.54, y_pos[-1] + 0.54, color=PAL["zca_tint"], alpha=0.86, zorder=0)
    ax.axhspan(y_pos[5] - 0.54, y_pos[6] + 1.18, color=PAL["amber_tint"], alpha=0.92, zorder=0)
    ax.axhline(y_pos[5] - 0.54, color=PAL["multilag"], lw=0.45, alpha=0.45, zorder=1)
    ax.axhline(y_pos[6] + 1.18, color=PAL["multilag"], lw=0.45, alpha=0.45, zorder=1)
    ax.axhline(3.52, color="#666666", lw=0.85, ls="--", zorder=2)

    flag_a = m_a["QuotSphere_Fixed1e3"]["pauc_er_05"]
    ax.plot([flag_a, flag_a], [4.10, y_pos[-1] + 0.54], color=PAL["zca"], lw=0.80, ls=":", alpha=0.58, zorder=2)

    bar_h = 0.42
    scale_keys = {"NoSphere_TraceNorm", "NoSphere_ScaleNorm"}
    halo_w = dict(boxstyle="square,pad=0.02", fc="white", ec="none", alpha=0.86)
    halo_amb = dict(boxstyle="square,pad=0.02", fc=PAL["amber_tint"], ec="none", alpha=0.92)
    for i, ((_, key), yp) in enumerate(zip(arms_a, y_pos)):
        a_pa, a_fpr = m_a[key]["pauc_er_05"], 100.0 * m_a[key]["test_fpr"]
        h_pa, h_fpr = m_h[key]["pauc_er_05"], 100.0 * m_h[key]["test_fpr"]
        is_flag = key == "QuotSphere_Fixed1e3"
        is_sc = key in scale_keys
        ax.barh(yp + 0.25, a_pa, height=bar_h, color=PAL["zca_fill"], edgecolor=PAL["zca"],
                lw=1.05 if is_flag else 0.72, zorder=3, label="Archive-118" if i == 0 else "_nolegend_")
        ax.barh(yp - 0.25, h_pa, height=bar_h, color=PAL["dsm_fill"], edgecolor=PAL["dsm"],
                lw=1.05 if is_flag else 0.72, zorder=3, label="Holdout-131" if i == 0 else "_nolegend_")
        fw = "bold" if is_flag else "normal"
        lbl_bb = halo_amb if is_sc else (halo_w if i >= 3 and not is_flag else None)
        ax.text(a_pa + 0.015, yp + 0.27, f"{a_pa:.3f} ({a_fpr:.1f}%)", ha="left", va="center",
                fontsize=5.9, fontweight=fw, bbox=lbl_bb,
                color=PAL["zca"] if is_flag else (PAL["multilag_dark"] if is_sc else "#262626"), zorder=5)
        ax.text(h_pa + 0.015, yp - 0.27, f"{h_pa:.3f} ({h_fpr:.1f}%)", ha="left", va="center",
                fontsize=5.9, fontweight=fw, bbox=lbl_bb if h_pa < flag_a else None,
                color=PAL["dsm"] if is_flag else (PAL["multilag_dark"] if is_sc else "#262626"), zorder=5)

    ax.text(0.03, y_pos[6] + 0.86, "Scale-matched: tFPR drops; Sphere leads",
            ha="left", va="center", fontsize=6.4, color=PAL["multilag_dark"], style="italic", bbox=halo_amb, zorder=5)
    ax.text(0.03, 3.64, "Geometry & Encoder", ha="left", va="bottom", fontsize=6.3, color="#444444", style="italic")
    ax.text(0.03, 3.40, "Classical Controls", ha="left", va="top", fontsize=6.3, color="#444444", style="italic")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([a[0] for a in arms_a], fontsize=6.8)
    yt = ax.get_yticklabels()
    yt[-1].set_fontweight("bold"); yt[-1].set_color(PAL["zca"])
    yt[5].set_color(PAL["multilag_dark"]); yt[6].set_color(PAL["multilag_dark"])
    ax.set_xlim(0.0, 1.32); ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylim(-0.62, y_pos[-1] + 0.62)
    ax.set_xlabel("pA@5 | tFPR% (cal0.005)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.64, 0.996), ncol=2,
               frameon=False, fontsize=7.2, columnspacing=1.0, handletextpad=0.30)
    return save_vector_pair(fig, "fig3a_ablation_bars")


def build_fig3b_precision_s3(ab: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 3b: Precision operators (Holdout-131 vs Probe S3)."""
    fig = plt.figure(figsize=(IEEE_COL_W, 2.18))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.06],
                           left=0.148, right=0.870, bottom=0.145, top=0.815, hspace=0.22)
    ax2a = fig.add_subplot(gs[0, 0])
    ax2b = fig.add_subplot(gs[1, 0], sharex=ax2a)

    s1_h = by_model(ab["suite1_geometry_precision"]["holdout131"]["rules"]["cal0.005"]["overall"])
    r2_h = by_model(r2["ridge4u_benchmarks"]["holdout131"]["rules"]["cal0.005"]["overall"])
    r2_s3 = {(r["scenario"], r["model"]): r for r in r2["probe_s3_ridge4u_and_null"]["scenarios_cal005"]}
    s1_h_ext = {**s1_h, "Prec_Ridge4u": r2_h["Ridge_4u"]}
    ops = [
        ("Resolv.\n(Ref.)", "Geom_QuotientSphere_Resolvent", "Resolvent_ZCA"),
        ("Ridge\n(4u)", "Prec_Ridge4u", "Ridge_4u"),
        ("Trunc.\nPinv", "Prec_TruncatedPinv", "Truncated_Pinv"),
        ("Ridge\n(u)", "Prec_RidgeMahalanobis", "Ridge_Mahalanobis"),
        ("Ledoit-\nWolf", "Prec_LedoitWolf", "Ledoit_Wolf"),
        ("Euclid.", "Prec_Euclidean", "Euclidean"),
    ]
    x_op = np.arange(len(ops), dtype=float)
    s3_rows = ab["suite3_synthetic_probes"]["S3_subspace_precision"]["rules"]["cal0.005"]
    s3_map = {(r["scenario"], r["model"]): r for r in s3_rows}
    s3_map[("S3c_NullEig_v31_0p08", "Ridge_4u")] = r2_s3[("S3c_NullEig_v31_0p08", "Ridge_4u")]
    s3_map[("S3e_NullDrift_v31_0p08_plus_v10", "Ridge_4u")] = r2_s3[("S3e_NullDrift_0p08", "Ridge_4u")]
    halo = dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.90)

    style_axes(ax2a, grid_axis="y", minor=False, hide_right=False)
    ax2a.spines["right"].set_color(PAL["multilag_dark"])
    ax2a.axvspan(-0.44, 0.44, color=PAL["zca_tint"], alpha=0.75, zorder=0)

    h_pas = [s1_h_ext[k1]["pauc_er_05"] for _, k1, _ in ops]
    h_fprs = [100.0 * s1_h_ext[k1]["test_fpr"] for _, k1, _ in ops]
    ax2a_r = ax2a.twinx()
    ax2a_r.spines["top"].set_visible(False)
    ax2a_r.spines["right"].set_color(PAL["multilag_dark"])
    ax2a_r.spines["right"].set_linewidth(0.75)

    ax2a_r.bar(x_op + 0.16, h_fprs, width=0.26, color=PAL["multilag_fill"], edgecolor=PAL["multilag_dark"],
               lw=0.8, alpha=0.88, zorder=2, label="Holdout tFPR (%)")
    ax2a.plot(x_op - 0.14, h_pas, color=PAL["zca"], lw=1.2, ls="-", zorder=4)
    ax2a.scatter(x_op - 0.14, h_pas, s=30, marker="D", fc=PAL["zca_fill"], ec=PAL["zca"],
                 lw=0.95, zorder=5, label="Holdout pA@5")
    ax2a.scatter([x_op[0] - 0.14], [h_pas[0]], s=94, marker="*", fc=PAL["zca_fill"], ec=PAL["zca"], lw=0.95, zorder=6)

    for xi, pa, fpr in zip(x_op, h_pas, h_fprs):
        idx_i = int(xi)
        if idx_i == 4:
            ax2a.text(xi - 0.28, pa - 0.015, f"{pa:.3f}", ha="center", va="top", fontsize=6.4, color=PAL["zca"], bbox=halo, zorder=7)
        elif idx_i == 5:
            ax2a.text(xi - 0.26, pa + 0.015, f"{pa:.3f}", ha="center", va="bottom", fontsize=6.4, color=PAL["zca"], bbox=halo, zorder=7)
        else:
            ax2a.text(xi - 0.14, pa + 0.013, f"{pa:.3f}", ha="center", va="bottom", fontsize=6.4,
                      fontweight="bold" if idx_i == 0 else "normal", color=PAL["zca"], zorder=7)
        x_fpr = xi + 0.24 if idx_i == 5 else xi + 0.17
        ax2a_r.text(x_fpr, fpr + 0.18, f"{fpr:.1f}%", ha="center", va="bottom", fontsize=6.3, color=PAL["multilag_dark"], zorder=7)

    ax2a.set_ylim(0.735, 0.905); ax2a.set_yticks([0.75, 0.80, 0.85])
    ax2a.set_ylabel("Holdout pA@5", color=PAL["zca"], fontsize=6.9)
    ax2a.tick_params(axis="y", colors=PAL["zca"], labelsize=7.0)
    ax2a_r.set_ylim(0.0, 5.4); ax2a_r.set_yticks([0, 2, 4])
    ax2a_r.set_ylabel("tFPR (%)", color=PAL["multilag_dark"], fontsize=7.2, labelpad=2.5)
    ax2a_r.tick_params(axis="y", colors=PAL["multilag_dark"], labelsize=7.0)
    plt.setp(ax2a.get_xticklabels(), visible=False)

    style_axes(ax2b, grid_axis="y", minor=False)
    ax2b.axvspan(-0.44, 0.44, color=PAL["zca_tint"], alpha=0.75, zorder=0)
    s3_anom = [s3_map[("S3c_NullEig_v31_0p08", k3)]["pauc_er_05"] for _, _, k3 in ops]
    s3_drift = [s3_map[("S3e_NullDrift_v31_0p08_plus_v10", k3)]["test_fpr"] for _, _, k3 in ops]

    w_b = 0.34
    ax2b.bar(x_op - w_b / 2, s3_anom, width=w_b, color=PAL["zcarand_fill"], edgecolor=PAL["zcarand"],
             lw=0.80, zorder=3, label="S3 Quiet Fault (pA@5)")
    ax2b.bar(x_op + w_b / 2, s3_drift, width=w_b, color=PAL["sota_fill"], edgecolor=PAL["sota"],
             lw=0.80, hatch="///", zorder=3, label="S3 Benign Drift (tFPR)")

    for xi, an, dr in zip(x_op, s3_anom, s3_drift):
        idx_i = int(xi)
        if idx_i == 4:
            ax2b.text(xi - 0.04, an + 0.035, f"{an:.2f}", ha="right", va="bottom", fontsize=6.2, color=PAL["zcarand"], fontweight="bold", zorder=6)
            ax2b.text(xi + 0.04, dr + 0.035, "100%", ha="left", va="bottom", fontsize=6.2, color=PAL["sota"], fontweight="bold", zorder=6)
        else:
            ax2b.text(xi - w_b / 2 - 0.02, an + 0.04, f"{an:.2f}", ha="center", va="bottom", fontsize=6.0,
                      color=PAL["zcarand"], fontweight="bold" if an > 0.8 else "normal", zorder=6)
            dr_txt = "100%" if dr >= 0.995 else f"{100 * dr:.1f}%"
            ax2b.text(xi + w_b / 2 + 0.03, dr + 0.045, dr_txt, ha="center", va="bottom", fontsize=5.7,
                      color=PAL["sota"], fontweight="bold" if dr > 0.1 else "normal", bbox=halo, zorder=7)

    ax2b.set_xticks(x_op); ax2b.set_xticklabels([o[0] for o in ops], fontsize=6.5)
    ax2b.get_xticklabels()[0].set_fontweight("bold"); ax2b.get_xticklabels()[0].set_color(PAL["zca"])
    ax2b.set_xlim(-0.56, len(ops) - 0.42); ax2b.set_ylim(0.0, 1.24); ax2b.set_yticks([0.0, 0.5, 1.0])
    ax2b.set_ylabel("Probe S3 Score", fontsize=6.9)

    h2a, l2a = ax2a.get_legend_handles_labels()
    h2r, l2r = ax2a_r.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    fig.legend(h2a + h2r + h2b, l2a + l2r + l2b, loc="upper center", bbox_to_anchor=(0.50, 0.998),
               ncol=2, frameon=False, fontsize=6.7, columnspacing=0.75, handletextpad=0.25)
    return save_vector_pair(fig, "fig3b_precision_s3")


def _median_ncal_label(cohort: str) -> str:
    """Read exact median calibration points from dataset_manifest_282.csv."""
    df = pd.read_csv(REPORTS / "dataset_manifest_282.csv")
    vals = df.loc[df["cohort"] == cohort, "n_cal"].to_numpy(dtype=float)
    med = float(np.median(vals))
    return f"{int(round(med)):,}" if abs(med - round(med)) < 1e-6 else f"{med:,.1f}"


def build_fig5a_calibration_split(st: Dict[str, Any], r3_core: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 5a: Two-Regime Calibration Split (exact med n_cal=493.5)."""
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.22))
    fig.subplots_adjust(left=0.275, right=0.985, bottom=0.165, top=0.880)

    style_axes(ax, grid_axis="x", minor=False)
    ax.set_xscale("log")
    a_cal = by_model(st["audit_1_hfpr_ptf1_shift"]["archive118"]["cal0.005"]["models"])
    h_cal = by_model(st["audit_1_hfpr_ptf1_shift"]["holdout131"]["cal0.005"]["models"])
    a_r3 = by_model(r3_core["suites"]["archive118"]["cal0.005"]["stream_mean"], key="arm")
    h_r3 = by_model(r3_core["suites"]["holdout131"]["cal0.005"]["stream_mean"], key="arm")
    clean_key_map = {
        "Control_QuotientGaussian": "Quotient_ZCA",
        "Control_QuotientGaussian_FrozenEnc": "Quotient_ZCA_Rand",
        "Centered_MultiLagDiff_ZeroPred": "Centered_MultiLag",
    }
    ncal_a_str = _median_ncal_label("Archive-118")
    ncal_h_str = _median_ncal_label("Prospective-131")

    rows_cal = [
        ("Quotient-ZCA", a_cal, a_r3, "Control_QuotientGaussian", PAL["zca"], PAL["zca_fill"]),
        ("Quotient-DSM", a_cal, a_r3, "Gem1_QuotientScoreAttractor", PAL["dsm"], PAL["dsm_fill"]),
        ("ZCA-Rand", a_cal, a_r3, "Control_QuotientGaussian_FrozenEnc", PAL["zcarand"], PAL["zcarand_fill"]),
        ("Cent.-MultiLag", a_cal, a_r3, "Centered_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("Centered-AE", a_cal, a_r3, "Centered_AE", "#555555", "#bdbdbd"),
        ("Cent.-TimesNet", a_cal, a_r3, "Centered_TimesNet", PAL["sota"], PAL["sota_fill"]),
        ("Cent.-CATCH", a_cal, a_r3, "Centered_CATCH", PAL["sota"], PAL["sota_fill"]),
        ("Quotient-ZCA ", h_cal, h_r3, "Control_QuotientGaussian", PAL["zca"], PAL["zca_fill"]),
        ("Quotient-DSM ", h_cal, h_r3, "Gem1_QuotientScoreAttractor", PAL["dsm"], PAL["dsm_fill"]),
        ("ZCA-Rand ", h_cal, h_r3, "Control_QuotientGaussian_FrozenEnc", PAL["zcarand"], PAL["zcarand_fill"]),
        ("Cent.-MultiLag ", h_cal, h_r3, "Centered_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("Centered-AE ", h_cal, h_r3, "Centered_AE", "#555555", "#bdbdbd"),
        ("Cent.-CATCH ", h_cal, h_r3, "Centered_CATCH", PAL["sota"], PAL["sota_fill"]),
    ]
    y_cal = np.array([16.8, 15.6, 14.4, 13.2, 12.0, 10.8, 9.6, 5.1, 3.9, 2.7, 1.5, 0.3, -0.9])
    halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.90)

    ax.axvline(0.5, color="#222222", lw=0.95, ls="--", zorder=2)
    ax.text(0.56, 17.8, "0.5% target", ha="left", va="top", fontsize=6.7, color="#222222", fontweight="bold")
    ax.axhline(7.55, color="#555555", lw=0.85, ls="--", zorder=2)
    ax.text(0.56, 7.85, f"Archive-118 (med $n_{{\\mathrm{{cal}}}}={ncal_a_str}$)", ha="left", va="bottom",
            fontsize=6.6, color="#333333", fontweight="bold", bbox=halo, zorder=6)
    ax.text(0.56, 7.20, f"Holdout-131 (med $n_{{\\mathrm{{cal}}}}={ncal_h_str}$)", ha="left", va="top",
            fontsize=6.6, color=PAL["zca"], fontweight="bold", bbox=halo, zorder=6)

    for (lbl, src, r3_src, key, ec, fc), yv in zip(rows_cal, y_cal):
        hf, tf = float(src[key]["hFPR_pct"]), float(src[key]["tFPR_pct"])
        ax.plot([hf, tf], [yv, yv], color=fc, lw=2.4, solid_capstyle="round", zorder=3)
        ax.scatter([hf], [yv], s=24, marker="o", fc="white", ec=ec, lw=1.2, zorder=5)
        ax.scatter([tf], [yv], s=26, marker="D", fc=fc, ec=ec, lw=0.95, zorder=6)
        r3_k = clean_key_map.get(key)
        if r3_k and r3_k in r3_src:
            cf = 100.0 * float(r3_src[r3_k]["clean_context_fpr"])
            ax.scatter([cf], [yv], s=20, marker="^", fc="#2ca25f", ec="#115e37", lw=0.85, zorder=7)
        hi = max(hf, tf)
        txt = f"{hf:.1f}→{tf:.1f}%" if hi >= 3.0 else f"{hf:.2f}→{tf:.2f}%"
        ax.text(hi * 1.18, yv, txt, ha="left", va="center", fontsize=6.1,
                fontweight="bold" if key == "Control_QuotientGaussian" else "normal",
                color=ec if key == "Control_QuotientGaussian" else "#333333", zorder=6)

    ax.set_yticks(y_cal); ax.set_yticklabels([r[0].strip() for r in rows_cal], fontsize=6.5)
    ax.set_xlim(0.42, 125.0); ax.set_ylim(-1.45, 18.0)
    ax.set_xticks([0.5, 1, 2, 5, 10, 25]); ax.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Mean FPR (%, log scale; cal0.005)")

    cal_handles = [
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="#333333", mew=1.2, ms=5.0, label=r"hFPR ($X_{\mathrm{hold}}$)"),
        Line2D([0], [0], marker="^", color="w", mfc="#2ca25f", mec="#115e37", mew=0.85, ms=5.0, label=r"$\mathrm{FPR}_{\mathrm{clean}}$"),
        Line2D([0], [0], marker="D", color="w", mfc="#777777", mec="#333333", ms=4.8, label=r"tFPR ($X_{\mathrm{test}}$)"),
    ]
    fig.legend(handles=cal_handles, loc="upper center", bbox_to_anchor=(0.56, 0.996),
               ncol=3, frameon=False, fontsize=6.8, columnspacing=0.65, handletextpad=0.22)
    return save_vector_pair(fig, "fig5a_calibration_split")


def build_fig5b_event_length(st: Dict[str, Any]) -> Dict[str, Any]:
    """Single-column Fig. 5b: Event-duration stratified pA@5 vs Bernoulli null."""
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.00))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.190, top=0.755)
    style_axes(ax, grid_axis="y", minor=False)
    halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.90)

    ed = st["audit_2_cluster_and_durations"]["event_duration_stratification"]["archive118"][
        "stratified_by_stream_median_L"
    ]["cal0.005"]
    cohorts = [
        ("short_le32", f"Short-med\n(L≤32, n={ed['short_le32']['n_streams']})"),
        ("med_33_256", f"Med-med\n(33–256, n={ed['med_33_256']['n_streams']})"),
        ("long_gt256", f"Long-med\n(>256, n={ed['long_gt256']['n_streams']})"),
    ]
    dur_models = [
        ("Quotient-ZCA", PAL["zca_fill"], PAL["zca"], None),
        ("Quotient-DSM", PAL["dsm_fill"], PAL["dsm"], None),
        ("Centered-MultiLag", PAL["multilag_fill"], PAL["multilag_dark"], None),
        ("Centered-AE", "#bdbdbd", "#555555", None),
        ("NCAD", "#d89aa7", PAL["sota"], None),
        ("Centered-TimesNet", "white", PAL["sota"], "///"),
        ("Centered-CATCH", PAL["sota_fill"], PAL["sota"], "..."),
    ]
    x_c, bw = np.arange(len(cohorts), dtype=float), 0.106
    for m_i, (m_name, fc, ec, h_pat) in enumerate(dur_models):
        off = (m_i - (len(dur_models) - 1) / 2.0) * bw
        vals = [by_model(ed[ck]["models"])[m_name]["pA5"] for ck, _ in cohorts]
        ax.bar(x_c + off, vals, width=bw * 0.90, color=fc, edgecolor=ec, lw=0.75, hatch=h_pat, zorder=3, label=m_name)

    for c_i, (ck, _) in enumerate(cohorts):
        null_v = float(ed[ck]["cohort_EpA5_null_exact"])
        half_span = (len(dur_models) * bw) / 2.0 + 0.04
        ax.plot([c_i - half_span, c_i + half_span], [null_v, null_v], color="#111111", lw=1.40, ls="--", zorder=6,
                label=r"Bernoulli $\mathbb{E}[\mathrm{pA@5}]$" if c_i == 0 else "_nolegend_")
        if c_i == 0:
            ax.text(c_i + 0.28, null_v + 0.048, r"$\mathbb{E}[\mathrm{pA@5}]$" + f"\n{null_v:.3f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#111111", bbox=halo, zorder=7)
        else:
            y_off = 0.045 if c_i == 1 else 0.056
            ax.text(c_i, null_v + y_off, r"$\mathbb{E}[\mathrm{pA@5}]$" + f"={null_v:.3f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#111111", bbox=halo, zorder=7)

    q_short = by_model(ed["short_le32"]["models"])["Quotient-ZCA"]["pA5"]
    n_short = float(ed["short_le32"]["cohort_EpA5_null_exact"])
    x_q0 = x_c[0] - (len(dur_models) - 1) / 2.0 * bw
    ax.annotate(
        f"ZCA {q_short:.3f}\n(+{q_short - n_short:.2f} vs " + r"$\mathbb{E}$" + ")",
        xy=(x_q0, q_short), xytext=(x_c[0] + 0.14, 1.00),
        ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["zca"],
        arrowprops=dict(arrowstyle="-|>", lw=0.60, color=PAL["zca"], shrinkB=3), zorder=8,
    )
    q_long_excer = float(by_model(ed["long_gt256"]["models"])["Quotient-ZCA"]["Exc_ER"])
    ax.text(x_c[2], 0.912, f"ZCA Exc.ER +{q_long_excer:.2f}", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=PAL["zca"], bbox=halo, zorder=7)

    ax.set_xticks(x_c); ax.set_xticklabels([c[1] for c in cohorts], fontsize=7.0)
    ax.set_xlim(-0.52, 2.55); ax.set_ylim(0.0, 1.18); ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Archive-118 Stratified pA@5", fontsize=7.5)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.52, 0.998), ncol=3,
               frameon=False, fontsize=6.2, columnspacing=0.50, handletextpad=0.22)
    return save_vector_pair(fig, "fig5b_event_length")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate pure-vector IEEE TNNLS Quotient Normal-Memory figures.")
    parser.add_argument(
        "--figs", nargs="*", choices=["1", "2a", "2b", "3a", "3b", "5a", "5b"], default=None,
        help="Optional subset of figure IDs to regenerate.",
    )
    args = parser.parse_args(argv)
    targets = set(args.figs) if args.figs else {"1", "2a", "2b", "3a", "3b", "5a", "5b"}

    setup_ieee_style()
    if args.figs is None:
        removed = clean_stale_figures()
        if removed:
            print(f"Removed {len(removed)} stale figure files: {removed}", file=sys.stderr)
    gt = load_json("quotient_memory_ground_truth.json")
    ab = load_json("quotient_reviewer_ablations.json")
    st = load_json("quotient_reviewer_stats_audit.json")
    ctrl = load_json("quotient_rev3_controls.json")
    r2 = load_json("quotient_r2_audit_summary.json")
    r3_core = load_json("quotient_r3_core_summary.json")

    builders = [
        ("1", lambda: build_fig1_architecture(ctrl)),
        ("2a", lambda: build_fig2a_pareto_arch118(gt)),
        ("2b", lambda: build_fig2b_pareto_hold131(gt)),
        ("3a", lambda: build_fig3a_ablation_bars(ab, ctrl)),
        ("3b", lambda: build_fig3b_precision_s3(ab, r2)),
        ("5a", lambda: build_fig5a_calibration_split(st, r3_core)),
        ("5b", lambda: build_fig5b_event_length(st)),
    ]
    results: List[Dict[str, Any]] = [fn() for fid, fn in builders if fid in targets]
    print(json.dumps(results, indent=2))
    failed = [r["stem"] for r in results if max(r["top_pct"], r["bottom_pct"], r["left_pct"], r["right_pct"]) > 1.5]
    if failed:
        print(f"ERROR: Border margin exceeded 1.5% on: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
