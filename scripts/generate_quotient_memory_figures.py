#!/usr/bin/env python3
"""Generate all 5 pure-vector IEEE TNNLS figures for Quotient Normal-Memory.

Reads verified metrics strictly from ``reports/quotient_rev3_controls.json``,
``reports/quotient_rev3_provenance_audit.json``,
``reports/quotient_reviewer_ablations.json``,
``reports/quotient_reviewer_stats_audit.json``,
``reports/quotient_memory_ground_truth.json``, and
``reports/quotient_memory_probes_latency.json``.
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _quotient_fig_helpers import (  # noqa: E402
    IEEE_FULL_W,
    PAL,
    arrow,
    build_fig1_architecture,
    by_model,
    clean_stale_figures,
    load_json,
    save_vector_pair,
    setup_ieee_style,
    style_axes,
)


# ============================================================================
# FIGURE 2: Archive-118 & Holdout-131 pA@5 vs tFPR Pareto Frontier
# ============================================================================
def build_fig2_regime_pareto(gt: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 2.38))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.174, top=0.758, wspace=0.22)

    arch = by_model(gt["archive118"]["rules"]["cal0.005"]["overall"])
    hold = by_model(gt["holdout131"]["rules"]["cal0.005"]["overall"])
    meta_map = {
        "Control_QuotientGaussian": ("Quotient-ZCA", "zca", "*", 175, PAL["zca_fill"], PAL["zca"]),
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM", "dsm", "D", 64, PAL["dsm_fill"], PAL["dsm"]),
        "Control_QuotientGaussian_FrozenEnc": ("Quotient-ZCA-Rand", "zcarand", "o", 56, PAL["zcarand_fill"], PAL["zcarand"]),
        "Gem1_FrozenEnc": ("Quotient-FrozenDSM", "fdsm", "v", 56, PAL["fdsm_fill"], PAL["fdsm"]),
        "Gem1_Untrained_DSM": ("DSM-Rand", "centered", "d", 42, "#dcdcdc", "#555555"),
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", "multilag", "^", 62, PAL["multilag_fill"], PAL["multilag_dark"]),
        "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhit.-MultiLag", "multilag", "P", 44, PAL["multilag_fill"], PAL["multilag"]),
        "Centered_AE": ("Centered-AE", "centered", "h", 46, "#bdbdbd", "#555555"),
        "Centered_BrenierFlow": ("Centered-Brenier", "centered", "H", 44, "#cfcfcf", "#555555"),
        "Centered_HelmholtzFluid": ("Cent.-Helmholtz", "centered", "8", 40, "#dadada", "#666666"),
        "NCAD": ("NCAD", "sota", "X", 50, PAL["sota_fill"], PAL["sota"]),
        "DCdetector": ("DCdetector", "sota", "d", 42, "#d89aa7", PAL["sota"]),
        "PCA-LinPred-LN": ("PCA-LinPred", "sota", "o", 40, "#cccccc", "#666666"),
        "AnomalyTransformer": ("AT", "sota", "s", 42, PAL["sota_fill"], PAL["sota"]),
        "TimesNet": ("TimesNet", "sota", "s", 48, PAL["sota_fill"], PAL["sota"]),
        "CATCH": ("CATCH", "sota", "X", 48, PAL["sota_fill"], PAL["sota"]),
        "TranAD": ("TranAD", "sota", "d", 42, PAL["sota_fill"], PAL["sota"]),
        "Centered_TimesNet": ("Centered-TimesNet", "csota", "s", 52, "white", PAL["sota"]),
        "Centered_CATCH": ("Centered-CATCH", "csota", "X", 52, "white", PAL["sota"]),
    }

    def _plot_panel(
        ax: plt.Axes, data: Dict[str, Dict[str, Any]],
        labels_cfg: Dict[str, Tuple[str, Tuple[int, int], str]], bold_k: set, halo_k: set,
    ) -> None:
        style_axes(ax, grid_axis="both", minor=False)
        ax.set_xscale("log")
        pts = sorted((100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"]) for k in meta_map if k in data)
        pareto, best_y = [], -1.0
        for x, y in pts:
            if y > best_y:
                pareto.append((x, y))
                best_y = y
        ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color="#555555", lw=1.05, ls="--", zorder=2)

        for k, (_, fam, mk, sz, fc, ec) in meta_map.items():
            if k in data:
                ax.scatter(
                    100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"], s=sz, marker=mk,
                    facecolor=fc, edgecolor=ec, lw=1.35 if fam == "csota" else (1.2 if fam == "zca" else 0.95),
                    zorder=7 if fam == "zca" else (6 if fam in ("dsm", "zcarand", "fdsm") else 4),
                )
        halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88)
        for k, (txt, (dx, dy), ha) in labels_cfg.items():
            if k not in data:
                continue
            x, y = 100.0 * data[k]["test_fpr"], data[k]["pauc_er_05"]
            fw = "bold" if k in bold_k else "normal"
            ax.annotate(
                txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                fontweight=fw, color=meta_map[k][5] if fw == "bold" else "#2a2a2a",
                ha=ha, va="center", zorder=8, bbox=halo if k in halo_k else None,
                arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3.5)
                if (abs(dy) > 8 or abs(dx) > 10) else None,
            )

    ax1.axvspan(15.0, 56.0, color=PAL["sota_tint"], alpha=0.62, zorder=0)
    ax1.axvline(15.0, color=PAL["sota"], lw=0.75, ls=":", alpha=0.75, zorder=1)
    ax1.text(35.8, 0.71, "Drift collapse\n(>15% tFPR)", ha="center", va="top",
             fontsize=7.6, color=PAL["sota"], fontweight="bold")
    arrow(ax1, (100.0 * arch["TimesNet"]["test_fpr"], arch["TimesNet"]["pauc_er_05"]),
          (100.0 * arch["Centered_TimesNet"]["test_fpr"], arch["Centered_TimesNet"]["pauc_er_05"]),
          PAL["sota"], lw=0.85, ls=":", rad=0.20, z=3, hl=3.0, hw=1.8)
    labels_a = {
        "Gem1_QuotientScoreAttractor": (f"Quotient-DSM ({arch['Gem1_QuotientScoreAttractor']['pauc_er_05']:.3f})", (16, 11), "left"),
        "Control_QuotientGaussian": (f"Quotient-ZCA ({arch['Control_QuotientGaussian']['pauc_er_05']:.3f})", (-18, 14), "center"),
        "Control_QuotientGaussian_FrozenEnc": ("ZCA-Rand", (-14, 1), "right"),
        "Gem1_FrozenEnc": ("FrozenDSM", (8, 3), "left"),
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", (10, 1), "left"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (-9, -1), "right"),
        "Centered_AE": ("Centered-AE", (8, -2), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (8, -9), "left"),
        "NCAD": ("NCAD", (-2, -16), "center"),
        "DCdetector": ("DCdetector", (-3, -15), "center"),
        "PCA-LinPred-LN": ("PCA-LinPred", (-7, -11), "right"),
        "Centered_TimesNet": ("Cent.-TimesNet", (-8, 21), "center"),
        "AnomalyTransformer": ("AT", (-12, -10), "right"),
        "Centered_CATCH": ("Cent.-CATCH", (-6, -16), "right"),
        "CATCH": ("CATCH", (-10, 17), "center"),
        "TranAD": ("TranAD", (7, -13), "left"),
        "TimesNet": ("TimesNet", (14, 17), "center"),
    }
    _plot_panel(ax1, arch, labels_a,
                {"Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc"},
                {"Centered_MultiLagDiff_ZeroPred", "Gem1_FrozenEnc", "Centered_BrenierFlow", "Control_QuotientGaussian"})
    ax1.set_xlim(1.85, 58.0); ax1.set_ylim(0.18, 0.94)
    ax1.set_xticks([2, 3, 5, 10, 20, 40]); ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel("Mean Test FPR, tFPR (%, log scale; lower better)")
    ax1.set_ylabel("pA@5 (higher better)")
    ax1.set_title("(a) Archive-118 (n = 118, 19 models)", pad=5)

    ax2.axvline(0.5, color="#333333", lw=0.8, ls=":", alpha=0.8, zorder=1)
    ax2.text(0.54, 0.485, "0.5%\ntarget", ha="left", va="bottom",
             fontsize=7.5, color="#333333", fontweight="bold")
    labels_b = {
        "Control_QuotientGaussian": (f"Quotient-ZCA (Ref., {hold['Control_QuotientGaussian']['pauc_er_05']:.3f})", (11, 11), "left"),
        "Control_QuotientGaussian_FrozenEnc": ("ZCA-Rand", (11, 5), "left"),
        "Gem1_FrozenEnc": ("FrozenDSM", (11, -1), "left"),
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM", (-14, 12), "right"),
        "Centered_AE": ("Centered-AE", (14, -15), "left"),
        "Centered_HelmholtzFluid": ("Cent.-\nHelmholtz", (-9, 5), "right"),
        "Centered_MultiLagDiff_ZeroPred": ("Cent.-\nMultiLag", (-9, -11), "right"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (13, -7), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (10, -13), "left"),
        "NCAD": ("NCAD", (-7, -12), "right"),
        "PCA-LinPred-LN": ("PCA-LinPred", (-9, 4), "right"),
        "Centered_CATCH": ("Cent.-CATCH", (-10, 13), "right"),
        "CATCH": ("CATCH", (-10, -13), "right"),
    }
    _plot_panel(ax2, hold, labels_b,
                {"Control_QuotientGaussian", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian_FrozenEnc"},
                {"Control_QuotientGaussian", "Centered_AE", "Centered_BrenierFlow", "Centered_HelmholtzFluid"})
    ax2.set_xlim(0.34, 16.0); ax2.set_ylim(0.46, 0.94)
    ax2.set_xticks([0.5, 1, 2, 5, 10]); ax2.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax2.set_xlabel("Mean Test FPR, tFPR (%, log scale; lower better)")
    ax2.set_ylabel("pA@5 (higher better)")
    ax2.set_title("(b) Holdout-131 (n = 131, 14 models)", pad=6)

    fam_handles = [
        Line2D([0], [0], marker="*", color="w", mfc=PAL["zca_fill"], mec=PAL["zca"], ms=10.5, label="Quotient-ZCA (Ref.)"),
        Line2D([0], [0], marker="D", color="w", mfc=PAL["dsm_fill"], mec=PAL["dsm"], ms=5.8, label="Quotient-DSM"),
        Line2D([0], [0], marker="o", color="w", mfc=PAL["zcarand_fill"], mec=PAL["zcarand"], ms=5.8, label="Quotient-ZCA-Rand"),
        Line2D([0], [0], marker="v", color="w", mfc=PAL["fdsm_fill"], mec=PAL["fdsm"], ms=5.8, label="Quotient-FrozenDSM"),
        Line2D([0], [0], marker="^", color="w", mfc=PAL["multilag_fill"], mec=PAL["multilag_dark"], ms=5.8, label="MultiLag (training-free)"),
        Line2D([0], [0], marker="h", color="w", mfc="#bdbdbd", mec="#555555", ms=5.8, label="Centered 64-step / Rand"),
        Line2D([0], [0], marker="s", color="w", mfc=PAL["sota_fill"], mec=PAL["sota"], ms=5.6, label="SOTA (hollow=Centered)"),
        Line2D([0], [0], color="#555555", lw=1.05, ls="--", label="Pareto frontier"),
    ]
    fig.legend(handles=fam_handles, loc="upper center", bbox_to_anchor=(0.50, 0.996),
               ncol=4, frameon=False, fontsize=7.6, columnspacing=0.85, handletextpad=0.30)
    return save_vector_pair(fig, "fig2_regime_pareto")


# ============================================================================
# FIGURE 3: Representation/Geometry Attribution + Precision-Operator Trade-off
# ============================================================================
def build_fig3_ablation_attribution(ab: Dict[str, Any], ctrl: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
    fig = plt.figure(figsize=(IEEE_FULL_W, 2.96))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.20, 1.00], height_ratios=[1.0, 1.08],
        left=0.184, right=0.928, bottom=0.128, top=0.810, wspace=0.28, hspace=0.22,
    )
    ax1 = fig.add_subplot(gs[:, 0])
    ax2a = fig.add_subplot(gs[0, 1])
    ax2b = fig.add_subplot(gs[1, 1], sharex=ax2a)

    s1_a = by_model(ab["suite1_geometry_precision"]["archive118"]["rules"]["cal0.005"]["overall"])
    s1_h = by_model(ab["suite1_geometry_precision"]["holdout131"]["rules"]["cal0.005"]["overall"])
    s2_a = by_model(ab["suite2_classical_controls"]["archive118"]["rules"]["cal0.005"]["overall"])
    s2_h = by_model(ab["suite2_classical_controls"]["holdout131"]["rules"]["cal0.005"]["overall"])
    ea_a = by_model(ctrl["exp_a_scale_controlled_sphere"]["archive118"]["rules"]["cal0.005"]["overall"])
    ea_h = by_model(ctrl["exp_a_scale_controlled_sphere"]["holdout131"]["rules"]["cal0.005"]["overall"])
    m_a, m_h = {**s2_a, **s1_a, **ea_a}, {**s2_h, **s1_h, **ea_h}

    # --- Panel (a): Representation & Geometry Attribution ---
    style_axes(ax1, grid_axis="x", minor=False)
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
    y_pos = np.array([0.0, 1.18, 2.36, 4.18, 5.36, 6.60, 7.78, 9.55, 10.73])
    ax1.axhspan(y_pos[-1] - 0.54, y_pos[-1] + 0.54, color=PAL["zca_tint"], alpha=0.86, zorder=0)
    ax1.axhspan(y_pos[5] - 0.54, y_pos[6] + 1.18, color=PAL["amber_tint"], alpha=0.92, zorder=0)
    ax1.axhline(y_pos[5] - 0.54, color=PAL["multilag"], lw=0.45, alpha=0.45, zorder=1)
    ax1.axhline(y_pos[6] + 1.18, color=PAL["multilag"], lw=0.45, alpha=0.45, zorder=1)
    ax1.axhline(3.26, color="#666666", lw=0.85, ls="--", zorder=2)

    flag_a = m_a["QuotSphere_Fixed1e3"]["pauc_er_05"]
    ax1.plot([flag_a, flag_a], [3.62, y_pos[-1] + 0.54], color=PAL["zca"], lw=0.80, ls=":", alpha=0.58, zorder=2)

    bar_h = 0.42
    scale_keys = {"NoSphere_TraceNorm", "NoSphere_ScaleNorm"}
    halo_w = dict(boxstyle="square,pad=0.02", fc="white", ec="none", alpha=0.86)
    halo_amb = dict(boxstyle="square,pad=0.02", fc=PAL["amber_tint"], ec="none", alpha=0.92)
    for i, ((_, key), yp) in enumerate(zip(arms_a, y_pos)):
        a_pa, a_fpr = m_a[key]["pauc_er_05"], 100.0 * m_a[key]["test_fpr"]
        h_pa, h_fpr = m_h[key]["pauc_er_05"], 100.0 * m_h[key]["test_fpr"]
        is_flag = key == "QuotSphere_Fixed1e3"
        is_sc = key in scale_keys
        ax1.barh(yp + 0.25, a_pa, height=bar_h, color=PAL["zca_fill"], edgecolor=PAL["zca"],
                 lw=1.1 if is_flag else 0.75, zorder=3,
                 label="Archive-118 pA@5 (tFPR)" if i == 0 else "_nolegend_")
        ax1.barh(yp - 0.25, h_pa, height=bar_h, color=PAL["dsm_fill"], edgecolor=PAL["dsm"],
                 lw=1.1 if is_flag else 0.75, zorder=3,
                 label="Holdout-131 pA@5 (tFPR)" if i == 0 else "_nolegend_")
        fw = "bold" if is_flag else "normal"
        lbl_bb = halo_amb if is_sc else (halo_w if i >= 3 and not is_flag else None)
        ax1.text(a_pa + 0.015, yp + 0.27, f"{a_pa:.3f} ({a_fpr:.1f}%)", ha="left", va="center",
                 fontsize=6.2, fontweight=fw, bbox=lbl_bb,
                 color=PAL["zca"] if is_flag else (PAL["multilag_dark"] if is_sc else "#262626"), zorder=5)
        ax1.text(h_pa + 0.015, yp - 0.27, f"{h_pa:.3f} ({h_fpr:.1f}%)", ha="left", va="center",
                 fontsize=6.2, fontweight=fw, bbox=lbl_bb if h_pa < flag_a else None,
                 color=PAL["dsm"] if is_flag else (PAL["multilag_dark"] if is_sc else "#262626"), zorder=5)

    ax1.text(0.03, y_pos[6] + 0.86, "Scale-matched: tFPR drops; Sphere keeps lead",
             ha="left", va="center", fontsize=7.0, color=PAL["multilag_dark"], style="italic",
             bbox=halo_amb, zorder=5)
    ax1.text(0.03, 3.36, "Geometry & Encoder", ha="left", va="bottom",
             fontsize=6.9, color="#444444", style="italic")
    ax1.text(0.03, 3.16, "Classical Controls", ha="left", va="top",
             fontsize=6.9, color="#444444", style="italic")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([a[0] for a in arms_a], fontsize=7.4)
    yt = ax1.get_yticklabels()
    yt[-1].set_fontweight("bold"); yt[-1].set_color(PAL["zca"])
    yt[5].set_color(PAL["multilag_dark"]); yt[6].set_color(PAL["multilag_dark"])
    ax1.set_xlim(0.0, 1.30); ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.set_ylim(-0.62, y_pos[-1] + 0.62)
    ax1.set_xlabel("pA@5 | tFPR% (cal0.005)")
    ax1.set_title("(a) Representation & Geometry Attribution", pad=6)

    # --- Panel (b): Precision-Operator Robustness vs Null-Space Trade-off ---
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
    halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.90)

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
               lw=0.8, alpha=0.88, zorder=2, label="Holdout-131 tFPR (%)")
    ax2a.plot(x_op - 0.14, h_pas, color=PAL["zca"], lw=1.25, ls="-", zorder=4)
    ax2a.scatter(x_op - 0.14, h_pas, s=34, marker="D", fc=PAL["zca_fill"], ec=PAL["zca"],
                 lw=1.0, zorder=5, label="Holdout-131 pA@5")
    ax2a.scatter([x_op[0] - 0.14], [h_pas[0]], s=104, marker="*", fc=PAL["zca_fill"], ec=PAL["zca"],
                 lw=1.0, zorder=6)

    for xi, pa, fpr in zip(x_op, h_pas, h_fprs):
        idx_i = int(xi)
        if idx_i == 4:  # Ledoit-Wolf: place below-left of diamond clear of 3.4% bar
            ax2a.text(xi - 0.30, pa - 0.015, f"{pa:.3f}", ha="center", va="top",
                      fontsize=6.8, color=PAL["zca"], bbox=halo, zorder=7)
        elif idx_i == 5:  # Euclid.: place above-left clear of 0.9% bar
            ax2a.text(xi - 0.26, pa + 0.016, f"{pa:.3f}", ha="center", va="bottom",
                      fontsize=6.8, color=PAL["zca"], bbox=halo, zorder=7)
        else:
            ax2a.text(xi - 0.14, pa + 0.013, f"{pa:.3f}", ha="center", va="bottom",
                      fontsize=6.8, fontweight="bold" if idx_i == 0 else "normal",
                      color=PAL["zca"], zorder=7)
        x_fpr = xi + 0.25 if idx_i == 5 else xi + 0.17
        ax2a_r.text(x_fpr, fpr + 0.18, f"{fpr:.1f}%", ha="center", va="bottom",
                    fontsize=6.7, color=PAL["multilag_dark"], zorder=7)

    ax2a.set_ylim(0.735, 0.902); ax2a.set_yticks([0.75, 0.80, 0.85])
    ax2a.set_ylabel("Holdout pA@5", color=PAL["zca"], fontsize=7.6)
    ax2a.tick_params(axis="y", colors=PAL["zca"], labelsize=7.5)
    ax2a_r.set_ylim(0.0, 5.4); ax2a_r.set_yticks([0, 2, 4])
    ax2a_r.set_ylabel("tFPR (%)", color=PAL["multilag_dark"], fontsize=7.6, labelpad=3)
    ax2a_r.tick_params(axis="y", colors=PAL["multilag_dark"], labelsize=7.5)
    plt.setp(ax2a.get_xticklabels(), visible=False)
    ax2a.set_title("(b) Precision Operators: Holdout vs. Probe S3", pad=6)

    style_axes(ax2b, grid_axis="y", minor=False)
    ax2b.axvspan(-0.44, 0.44, color=PAL["zca_tint"], alpha=0.75, zorder=0)
    s3_anom = [s3_map[("S3c_NullEig_v31_0p08", k3)]["pauc_er_05"] for _, _, k3 in ops]
    s3_drift = [s3_map[("S3e_NullDrift_v31_0p08_plus_v10", k3)]["test_fpr"] for _, _, k3 in ops]

    w_b = 0.34
    ax2b.bar(x_op - w_b / 2, s3_anom, width=w_b, color=PAL["zcarand_fill"], edgecolor=PAL["zcarand"],
             lw=0.85, zorder=3, label="S3 Quiet-Axis Fault (pA@5)")
    ax2b.bar(x_op + w_b / 2, s3_drift, width=w_b, color=PAL["sota_fill"], edgecolor=PAL["sota"],
             lw=0.85, hatch="///", zorder=3, label="S3 Benign Drift (tFPR %)")

    for xi, an, dr in zip(x_op, s3_anom, s3_drift):
        idx_i = int(xi)
        if idx_i == 4:  # Ledoit-Wolf
            ax2b.text(xi - 0.04, an + 0.035, f"{an:.2f}", ha="right", va="bottom",
                      fontsize=6.7, color=PAL["zcarand"], fontweight="bold", zorder=6)
            ax2b.text(xi + 0.04, dr + 0.035, "100%", ha="left", va="bottom",
                      fontsize=6.7, color=PAL["sota"], fontweight="bold", zorder=6)
        else:
            ax2b.text(xi - w_b / 2 - 0.02, an + 0.04, f"{an:.2f}", ha="center", va="bottom",
                      fontsize=6.3, color=PAL["zcarand"],
                      fontweight="bold" if an > 0.8 else "normal", zorder=6)
            dr_txt = "100%" if dr >= 0.995 else f"{100 * dr:.1f}%"
            x_dr = xi + w_b / 2 + 0.03
            ax2b.text(x_dr, dr + 0.045, dr_txt, ha="center", va="bottom", fontsize=5.8,
                      color=PAL["sota"], fontweight="bold" if dr > 0.1 else "normal",
                      bbox=halo, zorder=7)

    ax2b.set_xticks(x_op); ax2b.set_xticklabels([o[0] for o in ops], fontsize=6.6)
    ax2b.get_xticklabels()[0].set_fontweight("bold"); ax2b.get_xticklabels()[0].set_color(PAL["zca"])
    ax2b.set_xlim(-0.56, len(ops) - 0.42); ax2b.set_ylim(0.0, 1.24); ax2b.set_yticks([0.0, 0.5, 1.0])
    ax2b.set_ylabel("Probe S3 (pA@5 | tFPR)", fontsize=7.6)

    h1, l1 = ax1.get_legend_handles_labels()
    h2a, l2a = ax2a.get_legend_handles_labels()
    h2r, l2r = ax2a_r.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    fig.legend(h1 + h2a + h2r + h2b, l1 + l2a + l2r + l2b, loc="upper center",
               bbox_to_anchor=(0.50, 0.996), ncol=3, frameon=False,
               fontsize=7.5, columnspacing=0.95, handletextpad=0.32)
    return save_vector_pair(fig, "fig3_ablation_attribution")


# ============================================================================
# FIGURE 4: Mechanistic Synthetic Probes (S1 Amplitude + A3/B1/B2 Dynamics)
# ============================================================================
def build_fig4_probes_latency(ab: Dict[str, Any], pl: Dict[str, Any]) -> Dict[str, Any]:
    fig = plt.figure(figsize=(IEEE_FULL_W, 3.64))
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.12, 1.02],
        left=0.075, right=0.985, bottom=0.135, top=0.812, wspace=0.40,
    )
    gs_l = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.05, 1.0], hspace=0.16)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.05, 1.0], hspace=0.54)
    ax1a = fig.add_subplot(gs_l[0])
    ax1b = fig.add_subplot(gs_l[1], sharex=ax1a)
    ax2a = fig.add_subplot(gs_r[0])
    ax2b = fig.add_subplot(gs_r[1])

    s1 = ab["suite3_synthetic_probes"]["S1_amplitude_sweep"]
    amps = [float(a) for a in s1["amplitude_grid"]]
    s1_by: Dict[str, Dict[float, Dict[str, Any]]] = {}
    for r in s1["agg_mean"]:
        s1_by.setdefault(r["model"], {})[float(r["amplitude"])] = r
    x_idx = np.arange(len(amps), dtype=float)
    lats = [s1_by["Geom_QuotientSphere_Resolvent"][a]["latitude_deg_mean"] for a in amps]
    nom_idx = amps.index(1.0)

    s1_specs = [
        ("Geom_QuotientSphere_Resolvent", "Quotient-Sphere (Flagship)", PAL["zca"], PAL["zca_fill"], "*", "-", 7.5),
        ("Geom_UnitSphere_Resolvent", "Unit-Sphere", PAL["zcarand"], PAL["zcarand_fill"], "o", "--", 4.6),
        ("Geom_NoSphere_Resolvent", "No-Sphere", PAL["multilag_dark"], PAL["multilag_fill"], "^", ":", 5.0),
    ]
    style_axes(ax1a, grid_axis="both", minor=False)
    style_axes(ax1b, grid_axis="both", minor=False)
    for ax in (ax1a, ax1b):
        ax.axvspan(nom_idx - 0.34, nom_idx + 0.34, color=PAL["neutral_tint"], alpha=0.85, zorder=0)
        ax.axvline(nom_idx, color="#666666", lw=0.75, ls=":", zorder=1)

    for m_key, m_lbl, ec, fc, mk, ls, ms in s1_specs:
        rates = [100.0 * s1_by[m_key][a]["alarm_rate_cal005"] for a in amps]
        ratios = [s1_by[m_key][a]["norm_score_mean"] for a in amps]
        z = 5 if m_key == "Geom_QuotientSphere_Resolvent" else 4
        ax1a.plot(x_idx, rates, color=ec, lw=1.4, ls=ls, marker=mk, mfc=fc, mec=ec, ms=ms, zorder=z, label=m_lbl)
        ax1b.plot(x_idx, ratios, color=ec, lw=1.4, ls=ls, marker=mk, mfc=fc, mec=ec, ms=ms, zorder=z)

    q_r2 = 100.0 * s1_by["Geom_QuotientSphere_Resolvent"][2.0]["alarm_rate_cal005"]
    u_r2 = 100.0 * s1_by["Geom_UnitSphere_Resolvent"][2.0]["alarm_rate_cal005"]
    u_r5 = 100.0 * s1_by["Geom_UnitSphere_Resolvent"][5.0]["alarm_rate_cal005"]
    n_r1 = 100.0 * s1_by["Geom_NoSphere_Resolvent"][1.0]["alarm_rate_cal005"]
    q_r1 = 100.0 * s1_by["Geom_QuotientSphere_Resolvent"][1.0]["alarm_rate_cal005"]
    halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90)
    ax1a.annotate(f"Unit: {u_r2:.1f}%", xy=(4.0, u_r2), xytext=(4.1, u_r2 - 22),
                  ha="center", va="top", fontsize=7.5, color=PAL["zcarand"], fontweight="bold",
                  arrowprops=dict(arrowstyle="-", lw=0.5, color=PAL["zcarand"], shrinkB=3))
    ax1a.annotate(f"{u_r5:.1f}%", xy=(5.0, u_r5), xytext=(5.2, u_r5 - 24),
                  ha="center", va="top", fontsize=7.5, color=PAL["zcarand"],
                  arrowprops=dict(arrowstyle="-", lw=0.5, color=PAL["zcarand"], shrinkB=3))
    ax1a.annotate(f"Nom: {q_r1:.1f}% vs {n_r1:.1f}%", xy=(3.0, 2.5), xytext=(2.85, 73.0),
                  ha="center", va="center", fontsize=7.5, color="#333333", bbox=halo, zorder=6,
                  arrowprops=dict(arrowstyle="-|>", lw=0.55, color="#555555", shrinkB=3))
    ax1a.text(4.3, q_r2 + 5.0, f"{q_r2:.0f}–100%", ha="center", va="bottom",
              fontsize=7.5, color=PAL["zca"], fontweight="bold", zorder=6)

    ax1a.set_ylim(-6, 118); ax1a.set_yticks([0, 50, 100])
    ax1a.set_ylabel("Alarm Rate (%)", fontsize=7.9)
    plt.setp(ax1a.get_xticklabels(), visible=False)
    ax1a.set_title("(a) Probe S1: Pre-Sphere Amplitude Sweep", pad=6)

    q_s10 = s1_by["Geom_QuotientSphere_Resolvent"][10.0]["norm_score_mean"]
    n_s10 = s1_by["Geom_NoSphere_Resolvent"][10.0]["norm_score_mean"]
    ax1b.axhline(1.0, color="#333333", lw=0.85, ls="--", zorder=2)
    ax1b.text(0.1, 0.56, r"$\tau_{\mathrm{cal}}$", ha="left", va="center", fontsize=7.6, color="#333333")
    ax1b.annotate(f"Unbounded {n_s10:.1f}×", xy=(6.0, n_s10), xytext=(3.85, 16.5),
                  ha="center", va="center", fontsize=7.5, color=PAL["multilag_dark"], fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", lw=0.65, color=PAL["multilag_dark"], shrinkB=3))
    ax1b.annotate(f"Bounded ≤{q_s10:.2f}×", xy=(6.0, q_s10), xytext=(5.15, 4.9),
                  ha="center", va="center", fontsize=7.5, color=PAL["zca"], fontweight="bold",
                  bbox=halo, zorder=7,
                  arrowprops=dict(arrowstyle="-|>", lw=0.65, color=PAL["zca"], shrinkB=3))

    ax1b.set_yscale("log"); ax1b.set_ylim(0.45, 42.0); ax1b.set_yticks([1, 3, 10, 30])
    ax1b.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%g×"))
    ax1b.set_ylabel(r"Score / $\tau_{\mathrm{cal}}$ (log)", fontsize=7.9)
    ax1b.set_xticks(x_idx)
    ax1b.set_xticklabels([f"{a:g}{'*' if a == 1.0 else ''}\n{lat:.0f}°" for a, lat in zip(amps, lats)], fontsize=7.5)
    ax1b.set_xlabel(r"Amplitude $a$ (*=nominal) & Latitude $\phi(\|\mathbf{u}_t^s\|_2)$", fontsize=7.8)

    # --- Panel (b-i): Probe A3 Sustained Dynamic Fault ---
    style_axes(ax2a, grid_axis="x", minor=False)
    pa3 = {r["model"]: r for r in pl["synthetic_probes"]["probe_a"]["cal0.005"] if r["scenario"] == "A3_freq_shift_800"}
    s4_a3 = [r for r in ab["suite3_synthetic_probes"]["S4_ncad_synth"]["probe_a"]["cal0.005"]
             if r["scenario"] == "A3_freq_shift_800"][0]
    a3_rows = [
        ("NCAD", 100.0 * s4_a3["plateau_recall_320_800_cal005"], PAL["sota_fill"], PAL["sota"], "///"),
        ("Quotient-ZCA", 100.0 * pa3["Control_QuotientGaussian"]["plateau_recall_320_800_cal005"], PAL["zca_fill"], PAL["zca"], None),
        ("Quotient-DSM", 100.0 * pa3["Gem1_QuotientScoreAttractor"]["plateau_recall_320_800_cal005"], PAL["dsm_fill"], PAL["dsm"], None),
        ("FrozenDSM", 100.0 * pa3["Gem1_FrozenEnc"]["plateau_recall_320_800_cal005"], PAL["fdsm_fill"], PAL["fdsm"], None),
        ("ZCA-Rand", 100.0 * pa3["Control_QuotientGaussian_FrozenEnc"]["plateau_recall_320_800_cal005"], PAL["zcarand_fill"], PAL["zcarand"], None),
    ]
    ya = np.arange(len(a3_rows), dtype=float)
    for i, (lbl, val, fc, ec, h_pat) in enumerate(a3_rows):
        ax2a.barh(i, max(val, 0.45), height=0.62, color=fc, edgecolor=ec, lw=0.85, hatch=h_pat, zorder=3)
        txt = f"{val:.2f}% (self-contam.)" if lbl == "NCAD" else f"{val:.1f}%"
        ax2a.text(max(val, 0.45) + 1.4, i, txt, ha="left", va="center", fontsize=7.5,
                  fontweight="bold" if lbl in ("NCAD", "Quotient-ZCA", "ZCA-Rand") else "normal",
                  color=ec if lbl in ("NCAD", "Quotient-ZCA") else "#262626", zorder=5)
    ax2a.set_yticks(ya); ax2a.set_yticklabels([r[0] for r in a3_rows], fontsize=7.5)
    ax2a.set_xlim(0.0, 74.0); ax2a.set_xticks([0, 20, 40, 60])
    ax2a.set_xlabel("Probe A3 Post-320 Plateau Recall (%)", fontsize=7.8)
    ax2a.set_title("(b) Sustained Fault (A3) & Step Invariance (B1/B2)", pad=6)

    # --- Panel (b-ii): Probe B1 (+15σ) & B2 (+10σ) Post-Flush Error |Δs|/τ ---
    style_axes(ax2b, grid_axis="x", minor=False)
    b1_map = by_model(pl["synthetic_probes"]["probe_b1_offset15"]["agg_mean"])
    b2_map = {(r["model"], float(r["step_sigma"])): r for r in pl["synthetic_probes"]["probe_b2_step"]["agg_mean"]}
    s4_b1 = ab["suite3_synthetic_probes"]["S4_ncad_synth"]["probe_b1_offset15"]["agg_mean"][0]
    s4_b2 = [r for r in ab["suite3_synthetic_probes"]["S4_ncad_synth"]["probe_b2_step"]["agg_mean"]
             if float(r["step_sigma"]) == 10.0][0]

    def _b_tuple(lbl: str, key: str, fc: str, ec: str) -> Tuple[Any, ...]:
        tau = b2_map[(key, 10.0)]["tau_cal005"]
        return (lbl, b1_map[key]["shift15_abs_err_noTF32"] / tau,
                b2_map[(key, 10.0)]["post_win_max_abs_diff_vs_ref"] / tau,
                b2_map[(key, 10.0)]["recovery_steps"], fc, ec, None)

    b_rows = [
        ("NCAD", s4_b1["shift15_abs_err_noTF32"] / s4_b1["tau_cal005"],
         s4_b2["post_320_max_abs_diff_vs_ref"] / s4_b2["tau_cal005"], None, PAL["sota_fill"], PAL["sota"], "///"),
        _b_tuple("Quotient-DSM", "Gem1_QuotientScoreAttractor", PAL["dsm_fill"], PAL["dsm"]),
        _b_tuple("ZCA-Rand", "Control_QuotientGaussian_FrozenEnc", PAL["zcarand_fill"], PAL["zcarand"]),
        _b_tuple("Quotient-ZCA", "Control_QuotientGaussian", PAL["zca_fill"], PAL["zca"]),
    ]
    yb = np.arange(len(b_rows), dtype=float)
    ax2b.set_xscale("log")
    for i, (lbl, err15, err10, rec, fc, ec, h_pat) in enumerate(b_rows):
        ax2b.barh(i + 0.16, err15, height=0.28, color=fc, edgecolor=ec, lw=0.8, hatch=h_pat, zorder=3)
        ax2b.barh(i - 0.16, err10, height=0.28, color="white", edgecolor=ec, lw=0.95,
                  hatch=".." if lbl != "NCAD" else "///", zorder=3)
        if rec is None:
            ax2b.text(err10 * 1.45, i, f"{100*err15:.0f}% / {100*err10:.0f}% " + r"$\tau$",
                      ha="left", va="center", fontsize=7.5, fontweight="bold", color=PAL["sota"], zorder=6)
        else:
            ax2b.text(max(err15, err10) * 2.2, i, r"flush $t_0\!+\!63$" + f" ({rec:.0f} st)",
                      ha="left", va="center", fontsize=7.5,
                      fontweight="bold" if lbl == "Quotient-ZCA" else "normal",
                      color=ec if lbl == "Quotient-ZCA" else "#333333", zorder=6)

    ax2b.set_yticks(yb); ax2b.set_yticklabels([r[0] for r in b_rows], fontsize=7.5)
    ax2b.set_xlim(1e-7, 160.0); ax2b.set_xticks([1e-6, 1e-4, 1e-2, 1e0])
    ax2b.set_xlabel(r"Counterfactual Error $|\Delta s|/\tau_{\mathrm{cal}}$ (log, ↓)", fontsize=7.8)

    h1a, l1a = ax1a.get_legend_handles_labels()
    extra_b = [
        mpatches.Patch(fc=PAL["zca_fill"], ec=PAL["zca"], lw=0.8, label=r"B1 $+15\sigma$ offset"),
        mpatches.Patch(fc="white", ec=PAL["zca"], lw=0.9, hatch="..", label=r"B2 $+10\sigma$ post-flush"),
    ]
    fig.legend(h1a + extra_b, l1a + [e.get_label() for e in extra_b], loc="upper center",
               bbox_to_anchor=(0.50, 0.996), ncol=5, frameon=False,
               fontsize=7.5, columnspacing=0.72, handletextpad=0.28)
    return save_vector_pair(fig, "fig4_probes_latency")


# ============================================================================
# FIGURE 5: Two-Regime Calibration Split + Event-Duration Stratified pA@5
# ============================================================================
def build_fig5_datasets_calibration(st: Dict[str, Any], r3_core: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(IEEE_FULL_W, 2.58), gridspec_kw={"width_ratios": [1.06, 1.10]}
    )
    fig.subplots_adjust(left=0.136, right=0.988, bottom=0.154, top=0.730, wspace=0.24)

    style_axes(ax1, grid_axis="x", minor=False)
    ax1.set_xscale("log")
    a_cal = by_model(st["audit_1_hfpr_ptf1_shift"]["archive118"]["cal0.005"]["models"])
    h_cal = by_model(st["audit_1_hfpr_ptf1_shift"]["holdout131"]["cal0.005"]["models"])
    a_r3 = by_model(r3_core["suites"]["archive118"]["cal0.005"]["stream_mean"], key="arm")
    h_r3 = by_model(r3_core["suites"]["holdout131"]["cal0.005"]["stream_mean"], key="arm")
    clean_key_map = {
        "Control_QuotientGaussian": "Quotient_ZCA",
        "Control_QuotientGaussian_FrozenEnc": "Quotient_ZCA_Rand",
        "Centered_MultiLagDiff_ZeroPred": "Centered_MultiLag",
    }
    ncal_a = int(st["audit_3_reproducibility"]["split_5block_verified"]["archive118"]["ranges"]["n_cal"][1])
    ncal_h = int(st["audit_3_reproducibility"]["split_5block_verified"]["holdout131"]["ranges"]["n_cal"][1])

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
    halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90)

    ax1.axvline(0.5, color="#222222", lw=0.95, ls="--", zorder=2)
    ax1.text(0.56, 17.8, "0.5% target", ha="left", va="top",
             fontsize=7.0, color="#222222", fontweight="bold")
    ax1.axhline(7.55, color="#555555", lw=0.85, ls="--", zorder=2)
    ax1.text(0.56, 7.85, f"Archive-118 (med $n_{{\\mathrm{{cal}}}}={ncal_a}$)", ha="left", va="bottom",
             fontsize=6.8, color="#333333", fontweight="bold", bbox=halo, zorder=6)
    ax1.text(0.56, 7.20, f"Holdout-131 (med $n_{{\\mathrm{{cal}}}}={ncal_h:,}$)", ha="left", va="top",
             fontsize=6.8, color=PAL["zca"], fontweight="bold", bbox=halo, zorder=6)

    for (lbl, src, r3_src, key, ec, fc), yv in zip(rows_cal, y_cal):
        hf, tf = float(src[key]["hFPR_pct"]), float(src[key]["tFPR_pct"])
        ax1.plot([hf, tf], [yv, yv], color=fc, lw=2.6, solid_capstyle="round", zorder=3)
        ax1.scatter([hf], [yv], s=26, marker="o", fc="white", ec=ec, lw=1.25, zorder=5)
        ax1.scatter([tf], [yv], s=28, marker="D", fc=fc, ec=ec, lw=1.0, zorder=6)
        r3_k = clean_key_map.get(key)
        if r3_k and r3_k in r3_src:
            cf = 100.0 * float(r3_src[r3_k]["clean_context_fpr"])
            ax1.scatter([cf], [yv], s=22, marker="^", fc="#2ca25f", ec="#115e37", lw=0.85, zorder=7)
        hi = max(hf, tf)
        txt = f"{hf:.1f}→{tf:.1f}%" if hi >= 3.0 else f"{hf:.2f}→{tf:.2f}%"
        ax1.text(hi * 1.18, yv, txt, ha="left", va="center", fontsize=6.1,
                 fontweight="bold" if key == "Control_QuotientGaussian" else "normal",
                 color=ec if key == "Control_QuotientGaussian" else "#333333", zorder=6)

    ax1.set_yticks(y_cal); ax1.set_yticklabels([r[0].strip() for r in rows_cal], fontsize=6.1)
    ax1.set_xlim(0.42, 120.0); ax1.set_ylim(-1.45, 18.0)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 25]); ax1.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax1.set_xlabel("Mean FPR: hFPR (open), clean (tri.), tFPR (filled) (%, log)")
    ax1.set_title("(a) Two-Regime Calibration Split (cal0.005)", pad=6)

    # --- Panel (b): Event-Duration Stratified pA@5 vs Bernoulli E[pA@5] ---
    style_axes(ax2, grid_axis="y", minor=False)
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
        ax2.bar(x_c + off, vals, width=bw * 0.90, color=fc, edgecolor=ec, lw=0.8, hatch=h_pat, zorder=3, label=m_name)

    for c_i, (ck, _) in enumerate(cohorts):
        null_v = float(ed[ck]["cohort_EpA5_null_exact"])
        half_span = (len(dur_models) * bw) / 2.0 + 0.04
        ax2.plot([c_i - half_span, c_i + half_span], [null_v, null_v], color="#111111", lw=1.45, ls="--", zorder=6,
                 label=r"Bernoulli $\mathbb{E}[\mathrm{pA@5}]$" if c_i == 0 else "_nolegend_")
        if c_i == 0:
            ax2.text(c_i + 0.30, null_v + 0.048, r"$\mathbb{E}[\mathrm{pA@5}]$" + f"\n{null_v:.3f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="square,pad=0.02", fc="white", ec="none", alpha=0.90), zorder=7)
        else:
            y_off = 0.042 if c_i == 1 else 0.058
            ax2.text(c_i, null_v + y_off, r"$\mathbb{E}[\mathrm{pA@5}]$" + f"={null_v:.3f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111", bbox=halo, zorder=7)

    q_short = by_model(ed["short_le32"]["models"])["Quotient-ZCA"]["pA5"]
    n_short = float(ed["short_le32"]["cohort_EpA5_null_exact"])
    x_q0 = x_c[0] - (len(dur_models) - 1) / 2.0 * bw
    ax2.annotate(
        f"ZCA {q_short:.3f}\n(+{q_short - n_short:.2f} vs " + r"$\mathbb{E}$" + ")",
        xy=(x_q0, q_short), xytext=(x_c[0] + 0.14, 1.00),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["zca"],
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=PAL["zca"], shrinkB=3), zorder=8,
    )
    q_long_excer = float(by_model(ed["long_gt256"]["models"])["Quotient-ZCA"]["Exc_ER"])
    ax2.text(x_c[2], 0.908, f"ZCA Exc.ER +{q_long_excer:.2f}", ha="center", va="center",
             fontsize=7.0, fontweight="bold", color=PAL["zca"], bbox=halo, zorder=7)

    ax2.set_xticks(x_c); ax2.set_xticklabels([c[1] for c in cohorts], fontsize=7.5)
    ax2.set_xlim(-0.52, 2.55); ax2.set_ylim(0.0, 1.17); ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.set_ylabel("Archive-118 Stratified pA@5", fontsize=7.9)
    ax2.set_title(r"(b) Stratified pA@5 vs. Bernoulli $\mathbb{E}[\mathrm{pA@5}]$", pad=6)

    h2, l2 = ax2.get_legend_handles_labels()
    cal_extra = [
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="#333333", mew=1.3, ms=5.5, label=r"hFPR ($X_{\mathrm{hold}}$)"),
        Line2D([0], [0], marker="^", color="w", mfc="#2ca25f", mec="#115e37", mew=0.9, ms=5.4, label=r"$\mathrm{FPR}_{\mathrm{clean}}$ (audited)"),
        Line2D([0], [0], marker="D", color="w", mfc="#777777", mec="#333333", ms=5.2, label=r"tFPR ($X_{\mathrm{test}}$)"),
    ]
    fig.legend(h2 + cal_extra, l2 + [e.get_label() for e in cal_extra], loc="upper center",
               bbox_to_anchor=(0.50, 0.998), ncol=6, frameon=False,
               fontsize=6.9, columnspacing=0.52, handletextpad=0.25)
    return save_vector_pair(fig, "fig5_datasets_calibration")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate pure-vector IEEE TNNLS Quotient Normal-Memory figures.")
    parser.add_argument(
        "--figs", nargs="*", choices=["1", "2", "3", "4", "5"], default=None,
        help="Optional subset of figure numbers to regenerate (default: clean and build active manuscript figs 1,2,3,5).",
    )
    args = parser.parse_args(argv)
    targets = set(args.figs) if args.figs else {"1", "2", "3", "5"}

    setup_ieee_style()
    if args.figs is None:
        removed = clean_stale_figures()
        if removed:
            print(f"Removed {len(removed)} stale figure files: {removed}", file=sys.stderr)
    gt = load_json("quotient_memory_ground_truth.json")
    pl = load_json("quotient_memory_probes_latency.json")
    ab = load_json("quotient_reviewer_ablations.json")
    st = load_json("quotient_reviewer_stats_audit.json")
    ctrl = load_json("quotient_rev3_controls.json")
    r2 = load_json("quotient_r2_audit_summary.json")
    r3_core = load_json("quotient_r3_core_summary.json")

    builders = [
        ("1", lambda: build_fig1_architecture(ctrl)),
        ("2", lambda: build_fig2_regime_pareto(gt)),
        ("3", lambda: build_fig3_ablation_attribution(ab, ctrl, r2)),
        ("4", lambda: build_fig4_probes_latency(ab, pl)),
        ("5", lambda: build_fig5_datasets_calibration(st, r3_core)),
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
