#!/usr/bin/env python3
"""Generate true-vector IEEE TNNLS Figure 4: Calibration Reliability and Controlled Drift/Absorption."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SKILL_SCRIPTS = ROOT / ".agents" / "skills" / "beautiful-research-figures" / "scripts"
for p in (ROOT, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ieee_vector_style import (  # noqa: E402
    enforce_outside_legends,
    style_subtle_grid,
    vectorize_figure_collections,
)


def build_diagnostics_figure(summary_path: Path, out_stem: Path) -> None:
    """Plot Panel (a) p99.5 calibration reliability vs. N_cal and Panel (b) controlled drift FPR/ER."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333", "axes.linewidth": 0.75,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
        "axes.labelsize": 8.2, "axes.titlesize": 8.4, "legend.fontsize": 7.2,
        "figure.dpi": 300,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.75))
    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.15, top=0.66, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Calibration Length Sweep (HW_95 and Underestimation Prob.)
    # ------------------------------------------------------------------
    style_subtle_grid(ax_a, major_lw=0.6, major_alpha=0.22, minor_lw=0.3, minor_alpha=0.12, lock_square_aspect=False)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    sw_rel = sorted(data["calibration_and_corr"]["length_sweep"]["Lite_128Dial_RelTrans"], key=lambda r: r["n_cal"])
    sw_sft = sorted(data["calibration_and_corr"]["length_sweep"]["Lite_ZCA_Softmax"], key=lambda r: r["n_cal"])
    xs_n = np.array([r["n_cal"] for r in sw_rel], dtype=np.float64)
    hw_rel = 100.0 * np.array([r["stat_hw95_med"] for r in sw_rel], dtype=np.float64)
    hw_sft = 100.0 * np.array([r["stat_hw95_med"] for r in sw_sft], dtype=np.float64)
    und_rel = 100.0 * np.array([r["stat_underest_prob_mean"] for r in sw_rel], dtype=np.float64)
    sev_rel = 100.0 * np.array([r["stat_severe_underest_prob_mean"] for r in sw_rel], dtype=np.float64)

    ax_a.plot(xs_n, hw_rel, color="#0d7377", lw=1.8, marker="o", ms=4.2, label=r"Rel.-Trans. $\mathrm{HW}_{95}$ (%)", zorder=3)
    ax_a.plot(xs_n, hw_sft, color="#1d4e89", lw=1.4, ls="--", marker="s", ms=3.8, label=r"ZCA Softmax $\mathrm{HW}_{95}$ (%)", zorder=3)
    ax_a.plot(xs_n, und_rel, color="#a31d3d", lw=1.6, ls="-.", marker="^", ms=4.2, label=r"Any underest. $\mathbb{P}(\hat{\theta}{<}\theta^*)$", zorder=3)
    ax_a.plot(xs_n, sev_rel, color="#d95f02", lw=1.6, ls=":", marker="v", ms=4.0, label=r"Severe $\mathbb{P}(\hat{\theta}{<}0.9\theta^*)$", zorder=3)
    ax_a.axhline(15.0, color="#666666", lw=0.85, ls=":", zorder=2)
    ax_a.annotate(
        r"15% $\mathrm{HW}_{95}$ gate",
        xy=(3500.0, 15.0),
        xytext=(xs_n[-1], 24.5),
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#444444",
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7, shrinkA=0, shrinkB=1),
    )

    ax_a.set_xscale("log")
    ax_a.set_xticks(xs_n)
    ax_a.set_xticklabels([f"{int(v)}" for v in xs_n])
    ax_a.set_xlabel(r"Calibration Length $N_{\mathrm{cal}}$ (windows, log scale)", labelpad=2.0)
    ax_a.set_ylabel("Threshold Variability / Risk (%)", labelpad=2.0)
    ax_a.set_ylim(0.0, 82.0)
    ax_a.set_title(r"(a) $p_{99.5}$ Reliability vs. Calibration Length", y=1.30, fontweight="bold")
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.1,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (b): Controlled Drift Modes (Post-Drift FPR vs. Fault ER)
    # ------------------------------------------------------------------
    style_subtle_grid(ax_b, major_lw=0.6, major_alpha=0.22, minor_lw=0.3, minor_alpha=0.12, lock_square_aspect=False)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    d_rows = data["controlled_drift_absorption"]["drift_means"]
    lookup = {(r["mode"], r["detector"]): r for r in d_rows}
    modes = ["Mean_Drift", "Covariance_Drift", "Variance_Drift", "Abrupt_Regime_Step"]
    mode_lbls = ["Mean\nDrift", "Cov.\nRot.", "Var.\nDrift", "Abrupt\nStep"]
    dets = [
        ("Lite_128Dial_RelTrans", "Rel.-Trans.", "#0d7377"),
        ("Lite_ZCA_Softmax", "ZCA Softmax", "#1d4e89"),
        ("MSPC_MEWMA_lam0015", "MEWMA", "#6a408d"),
        ("MSPC_CUSUM_k05_Max", "CUSUM", "#e13661"),
    ]
    x_pos = np.arange(len(modes), dtype=np.float64)
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(dets))

    handles_b = []
    for (det_k, det_l, col), off in zip(dets, offsets):
        fprs = [100.0 * lookup[(m, det_k)]["post_fpr"] for m in modes]
        ers = [100.0 * lookup[(m, det_k)]["fault_er"] for m in modes]
        ax_b.bar(x_pos + off, fprs, width=width * 0.92, color=col, alpha=0.82, edgecolor="#222222", linewidth=0.4, zorder=3)
        ax_b.plot(x_pos + off, ers, linestyle="none", marker="D", markersize=3.8, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1, zorder=5)
        handles_b.append(Patch(facecolor=col, edgecolor="#222222", linewidth=0.4, alpha=0.82, label=det_l))
    handles_b.append(Patch(facecolor="#D0D5DD", edgecolor="#222222", linewidth=0.4, label=r"Bars: False alarms ($\downarrow$)"))
    handles_b.append(Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#333333", markersize=4.0, label=r"Fault recall ($\uparrow$)"))

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(mode_lbls)
    ax_b.set_ylabel("Post-Drift FPR / Fault ER (%)", labelpad=2.0)
    ax_b.set_ylim(0.0, 105.0)
    ax_b.set_title("(b) Controlled Chronological Drift & Fault Detection", y=1.30, fontweight="bold")
    ax_b.legend(
        handles=handles_b,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.0,
        handletextpad=0.4,
        labelspacing=0.35,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    vectorize_figure_collections(fig)
    enforce_outside_legends(fig)
    for ext in ("svg", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), format=ext, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[R8-FIG4] Saved vector Fig. 4 to {out_stem}.pdf and .svg", flush=True)


if __name__ == "__main__":
    rep = ROOT / "reports"
    out = ROOT / "paper" / "NCAD_CS" / "figures" / "r8_calibration_and_drift"
    build_diagnostics_figure(rep / "r8_unified_summary.json", out)
