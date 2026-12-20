#!/usr/bin/env python3
"""Generate publication-grade IEEE TNNLS Figure 1 architecture & circuit diagram.

Draws an airy, glanceable, full-width (7.16 in native IEEE two-column) pure-vector figure:
  (a) Two-Population NeuralBTSP Signal-Flow Circuit:
      - Multi-channel telemetry x_t -> asinh compression -> zero-diagonal LOO CA3
        encoder (M_kk = 0) -> competing frozen W_base and plastic W_btsp(t)
        readouts -> causal covariance spectral filter W_d -> alert score s_t > tau_99.5.
      - Isolated right-to-left apical dendritic gate & Milstein-Magee bounded
        [-W_max, +W_max] fast-weight feedback loop with unit delay z^{-1}.
      - Frameless external legend strip above the diagram (zero interior clutter).
  (b) Sleek Visual Contrast Strip — Global NeuralBTSP vs. CA-NeuralBTSP:
      - Three minimal icon-and-label pills (no equation clutter) contrasting
        scalar vs. per-channel competition (gamma_t -> gamma_{t,k}),
        fixed vs. scale-adaptive plateau threshold (theta_plat -> theta_k),
        and scalar ReLU vs. per-channel sigmoid rate (eta -> eta_k).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "BTSP Inspired NN" / "figures"
SVG_PATH = FIG_DIR / "neural_btsp_architecture.svg"
PDF_PATH = FIG_DIR / "neural_btsp_architecture.pdf"

# Harmonious grayscale-safe editorial palette (Churkin Purple-Grey-Teal + Slate)
C_INK = "#1B2632"
C_SUB = "#526375"
C_SLATE = "#355C7D"
C_SLATE_LT = "#EBF2F8"
C_SLATE_MID = "#BDD2E4"
C_TEAL = "#2A7B80"
C_TEAL_LT = "#EBF6F6"
C_TEAL_MID = "#93C7C9"
C_PLUM = "#6A408D"
C_PLUM_LT = "#F5EFFB"
C_PLUM_MID = "#C4ADD9"
C_AMBER = "#9A5B13"
C_AMBER_LT = "#FDF5E8"
C_CORAL = "#C0394D"
C_CORAL_LT = "#FDEFF2"
C_ZONE_EDGE = "#C6D1DC"
C_DIVIDER = "#DCE4EC"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.8,
    r: float = 0.08,
    ls: str = "-",
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_INK,
    lw: float = 1.0,
    ls: str = "-",
    zorder: int = 7,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _wire(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = C_INK,
    lw: float = 1.0,
    ls: str = "-",
    zorder: int = 7,
) -> None:
    if len(pts) > 2:
        ax.plot(
            [p[0] for p in pts[:-1]],
            [p[1] for p in pts[:-1]],
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            zorder=zorder,
        )
    _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def _op_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    sym: str,
    radius: float = 0.20,
    fc: str = "#FFFFFF",
    ec: str = C_INK,
    txt_color: str = C_INK,
    fontsize: float = 8.2,
    zorder: int = 8,
) -> None:
    ax.add_patch(Circle((cx, cy), radius, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=zorder))
    ax.text(
        cx,
        cy,
        sym,
        fontsize=fontsize,
        color=txt_color,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=zorder + 1,
    )


def _draw_mlp_stack(
    ax: plt.Axes,
    x: float,
    cy: float,
    heights: tuple[float, ...],
    bar_w: float = 0.14,
    gap: float = 0.055,
    fc: str = C_SLATE_MID,
    ec: str = C_SLATE,
) -> float:
    cur_x = x
    for idx, h in enumerate(heights):
        shade = fc if idx % 2 == 0 else C_SLATE_LT
        _rbox(ax, cur_x, cy - h / 2.0, bar_w, h, shade, ec, lw=0.75, r=0.03, zorder=4)
        cur_x += bar_w + gap
    return cur_x - gap


def _draw_matrix_slab(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    rows: int,
    cols: int,
    fc_hi: str,
    fc_lo: str,
    ec: str,
    zero_diag: bool = False,
) -> None:
    cw, ch = w / cols, h / rows
    rng = np.random.default_rng(7)
    for r in range(rows):
        for c in range(cols):
            rx = x + c * cw
            ry = y + (rows - 1 - r) * ch
            if zero_diag and r == c:
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor="#FFFFFF", edgecolor=ec, linewidth=0.4, zorder=4))
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + 0.02, ry + ch - 0.02], color=C_CORAL, lw=0.75, zorder=5)
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + ch - 0.02, ry + 0.02], color=C_CORAL, lw=0.75, zorder=5)
            else:
                fc = fc_hi if rng.random() > 0.42 else fc_lo
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor=fc, edgecolor=ec, linewidth=0.38, zorder=4))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=0.85, zorder=6))


def _draw_padlock(ax: plt.Axes, cx: float, cy: float, color: str = C_SLATE) -> None:
    theta = np.linspace(0, np.pi, 24)
    ax.plot(cx + 0.062 * np.cos(theta), cy + 0.042 + 0.072 * np.sin(theta), color=color, lw=0.95, zorder=9)
    ax.add_patch(Rectangle((cx - 0.085, cy - 0.075), 0.17, 0.125, facecolor=color, edgecolor=color, lw=0.5, zorder=9))
    ax.add_patch(Circle((cx, cy - 0.015), 0.021, facecolor="#FFFFFF", edgecolor="none", zorder=10))


def _draw_mini_waveforms(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_SLATE, lw=0.8, r=0.06, zorder=3)
    t = np.linspace(0.0, 1.0, 90)
    traces = [
        0.16 * np.sin(11 * t) + 0.06 * np.cos(23 * t),
        0.12 * np.sin(7 * t + 0.8) + 0.18 * (t > 0.52),
        0.10 * np.cos(15 * t) + 0.25 * np.exp(-((t - 0.72) / 0.045) ** 2),
        0.09 * np.sin(9 * t - 0.4) - 0.10 * t,
    ]
    colors = [C_SLATE, C_TEAL, C_PLUM, C_SUB]
    for idx, (tr, col) in enumerate(zip(traces, colors)):
        base_y = y + h * (0.82 - idx * 0.21)
        ax.plot(x + 0.06 + (w - 0.12) * t, base_y + tr * 0.22, color=col, lw=0.85, zorder=5)


def _draw_asinh_icon(ax: plt.Axes, cx: float, cy: float, size: float = 0.50) -> None:
    half = size / 2.0
    _rbox(ax, cx - half, cy - half, size, size, "#FFFFFF", C_SLATE, lw=0.85, r=0.06, zorder=4)
    ax.plot([cx - half + 0.05, cx + half - 0.05], [cy, cy], color="#CBD5E1", lw=0.55, zorder=5)
    ax.plot([cx, cx], [cy - half + 0.05, cy + half - 0.05], color="#CBD5E1", lw=0.55, zorder=5)
    u = np.linspace(-3.5, 3.5, 60)
    v = np.arcsinh(u) / np.max(np.abs(np.arcsinh(u)))
    ax.plot(cx + (u / 3.5) * (half - 0.06), cy + v * (half - 0.07), color=C_SLATE, lw=1.25, zorder=6)


def _draw_plateau_waveform(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_AMBER, lw=0.85, r=0.07, zorder=3)
    t = np.linspace(0.0, 1.0, 100)
    vd = 0.14 + 0.12 * np.exp(-((t - 0.18) / 0.04) ** 2) + 0.58 / (1.0 + np.exp(-16.0 * (t - 0.48)))
    vd *= 1.0 - 0.25 / (1.0 + np.exp(-16.0 * (t - 0.85)))
    thr = 0.44
    px = x + 0.08 + (w - 0.16) * t
    py = y + 0.07 + (h - 0.15) * vd
    py_thr = y + 0.07 + (h - 0.15) * thr
    ax.fill_between(px, py_thr, py, where=(vd >= thr), facecolor=C_AMBER_LT, edgecolor="none", zorder=4)
    ax.plot([x + 0.07, x + w - 0.07], [py_thr, py_thr], color=C_CORAL, ls="--", lw=0.85, zorder=5)
    ax.plot(px, py, color=C_AMBER, lw=1.2, zorder=6)
    ax.text(x + 0.10, py_thr + 0.05, r"$\theta_{\mathrm{plat}}$", fontsize=7.6, color=C_CORAL, ha="left", va="bottom", zorder=7)
    ax.text(x + w - 0.09, y + 0.05, r"$V_d(t)$", fontsize=7.6, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)


def _draw_milstein_curve(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_CORAL, lw=0.85, r=0.07, zorder=3)
    cx, cy = x + w / 2.0, y + h / 2.0
    ax.plot([x + 0.08, x + w - 0.08], [cy, cy], color="#CBD5E1", lw=0.55, zorder=4)
    ax.plot([cx, cx], [y + 0.07, y + h - 0.07], color="#CBD5E1", lw=0.55, zorder=4)
    y_hi, y_lo = y + h - 0.11, y + 0.11
    ax.plot([x + 0.08, x + w - 0.08], [y_hi, y_hi], color=C_CORAL, ls="--", lw=0.8, zorder=5)
    ax.plot([x + 0.08, x + w - 0.08], [y_lo, y_lo], color=C_CORAL, ls="--", lw=0.8, zorder=5)
    z = np.linspace(-5.0, 5.0, 90)
    sat = z / (1.0 + np.abs(z))
    ax.plot(cx + (z / 5.0) * (w / 2.0 - 0.10), cy + sat * (h / 2.0 - 0.13), color=C_PLUM, lw=1.35, zorder=6)
    ax.text(x + 0.10, y_hi - 0.02, r"$+W_{\max}$", fontsize=7.5, color=C_CORAL, ha="left", va="top", zorder=7)
    ax.text(x + w - 0.08, y_lo + 0.02, r"$-W_{\max}$", fontsize=7.5, color=C_CORAL, ha="right", va="bottom", zorder=7)


def _draw_score_plot(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_INK, lw=0.85, r=0.07, zorder=3)
    t = np.linspace(0.0, 1.0, 100)
    s = 0.16 + 0.06 * np.sin(20 * t) ** 2 + 0.10 * np.exp(-((t - 0.34) / 0.08) ** 2)
    s += 0.68 * np.exp(-((t - 0.74) / 0.065) ** 2)
    thr = 0.48
    px = x + 0.08 + (w - 0.16) * t
    py = y + 0.07 + (h - 0.15) * s
    py_thr = y + 0.07 + (h - 0.15) * thr
    ax.fill_between(px, py_thr, py, where=(s >= thr), facecolor=C_CORAL_LT, edgecolor="none", zorder=4)
    ax.plot([x + 0.07, x + w - 0.07], [py_thr, py_thr], color=C_CORAL, ls="--", lw=0.85, zorder=5)
    ax.plot(px, py, color=C_INK, lw=1.2, zorder=6)
    peak_i = int(np.argmax(s))
    ax.scatter([px[peak_i]], [py[peak_i]], s=20, facecolor=C_CORAL, edgecolor="#FFFFFF", lw=0.6, zorder=8)
    ax.text(x + 0.09, py_thr + 0.04, r"$\tau_{99.5}$", fontsize=7.6, color=C_CORAL, fontweight="bold", ha="left", va="bottom", zorder=7)
    ax.text(x + 0.09, y + 0.05, r"$s_t$", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="bottom", zorder=7)


def _draw_panel_b_ca_strip(ax: plt.Axes) -> None:
    """Draw a sleek, airy Panel (b) contrasting Global vs. Scale-Adaptive CA-NeuralBTSP."""
    _rbox(ax, 0.06, 0.05, 14.20, 1.46, "#FAF8FC", C_PLUM_MID, lw=0.85, r=0.10, ls="-", zorder=1)
    ax.text(
        0.22,
        1.43,
        "(b) Cell-Autonomous Scale-Adaptive Extension (CA-NeuralBTSP)",
        fontsize=8.0,
        color=C_PLUM,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=3,
    )
    ax.text(
        14.10,
        1.43,
        r"Same CA3, $\mathbf{W}_{\mathrm{base}}$, bounds, $\mathbf{W}_d$; 3 controls localized per channel $k$",
        fontsize=7.3,
        color=C_SUB,
        ha="right",
        va="top",
        zorder=3,
    )

    # Subtle vertical dividers separating 3 airy columns (no nested box-inside-box clutter)
    for dx in (4.86, 9.72):
        ax.plot([dx, dx], [0.16, 1.08], color=C_DIVIDER, lw=0.85, zorder=2)

    # --- Column 1: Somatic Competition (scalar gamma_t -> per-channel gamma_{t,k}) ---
    for k in range(3):
        ky = 0.89 - k * 0.09
        ax.plot([0.26, 0.56], [ky, 0.80], color=C_SLATE, lw=0.75, zorder=4)
    _op_node(ax, 0.70, 0.80, r"$\gamma_t$", radius=0.13, fc=C_SLATE_LT, ec=C_SLATE, txt_color=C_SLATE, fontsize=7.0)
    _arrow(ax, (0.83, 0.80), (1.06, 0.80), C_SLATE, lw=0.75)

    _rbox(ax, 0.52, 0.21, 0.36, 0.32, C_PLUM_LT, C_PLUM, lw=0.75, r=0.05, zorder=5)
    ax.text(0.70, 0.37, r"$\gamma_{t,k}$", fontsize=7.1, color=C_PLUM, fontweight="bold", ha="center", va="center", zorder=6)
    for k in range(3):
        ky = 0.46 - k * 0.095
        ax.plot([0.26, 0.52], [ky, ky], color=C_PLUM, lw=0.75, zorder=4)
        _arrow(ax, (0.88, ky), (1.08, ky), C_PLUM, lw=0.75)

    ax.text(1.22, 1.08, "1. Somatic Competition", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(1.22, 0.70, r"Global: scalar $\gamma_t$ across all channels", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(1.22, 0.34, r"CA: decoupled $\gamma_{t,k}$ per channel $k$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)

    # --- Column 2: Scale-Adaptive Apical Threshold (theta_plat -> theta_k) ---
    bx0, by0, bw, bh = 5.04, 0.20, 0.96, 0.76
    _rbox(ax, bx0, by0, bw, bh, "#FFFFFF", C_DIVIDER, lw=0.65, r=0.04, zorder=3)
    bar_hs = [0.17, 0.56, 0.34]
    bar_xs = [bx0 + 0.10, bx0 + 0.39, bx0 + 0.68]
    bar_w = 0.18
    for bx, h_val in zip(bar_xs, bar_hs):
        ax.add_patch(Rectangle((bx, by0 + 0.05), bar_w, h_val, facecolor=C_TEAL_MID, edgecolor=C_TEAL, lw=0.55, zorder=4))
        th_y = by0 + 0.05 + h_val * 0.82
        ax.plot([bx - 0.025, bx + bar_w + 0.025], [th_y, th_y], color=C_PLUM, lw=1.35, zorder=6)
    ax.plot([bx0 + 0.05, bx0 + bw - 0.05], [by0 + 0.42, by0 + 0.42], color=C_CORAL, ls="--", lw=0.95, zorder=5)

    ax.text(6.14, 1.08, "2. Apical Plateau Threshold", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(6.14, 0.70, r"Global: single $\theta_{\mathrm{plat}}$ on RMS $\|\mathbf{V}_d\|_2$", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(6.14, 0.34, r"CA: scale-adaptive $\theta_k \propto \sigma_{\mathrm{nom},k}$ on $|V_{d,k}|$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)

    # --- Column 3: Plasticity Rate Activation (scalar ReLU -> per-channel sigmoid) ---
    px0, py0, pw, ph = 9.90, 0.20, 0.92, 0.76
    _rbox(ax, px0, py0, pw, ph, "#FFFFFF", C_DIVIDER, lw=0.65, r=0.04, zorder=3)
    ax.plot([px0 + 0.05, px0 + pw - 0.05], [py0 + 0.14, py0 + 0.14], color="#CBD5E1", lw=0.5, zorder=4)
    ax.plot([px0 + pw * 0.34, px0 + pw * 0.34], [py0 + 0.06, py0 + ph - 0.06], color="#CBD5E1", lw=0.5, zorder=4)
    u = np.linspace(-1.7, 3.3, 80)
    ux = px0 + 0.06 + ((u + 1.7) / 5.0) * (pw - 0.12)
    y_relu = np.minimum(0.92, np.maximum(0.0, u / 1.55))
    y_sig = 0.92 / (1.0 + np.exp(-2.1 * u))
    ax.plot(ux, py0 + 0.14 + y_relu * (ph - 0.22), color=C_SLATE, ls="--", lw=1.1, zorder=5)
    ax.plot(ux, py0 + 0.14 + y_sig * (ph - 0.22), color=C_PLUM, lw=1.35, zorder=6)

    ax.text(10.96, 1.08, "3. Plasticity Rate Activation", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(10.96, 0.70, r"Global: scalar $\mathrm{ReLU}(\alpha_\eta)$ (zero-stop)", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(10.96, 0.34, r"CA: per-channel $\eta_k = 0.95\,\sigma(\alpha_{\eta,k}) > 0$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)


def build_figure(preview_png: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Native IEEE two-column width (7.16 in), airy balanced height (3.16 in)
    fig, ax = plt.subplots(figsize=(7.16, 3.16))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0.0, 14.32)
    ax.set_ylim(0.0, 6.32)
    ax.axis("off")

    dy = 0.24  # vertical lift for Panel (a) above airy Panel (b)

    # =====================================================================
    # EXTERNAL TOP LEGEND STRIP (FRAMELESS — ZERO INTERIOR BOX CLUTTER)
    # =====================================================================
    ax.text(
        0.08,
        6.26,
        "(a) Two-Population NeuralBTSP Signal-Flow Circuit",
        fontsize=8.2,
        color=C_INK,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=6,
    )
    # Compact right-aligned external legend keys on the title row
    ax.plot([6.24, 6.60], [6.16, 6.16], color=C_SLATE, lw=1.45, zorder=6)
    ax.text(6.68, 6.16, r"Phase 1: offline fit ($X_{\mathrm{tr}}$)", fontsize=7.3, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([9.26, 9.62], [6.16, 6.16], color=C_CORAL, lw=1.45, ls="--", zorder=6)
    ax.text(9.70, 6.16, r"Phase 2: BPTT ($X_{\mathrm{sel}}, X_q$)", fontsize=7.3, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([12.22, 12.56], [6.16, 6.16], color=C_TEAL, lw=1.35, ls=":", zorder=6)
    ax.text(12.64, 6.16, r"Eligibility $\mathbf{e}_t$", fontsize=7.3, color=C_SUB, ha="left", va="center", zorder=6)

    # =====================================================================
    # PANEL (a) MODULE ENCLOSURES (AIRY SPACING LIKE ORIGINAL DIAGRAM)
    # =====================================================================
    _rbox(ax, 2.02, 3.06 + dy, 3.54, 2.24, "#F8FAFC", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(2.14, 5.21 + dy, "Leave-One-Out Encoder (CA3)", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 5.78, 3.06 + dy, 4.58, 2.24, "#F8FBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(5.88, 5.21 + dy, "Two-Population Readout (CA1)", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 10.64, 3.06 + dy, 3.62, 2.24, "#FBFBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(10.76, 5.21 + dy, "Causal Somatic Score", fontsize=7.8, color=C_INK, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 4.24, 1.46 + dy, 10.02, 1.38, "#FCF9FE", C_PLUM_MID, lw=0.8, r=0.10, ls="--", zorder=1)
    ax.text(4.42, 2.75 + dy, "Internal Apical Gate & Bounded Fast-Weight Loop (not scored)", fontsize=7.6, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=3)

    # =====================================================================
    # FAR LEFT: MULTI-CHANNEL WAVEFORMS & ASINH COMPRESSION
    # =====================================================================
    _draw_mini_waveforms(ax, 0.08, 4.10 + dy, 1.44, 0.94)
    ax.text(0.80, 5.10 + dy, r"Telemetry $\mathbf{x}_t$", fontsize=7.8, color=C_INK, fontweight="bold", ha="center", va="bottom", zorder=6)
    ax.text(0.56, 3.90 + dy, r"$\mathbb{R}^K$", fontsize=7.5, color=C_SUB, ha="right", va="center", zorder=6)

    _draw_asinh_icon(ax, 0.80, 3.44 + dy, size=0.52)
    ax.text(0.80, 3.12 + dy, r"$\operatorname{asinh}(\tilde{\mathbf{x}}_t)$", fontsize=7.6, color=C_SLATE, ha="center", va="top", zorder=6)
    _arrow(ax, (0.80, 4.10 + dy), (0.80, 3.70 + dy), C_SLATE, lw=0.95)

    # Target y_t splits into Node MLP and cleanly up-and-over along y = 5.47 + dy
    _wire(ax, [(1.06, 3.44 + dy), (1.74, 3.44 + dy), (1.74, 4.08 + dy), (2.18, 4.08 + dy)], C_SLATE, lw=1.0)
    ax.scatter([1.74], [4.08 + dy], s=14, facecolor=C_SLATE, edgecolor="none", zorder=9)
    ax.text(1.42, 3.52 + dy, r"$\mathbf{y}_t$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(1.74, 4.08 + dy), (1.74, 5.48 + dy), (8.48, 5.48 + dy), (8.48, 4.76 + dy)], C_SLATE, lw=0.95)
    ax.text(
        5.12,
        5.53 + dy,
        r"compressed sensory target $\mathbf{y}_t \in \mathbb{R}^K$ (EC3)",
        fontsize=7.5,
        color=C_SLATE,
        ha="center",
        va="bottom",
        zorder=7,
    )

    # =====================================================================
    # MODULE A: LEAVE-ONE-OUT CA3 ENCODER
    # =====================================================================
    x_after_node = _draw_mlp_stack(ax, 2.20, 4.08 + dy, (0.94, 0.76, 0.64), bar_w=0.14, gap=0.05)
    ax.text(2.46, 3.54 + dy, "Node\nMLP", fontsize=7.5, color=C_SLATE, ha="center", va="top", zorder=6)

    _arrow(ax, (x_after_node, 4.08 + dy), (3.10, 4.08 + dy), C_SLATE, lw=0.95)
    _draw_matrix_slab(ax, 3.12, 3.64 + dy, 0.88, 0.88, rows=5, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE, zero_diag=True)
    ax.text(3.56, 4.58 + dy, r"$\mathbf{M}_{kk}\!=\!0$", fontsize=7.7, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(3.56, 3.56 + dy, "LOO Mix", fontsize=7.5, color=C_INK, ha="center", va="top", zorder=6)
    ax.text(3.58, 3.30 + dy, r"($K\!=\!1$: lag EMA)", fontsize=7.3, color=C_SUB, ha="center", va="top", zorder=6)

    _arrow(ax, (4.00, 4.08 + dy), (4.26, 4.08 + dy), C_SLATE, lw=0.95)
    x_after_ca3 = _draw_mlp_stack(ax, 4.28, 4.08 + dy, (0.68, 0.86), bar_w=0.14, gap=0.05, fc=C_TEAL_MID, ec=C_TEAL)
    ax.text(4.45, 3.56 + dy, "CA3", fontsize=7.5, color=C_TEAL, ha="center", va="top", zorder=6)
    _arrow(ax, (x_after_ca3, 4.08 + dy), (4.86, 4.08 + dy), C_TEAL, lw=0.95)
    _op_node(ax, 5.07, 4.08 + dy, r"$\mathrm{N}$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.0)
    ax.text(5.07, 3.80 + dy, "RMS", fontsize=7.5, color=C_TEAL, ha="center", va="top", zorder=6)

    # Feature bus Phi_t -> Dual CA1 + down to eligibility trace
    _wire(ax, [(5.27, 4.08 + dy), (6.08, 4.08 + dy)], C_TEAL, lw=1.05)
    ax.text(5.66, 4.20 + dy, r"$\boldsymbol{\Phi}_t$", fontsize=8.0, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(6.08, 4.08 + dy), (6.08, 4.56 + dy), (6.40, 4.56 + dy)], C_SLATE, lw=1.0)
    _wire(ax, [(6.08, 4.08 + dy), (6.08, 3.66 + dy), (6.40, 3.66 + dy)], C_PLUM, lw=1.0)
    ax.scatter([6.08], [4.08 + dy], s=16, facecolor=C_TEAL, edgecolor="none", zorder=9)

    # =====================================================================
    # MODULE B: TWO-POPULATION READOUT & SOMA COMPETITION
    # =====================================================================
    _draw_matrix_slab(ax, 6.42, 4.27 + dy, 0.94, 0.58, rows=4, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE)
    _draw_padlock(ax, 7.31, 4.85 + dy, color=C_SLATE)
    ax.text(6.89, 4.21 + dy, r"$\mathbf{W}_{\mathrm{base}}$ (frozen)", fontsize=7.4, color=C_SLATE, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 4.56 + dy), (8.28, 4.56 + dy), C_SLATE, lw=0.95)
    _op_node(ax, 8.48, 4.56 + dy, r"$-$", radius=0.19, fc="#FFFFFF", ec=C_SLATE, txt_color=C_SLATE, fontsize=9.0)
    ax.text(8.70, 4.75 + dy, "+", fontsize=7.6, color=C_SLATE, fontweight="bold", ha="left", va="center", zorder=8)

    _draw_matrix_slab(ax, 6.42, 3.36 + dy, 0.94, 0.58, rows=4, cols=5, fc_hi=C_PLUM_MID, fc_lo=C_PLUM_LT, ec=C_PLUM)
    ax.text(6.89, 3.30 + dy, r"$\mathbf{W}_{\mathrm{btsp}}(t)$", fontsize=7.5, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 3.66 + dy), (8.28, 3.66 + dy), C_PLUM, lw=0.95)
    _op_node(ax, 8.48, 3.66 + dy, r"$-$", radius=0.19, fc="#FFFFFF", ec=C_PLUM, txt_color=C_PLUM, fontsize=9.0)
    _arrow(ax, (8.48, 4.37 + dy), (8.48, 3.85 + dy), C_SLATE, lw=0.95)
    ax.text(8.34, 4.11 + dy, r"$\mathbf{d}_t^{\mathrm{st}}$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=7)

    # Soma competition gate & convex mixer
    _op_node(ax, 9.26, 4.11 + dy, r"$\sigma$", radius=0.19, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.8)
    ax.text(9.60, 4.26 + dy, r"$\gamma_t$", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=8)
    _op_node(ax, 9.98, 4.11 + dy, r"$\oplus$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=9.2)
    ax.text(9.98, 3.40 + dy, "Soma", fontsize=7.5, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _wire(ax, [(8.67, 4.56 + dy), (9.98, 4.56 + dy), (9.98, 4.31 + dy)], C_SLATE, lw=0.95)
    _wire(ax, [(9.26, 4.56 + dy), (9.26, 4.30 + dy)], C_SLATE, lw=0.85)
    _wire(ax, [(8.67, 3.66 + dy), (9.98, 3.66 + dy), (9.98, 3.91 + dy)], C_PLUM, lw=0.95)
    _wire(ax, [(9.26, 3.66 + dy), (9.26, 3.92 + dy)], C_PLUM, lw=0.85)
    _arrow(ax, (9.45, 4.11 + dy), (9.78, 4.11 + dy), C_TEAL, lw=0.95)
    ax.text(8.92, 3.52 + dy, r"$\mathbf{d}_t^{\mathrm{pl}}$", fontsize=7.8, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # =====================================================================
    # MODULE D: CAUSAL SOMATIC SCORE (RIGHT)
    # =====================================================================
    _arrow(ax, (10.18, 4.11 + dy), (10.86, 4.11 + dy), C_TEAL, lw=1.15)
    ax.text(10.52, 4.25 + dy, r"$\mathbf{d}_t^{\mathrm{eff}}$", fontsize=7.9, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)

    _draw_matrix_slab(ax, 10.88, 3.77 + dy, 0.68, 0.68, rows=4, cols=4, fc_hi=C_TEAL_MID, fc_lo=C_TEAL_LT, ec=C_TEAL)
    ax.text(11.22, 3.66 + dy, r"$\mathbf{W}_d$", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (11.56, 4.11 + dy), (11.86, 4.11 + dy), C_INK, lw=1.0)
    _op_node(ax, 12.08, 4.11 + dy, r"$\|\cdot\|$", radius=0.20, fc="#FFFFFF", ec=C_INK, txt_color=C_INK, fontsize=7.8)

    _arrow(ax, (12.28, 4.11 + dy), (12.56, 4.11 + dy), C_INK, lw=1.0)
    _draw_score_plot(ax, 12.58, 3.54 + dy, 1.48, 1.12)
    ax.text(13.32, 4.72 + dy, "Alert Score", fontsize=7.7, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(13.32, 3.44 + dy, r"$X_{\mathrm{cal}}$ cutoff", fontsize=7.4, color=C_SUB, ha="center", va="top", zorder=6)

    # =====================================================================
    # MODULE C: RIGHT-TO-LEFT APICAL GATE & BOUNDED FEEDBACK LOOP
    # =====================================================================
    ax.scatter([10.52], [4.11 + dy], s=18, facecolor=C_TEAL, edgecolor="none", zorder=9)
    _wire(ax, [(10.52, 4.11 + dy), (10.52, 2.95 + dy), (12.96, 2.95 + dy), (12.96, 2.46 + dy)], C_AMBER, lw=1.0, ls="--")

    # 1. Apical Voltage Integrator + Plateau Gate Waveform
    _draw_plateau_waveform(ax, 11.86, 1.58 + dy, 2.22, 0.88)
    ax.text(11.66, 2.08 + dy, r"$g_{\mathrm{plat}}$", fontsize=7.7, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)

    # 2. Three-Factor Trace Product (e_t x q_t)
    _arrow(ax, (11.86, 2.02 + dy), (10.74, 2.02 + dy), C_AMBER, lw=1.0, ls="--")
    _op_node(ax, 10.52, 2.02 + dy, r"$\otimes$", radius=0.20, fc=C_PLUM_LT, ec=C_PLUM, txt_color=C_PLUM, fontsize=9.2)
    ax.text(10.52, 1.76 + dy, r"$\eta \mathbf{q}_t \mathbf{e}_t^\top$", fontsize=7.6, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # Tap Phi_t cleanly down at x=6.08 -> y=2.92+dy -> x=10.22 -> cleanly onto perimeter of (x)
    ax.plot([6.08, 6.08], [3.66 + dy, 2.92 + dy], color=C_TEAL, lw=0.95, ls=":", zorder=6)
    _wire(ax, [(6.08, 2.92 + dy), (10.20, 2.92 + dy), (10.20, 2.24 + dy), (10.37, 2.15 + dy)], C_TEAL, lw=0.95, ls=":")
    ax.text(
        8.25,
        2.96 + dy,
        r"$\mathbf{e}_t(\boldsymbol{\Phi})$",
        fontsize=7.5,
        color=C_TEAL,
        ha="center",
        va="bottom",
        zorder=8,
    )

    # 3. Milstein-Magee Bounded Saturation Curve
    _arrow(ax, (10.32, 2.02 + dy), (9.46, 2.02 + dy), C_PLUM, lw=1.0, ls="--")
    _draw_milstein_curve(ax, 7.30, 1.58 + dy, 2.14, 0.88)

    # 4. Unit-Delay Register z^{-1} -> feedback UP in clean gutter at x=5.68
    _arrow(ax, (7.30, 2.02 + dy), (6.08, 2.02 + dy), C_CORAL, lw=1.05, ls="--")
    _rbox(ax, 5.28, 1.76 + dy, 0.80, 0.52, C_CORAL_LT, C_CORAL, lw=0.95, r=0.06, zorder=6)
    ax.text(5.68, 2.02 + dy, r"$z^{-1}$", fontsize=8.2, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=8)
    ax.text(5.16, 2.02 + dy, r"$t\!\to\!t\!+\!1$", fontsize=7.6, color=C_CORAL, fontweight="bold", ha="right", va="center", zorder=7)
    _wire(ax, [(5.68, 2.28 + dy), (5.68, 3.46 + dy), (6.42, 3.46 + dy)], C_CORAL, lw=1.05, ls="--")

    # =====================================================================
    # PANEL (b): SLEEK VISUAL STRIP FOR CELL-AUTONOMOUS CA-NEURALBTSP
    # =====================================================================
    _draw_panel_b_ca_strip(ax)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, dpi=240, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP Figure 1 IEEE architecture diagram.")
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
