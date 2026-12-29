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
        global vs. per-sensor predictor competition (gamma_t -> gamma_{t,k}),
        global vs. per-sensor slow-error threshold (theta_plat -> theta_k),
        and global vs. per-sensor sigmoid adaptation rate
        (eta = 0.95*sigma(alpha_eta) -> eta_k = 0.95*sigma(alpha_{eta,k})).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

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


def _draw_stage_badge(
    ax: plt.Axes,
    x_left: float,
    cy: float,
    num: str,
    label: str,
    accent: str,
    tint: str,
    pill_w: float,
    pill_h: float = 0.30,
    aspect_y_over_x: float = 1.184,
) -> None:
    """Draw a crisp numbered stage pill badge (true circular numeral + label)."""
    _rbox(ax, x_left, cy - pill_h / 2.0, pill_w, pill_h, tint, accent, lw=0.95, r=0.12, zorder=9)
    circ_d = 0.23
    cx = x_left + 0.175
    ax.add_patch(
        Ellipse(
            (cx, cy),
            width=circ_d,
            height=circ_d * aspect_y_over_x,
            facecolor=accent,
            edgecolor="#FFFFFF",
            linewidth=0.65,
            zorder=10,
        )
    )
    ax.text(
        cx,
        cy,
        num,
        fontsize=7.3,
        color="#FFFFFF",
        fontweight="bold",
        ha="center",
        va="center",
        zorder=11,
    )
    ax.text(
        x_left + 0.34,
        cy,
        label,
        fontsize=7.5,
        color=accent,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=11,
    )


def _draw_stage_bracket(
    ax: plt.Axes,
    x0: float,
    x1: float,
    cy: float,
    num: str,
    label: str,
    accent: str,
    tint: str,
    pill_w: float,
    tick_h: float = 0.14,
) -> None:
    """Draw a horizontal architectural stage span bracket with centered numbered badge."""
    mid = 0.5 * (x0 + x1)
    half = pill_w / 2.0 + 0.08
    ax.plot([x0, x0, mid - half], [cy - tick_h, cy, cy], color=accent, lw=0.9, solid_capstyle="round", zorder=8)
    ax.plot([mid + half, x1, x1], [cy, cy, cy - tick_h], color=accent, lw=0.9, solid_capstyle="round", zorder=8)
    _draw_stage_badge(ax, mid - pill_w / 2.0, cy, num, label, accent, tint, pill_w)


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
    # Streaming history up to current step t (blank to the right = unseen future, strictly causal)
    x_left = x + 0.06
    x_now = x + w * 0.78
    t = np.linspace(0.0, 1.0, 80)
    traces = [
        0.16 * np.sin(10 * t) + 0.06 * np.cos(21 * t),
        0.12 * np.sin(7 * t + 0.8) + 0.18 * (t > 0.56),
        0.10 * np.cos(14 * t) + 0.24 * np.exp(-((t - 0.86) / 0.08) ** 2),
        0.09 * np.sin(9 * t - 0.4) - 0.10 * t,
    ]
    colors = [C_SLATE, C_TEAL, C_PLUM, C_SUB]
    # Subtle highlight band & dashed vertical cursor marking single-timestep slice x_t
    ax.add_patch(Rectangle((x_now - 0.045, y + 0.03), 0.09, h - 0.06, facecolor=C_SLATE_LT, edgecolor="none", zorder=3.5))
    ax.plot([x_now, x_now], [y + 0.03, y + h - 0.03], color=C_CORAL, ls="--", lw=0.85, zorder=4.5)
    for idx, (tr, col) in enumerate(zip(traces, colors)):
        base_y = y + h * (0.82 - idx * 0.21)
        px = x_left + (x_now - x_left) * t
        py = base_y + tr * 0.22
        ax.plot(px, py, color=col, lw=0.8, alpha=0.58, zorder=5)
        ax.scatter([px[-1]], [py[-1]], s=13, facecolor=col, edgecolor="#FFFFFF", lw=0.45, zorder=7)
    ax.text(x_now + 0.065, y + 0.05, r"$t$", fontsize=7.0, color=C_CORAL, fontweight="bold", ha="left", va="bottom", zorder=7)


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
    _rbox(ax, 0.06, 0.04, 14.20, 1.24, "#FAF8FC", C_PLUM_MID, lw=0.85, r=0.10, ls="-", zorder=1)
    ax.text(
        0.22,
        1.22,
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
        1.22,
        r"Same peer enc., $\mathbf{W}_{\mathrm{base}}$, bounds, $\mathbf{W}_d$; 3 controls per sensor $k$",
        fontsize=7.3,
        color=C_SUB,
        ha="right",
        va="top",
        zorder=3,
    )

    # Subtle vertical dividers separating 3 airy columns (no nested box-inside-box clutter)
    for dx in (4.86, 9.72):
        ax.plot([dx, dx], [0.12, 0.94], color=C_DIVIDER, lw=0.85, zorder=2)

    # --- Column 1: Predictor Competition (global gamma_t -> per-sensor gamma_{t,k}) ---
    for k in range(3):
        ky = 0.73 - k * 0.085
        ax.plot([0.26, 0.56], [ky, 0.645], color=C_SLATE, lw=0.75, zorder=4)
    _op_node(ax, 0.70, 0.645, r"$\gamma_t$", radius=0.125, fc=C_SLATE_LT, ec=C_SLATE, txt_color=C_SLATE, fontsize=7.0)
    _arrow(ax, (0.825, 0.645), (1.06, 0.645), C_SLATE, lw=0.75)

    _rbox(ax, 0.52, 0.12, 0.36, 0.30, C_PLUM_LT, C_PLUM, lw=0.75, r=0.05, zorder=5)
    ax.text(0.70, 0.27, r"$\gamma_{t,k}$", fontsize=7.1, color=C_PLUM, fontweight="bold", ha="center", va="center", zorder=6)
    for k in range(3):
        ky = 0.35 - k * 0.085
        ax.plot([0.26, 0.52], [ky, ky], color=C_PLUM, lw=0.75, zorder=4)
        _arrow(ax, (0.88, ky), (1.08, ky), C_PLUM, lw=0.75)

    ax.text(1.22, 0.94, "1. Predictor Competition", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(1.22, 0.55, r"Global: scalar $\gamma_t$ across all sensors", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(1.22, 0.23, r"CA: decoupled $\gamma_{t,k}$ per sensor $k$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)

    # --- Column 2: Slow-Error Threshold (global theta_plat -> per-sensor theta_k) ---
    bx0, by0, bw, bh = 5.04, 0.13, 0.96, 0.68
    _rbox(ax, bx0, by0, bw, bh, "#FFFFFF", C_DIVIDER, lw=0.65, r=0.04, zorder=3)
    bar_hs = [0.15, 0.50, 0.30]
    bar_xs = [bx0 + 0.10, bx0 + 0.39, bx0 + 0.68]
    bar_w = 0.18
    for bx, h_val in zip(bar_xs, bar_hs):
        ax.add_patch(Rectangle((bx, by0 + 0.05), bar_w, h_val, facecolor=C_TEAL_MID, edgecolor=C_TEAL, lw=0.55, zorder=4))
        th_y = by0 + 0.05 + h_val * 0.82
        ax.plot([bx - 0.025, bx + bar_w + 0.025], [th_y, th_y], color=C_PLUM, lw=1.35, zorder=6)
    ax.plot([bx0 + 0.05, bx0 + bw - 0.05], [by0 + 0.37, by0 + 0.37], color=C_CORAL, ls="--", lw=0.95, zorder=5)

    ax.text(6.14, 0.94, "2. Slow-Error Threshold", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(6.14, 0.55, r"Global: single $\theta_{\mathrm{plat}}$ on $(1/\sqrt{K})\|\mathbf{V}_d\|_2$", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(6.14, 0.23, r"CA: per-sensor $\theta_k \propto \sigma_{\mathrm{nom},k}$ on $|V_{d,k}|$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)

    # --- Column 3: Sigmoid Adaptation Rate (global eta -> per-sensor eta_k) ---
    px0, py0, pw, ph = 9.90, 0.13, 0.92, 0.68
    _rbox(ax, px0, py0, pw, ph, "#FFFFFF", C_DIVIDER, lw=0.65, r=0.04, zorder=3)
    y_base = py0 + 0.09
    y_span = ph - 0.18
    ax.plot([px0 + 0.05, px0 + pw - 0.05], [y_base, y_base], color="#CBD5E1", lw=0.5, zorder=4)
    ax.plot([px0 + 0.05, px0 + pw - 0.05], [y_base + 0.95 * y_span, y_base + 0.95 * y_span], color="#CBD5E1", ls=":", lw=0.65, zorder=4)
    ax.plot([px0 + pw * 0.50, px0 + pw * 0.50], [py0 + 0.05, py0 + ph - 0.05], color="#CBD5E1", lw=0.5, zorder=4)
    u = np.linspace(-3.0, 3.0, 90)
    ux = px0 + 0.06 + ((u + 3.0) / 6.0) * (pw - 0.12)
    y_sig = 0.95 / (1.0 + np.exp(-1.55 * u))
    ax.plot(ux, y_base + y_sig * y_span, color=C_SLATE, lw=1.15, zorder=5)
    # Single shared global operating point on 0.95*sigma(alpha_eta)
    u_g = -0.45
    x_g = px0 + 0.06 + ((u_g + 3.0) / 6.0) * (pw - 0.12)
    y_g = y_base + (0.95 / (1.0 + np.exp(-1.55 * u_g))) * y_span
    ax.plot([px0 + 0.06, px0 + pw - 0.06], [y_g, y_g], color=C_SLATE, ls="--", lw=0.80, alpha=0.85, zorder=5.5)
    ax.scatter([x_g], [y_g], s=18, marker="D", facecolor=C_SLATE_LT, edgecolor=C_SLATE, lw=0.85, zorder=7)
    # Three distinct per-sensor operating points on 0.95*sigma(alpha_{eta,k})
    for u_k in (-1.75, 0.55, 1.95):
        x_k = px0 + 0.06 + ((u_k + 3.0) / 6.0) * (pw - 0.12)
        y_k = y_base + (0.95 / (1.0 + np.exp(-1.55 * u_k))) * y_span
        ax.plot([x_k, x_k], [y_base, y_k], color=C_PLUM, lw=0.75, alpha=0.75, zorder=6)
        ax.scatter([x_k], [y_k], s=17, marker="o", facecolor=C_PLUM, edgecolor="#FFFFFF", lw=0.45, zorder=8)

    ax.text(10.96, 0.94, "3. Sigmoid Adaptation Rate", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(10.96, 0.55, r"Global: scalar $\eta = 0.95\,\sigma(\alpha_\eta)$", fontsize=7.3, color=C_SLATE, ha="left", va="center", zorder=4)
    ax.text(10.96, 0.23, r"CA: per-sensor $\eta_k = 0.95\,\sigma(\alpha_{\eta,k})$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=4)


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

    # Native IEEE two-column width (7.16 in), balanced height (2.48 in)
    fig, ax = plt.subplots(figsize=(7.16, 2.48))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0.0, 14.32)
    ax.set_ylim(0.0, 5.96)
    ax.axis("off")

    # =====================================================================
    # EXTERNAL TOP LEGEND STRIP (FRAMELESS — ZERO INTERIOR BOX CLUTTER)
    # =====================================================================
    ax.text(
        0.08,
        5.92,
        "(a) Two-Population NeuralBTSP Signal-Flow Circuit",
        fontsize=8.2,
        color=C_INK,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=6,
    )
    ax.plot([6.24, 6.60], [5.83, 5.83], color=C_SLATE, lw=1.45, zorder=6)
    ax.text(6.68, 5.83, r"Phase 1: offline fit ($X_{\mathrm{tr}}$)", fontsize=7.3, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([9.26, 9.62], [5.83, 5.83], color=C_CORAL, lw=1.45, ls="--", zorder=6)
    ax.text(9.70, 5.83, r"Phase 2: BPTT ($X_{\mathrm{sel}}, X_q$)", fontsize=7.3, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([12.22, 12.56], [5.83, 5.83], color=C_TEAL, lw=1.35, ls=":", zorder=6)
    ax.text(12.64, 5.83, r"Eligibility $\mathbf{e}_t$", fontsize=7.3, color=C_SUB, ha="left", va="center", zorder=6)

    # =====================================================================
    # STAGE NUMBER BADGES MATCHING SECTION III-A ((1) Predict, (2) Score, (3) Adapt)
    # =====================================================================
    _draw_stage_bracket(ax, 2.02, 10.36, 5.44, "1", "Predict", C_SLATE, C_SLATE_LT, pill_w=1.10)
    _draw_stage_bracket(ax, 10.64, 14.26, 5.44, "2", "Score", C_TEAL, C_TEAL_LT, pill_w=0.98)

    # =====================================================================
    # PANEL (a) MODULE ENCLOSURES (SLEEK FULL-WIDTH PROPORTIONS)
    # =====================================================================
    _rbox(ax, 2.02, 2.86, 3.54, 1.94, "#F8FAFC", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(2.12, 4.74, "Leave-One-Out Peer Encoder (CA3)", fontsize=7.4, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 5.78, 2.86, 4.58, 1.94, "#F8FBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(5.83, 4.74, "Two-Population Readout (CA1)", fontsize=7.2, color=C_TEAL, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 10.64, 2.86, 3.62, 1.94, "#FBFBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(10.76, 4.74, "Causal Effective-Error Score", fontsize=7.4, color=C_INK, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 4.24, 1.36, 10.02, 1.34, "#FCF9FE", C_PLUM_MID, lw=0.8, r=0.10, ls="--", zorder=1)
    _draw_stage_badge(ax, 4.34, 2.52, "3", "Adapt", C_PLUM, C_PLUM_LT, pill_w=0.98, pill_h=0.28)
    ax.text(6.24, 2.52, "Internal Slow-Error Gate & Bounded Fast-Weight Loop (not scored)", fontsize=7.4, color=C_PLUM, fontweight="bold", ha="left", va="center", zorder=3)

    # =====================================================================
    # FAR LEFT: MULTI-CHANNEL WAVEFORMS & ASINH COMPRESSION
    # =====================================================================
    _draw_mini_waveforms(ax, 0.08, 3.74, 1.44, 0.86)
    ax.text(0.80, 4.65, r"Telemetry $\mathbf{x}_t$", fontsize=7.8, color=C_INK, fontweight="bold", ha="center", va="bottom", zorder=6)
    ax.text(0.56, 3.58, r"$\mathbb{R}^K$", fontsize=7.5, color=C_SUB, ha="right", va="center", zorder=6)

    _draw_asinh_icon(ax, 0.80, 3.20, size=0.48)
    ax.text(0.80, 2.91, r"$\operatorname{asinh}(\tilde{\mathbf{x}}_t)$", fontsize=7.6, color=C_SLATE, ha="center", va="top", zorder=6)
    _arrow(ax, (0.80, 3.74), (0.80, 3.44), C_SLATE, lw=0.95)

    # Target y_t splits into Node MLP and cleanly up-and-over along y = 4.94
    _wire(ax, [(1.04, 3.20), (1.74, 3.20), (1.74, 3.76), (2.18, 3.76)], C_SLATE, lw=1.0)
    ax.scatter([1.74], [3.76], s=14, facecolor=C_SLATE, edgecolor="none", zorder=9)
    ax.text(1.42, 3.27, r"$\mathbf{y}_t$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(1.74, 3.76), (1.74, 4.94), (8.90, 4.94), (8.90, 4.355)], C_SLATE, lw=0.95)
    ax.text(
        5.12,
        4.97,
        r"compressed sensory target $\mathbf{y}_t \in \mathbb{R}^K$ (EC3)",
        fontsize=7.4,
        color=C_SLATE,
        ha="center",
        va="bottom",
        zorder=7,
    )

    # =====================================================================
    # MODULE A: LEAVE-ONE-OUT CA3 ENCODER
    # =====================================================================
    x_after_node = _draw_mlp_stack(ax, 2.20, 3.76, (0.84, 0.68, 0.56), bar_w=0.14, gap=0.05)
    ax.text(2.46, 3.28, "Node\nMLP", fontsize=7.4, color=C_SLATE, ha="center", va="top", zorder=6)

    _arrow(ax, (x_after_node, 3.76), (3.10, 3.76), C_SLATE, lw=0.95)
    _draw_matrix_slab(ax, 3.12, 3.36, 0.84, 0.80, rows=5, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE, zero_diag=True)
    ax.text(3.54, 4.21, r"$\mathbf{M}_{kk}\!=\!0$", fontsize=7.6, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(3.54, 3.30, "LOO Mix", fontsize=7.4, color=C_INK, ha="center", va="top", zorder=6)
    ax.text(3.46, 3.06, r"($K\!=\!1$: lag EMA)", fontsize=6.9, color=C_SUB, ha="center", va="top", zorder=6)

    _arrow(ax, (3.96, 3.76), (4.26, 3.76), C_SLATE, lw=0.95)
    x_after_ca3 = _draw_mlp_stack(ax, 4.28, 3.76, (0.62, 0.78), bar_w=0.14, gap=0.05, fc=C_TEAL_MID, ec=C_TEAL)
    ax.text(4.52, 3.28, "Peer\nMLP", fontsize=7.4, color=C_TEAL, ha="center", va="top", zorder=6)
    _arrow(ax, (x_after_ca3, 3.76), (4.86, 3.76), C_TEAL, lw=0.95)
    _op_node(ax, 5.06, 3.76, r"$\mathrm{N}$", radius=0.19, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.0)
    ax.text(5.06, 3.50, "RMS", fontsize=7.4, color=C_TEAL, ha="center", va="top", zorder=6)

    # Feature bus Phi_t -> Dual CA1 + down to eligibility trace
    _wire(ax, [(5.25, 3.76), (6.08, 3.76)], C_TEAL, lw=1.05)
    ax.text(5.66, 3.87, r"$\boldsymbol{\Phi}_t$", fontsize=8.0, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(6.08, 3.76), (6.08, 4.18), (6.40, 4.18)], C_SLATE, lw=1.0)
    _wire(ax, [(6.08, 3.76), (6.08, 3.38), (6.40, 3.38)], C_PLUM, lw=1.0)
    ax.scatter([6.08], [3.76], s=16, facecolor=C_TEAL, edgecolor="none", zorder=9)

    # =====================================================================
    # MODULE B: TWO-POPULATION READOUT & SOMA COMPETITION
    # =====================================================================
    _draw_matrix_slab(ax, 6.42, 3.92, 0.94, 0.52, rows=4, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE)
    _draw_padlock(ax, 7.31, 4.44, color=C_SLATE)
    ax.text(6.89, 3.87, r"$\mathbf{W}_{\mathrm{base}}$ (frozen)", fontsize=7.3, color=C_SLATE, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 4.18), (8.725, 4.18), C_SLATE, lw=0.95)
    ax.text(8.02, 4.195, r"$\hat{\mathbf{y}}_t^{\mathrm{base}}$", fontsize=7.3, color=C_SLATE, fontweight="bold", ha="center", va="bottom", zorder=7)
    _op_node(ax, 8.90, 4.18, r"$-$", radius=0.175, fc="#FFFFFF", ec=C_SLATE, txt_color=C_SLATE, fontsize=8.8)
    ax.text(8.72, 4.34, "+", fontsize=7.4, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=8)

    _draw_matrix_slab(ax, 6.42, 3.12, 0.94, 0.52, rows=4, cols=5, fc_hi=C_PLUM_MID, fc_lo=C_PLUM_LT, ec=C_PLUM)
    ax.text(6.89, 3.07, r"$\mathbf{W}_{\mathrm{btsp}}(t)$", fontsize=7.4, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 3.38), (8.725, 3.38), C_PLUM, lw=0.95)
    ax.text(8.02, 3.41, r"$\Delta \mathbf{y}_t^{\mathrm{pl}}$", fontsize=7.3, color=C_PLUM, fontweight="bold", ha="center", va="bottom", zorder=7)
    _op_node(ax, 8.90, 3.38, r"$-$", radius=0.175, fc="#FFFFFF", ec=C_PLUM, txt_color=C_PLUM, fontsize=8.8)
    _arrow(ax, (8.90, 4.005), (8.90, 3.555), C_SLATE, lw=0.95)
    ax.text(8.76, 3.78, r"$\mathbf{d}_t^{\mathrm{st}}$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=7)

    # Soma competition gate & convex mixer
    _op_node(ax, 9.46, 3.78, r"$\sigma$", radius=0.175, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.5)
    ax.text(9.46, 4.24, r"$\Delta\|\mathbf{d}\|^2$", fontsize=6.9, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=8)
    ax.text(9.74, 3.91, r"$\gamma_t$", fontsize=7.7, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=8)
    _op_node(ax, 10.04, 3.78, r"$\oplus$", radius=0.185, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.9)
    ax.text(10.04, 3.14, "Blend", fontsize=7.4, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _wire(ax, [(9.075, 4.18), (10.04, 4.18), (10.04, 3.965)], C_SLATE, lw=0.95)
    _wire(ax, [(9.46, 4.18), (9.46, 3.955)], C_SLATE, lw=0.85)
    _wire(ax, [(9.075, 3.38), (10.04, 3.38), (10.04, 3.595)], C_PLUM, lw=0.95)
    _wire(ax, [(9.46, 3.38), (9.46, 3.605)], C_PLUM, lw=0.85)
    _arrow(ax, (9.635, 3.78), (9.855, 3.78), C_TEAL, lw=0.95)
    ax.text(9.20, 3.25, r"$\mathbf{d}_t^{\mathrm{pl}}$", fontsize=7.8, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # =====================================================================
    # MODULE D: CAUSAL SOMATIC SCORE (RIGHT)
    # =====================================================================
    _arrow(ax, (10.225, 3.78), (10.86, 3.78), C_TEAL, lw=1.15)
    ax.text(10.52, 3.91, r"$\mathbf{d}_t^{\mathrm{eff}}$", fontsize=7.9, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)

    _draw_matrix_slab(ax, 10.88, 3.46, 0.66, 0.64, rows=4, cols=4, fc_hi=C_TEAL_MID, fc_lo=C_TEAL_LT, ec=C_TEAL)
    ax.text(11.21, 3.37, r"$\mathbf{W}_d$", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (11.54, 3.78), (11.86, 3.78), C_INK, lw=1.0)
    _op_node(ax, 12.07, 3.78, r"$\|\cdot\|$", radius=0.19, fc="#FFFFFF", ec=C_INK, txt_color=C_INK, fontsize=7.8)

    _arrow(ax, (12.26, 3.78), (12.56, 3.78), C_INK, lw=1.0)
    _draw_score_plot(ax, 12.58, 3.28, 1.48, 0.98)
    ax.text(13.32, 4.30, "Alert Score", fontsize=7.6, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(13.32, 3.20, r"$X_{\mathrm{cal}}$ cutoff", fontsize=7.3, color=C_SUB, ha="center", va="top", zorder=6)

    # =====================================================================
    # MODULE C: RIGHT-TO-LEFT APICAL GATE & BOUNDED FEEDBACK LOOP
    # =====================================================================
    ax.scatter([10.52], [3.78], s=18, facecolor=C_TEAL, edgecolor="none", zorder=9)
    _wire(ax, [(10.52, 3.78), (10.52, 2.78), (12.96, 2.78), (12.96, 2.22)], C_AMBER, lw=1.0, ls="--")

    # 1. Apical Voltage Integrator + Plateau Gate Waveform
    _draw_plateau_waveform(ax, 11.86, 1.47, 2.22, 0.75)
    ax.text(11.30, 1.93, r"$g_{\mathrm{plat}}$", fontsize=7.4, color=C_AMBER, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(11.30, 1.78, r"$\mathbf{q}_t(\mathbf{d}_t^{\mathrm{pl}})$", fontsize=7.0, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # 2. Three-Factor Trace Product (e_t x q_t)
    _arrow(ax, (11.86, 1.85), (10.71, 1.85), C_AMBER, lw=1.0, ls="--")
    _op_node(ax, 10.52, 1.85, r"$\otimes$", radius=0.185, fc=C_PLUM_LT, ec=C_PLUM, txt_color=C_PLUM, fontsize=9.0)
    ax.text(10.52, 1.62, r"$\eta \mathbf{q}_t \mathbf{e}_t^\top$", fontsize=7.4, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # Tap Phi_t cleanly down at x=6.08 -> y=2.33 (below title, above Milstein) -> straight into top of (x)
    ax.plot([6.08, 6.08], [3.38, 2.33], color=C_TEAL, lw=0.95, ls=":", zorder=6)
    _wire(ax, [(6.08, 2.33), (10.52, 2.33), (10.52, 2.045)], C_TEAL, lw=0.95, ls=":")
    ax.text(
        6.70,
        2.12,
        r"$\mathbf{e}_t(\boldsymbol{\Phi})$",
        fontsize=7.4,
        color=C_TEAL,
        ha="center",
        va="center",
        zorder=8,
    )

    # 3. Milstein-Magee Bounded Saturation Curve
    _arrow(ax, (10.335, 1.85), (9.46, 1.85), C_PLUM, lw=1.0, ls="--")
    _draw_milstein_curve(ax, 7.30, 1.47, 2.14, 0.75)

    # 4. Unit-Delay Register z^{-1} -> feedback UP in clean gutter at x=5.68
    _arrow(ax, (7.30, 1.85), (6.08, 1.85), C_CORAL, lw=1.05, ls="--")
    _rbox(ax, 5.28, 1.61, 0.80, 0.48, C_CORAL_LT, C_CORAL, lw=0.95, r=0.06, zorder=6)
    ax.text(5.68, 1.85, r"$z^{-1}$", fontsize=8.2, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=8)
    ax.text(5.16, 1.85, r"$t\!\to\!t\!+\!1$", fontsize=7.5, color=C_CORAL, fontweight="bold", ha="right", va="center", zorder=7)
    _wire(ax, [(5.68, 2.09), (5.68, 3.24), (6.42, 3.24)], C_CORAL, lw=1.05, ls="--")

    # =====================================================================
    # PANEL (b): SLEEK VISUAL STRIP FOR CELL-AUTONOMOUS CA-NEURALBTSP
    # =====================================================================
    _draw_panel_b_ca_strip(ax)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, dpi=240, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP Figure 1 IEEE architecture diagram.")
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
