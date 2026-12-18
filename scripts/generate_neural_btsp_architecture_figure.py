"""Generate genuine IEEE TNNLS Figure 1 neural architecture & circuit diagram.

Draws NeuralBTSP as a signal-processing and neural-circuit schematic (rather
than a box-and-arrow flowchart), including:
  - Multi-channel input telemetry waveforms x_t -> asinh compression curve
  - Stacked MLP tensor slabs + explicit 5x5 zero-diagonal LOO mask matrix M
  - Dual-population CA1 readouts (padlock-frozen W_base vs. plastic W_btsp(t))
    with explicit (-), (x), (+), sigmoid, and L2 circuit operator nodes
  - Closed-loop right-to-left apical dendritic feedback circuit featuring a
    leaky-voltage threshold waveform (V_d > theta_plat), three-factor trace
    product (e_t x q_t), bounded Milstein-Magee saturation curve, and z^{-1}
    unit-delay register feeding W_btsp(t+1)
  - Causal resolvent whitening and live anomaly-score trace s_t > tau_99.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "BTSP Inspired NN" / "figures"
SVG_PATH = FIG_DIR / "neural_btsp_architecture.svg"
PDF_PATH = FIG_DIR / "neural_btsp_architecture.pdf"

# Harmonious grayscale-safe editorial palette (Churkin Purple-Grey-Teal + Slate)
C_INK = "#1B2632"
C_SUB = "#4A5A6A"
C_SLATE = "#355C7D"
C_SLATE_LT = "#E8F0F6"
C_SLATE_MID = "#B7CDE0"
C_TEAL = "#2A7B80"
C_TEAL_LT = "#E9F5F5"
C_TEAL_MID = "#8BC2C4"
C_PLUM = "#6A408D"
C_PLUM_LT = "#F3ECF9"
C_PLUM_MID = "#BBA1D4"
C_AMBER = "#9A5B13"
C_AMBER_LT = "#FDF5E8"
C_CORAL = "#C0394D"
C_CORAL_LT = "#FDEFF2"
C_ZONE_EDGE = "#B9C5D1"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.25,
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
    lw: float = 1.6,
    ls: str = "-",
    zorder: int = 7,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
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
    lw: float = 1.6,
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
    radius: float = 0.21,
    fc: str = "#FFFFFF",
    ec: str = C_INK,
    txt_color: str = C_INK,
    fontsize: float = 15.0,
    zorder: int = 8,
) -> None:
    ax.add_patch(Circle((cx, cy), radius, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=zorder))
    ax.text(cx, cy, sym, fontsize=fontsize, color=txt_color, fontweight="bold", ha="center", va="center", zorder=zorder + 1)


def _draw_mlp_stack(
    ax: plt.Axes,
    x: float,
    cy: float,
    heights: tuple[float, ...],
    bar_w: float = 0.16,
    gap: float = 0.06,
    fc: str = C_SLATE_MID,
    ec: str = C_SLATE,
) -> float:
    """Draw stacked neural layer bars and return right-edge x coordinate."""
    cur_x = x
    for idx, h in enumerate(heights):
        shade = fc if idx % 2 == 0 else C_SLATE_LT
        _rbox(ax, cur_x, cy - h / 2.0, bar_w, h, shade, ec, lw=1.15, r=0.03, zorder=4)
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
    """Draw a visual weight-matrix / mask grid."""
    cw, ch = w / cols, h / rows
    rng = np.random.default_rng(7)
    for r in range(rows):
        for c in range(cols):
            rx = x + c * cw
            ry = y + (rows - 1 - r) * ch
            if zero_diag and r == c:
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor="#FFFFFF", edgecolor=ec, linewidth=0.7, zorder=4))
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + 0.02, ry + ch - 0.02], color=C_CORAL, linewidth=1.1, zorder=5)
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + ch - 0.02, ry + 0.02], color=C_CORAL, linewidth=1.1, zorder=5)
            else:
                fc = fc_hi if rng.random() > 0.42 else fc_lo
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor=fc, edgecolor=ec, linewidth=0.6, zorder=4))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=1.4, zorder=6))


def _draw_padlock(ax: plt.Axes, cx: float, cy: float, color: str = C_SLATE) -> None:
    """Draw a crisp minimalist padlock icon denoting frozen weights."""
    theta = np.linspace(0, np.pi, 24)
    ax.plot(cx + 0.065 * np.cos(theta), cy + 0.045 + 0.075 * np.sin(theta), color=color, linewidth=1.5, zorder=9)
    ax.add_patch(Rectangle((cx - 0.09, cy - 0.08), 0.18, 0.13, facecolor=color, edgecolor=color, linewidth=0.8, zorder=9))
    ax.add_patch(Circle((cx, cy - 0.015), 0.022, facecolor="#FFFFFF", edgecolor="none", zorder=10))


def _draw_mini_waveforms(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Draw 4 stacked multivariate telemetry sensor traces inside a clean frame."""
    _rbox(ax, x, y, w, h, "#FFFFFF", C_SLATE, lw=1.25, r=0.06, zorder=3)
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
        ax.plot(x + 0.06 + (w - 0.12) * t, base_y + tr * 0.26, color=col, linewidth=1.3, zorder=5)


def _draw_asinh_icon(ax: plt.Axes, cx: float, cy: float, size: float = 0.54) -> None:
    """Draw a compact transfer-function icon showing the smooth asinh curve."""
    half = size / 2.0
    _rbox(ax, cx - half, cy - half, size, size, "#FFFFFF", C_SLATE, lw=1.35, r=0.07, zorder=4)
    ax.plot([cx - half + 0.06, cx + half - 0.06], [cy, cy], color="#CBD5E1", lw=0.8, zorder=5)
    ax.plot([cx, cx], [cy - half + 0.06, cy + half - 0.06], color="#CBD5E1", lw=0.8, zorder=5)
    u = np.linspace(-3.5, 3.5, 60)
    v = np.arcsinh(u)
    v = v / np.max(np.abs(v))
    ax.plot(cx + (u / 3.5) * (half - 0.07), cy + v * (half - 0.08), color=C_SLATE, lw=1.9, zorder=6)


def _draw_plateau_waveform(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Draw apical leaky voltage V_d(t) crossing threshold theta_plat -> plateau pulse."""
    _rbox(ax, x, y, w, h, "#FFFFFF", C_AMBER, lw=1.3, r=0.07, zorder=3)
    t = np.linspace(0.0, 1.0, 100)
    vd = 0.14 + 0.12 * np.exp(-((t - 0.18) / 0.04) ** 2) + 0.58 / (1.0 + np.exp(-16.0 * (t - 0.48)))
    vd *= 1.0 - 0.25 / (1.0 + np.exp(-16.0 * (t - 0.85)))
    thr = 0.44
    px = x + 0.08 + (w - 0.16) * t
    py = y + 0.08 + (h - 0.18) * vd
    py_thr = y + 0.08 + (h - 0.18) * thr
    ax.fill_between(px, py_thr, py, where=(vd >= thr), facecolor=C_AMBER_LT, edgecolor="none", zorder=4)
    ax.plot([x + 0.07, x + w - 0.07], [py_thr, py_thr], color=C_CORAL, linestyle="--", linewidth=1.2, zorder=5)
    ax.plot(px, py, color=C_AMBER, linewidth=1.8, zorder=6)
    ax.text(x + 0.11, py_thr + 0.06, r"$\theta_{\mathrm{plat}}$", fontsize=14.1, color=C_CORAL, ha="left", va="bottom", zorder=7)
    ax.text(x + w - 0.09, y + 0.08, r"$V_d(t)$", fontsize=14.1, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)


def _draw_milstein_curve(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Draw bounded bidirectional saturation curve strictly inside [-W_max, +W_max]."""
    _rbox(ax, x, y, w, h, "#FFFFFF", C_CORAL, lw=1.3, r=0.07, zorder=3)
    cx, cy = x + w / 2.0, y + h / 2.0
    ax.plot([x + 0.08, x + w - 0.08], [cy, cy], color="#CBD5E1", lw=0.8, zorder=4)
    ax.plot([cx, cx], [y + 0.08, y + h - 0.08], color="#CBD5E1", lw=0.8, zorder=4)
    y_hi, y_lo = y + h - 0.14, y + 0.14
    ax.plot([x + 0.08, x + w - 0.08], [y_hi, y_hi], color=C_CORAL, ls="--", lw=1.1, zorder=5)
    ax.plot([x + 0.08, x + w - 0.08], [y_lo, y_lo], color=C_CORAL, ls="--", lw=1.1, zorder=5)
    z = np.linspace(-5.0, 5.0, 90)
    sat = z / (1.0 + np.abs(z))
    ax.plot(cx + (z / 5.0) * (w / 2.0 - 0.10), cy + sat * (h / 2.0 - 0.15), color=C_PLUM, lw=2.0, zorder=6)
    ax.text(x + 0.10, y_hi - 0.03, r"$+W_{\max}$", fontsize=14.1, color=C_CORAL, ha="left", va="top", zorder=7)
    ax.text(x + w - 0.08, y_lo + 0.02, r"$-W_{\max}$", fontsize=14.1, color=C_CORAL, ha="right", va="bottom", zorder=7)


def _draw_score_plot(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    """Draw live causal anomaly score s_t crossing threshold tau_99.5."""
    _rbox(ax, x, y, w, h, "#FFFFFF", C_INK, lw=1.3, r=0.07, zorder=3)
    t = np.linspace(0.0, 1.0, 100)
    s = 0.16 + 0.06 * np.sin(20 * t) ** 2 + 0.10 * np.exp(-((t - 0.34) / 0.08) ** 2)
    s += 0.68 * np.exp(-((t - 0.74) / 0.065) ** 2)
    thr = 0.48
    px = x + 0.08 + (w - 0.16) * t
    py = y + 0.08 + (h - 0.18) * s
    py_thr = y + 0.08 + (h - 0.18) * thr
    ax.fill_between(px, py_thr, py, where=(s >= thr), facecolor=C_CORAL_LT, edgecolor="none", zorder=4)
    ax.plot([x + 0.07, x + w - 0.07], [py_thr, py_thr], color=C_CORAL, ls="--", lw=1.3, zorder=5)
    ax.plot(px, py, color=C_INK, lw=1.8, zorder=6)
    peak_i = int(np.argmax(s))
    ax.scatter([px[peak_i]], [py[peak_i]], s=46, facecolor=C_CORAL, edgecolor="#FFFFFF", linewidth=1.0, zorder=8)
    ax.text(x + 0.10, py_thr + 0.05, r"$\tau_{99.5}$", fontsize=14.1, color=C_CORAL, fontweight="bold", ha="left", va="bottom", zorder=7)
    ax.text(x + 0.10, y + 0.08, r"$s_t$", fontsize=14.1, color=C_INK, fontweight="bold", ha="left", va="bottom", zorder=7)


def build_figure(preview_png: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 14.5,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(13.4, 6.5))
    ax.set_xlim(0.0, 13.4)
    ax.set_ylim(0.0, 6.5)
    ax.axis("off")

    # =====================================================================
    # SUBTLE DASHED ARCHITECTURAL ENCLOSURES (NO SWIMLANE FLOWCHART HEADERS)
    # =====================================================================
    _rbox(ax, 2.00, 2.74, 3.36, 2.94, "#F8FAFC", C_ZONE_EDGE, lw=1.1, r=0.12, ls="--", zorder=1)
    ax.text(2.14, 5.54, "Leave-One-Out Encoder (CA3)", fontsize=13.8, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 5.64, 2.74, 4.18, 3.24, "#F8FBFD", C_ZONE_EDGE, lw=1.1, r=0.12, ls="--", zorder=1)
    ax.text(5.78, 5.84, "Two-Population Readout (CA1)", fontsize=13.8, color=C_TEAL, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 10.14, 2.74, 3.12, 3.24, "#FBFBFD", C_ZONE_EDGE, lw=1.1, r=0.12, ls="--", zorder=1)
    ax.text(10.28, 5.84, "Causal Somatic Score", fontsize=13.8, color=C_INK, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 4.02, 0.78, 9.24, 1.66, "#FCF9FE", C_PLUM_MID, lw=1.15, r=0.12, ls="--", zorder=1)
    ax.text(4.18, 2.34, "Internal Apical Gate & Bounded Fast-Weight Loop (not scored)", fontsize=13.6, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=3)

    # =====================================================================
    # FAR LEFT: MULTI-CHANNEL WAVEFORMS & ASINH COMPRESSION
    # =====================================================================
    _draw_mini_waveforms(ax, 0.14, 3.92, 1.44, 1.24)
    ax.text(0.86, 5.33, r"Telemetry $\mathbf{x}_t$", fontsize=14.1, color=C_INK, fontweight="bold", ha="center", va="bottom", zorder=6)
    ax.text(0.86, 3.74, r"$\mathbb{R}^K$", fontsize=13.8, color=C_SUB, ha="center", va="top", zorder=6)

    _draw_asinh_icon(ax, 0.86, 3.12, size=0.58)
    ax.text(0.86, 2.72, r"$\operatorname{asinh}(\tilde{\mathbf{x}}_t)$", fontsize=13.8, color=C_SLATE, ha="center", va="top", zorder=6)
    _arrow(ax, (0.86, 3.92), (0.86, 3.41), C_SLATE, lw=1.5)

    # Target y_t splits: cleanly UP to y=4.10 into Node MLP AND up-and-over along y = 6.18 to Stabilized comparator
    _wire(ax, [(1.15, 3.12), (1.76, 3.12), (1.76, 4.10), (2.18, 4.10)], C_SLATE, lw=1.6)
    ax.scatter([1.76], [4.10], s=26, facecolor=C_SLATE, edgecolor="none", zorder=9)
    ax.text(1.48, 3.24, r"$\mathbf{y}_t$", fontsize=14.1, color=C_SLATE, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(1.76, 4.10), (1.76, 6.18), (7.94, 6.18), (7.94, 5.13)], C_SLATE, lw=1.55)
    ax.text(4.78, 6.26, r"compressed sensory target $\mathbf{y}_t \in \mathbb{R}^K$ (EC3)", fontsize=13.8, color=C_SLATE, ha="center", va="bottom", zorder=7)

    # =====================================================================
    # MODULE A: LEAVE-ONE-OUT CA3 ENCODER
    # =====================================================================
    # Node MLP stack
    x_after_node = _draw_mlp_stack(ax, 2.18, 4.10, (1.06, 0.84, 0.72), bar_w=0.14, gap=0.05)
    ax.text(2.44, 3.44, "Node\nMLP", fontsize=13.6, color=C_SLATE, ha="center", va="top", zorder=6)

    # 5x5 Zero-diagonal peer-mixing matrix M
    _arrow(ax, (x_after_node, 4.10), (3.08, 4.10), C_SLATE, lw=1.5)
    _draw_matrix_slab(ax, 3.10, 3.60, 0.96, 0.96, rows=5, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE, zero_diag=True)
    ax.text(3.58, 4.74, r"$\mathbf{M}_{kk}\!=\!0$", fontsize=13.8, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(3.58, 3.46, "LOO Mix", fontsize=13.6, color=C_INK, ha="center", va="top", zorder=6)
    ax.text(3.66, 3.04, r"($K\!=\!1$: lag EMA)", fontsize=13.2, color=C_SUB, ha="center", va="top", zorder=6)

    # CA3 MLP + RMS norm circle
    _arrow(ax, (4.06, 4.10), (4.30, 4.10), C_SLATE, lw=1.5)
    x_after_ca3 = _draw_mlp_stack(ax, 4.32, 4.10, (0.76, 0.96), bar_w=0.14, gap=0.05, fc=C_TEAL_MID, ec=C_TEAL)
    ax.text(4.49, 3.46, "CA3", fontsize=13.6, color=C_TEAL, ha="center", va="top", zorder=6)
    _arrow(ax, (x_after_ca3, 4.10), (4.82, 4.10), C_TEAL, lw=1.45)
    _op_node(ax, 5.03, 4.10, r"$\mathrm{N}$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=14.2)
    ax.text(5.03, 3.74, "RMS", fontsize=13.6, color=C_TEAL, ha="center", va="top", zorder=6)

    # Feature bus Phi_t -> Dual CA1 + down to eligibility trace
    _wire(ax, [(5.23, 4.10), (5.84, 4.10)], C_TEAL, lw=1.7)
    ax.text(5.50, 4.26, r"$\boldsymbol{\Phi}_t$", fontsize=14.2, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    # Branch up to W_base and down to W_btsp(t)
    _wire(ax, [(5.84, 4.10), (5.84, 4.92), (6.16, 4.92)], C_SLATE, lw=1.6)
    _wire(ax, [(5.84, 4.10), (5.84, 3.58), (6.16, 3.58)], C_PLUM, lw=1.6)
    ax.scatter([5.84], [4.10], s=30, facecolor=C_TEAL, edgecolor="none", zorder=9)

    # =====================================================================
    # MODULE B: TWO-POPULATION READOUT & SOMA COMPETITION
    # =====================================================================
    # Upper branch: Frozen Stabilized Matrix W_base
    _draw_matrix_slab(ax, 6.18, 4.54, 0.96, 0.76, rows=4, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE)
    _draw_padlock(ax, 7.08, 5.28, color=C_SLATE)
    ax.text(6.66, 4.42, r"$\mathbf{W}_{\mathrm{base}}$ (frozen)", fontsize=13.6, color=C_SLATE, fontweight="bold", ha="center", va="top", zorder=7)

    # Comparator (-): y_t - y_base = d_st
    _arrow(ax, (7.14, 4.92), (7.73, 4.92), C_SLATE, lw=1.55)
    _op_node(ax, 7.94, 4.92, r"$-$", radius=0.20, fc="#FFFFFF", ec=C_SLATE, txt_color=C_SLATE, fontsize=16.0)
    ax.text(8.18, 5.14, "+", fontsize=13.8, color=C_SLATE, fontweight="bold", ha="left", va="center", zorder=8)

    # Lower branch: Plastic Matrix W_btsp(t)
    _draw_matrix_slab(ax, 6.18, 3.20, 0.96, 0.76, rows=4, cols=5, fc_hi=C_PLUM_MID, fc_lo=C_PLUM_LT, ec=C_PLUM)
    ax.text(6.66, 3.08, r"$\mathbf{W}_{\mathrm{btsp}}(t)$", fontsize=13.8, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # Comparator (-): d_st - dy_pl = d_pl
    _arrow(ax, (7.14, 3.58), (7.73, 3.58), C_PLUM, lw=1.55)
    _op_node(ax, 7.94, 3.58, r"$-$", radius=0.20, fc="#FFFFFF", ec=C_PLUM, txt_color=C_PLUM, fontsize=16.0)
    _arrow(ax, (7.94, 4.72), (7.94, 3.78), C_SLATE, lw=1.5)
    ax.text(7.80, 4.25, r"$\mathbf{d}_t^{\mathrm{st}}$", fontsize=14.0, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=7)

    # Soma Competition Gate (sigma -> gamma_t) and Convex Mixer (+)
    _op_node(ax, 8.74, 4.25, r"$\sigma$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=15.5)
    ax.text(9.08, 4.46, r"$\gamma_t$", fontsize=14.0, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=8)
    _op_node(ax, 9.44, 4.25, r"$\oplus$", radius=0.21, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=16.0)
    ax.text(9.44, 3.86, "Soma", fontsize=13.6, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    # Route d_st and d_pl into both sigma gate and soma mixer
    _wire(ax, [(8.14, 4.92), (9.44, 4.92), (9.44, 4.46)], C_SLATE, lw=1.5)
    _wire(ax, [(8.74, 4.92), (8.74, 4.45)], C_SLATE, lw=1.35)
    _wire(ax, [(8.14, 3.58), (9.44, 3.58), (9.44, 4.04)], C_PLUM, lw=1.5)
    _wire(ax, [(8.74, 3.58), (8.74, 4.05)], C_PLUM, lw=1.35)
    _arrow(ax, (8.94, 4.25), (9.23, 4.25), C_TEAL, lw=1.5)
    ax.text(8.42, 3.36, r"$\mathbf{d}_t^{\mathrm{pl}}$", fontsize=14.0, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # =====================================================================
    # MODULE D: CAUSAL SOMATIC SCORE (RIGHT)
    # =====================================================================
    _arrow(ax, (9.65, 4.25), (10.30, 4.25), C_TEAL, lw=1.8)
    ax.text(9.97, 4.42, r"$\mathbf{d}_t^{\mathrm{eff}}$", fontsize=14.2, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)

    # Resolvent Whitening Matrix W_d
    _draw_matrix_slab(ax, 10.32, 3.89, 0.70, 0.70, rows=4, cols=4, fc_hi=C_TEAL_MID, fc_lo=C_TEAL_LT, ec=C_TEAL)
    ax.text(10.67, 3.74, r"$\mathbf{W}_d$", fontsize=14.0, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    # Norm node ||.||_2
    _arrow(ax, (11.02, 4.25), (11.30, 4.25), C_INK, lw=1.55)
    _op_node(ax, 11.52, 4.25, r"$\|\cdot\|$", radius=0.21, fc="#FFFFFF", ec=C_INK, txt_color=C_INK, fontsize=13.8)

    # Live Causal Score Trace s_t > tau_99.5
    _arrow(ax, (11.73, 4.25), (11.96, 4.25), C_INK, lw=1.55)
    _draw_score_plot(ax, 11.98, 3.54, 1.16, 1.38)
    ax.text(12.56, 5.05, "Alert Score", fontsize=13.8, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(12.56, 3.38, r"$\mathcal{X}_{\mathrm{cal}}$ cutoff", fontsize=13.6, color=C_SUB, ha="center", va="top", zorder=6)

    # =====================================================================
    # MODULE C: RIGHT-TO-LEFT APICAL GATE & BOUNDED FEEDBACK LOOP
    # =====================================================================
    # Tap d_eff downward cleanly from x = 9.97 into Apical Integrator Waveform
    ax.scatter([9.97], [4.25], s=32, facecolor=C_TEAL, edgecolor="none", zorder=9)
    _wire(ax, [(9.97, 4.25), (9.97, 2.58), (11.96, 2.58), (11.96, 2.02)], C_AMBER, lw=1.6, ls="--")

    # 1. Apical Voltage Integrator + Plateau Gate Waveform (right side of feedback loop)
    _draw_plateau_waveform(ax, 10.94, 0.96, 2.12, 1.06)
    ax.text(10.64, 1.62, r"$g_{\mathrm{plat}}$", fontsize=14.0, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)

    # 2. Three-Factor Trace Product (e_t x q_t)
    _arrow(ax, (10.94, 1.48), (9.94, 1.48), C_AMBER, lw=1.6, ls="--")
    _op_node(ax, 9.72, 1.48, r"$\otimes$", radius=0.22, fc=C_PLUM_LT, ec=C_PLUM, txt_color=C_PLUM, fontsize=16.5)
    ax.text(9.72, 1.12, r"$\eta \mathbf{q}_t \mathbf{e}_t^\top$", fontsize=14.0, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # Tap Phi_t into eligibility trace e_t -> (x) junction
    ax.plot([5.84, 5.84], [3.58, 2.58], color=C_TEAL, lw=1.35, ls=":", zorder=6)
    _wire(ax, [(5.84, 2.58), (9.72, 2.58), (9.72, 1.70)], C_TEAL, lw=1.35, ls=":")
    ax.text(8.76, 2.56, r"$\mathbf{e}_t(\boldsymbol{\Phi})$", fontsize=13.8, color=C_TEAL, ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none"), zorder=8)

    # 3. Milstein-Magee Bounded Saturation Curve (middle-left of feedback loop)
    _arrow(ax, (9.50, 1.48), (8.72, 1.48), C_PLUM, lw=1.6, ls="--")
    _draw_milstein_curve(ax, 6.72, 0.96, 1.98, 1.06)

    # 4. Unit-Delay Register z^{-1} -> feedback UP into W_btsp(t)
    _arrow(ax, (6.72, 1.48), (5.92, 1.48), C_CORAL, lw=1.65, ls="--")
    _rbox(ax, 5.14, 1.18, 0.78, 0.60, C_CORAL_LT, C_CORAL, lw=1.5, r=0.06, zorder=6)
    ax.text(5.53, 1.48, r"$z^{-1}$", fontsize=14.8, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=8)
    ax.text(4.60, 1.48, r"$t\!\to\!t\!+\!1$", fontsize=13.6, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=7)
    _wire(ax, [(5.53, 1.78), (5.53, 3.36), (6.18, 3.36)], C_CORAL, lw=1.7, ls="--")

    # =====================================================================
    # SUBTLE BOTTOM TWO-PHASE META-LEARNING LEGEND BAR
    # =====================================================================
    _rbox(ax, 0.14, 0.08, 13.12, 0.52, "#F6F8FA", C_ZONE_EDGE, lw=1.0, r=0.07, zorder=2)
    ax.plot([0.34, 0.80], [0.34, 0.34], color=C_SLATE, lw=2.2, zorder=5)
    ax.text(0.92, 0.34, r"Phase 1: Offline fit of CA3 & $\mathbf{W}_{\mathrm{base}}$ on $\mathcal{X}_{\mathrm{tr}}$ (frozen)", fontsize=13.2, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([6.28, 6.74], [0.34, 0.34], color=C_CORAL, lw=2.2, ls="--", zorder=5)
    ax.text(6.86, 0.34, r"Phase 2: Meta-learn $(\lambda_d,\lambda_p,\lambda_e,\eta,\theta_{\mathrm{plat}},\rho)$ on $\mathcal{X}_{\mathrm{sel}},\mathcal{X}_q$", fontsize=13.2, color=C_INK, ha="left", va="center", zorder=6)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.05)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP Figure 1 IEEE architecture diagram.")
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
