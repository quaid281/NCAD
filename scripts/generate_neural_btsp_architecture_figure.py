#!/usr/bin/env python3
"""Generate publication-grade IEEE TNNLS Figure 1 architecture & circuit diagram.

Draws a compact, full-width (7.16 in native IEEE two-column) pure-vector figure:
  (a) Two-Population NeuralBTSP Signal-Flow Circuit:
      - Multi-channel telemetry x_t -> asinh compression -> zero-diagonal LOO CA3
        encoder (M_kk = 0) -> competing frozen W_base and plastic W_btsp(t)
        readouts -> causal resolvent whitening W_d -> alert score s_t > tau_99.5.
      - Isolated right-to-left apical dendritic gate & Milstein-Magee bounded
        [-W_max, +W_max] fast-weight feedback loop with unit delay z^{-1}.
      - Compact two-phase meta-learning legend seated in the lower-left niche.
  (b) Global NeuralBTSP vs. Cell-Autonomous Scale-Adaptive CA-NeuralBTSP:
      - Visual circuit contrast across the three localized modules: somatic
        competition (gamma_t vs. gamma_{t,k}), scale-adaptive apical threshold
        (theta_plat vs. theta_k = softplus(alpha_{theta,k}) * sigma_{nom,k}),
        and plasticity rate (scalar ReLU eta vs. per-channel sigmoid eta_k).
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
    lw: float = 0.85,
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
    radius: float = 0.21,
    fc: str = "#FFFFFF",
    ec: str = C_INK,
    txt_color: str = C_INK,
    fontsize: float = 8.2,
    zorder: int = 8,
) -> None:
    ax.add_patch(Circle((cx, cy), radius, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=zorder))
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
    bar_w: float = 0.15,
    gap: float = 0.055,
    fc: str = C_SLATE_MID,
    ec: str = C_SLATE,
) -> float:
    cur_x = x
    for idx, h in enumerate(heights):
        shade = fc if idx % 2 == 0 else C_SLATE_LT
        _rbox(ax, cur_x, cy - h / 2.0, bar_w, h, shade, ec, lw=0.8, r=0.03, zorder=4)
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
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor="#FFFFFF", edgecolor=ec, linewidth=0.45, zorder=4))
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + 0.02, ry + ch - 0.02], color=C_CORAL, lw=0.75, zorder=5)
                ax.plot([rx + 0.02, rx + cw - 0.02], [ry + ch - 0.02, ry + 0.02], color=C_CORAL, lw=0.75, zorder=5)
            else:
                fc = fc_hi if rng.random() > 0.42 else fc_lo
                ax.add_patch(Rectangle((rx, ry), cw, ch, facecolor=fc, edgecolor=ec, linewidth=0.4, zorder=4))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ec, linewidth=0.9, zorder=6))


def _draw_padlock(ax: plt.Axes, cx: float, cy: float, color: str = C_SLATE) -> None:
    theta = np.linspace(0, np.pi, 24)
    ax.plot(cx + 0.065 * np.cos(theta), cy + 0.045 + 0.075 * np.sin(theta), color=color, lw=1.0, zorder=9)
    ax.add_patch(Rectangle((cx - 0.09, cy - 0.08), 0.18, 0.13, facecolor=color, edgecolor=color, lw=0.5, zorder=9))
    ax.add_patch(Circle((cx, cy - 0.015), 0.022, facecolor="#FFFFFF", edgecolor="none", zorder=10))


def _draw_mini_waveforms(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_SLATE, lw=0.85, r=0.06, zorder=3)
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
    _rbox(ax, cx - half, cy - half, size, size, "#FFFFFF", C_SLATE, lw=0.9, r=0.06, zorder=4)
    ax.plot([cx - half + 0.05, cx + half - 0.05], [cy, cy], color="#CBD5E1", lw=0.55, zorder=5)
    ax.plot([cx, cx], [cy - half + 0.05, cy + half - 0.05], color="#CBD5E1", lw=0.55, zorder=5)
    u = np.linspace(-3.5, 3.5, 60)
    v = np.arcsinh(u) / np.max(np.abs(np.arcsinh(u)))
    ax.plot(cx + (u / 3.5) * (half - 0.06), cy + v * (half - 0.07), color=C_SLATE, lw=1.25, zorder=6)


def _draw_plateau_waveform(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_AMBER, lw=0.9, r=0.07, zorder=3)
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
    ax.text(x + w - 0.09, y + 0.06, r"$V_d(t)$", fontsize=7.6, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)


def _draw_milstein_curve(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_CORAL, lw=0.9, r=0.07, zorder=3)
    cx, cy = x + w / 2.0, y + h / 2.0
    ax.plot([x + 0.08, x + w - 0.08], [cy, cy], color="#CBD5E1", lw=0.55, zorder=4)
    ax.plot([cx, cx], [y + 0.07, y + h - 0.07], color="#CBD5E1", lw=0.55, zorder=4)
    y_hi, y_lo = y + h - 0.11, y + 0.11
    ax.plot([x + 0.08, x + w - 0.08], [y_hi, y_hi], color=C_CORAL, ls="--", lw=0.8, zorder=5)
    ax.plot([x + 0.08, x + w - 0.08], [y_lo, y_lo], color=C_CORAL, ls="--", lw=0.8, zorder=5)
    z = np.linspace(-5.0, 5.0, 90)
    sat = z / (1.0 + np.abs(z))
    ax.plot(cx + (z / 5.0) * (w / 2.0 - 0.10), cy + sat * (h / 2.0 - 0.13), color=C_PLUM, lw=1.35, zorder=6)
    ax.text(x + 0.10, y_hi - 0.02, r"$+W_{\max}$", fontsize=7.6, color=C_CORAL, ha="left", va="top", zorder=7)
    ax.text(x + w - 0.08, y_lo + 0.02, r"$-W_{\max}$", fontsize=7.6, color=C_CORAL, ha="right", va="bottom", zorder=7)


def _draw_score_plot(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    _rbox(ax, x, y, w, h, "#FFFFFF", C_INK, lw=0.9, r=0.07, zorder=3)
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
    ax.text(x + 0.09, y + 0.06, r"$s_t$", fontsize=7.6, color=C_INK, fontweight="bold", ha="left", va="bottom", zorder=7)


def _draw_panel_b_ca_comparison(ax: plt.Axes) -> None:
    """Draw Panel (b): Global NeuralBTSP vs. Scale-Adaptive CA-NeuralBTSP."""
    _rbox(ax, 0.06, 0.04, 14.20, 1.94, "#FAFBFC", C_PLUM_MID, lw=0.9, r=0.10, ls="-", zorder=1)
    ax.text(
        0.20,
        1.89,
        "(b) Global NeuralBTSP vs. Cell-Autonomous Scale-Adaptive CA-NeuralBTSP",
        fontsize=8.2,
        color=C_PLUM,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=3,
    )
    ax.text(
        14.12,
        1.89,
        r"(shared CA3, $\mathbf{W}_{\mathrm{base}}$, $[-W_{\max}, +W_{\max}]$ bounds, $\mathbf{W}_d$)",
        fontsize=7.6,
        color=C_SUB,
        ha="right",
        va="top",
        zorder=3,
    )

    card_y, card_h = 0.13, 1.44
    cards = [
        (0.18, 4.48, "1. Somatic Competition"),
        (4.80, 4.86, "2. Apical Plateau Threshold"),
        (9.80, 4.34, "3. Plasticity Rate Activation"),
    ]
    for cx, cw, title in cards:
        _rbox(ax, cx, card_y, cw, card_h, "#FFFFFF", C_ZONE_EDGE, lw=0.75, r=0.07, zorder=2)
        ax.text(cx + 0.12, card_y + card_h - 0.07, title, fontsize=7.7, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)

    # --- Sub-card 1: Global scalar gamma_t vs CA per-channel gamma_{t,k} ---
    for k in range(3):
        ky = 1.15 - k * 0.12
        ax.plot([0.28, 0.68], [ky, 1.03], color=C_SLATE, lw=0.75, zorder=4)
    _op_node(ax, 0.84, 1.03, r"$\gamma_t$", radius=0.16, fc=C_SLATE_LT, ec=C_SLATE, txt_color=C_SLATE, fontsize=7.5)
    _arrow(ax, (1.00, 1.03), (1.26, 1.03), C_SLATE, lw=0.8)

    # Clean vector gate block for per-channel gamma_{t,k} (zero text/line collision)
    _rbox(ax, 0.60, 0.25, 0.46, 0.44, C_PLUM_LT, C_PLUM, lw=0.8, r=0.05, zorder=5)
    ax.text(0.83, 0.47, r"$\gamma_{t,k}$", fontsize=7.6, color=C_PLUM, fontweight="bold", ha="center", va="center", zorder=6)
    for k in range(3):
        ky = 0.60 - k * 0.13
        ax.plot([0.28, 0.60], [ky, ky], color=C_PLUM, lw=0.75, zorder=4)
        _arrow(ax, (1.06, ky), (1.28, ky), C_PLUM, lw=0.75)

    ax.text(1.38, 1.21, "Global (scalar):", fontsize=7.5, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(1.38, 0.96, r"$\gamma_t\!=\!\sigma(6(\|\mathbf{d}_t^{\mathrm{st}}\|_2^2 - \|\mathbf{d}_t^{\mathrm{pl}}\|_2^2))$", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)
    ax.text(1.38, 0.66, "CA (per-channel, decoupled):", fontsize=7.5, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(1.38, 0.42, r"$\gamma_{t,k}\!=\!\sigma(6((d_{t,k}^{\mathrm{st}})^2 - (d_{t,k}^{\mathrm{pl}})^2))$", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)

    # --- Sub-card 2: Scalar theta_plat vs Scale-Adaptive theta_k ~ sigma_{nom,k} ---
    bx0, by0, bw, bh = 4.94, 0.24, 1.14, 0.94
    _rbox(ax, bx0, by0, bw, bh, "#F8FAFC", C_ZONE_EDGE, lw=0.65, r=0.04, zorder=3)
    bar_hs = [0.20, 0.66, 0.40]
    bar_xs = [bx0 + 0.13, bx0 + 0.47, bx0 + 0.81]
    bar_w = 0.20
    for bx, h_val in zip(bar_xs, bar_hs):
        ax.add_patch(Rectangle((bx, by0 + 0.05), bar_w, h_val, facecolor=C_TEAL_MID, edgecolor=C_TEAL, lw=0.6, zorder=4))
        th_y = by0 + 0.05 + h_val * 0.82
        ax.plot([bx - 0.03, bx + bar_w + 0.03], [th_y, th_y], color=C_PLUM, lw=1.4, zorder=6)
    ax.plot([bx0 + 0.06, bx0 + bw - 0.06], [by0 + 0.50, by0 + 0.50], color=C_CORAL, ls="--", lw=1.0, zorder=5)
    ax.text(bx0 + 0.07, by0 + 0.54, r"$\theta_{\mathrm{plat}}$", fontsize=7.5, color=C_CORAL, ha="left", va="bottom", zorder=7)
    ax.text(bx0 + bw - 0.06, by0 + 0.77, r"$\theta_k$", fontsize=7.5, color=C_PLUM, fontweight="bold", ha="right", va="bottom", zorder=7)

    ax.text(6.20, 1.21, "Global (fixed raw scale):", fontsize=7.5, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(6.20, 0.97, r"$\theta_{\mathrm{plat}}$ on RMS $\sqrt{\|\mathbf{V}_d\|_2^2 / K}$", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)
    ax.text(6.20, 0.66, r"CA (scale-adaptive, on $|V_{d,k}|$):", fontsize=7.5, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(6.20, 0.41, r"$\theta_k\!=\!\mathrm{softplus}(\alpha_{\theta,k})\,\sigma_{\mathrm{nom},k}$", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)

    # --- Sub-card 3: Scalar ReLU eta vs Per-Channel Sigmoid eta_k ---
    px0, py0, pw, ph = 9.94, 0.24, 1.08, 0.94
    _rbox(ax, px0, py0, pw, ph, "#F8FAFC", C_ZONE_EDGE, lw=0.65, r=0.04, zorder=3)
    ax.plot([px0 + 0.06, px0 + pw - 0.06], [py0 + 0.15, py0 + 0.15], color="#CBD5E1", lw=0.55, zorder=4)
    ax.plot([px0 + pw * 0.34, px0 + pw * 0.34], [py0 + 0.07, py0 + ph - 0.07], color="#CBD5E1", lw=0.55, zorder=4)
    u = np.linspace(-1.7, 3.3, 80)
    ux = px0 + 0.07 + ((u + 1.7) / 5.0) * (pw - 0.14)
    y_relu = np.minimum(0.92, np.maximum(0.0, u / 1.55))
    y_sig = 0.92 / (1.0 + np.exp(-2.1 * u))
    ax.plot(ux, py0 + 0.15 + y_relu * (ph - 0.25), color=C_SLATE, ls="--", lw=1.15, zorder=5)
    ax.plot(ux, py0 + 0.15 + y_sig * (ph - 0.25), color=C_PLUM, lw=1.35, zorder=6)
    ax.text(px0 + 0.08, py0 + ph - 0.08, r"$\sigma$", fontsize=7.8, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=7)
    ax.text(px0 + pw - 0.04, py0 + 0.17, "ReLU", fontsize=7.5, color=C_SLATE, ha="right", va="bottom", zorder=7)

    ax.text(11.14, 1.21, "Global (scalar ReLU):", fontsize=7.5, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(11.14, 0.97, r"$\eta\!=\!\mathrm{ReLU}(\alpha_\eta)\!\geq\!0$ (zero-stop)", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)
    ax.text(11.14, 0.66, "CA (per-channel sigmoid):", fontsize=7.5, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(11.14, 0.42, r"$\eta_k\!=\!0.95\,\sigma(\alpha_{\eta,k})\!\in\!(0, 0.95)$", fontsize=7.5, color=C_INK, ha="left", va="top", zorder=4)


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

    # Native IEEE two-column width (7.16 in), compact height (3.11 in); 1 data unit = 0.5 in
    fig, ax = plt.subplots(figsize=(7.16, 3.11))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0.0, 14.32)
    ax.set_ylim(0.0, 6.22)
    ax.axis("off")

    # =====================================================================
    # PANEL (a) TITLE + ENCLOSURES
    # =====================================================================
    ax.text(
        0.08,
        6.18,
        "(a) Two-Population NeuralBTSP Signal-Flow Circuit",
        fontsize=8.3,
        color=C_INK,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=6,
    )

    _rbox(ax, 2.02, 3.64, 3.54, 2.16, "#F8FAFC", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(2.14, 5.72, "Leave-One-Out Encoder (CA3)", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 5.78, 3.64, 4.58, 2.16, "#F8FBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(5.88, 5.72, "Two-Pop. Readout (CA1)", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 10.64, 3.64, 3.62, 2.16, "#FBFBFD", C_ZONE_EDGE, lw=0.75, r=0.10, ls="--", zorder=1)
    ax.text(10.76, 5.72, "Causal Somatic Score", fontsize=7.8, color=C_INK, fontweight="bold", ha="left", va="top", zorder=3)

    _rbox(ax, 4.24, 2.10, 10.02, 1.32, "#FCF9FE", C_PLUM_MID, lw=0.8, r=0.10, ls="--", zorder=1)
    ax.text(5.86, 3.35, "Internal Apical Gate & Fast-Weight Loop", fontsize=7.6, color=C_PLUM, fontweight="bold", ha="left", va="top", zorder=3)
    ax.text(14.12, 3.35, "(not scored)", fontsize=7.5, color=C_PLUM, ha="right", va="top", zorder=3)

    # Compact two-phase legend nested cleanly in the lower-left space
    _rbox(ax, 0.06, 2.10, 4.00, 1.32, "#F6F8FA", C_ZONE_EDGE, lw=0.75, r=0.08, zorder=2)
    ax.text(0.18, 3.34, "Two-Phase Meta-Learning", fontsize=7.7, color=C_INK, fontweight="bold", ha="left", va="top", zorder=4)
    ax.plot([0.18, 0.56], [2.94, 2.94], color=C_SLATE, lw=1.4, zorder=5)
    ax.text(0.64, 2.94, r"Phase 1: CA3 & $\mathbf{W}_{\mathrm{base}}$ on $\mathcal{X}_{\mathrm{tr}}$ (frozen)", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([0.18, 0.56], [2.62, 2.62], color=C_CORAL, lw=1.4, ls="--", zorder=5)
    ax.text(0.64, 2.62, r"Phase 2: BPTT $(\lambda,\eta,\theta,\rho)$ on $\mathcal{X}_{\mathrm{sel}},\mathcal{X}_q$", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=6)
    ax.plot([0.18, 0.56], [2.30, 2.30], color=C_TEAL, lw=1.3, ls=":", zorder=5)
    ax.text(0.64, 2.30, r"Eligibility trace $\mathbf{e}_t(\boldsymbol{\Phi})$ (causal)", fontsize=7.5, color=C_SUB, ha="left", va="center", zorder=6)

    # =====================================================================
    # FAR LEFT: MULTI-CHANNEL WAVEFORMS & ASINH COMPRESSION
    # =====================================================================
    _draw_mini_waveforms(ax, 0.08, 4.68, 1.44, 0.92)
    ax.text(0.80, 5.66, r"Telemetry $\mathbf{x}_t$", fontsize=7.8, color=C_INK, fontweight="bold", ha="center", va="bottom", zorder=6)
    ax.text(0.56, 4.48, r"$\mathbb{R}^K$", fontsize=7.5, color=C_SUB, ha="right", va="center", zorder=6)

    _draw_asinh_icon(ax, 0.80, 4.02, size=0.52)
    ax.text(0.80, 3.71, r"$\operatorname{asinh}(\tilde{\mathbf{x}}_t)$", fontsize=7.6, color=C_SLATE, ha="center", va="top", zorder=6)
    _arrow(ax, (0.80, 4.68), (0.80, 4.28), C_SLATE, lw=0.95)

    # Target y_t splits into Node MLP and up-and-over along y = 5.96 to Stabilized comparator (clear of title)
    _wire(ax, [(1.06, 4.02), (1.74, 4.02), (1.74, 4.64), (2.18, 4.64)], C_SLATE, lw=1.0)
    ax.scatter([1.74], [4.64], s=14, facecolor=C_SLATE, edgecolor="none", zorder=9)
    ax.text(1.42, 4.10, r"$\mathbf{y}_t$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(1.74, 4.64), (1.74, 5.97), (8.48, 5.97), (8.48, 5.31)], C_SLATE, lw=0.95)
    ax.text(8.68, 5.98, r"compressed sensory target $\mathbf{y}_t \in \mathbb{R}^K$ (EC3)", fontsize=7.6, color=C_SLATE, ha="left", va="bottom", zorder=7)

    # =====================================================================
    # MODULE A: LEAVE-ONE-OUT CA3 ENCODER
    # =====================================================================
    x_after_node = _draw_mlp_stack(ax, 2.20, 4.64, (0.94, 0.76, 0.64), bar_w=0.14, gap=0.05)
    ax.text(2.46, 4.10, "Node\nMLP", fontsize=7.5, color=C_SLATE, ha="center", va="top", zorder=6)

    _arrow(ax, (x_after_node, 4.64), (3.10, 4.64), C_SLATE, lw=0.95)
    _draw_matrix_slab(ax, 3.12, 4.20, 0.88, 0.88, rows=5, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE, zero_diag=True)
    ax.text(3.56, 5.14, r"$\mathbf{M}_{kk}\!=\!0$", fontsize=7.7, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(3.56, 4.12, "LOO Mix", fontsize=7.5, color=C_INK, ha="center", va="top", zorder=6)
    ax.text(3.58, 3.86, r"($K\!=\!1$: lag EMA)", fontsize=7.5, color=C_SUB, ha="center", va="top", zorder=6)

    _arrow(ax, (4.00, 4.64), (4.26, 4.64), C_SLATE, lw=0.95)
    x_after_ca3 = _draw_mlp_stack(ax, 4.28, 4.64, (0.68, 0.86), bar_w=0.14, gap=0.05, fc=C_TEAL_MID, ec=C_TEAL)
    ax.text(4.45, 4.12, "CA3", fontsize=7.5, color=C_TEAL, ha="center", va="top", zorder=6)
    _arrow(ax, (x_after_ca3, 4.64), (4.86, 4.64), C_TEAL, lw=0.95)
    _op_node(ax, 5.07, 4.64, r"$\mathrm{N}$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.0)
    ax.text(5.07, 4.36, "RMS", fontsize=7.5, color=C_TEAL, ha="center", va="top", zorder=6)

    # Feature bus Phi_t -> Dual CA1 + down to eligibility trace
    _wire(ax, [(5.27, 4.64), (6.08, 4.64)], C_TEAL, lw=1.05)
    ax.text(5.66, 4.76, r"$\boldsymbol{\Phi}_t$", fontsize=8.0, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    _wire(ax, [(6.08, 4.64), (6.08, 5.12), (6.40, 5.12)], C_SLATE, lw=1.0)
    _wire(ax, [(6.08, 4.64), (6.08, 4.22), (6.40, 4.22)], C_PLUM, lw=1.0)
    ax.scatter([6.08], [4.64], s=16, facecolor=C_TEAL, edgecolor="none", zorder=9)

    # =====================================================================
    # MODULE B: TWO-POPULATION READOUT & SOMA COMPETITION
    # =====================================================================
    _draw_matrix_slab(ax, 6.42, 4.83, 0.94, 0.58, rows=4, cols=5, fc_hi=C_SLATE_MID, fc_lo=C_SLATE_LT, ec=C_SLATE)
    _draw_padlock(ax, 7.30, 5.41, color=C_SLATE)
    ax.text(6.89, 4.77, r"$\mathbf{W}_{\mathrm{base}}$ (frozen)", fontsize=7.5, color=C_SLATE, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 5.12), (8.28, 5.12), C_SLATE, lw=0.95)
    _op_node(ax, 8.48, 5.12, r"$-$", radius=0.19, fc="#FFFFFF", ec=C_SLATE, txt_color=C_SLATE, fontsize=9.0)
    ax.text(8.70, 5.31, "+", fontsize=7.6, color=C_SLATE, fontweight="bold", ha="left", va="center", zorder=8)

    _draw_matrix_slab(ax, 6.42, 3.92, 0.94, 0.58, rows=4, cols=5, fc_hi=C_PLUM_MID, fc_lo=C_PLUM_LT, ec=C_PLUM)
    ax.text(6.89, 3.86, r"$\mathbf{W}_{\mathrm{btsp}}(t)$", fontsize=7.6, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (7.36, 4.22), (8.28, 4.22), C_PLUM, lw=0.95)
    _op_node(ax, 8.48, 4.22, r"$-$", radius=0.19, fc="#FFFFFF", ec=C_PLUM, txt_color=C_PLUM, fontsize=9.0)
    _arrow(ax, (8.48, 4.93), (8.48, 4.41), C_SLATE, lw=0.95)
    ax.text(8.34, 4.67, r"$\mathbf{d}_t^{\mathrm{st}}$", fontsize=7.8, color=C_SLATE, fontweight="bold", ha="right", va="center", zorder=7)

    # Soma competition gate & convex mixer
    _op_node(ax, 9.26, 4.67, r"$\sigma$", radius=0.19, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=8.8)
    ax.text(9.60, 4.82, r"$\gamma_t$", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=8)
    _op_node(ax, 9.98, 4.67, r"$\oplus$", radius=0.20, fc=C_TEAL_LT, ec=C_TEAL, txt_color=C_TEAL, fontsize=9.2)
    ax.text(9.98, 3.94, "Soma", fontsize=7.5, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _wire(ax, [(8.67, 5.12), (9.98, 5.12), (9.98, 4.87)], C_SLATE, lw=0.95)
    _wire(ax, [(9.26, 5.12), (9.26, 4.86)], C_SLATE, lw=0.85)
    _wire(ax, [(8.67, 4.22), (9.98, 4.22), (9.98, 4.47)], C_PLUM, lw=0.95)
    _wire(ax, [(9.26, 4.22), (9.26, 4.48)], C_PLUM, lw=0.85)
    _arrow(ax, (9.45, 4.67), (9.78, 4.67), C_TEAL, lw=0.95)
    ax.text(8.92, 4.08, r"$\mathbf{d}_t^{\mathrm{pl}}$", fontsize=7.8, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # =====================================================================
    # MODULE D: CAUSAL SOMATIC SCORE (RIGHT)
    # =====================================================================
    _arrow(ax, (10.18, 4.67), (10.86, 4.67), C_TEAL, lw=1.15)
    ax.text(10.52, 4.81, r"$\mathbf{d}_t^{\mathrm{eff}}$", fontsize=7.9, color=C_TEAL, fontweight="bold", ha="center", va="bottom", zorder=7)

    _draw_matrix_slab(ax, 10.88, 4.33, 0.68, 0.68, rows=4, cols=4, fc_hi=C_TEAL_MID, fc_lo=C_TEAL_LT, ec=C_TEAL)
    ax.text(11.22, 4.22, r"$\mathbf{W}_d$", fontsize=7.8, color=C_TEAL, fontweight="bold", ha="center", va="top", zorder=7)

    _arrow(ax, (11.56, 4.67), (11.86, 4.67), C_INK, lw=1.0)
    _op_node(ax, 12.08, 4.67, r"$\|\cdot\|$", radius=0.20, fc="#FFFFFF", ec=C_INK, txt_color=C_INK, fontsize=7.8)

    _arrow(ax, (12.28, 4.67), (12.56, 4.67), C_INK, lw=1.0)
    _draw_score_plot(ax, 12.58, 4.10, 1.48, 1.12)
    ax.text(13.32, 5.28, "Alert Score", fontsize=7.7, color=C_CORAL, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.text(13.32, 4.00, r"$\mathcal{X}_{\mathrm{cal}}$ cutoff", fontsize=7.5, color=C_SUB, ha="center", va="top", zorder=6)

    # =====================================================================
    # MODULE C: RIGHT-TO-LEFT APICAL GATE & BOUNDED FEEDBACK LOOP
    # =====================================================================
    ax.scatter([10.52], [4.67], s=18, facecolor=C_TEAL, edgecolor="none", zorder=9)
    _wire(ax, [(10.52, 4.67), (10.52, 3.56), (12.44, 3.56), (12.44, 3.10)], C_AMBER, lw=1.0, ls="--")

    # 1. Apical Voltage Integrator + Plateau Gate Waveform
    _draw_plateau_waveform(ax, 11.86, 2.22, 2.22, 0.88)
    ax.text(11.68, 2.72, r"$g_{\mathrm{plat}}$", fontsize=7.7, color=C_AMBER, fontweight="bold", ha="right", va="bottom", zorder=7)

    # 2. Three-Factor Trace Product (e_t x q_t)
    _arrow(ax, (11.86, 2.66), (10.74, 2.66), C_AMBER, lw=1.0, ls="--")
    _op_node(ax, 10.52, 2.66, r"$\otimes$", radius=0.20, fc=C_PLUM_LT, ec=C_PLUM, txt_color=C_PLUM, fontsize=9.2)
    ax.text(10.52, 2.40, r"$\eta \mathbf{q}_t \mathbf{e}_t^\top$", fontsize=7.7, color=C_PLUM, fontweight="bold", ha="center", va="top", zorder=7)

    # Tap Phi_t cleanly down at x=6.08 -> y=3.48 -> x=10.52 (past title!) -> down into (x)
    ax.plot([6.08, 6.08], [4.22, 3.48], color=C_TEAL, lw=0.9, ls=":", zorder=6)
    _wire(ax, [(6.08, 3.48), (10.52, 3.48), (10.52, 2.86)], C_TEAL, lw=0.9, ls=":")
    ax.text(
        8.68,
        3.51,
        r"$\mathbf{e}_t(\boldsymbol{\Phi})$",
        fontsize=7.6,
        color=C_TEAL,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.05", "fc": "#FFFFFF", "ec": "none"},
        zorder=8,
    )

    # 3. Milstein-Magee Bounded Saturation Curve
    _arrow(ax, (10.32, 2.66), (9.46, 2.66), C_PLUM, lw=1.0, ls="--")
    _draw_milstein_curve(ax, 7.30, 2.22, 2.14, 0.88)

    # 4. Unit-Delay Register z^{-1} -> feedback UP in the clean gutter at x=5.68 (zero text crossing)
    _arrow(ax, (7.30, 2.66), (6.08, 2.66), C_CORAL, lw=1.05, ls="--")
    _rbox(ax, 5.28, 2.40, 0.80, 0.52, C_CORAL_LT, C_CORAL, lw=0.95, r=0.06, zorder=6)
    ax.text(5.68, 2.66, r"$z^{-1}$", fontsize=8.2, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=8)
    ax.text(5.16, 2.66, r"$t\!\to\!t\!+\!1$", fontsize=7.6, color=C_CORAL, fontweight="bold", ha="right", va="center", zorder=7)
    _wire(ax, [(5.68, 2.92), (5.68, 4.02), (6.42, 4.02)], C_CORAL, lw=1.05, ls="--")

    # =====================================================================
    # PANEL (b): GLOBAL VS CELL-AUTONOMOUS SCALE-ADAPTIVE CA-NEURALBTSP
    # =====================================================================
    _draw_panel_b_ca_comparison(ax)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, dpi=220, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP Figure 1 IEEE architecture diagram.")
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
