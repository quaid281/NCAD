#!/usr/bin/env python3
"""Generate publication-grade IEEE TNNLS Figure 1 schematic for SpectralNSOperatorAD.

Produces a 100% pure-vector, two-column IEEE signal-processing and spectral-operator
architecture diagram (`.svg` and TrueType `.pdf`) faithful to
`src/models/fluid_ad/spectral_ns_operator.py`:
  - Row 1 Left: Telemetry X_t in R^{64 x K}, train-only Safe Scaler, and
    Finite-Window Translation Split (Galilean-Inspired; invariant to X + 1 c^T).
  - Row 1 Top-Right (Dashed Lavender): Training-Only Auxiliary Lane (`x_dc` ->
    `dc_net` MLP -> 2-term Parseval Objective `L = L_L2 + 0.5 L_H1`; bypassed at test).
  - Row 1 Bottom-Right (Solid Teal/Coral): Causal Inference Masked Eddy (`E=8`,
    `m_mask`, binary indicator `M_t`) and Input Lift (`Linear(K+1 -> 32) + SiLU`).
  - Row 2: 2x Residual `SpectralNSBlock` (`rFFT`, Cayley unitary mixer, viscous
    damper `exp(-nu omega^2)`, causal wave phase `exp(i phi omega)`, `irFFT`, and
    local `LayerNorm + MLP`) followed by Output Projection and Zero-Mean Centering.
  - Row 3 (Bold Coral): Masked 8-step Eddy Tail Residual `e_tail` -> parallel
    RMS Energy + H^1 Enstrophy -> `ShockOnly` Causal Score `S(t)` (0 post-hoc rules).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures"
SVG_PATH = FIG_DIR / "fig1_spectralns_architecture.svg"
PDF_PATH = FIG_DIR / "fig1_spectralns_architecture.pdf"

# Dr. Andrey Churkin harmonic categorical palette + muted coral shock highlight
C_PURPLE = "#9671bd"
C_PURPLE_DARK = "#6a408d"
C_PURPLE_TINT = "#f4effa"
C_PURPLE_MID = "#d6c5eb"

C_GREY = "#7e7e7e"
C_GREY_DARK = "#4e4e4e"
C_GREY_TINT = "#f5f6f7"
C_GREY_LIGHT = "#d9dde2"

C_TEAL = "#77b5b6"
C_TEAL_DARK = "#2d7a80"
C_TEAL_TINT = "#eef7f7"
C_TEAL_MID = "#c4e2e2"

C_CORAL = "#b85042"
C_CORAL_DARK = "#8c3327"
C_CORAL_TINT = "#fdf1ef"
C_CORAL_MID = "#ecc4be"

C_INK = "#1e2226"
C_SUB = "#4c525a"
C_WHITE = "#ffffff"

# Calibrated canvas & typography for ZERO SVG warnings at 7.0 in IEEE double-column width
# Min mathtext base = 22.8 pt -> 0.7x subscript = 15.96 pt -> ~7.60 pt at 7.0 in (>= 7.5 pt)
CANVAS_W = 14.60
CANVAS_H = 12.05
F_BODY = 22.8
F_CARD = 23.0
F_ZONE = 23.6


def _configure_ieee_typography() -> None:
    """Enforce zero DejaVu Sans, Type 42 PDF fonts, and editable SVG text."""
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": F_BODY,
            "axes.titlesize": F_ZONE,
            "axes.labelsize": F_BODY,
            "xtick.labelsize": F_BODY,
            "ytick.labelsize": F_BODY,
            "legend.fontsize": F_BODY,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _rbox(
    ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str,
    lw: float = 1.45, r: float = 0.09, ls: str = "-", zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _pill(
    ax: plt.Axes, x: float, y: float, w: float, h: float, label: str,
    fc: str, ec: str, txt_color: str, fontsize: float = F_BODY, ls: str = "-", zorder: int = 6,
) -> None:
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=1.25, r=0.14, ls=ls, zorder=zorder)
    ax.text(x + w / 2.0, y + h / 2.0, label, fontsize=fontsize, fontweight="bold",
            color=txt_color, ha="center", va="center", zorder=zorder + 1)


def _arrow(
    ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float],
    color: str = C_GREY_DARK, lw: float = 2.0, ls: str = "-", zorder: int = 7,
) -> None:
    arr = FancyArrowPatch(
        p0, p1, arrowstyle="-|>,head_length=6.6,head_width=3.8",
        color=color, linewidth=lw, linestyle=ls, shrinkA=0.0, shrinkB=0.0, zorder=zorder,
    )
    ax.add_patch(arr)


def _wire(
    ax: plt.Axes, pts: list[tuple[float, float]], color: str = C_GREY_DARK,
    lw: float = 2.0, ls: str = "-", zorder: int = 7, arrow: bool = True,
) -> None:
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    if arrow:
        _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)
    else:
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]],
                color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)


def _op_node(
    ax: plt.Axes, cx: float, cy: float, sym: str, radius: float = 0.21,
    fc: str = C_WHITE, ec: str = C_GREY_DARK, txt_color: str = C_INK,
    fontsize: float = 23.5, zorder: int = 9,
) -> None:
    ax.add_patch(Circle((cx, cy), radius, facecolor=fc, edgecolor=ec, linewidth=1.9, zorder=zorder))
    ax.text(cx, cy, sym, fontsize=fontsize, color=txt_color, fontweight="bold",
            ha="center", va="center", zorder=zorder + 1)


def _dot(ax: plt.Axes, cx: float, cy: float, color: str = C_TEAL_DARK, r: float = 0.055) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="none", zorder=10))


def _synthesize_sample_signals() -> dict[str, np.ndarray]:
    """Compute realistic 64-step telemetry, centered oscillatory split, and H^1 spectrum."""
    t = np.arange(64, dtype=np.float64)
    u = t / 63.0

    ch1 = 2.35 + 0.22 * np.sin(2.0 * np.pi * 1.4 * u) + 0.14 * (u - 0.5)
    ch2 = -1.25 + 0.34 * np.cos(2.0 * np.pi * 2.5 * u + 0.4) + 0.10 * np.sin(2.0 * np.pi * 6.0 * u)
    shock_burst = 1.05 * np.exp(-((t - 59.8) / 1.45) ** 2) * np.sin(2.0 * np.pi * 0.28 * (t - 56.0) + 0.5)
    ch3 = 0.08 + 0.24 * np.sin(2.0 * np.pi * 3.1 * u) + shock_burst

    x_norm = np.stack([ch1, ch2, ch3], axis=1)
    x_dc = np.mean(x_norm, axis=0, keepdims=True)
    x_osc = x_norm - x_dc

    x_hat_tail = np.stack(
        [
            x_osc[56:, 0] * 0.96,
            x_osc[56:, 1] * 0.94,
            0.24 * np.sin(2.0 * np.pi * 3.1 * u[56:]),
        ],
        axis=1,
    )
    e_tail = x_hat_tail - x_osc[56:, :]
    fft_tail = np.fft.rfft(e_tail, axis=0) / 8.0
    omega_tail = np.linspace(0.0, 1.0, fft_tail.shape[0])
    h1_spec = (omega_tail ** 2) * np.mean(fft_tail.real ** 2 + fft_tail.imag ** 2, axis=1)

    return {
        "t": t,
        "x_norm": x_norm,
        "x_dc": x_dc,
        "x_osc": x_osc,
        "x_hat_tail": x_hat_tail,
        "e_tail": e_tail,
        "omega_tail": omega_tail,
        "h1_spec": h1_spec,
    }


def _draw_top_legend(ax: plt.Axes) -> None:
    """Strictly external frameless horizontal legend bar above all panels."""
    handles = [
        Line2D([0], [0], color=C_TEAL_DARK, lw=3.0, linestyle="-"),
        Line2D([0], [0], color=C_CORAL_DARK, lw=3.0, linestyle="-"),
        Line2D([0], [0], color=C_PURPLE_DARK, lw=2.5, linestyle="--"),
        Line2D([0], [0], color=C_GREY_DARK, lw=2.4, linestyle="-"),
    ]
    labels = [
        r"Causal Inference ($\mathbf{x}_{\mathrm{osc}} \to \hat{\mathbf{x}}_{\mathrm{osc}}$)",
        r"Masked Eddy ($E{=}8$) & ShockOnly $S(t)$",
        r"Training-Only Lane (bypassed at test)",
        r"Scaler, Residual Skip & Local FFN",
    ]
    leg = ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        columnspacing=1.3,
        handlelength=2.0,
        handletextpad=0.45,
    )
    for txt in leg.get_texts():
        txt.set_color(C_INK)


def _draw_zone_a_input_and_split(
    ax: plt.Axes, sig: dict[str, np.ndarray]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Zone A (Row 1 Left): Telemetry X_t, Safe Scaler, and Finite-Window Translation Split."""
    zx, zy, zw, zh = 0.28, 7.06, 5.66, 3.74
    _rbox(ax, zx, zy, zw, zh, C_GREY_TINT, C_GREY, lw=1.3, r=0.12, ls="-", zorder=1)
    ax.text(
        zx + 0.14,
        zy + zh - 0.08,
        "A. Finite-Window Translation Split",
        fontsize=F_ZONE,
        fontweight="bold",
        color=C_INK,
        ha="left",
        va="top",
        zorder=4,
    )
    ax.text(
        zx + 0.14,
        zy + zh - 0.48,
        r"(Galilean-Inspired; inv. to $\mathbf{X}+\mathbf{1}\mathbf{c}^\top$)",
        fontsize=F_BODY,
        color=C_TEAL_DARK,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=4,
    )

    # 1. Telemetry Window X_t in R^{64 x K}
    wx, wy, ww, wh = 0.42, 8.40, 2.86, 1.48
    _rbox(ax, wx, wy, ww, wh, C_WHITE, C_GREY_DARK, lw=1.4, r=0.07, zorder=3)
    ax.text(
        wx + ww / 2.0,
        wy + wh - 0.06,
        r"$\mathbf{X}_t \in \mathbb{R}^{64 \times K}$",
        fontsize=F_CARD,
        fontweight="bold",
        color=C_INK,
        ha="center",
        va="top",
        zorder=6,
    )

    px0, px1 = wx + 0.50, wx + ww - 0.14
    tx_eddy = px0 + (56.0 / 63.0) * (px1 - px0)
    ax.add_patch(Rectangle((tx_eddy, wy + 0.14), px1 - tx_eddy, wh - 0.58, facecolor=C_CORAL_TINT, edgecolor="none", zorder=4))
    ax.plot([tx_eddy, tx_eddy], [wy + 0.14, wy + wh - 0.44], color=C_CORAL, lw=1.1, ls=":", zorder=5)

    xs = px0 + (px1 - px0) * (sig["t"] / 63.0)
    ch_cols = [C_PURPLE_DARK, C_GREY_DARK, C_TEAL_DARK]
    ch_lbls = [r"$c_1$", r"$c_2$", r"$c_K$"]
    baselines = [wy + 0.90, wy + 0.58, wy + 0.28]
    scales = [0.075, 0.095, 0.135]
    offsets = [2.35, -1.25, 0.08]
    for j in range(3):
        ys = baselines[j] + scales[j] * (sig["x_norm"][:, j] - offsets[j])
        ax.plot(xs, ys, color=ch_cols[j], lw=1.75, zorder=6)
        ax.text(wx + 0.10, baselines[j], ch_lbls[j], fontsize=F_BODY, color=ch_cols[j], fontweight="bold", ha="left", va="center", zorder=7)

    # 2. Safe Train-Only Scaler
    sx, sy, sw, sh = 0.42, 7.20, 2.86, 0.94
    _arrow(ax, (wx + ww / 2.0, wy), (sx + sw / 2.0, sy + sh), color=C_GREY_DARK, lw=2.0)
    _rbox(ax, sx, sy, sw, sh, C_WHITE, C_GREY_DARK, lw=1.4, r=0.07, zorder=3)
    ax.text(sx + sw / 2.0, sy + sh - 0.08, "Safe Scaler (train)", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="top", zorder=5)
    ax.text(sx + sw / 2.0, sy + 0.10, r"$\mathbf{X}_{\mathrm{n}}=(\mathbf{X}_t{-}\mu_{\mathrm{tr}})/\sigma_{\mathrm{tr}}$", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=5)

    # 3. Finite-Window Translation Split (right half of Zone A)
    j_pt = (3.56, sy + sh / 2.0)
    _wire(ax, [(sx + sw, j_pt[1]), j_pt], color=C_GREY_DARK, lw=2.1, arrow=False)
    _dot(ax, j_pt[0], j_pt[1], color=C_GREY_DARK)

    # Window Mean <X_n>_t -> exits dashed purple RIGHT into Training-Only Lane
    mx, my, mw, mh = 3.84, 9.00, 1.96, 0.94
    _wire(ax, [j_pt, (j_pt[0], my + mh / 2.0), (mx, my + mh / 2.0)], color=C_PURPLE_DARK, lw=2.0, ls="--", arrow=True)
    _rbox(ax, mx, my, mw, mh, C_PURPLE_TINT, C_PURPLE_DARK, lw=1.5, r=0.07, ls="--", zorder=4)
    ax.text(mx + mw / 2.0, my + mh - 0.08, r"Mean $\langle\mathbf{X}_{\mathrm{n}}\rangle_t$", fontsize=F_BODY, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)
    ax.text(mx + mw / 2.0, my + 0.10, r"$\mathbf{x}_{\mathrm{dc}}\in\mathbb{R}^{K}$", fontsize=F_BODY, color=C_PURPLE_DARK, ha="center", va="bottom", zorder=6)

    # Difference (-) -> exits solid teal RIGHT into Causal Inference Lane
    sub_x, sub_y = 4.82, j_pt[1]
    _arrow(ax, j_pt, (sub_x - 0.21, sub_y), color=C_GREY_DARK, lw=2.0)
    _arrow(ax, (mx + mw / 2.0, my), (sub_x, sub_y + 0.21), color=C_PURPLE_DARK, lw=1.9, ls="--")
    _op_node(ax, sub_x, sub_y, r"$-$", radius=0.21, fc=C_WHITE, ec=C_TEAL_DARK, txt_color=C_TEAL_DARK, fontsize=24.0)
    ax.text(sub_x - 0.34, sub_y + 0.22, r"$+$", fontsize=F_BODY, fontweight="bold", color=C_GREY_DARK, ha="center", va="center", zorder=8)
    ax.text(sub_x + 0.22, sub_y + 0.42, r"$-$", fontsize=F_BODY, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="center", zorder=8)
    ax.text(sub_x + 0.44, sub_y - 0.30, r"$\mathbf{x}_{\mathrm{osc}}$", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="left", va="center", zorder=8)

    return (mx + mw, my + mh / 2.0), (sub_x + 0.21, sub_y)


def _draw_training_only_lane(
    ax: plt.Axes, dc_in: tuple[float, float]
) -> tuple[float, float]:
    """Top-Right Band: Unmistakably separated dashed lavender Training-Only Lane."""
    lx, ly, lw, lh = 6.14, 8.88, 8.30, 1.92
    _rbox(ax, lx, ly, lw, lh, C_PURPLE_TINT, C_PURPLE_DARK, lw=1.55, r=0.12, ls="--", zorder=1)
    _pill(
        ax,
        lx + 0.14,
        ly + lh - 0.44,
        6.50,
        0.34,
        "TRAINING-ONLY LANE (bypassed at test)",
        fc=C_PURPLE_MID,
        ec=C_PURPLE_DARK,
        txt_color=C_PURPLE_DARK,
        fontsize=F_BODY,
        ls="--",
    )

    # 1. dc_net MLP
    dx, dy, dw, dh = 6.26, 8.98, 2.58, 1.36
    _wire(ax, [dc_in, (dx, dc_in[1])], color=C_PURPLE_DARK, lw=2.0, ls="--", arrow=True)
    _rbox(ax, dx, dy, dw, dh, C_WHITE, C_PURPLE_DARK, lw=1.4, r=0.07, ls="--", zorder=3)
    ax.text(dx + dw / 2.0, dy + dh - 0.08, r"$\mathrm{dc\_net}$ (MLP)", fontsize=F_CARD, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)
    bx_s = dx + 0.18
    for bh_i, fc_i in [(0.48, C_PURPLE_MID), (0.28, C_PURPLE), (0.48, C_PURPLE_MID)]:
        _rbox(ax, bx_s, dy + 0.45 - bh_i / 2.0, 0.14, bh_i, fc_i, C_PURPLE_DARK, lw=1.0, r=0.02, zorder=4)
        bx_s += 0.20
    ax.text(dx + 0.86, dy + 0.45, r"$K \to d_{\mathrm{dc}} \to K$", fontsize=F_BODY, color=C_INK, ha="left", va="center", zorder=6)

    # 2. 2-Term Parseval Training Objective
    px, py, pw, ph = 9.42, 8.98, 4.92, 1.36
    _arrow(ax, (dx + dw, dy + dh / 2.0), (px, dy + dh / 2.0), color=C_PURPLE_DARK, lw=2.0, ls="--")
    ax.text((dx + dw + px) / 2.0, dy + dh / 2.0 + 0.14, r"$\hat{\mathbf{x}}_{\mathrm{dc}}$", fontsize=F_CARD, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="bottom", zorder=7)

    _rbox(ax, px, py, pw, ph, C_WHITE, C_PURPLE_DARK, lw=1.4, r=0.07, ls="--", zorder=3)
    ax.text(px + pw / 2.0, py + ph - 0.07, r"$L = L_{\mathrm{L2}} + 0.5\,L_{\mathrm{H1}}$ (Parseval)", fontsize=F_CARD, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)
    ax.text(px + pw / 2.0, py + 0.66, r"$L_{\mathrm{L2}}=\mathrm{MSE}(\hat{\mathbf{x}}_{\mathrm{dc}}{+}\hat{\mathbf{x}}_{\mathrm{osc}},\mathbf{X}_{\mathrm{n}})$", fontsize=F_BODY, color=C_SUB, ha="center", va="center", zorder=6)
    ax.text(px + pw / 2.0, py + 0.10, r"$L_{\mathrm{H1}}=\mathrm{mean}(\omega^2\,|\mathrm{rFFT}(\Delta\mathbf{x}_{\mathrm{osc}})/64|^2)$", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)

    return (14.12, py)


def _draw_zone_b_masked_eddy_lift(
    ax: plt.Axes, sig: dict[str, np.ndarray], osc_in: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Bottom-Right of Row 1: Causal Inference Masked Eddy Patch (E=8) & Input Lift."""
    zx, zy, zw, zh = 6.14, 7.06, 7.64, 1.66
    _rbox(ax, zx, zy, zw, zh, C_TEAL_TINT, C_TEAL_DARK, lw=1.65, r=0.12, ls="-", zorder=1)
    _pill(
        ax,
        zx + 0.14,
        zy + zh - 0.42,
        7.34,
        0.34,
        "B. CAUSAL INFERENCE: Masked Eddy & Lift",
        fc=C_TEAL_MID,
        ec=C_TEAL_DARK,
        txt_color=C_TEAL_DARK,
        fontsize=F_BODY,
    )

    # 1. Zero-Mean x_osc + Highlighted Masked E=8 Eddy Patch
    ox, oy, ow, oh = 6.28, 7.18, 3.88, 1.02
    _wire(ax, [osc_in, (ox, osc_in[1])], color=C_TEAL_DARK, lw=2.3, arrow=True)
    _rbox(ax, ox, oy, ow, oh, C_WHITE, C_TEAL_DARK, lw=1.5, r=0.07, zorder=3)

    px0, px1 = ox + 0.14, ox + ow - 0.14
    tx_eddy = px0 + 0.68 * (px1 - px0)
    y_zero = oy + 0.68
    ax.plot([px0, tx_eddy], [y_zero, y_zero], color=C_GREY_LIGHT, lw=1.0, ls="--", zorder=4)

    xs_obs = px0 + (tx_eddy - px0) * np.linspace(0.0, 1.0, 57)
    for j, col in enumerate([C_PURPLE_DARK, C_GREY_DARK, C_TEAL_DARK]):
        ax.plot(xs_obs, y_zero + 0.25 * sig["x_osc"][:57, j], color=col, lw=1.6, zorder=6)

    ax.add_patch(Rectangle((tx_eddy, oy + 0.42), px1 - tx_eddy, 0.52, facecolor=C_CORAL_TINT, edgecolor=C_CORAL_DARK, lw=1.55, ls="-", zorder=5))
    ax.text((tx_eddy + px1) / 2.0, oy + 0.68, r"$\mathbf{m}_{\mathrm{mask}}$", fontsize=F_CARD, fontweight="bold", color=C_CORAL_DARK, ha="center", va="center", zorder=7)

    by0, by1 = oy + 0.08, oy + 0.34
    ax.add_patch(Rectangle((px0, by0), tx_eddy - px0, by1 - by0, facecolor=C_TEAL_MID, edgecolor=C_TEAL_DARK, lw=1.0, zorder=4))
    ax.add_patch(Rectangle((tx_eddy, by0), px1 - tx_eddy, by1 - by0, facecolor=C_CORAL_MID, edgecolor=C_CORAL_DARK, lw=1.1, zorder=4))
    ax.text((px0 + tx_eddy) / 2.0, (by0 + by1) / 2.0, r"$\mathbf{M}_t{=}1$ (56 obs.)", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text((tx_eddy + px1) / 2.0, (by0 + by1) / 2.0, r"$E{=}8$", fontsize=F_BODY, fontweight="bold", color=C_CORAL_DARK, ha="center", va="center", zorder=6)

    # 2. Input Lift: Clean 2-line card (zero crowding!)
    lx, ly, lw, lh = 10.42, 7.18, 3.22, 1.02
    _arrow(ax, (ox + ow, oy + oh / 2.0), (lx, oy + oh / 2.0), color=C_TEAL_DARK, lw=2.3)
    _rbox(ax, lx, ly, lw, lh, C_WHITE, C_TEAL_DARK, lw=1.5, r=0.07, zorder=3)
    ax.text(lx + lw / 2.0, ly + lh - 0.10, r"$\mathrm{Lin}(K{+}1\!\to\!32)+\mathrm{SiLU}$", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax.text(lx + lw / 2.0, ly + 0.12, r"$[\tilde{\mathbf{x}}_{\mathrm{in}}\,\|\,\mathbf{M}_t] \to \mathbf{h}^{(0)}$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=6)

    # Clean bypass tap for raw x_osc[:, -8:]
    osc_tap = (ox + 0.42, oy)
    _dot(ax, osc_tap[0], osc_tap[1], color=C_TEAL_DARK)
    return (lx + lw / 2.0, ly), osc_tap


def _draw_row2_spectral_and_head(
    ax: plt.Axes, h0_out: tuple[float, float], loss_tap: tuple[float, float]
) -> tuple[float, float]:
    """Row 2: 2x Residual SpectralNSBlock (Left) + Centered Output Head (Right)."""
    # --- Zone C: 2x Residual SpectralNSBlock ---
    zx, zy, zw, zh = 0.40, 2.98, 10.22, 3.42
    _rbox(ax, zx + 0.08, zy + 0.08, zw, zh, C_TEAL_MID, C_TEAL_DARK, lw=1.1, r=0.12, zorder=1)
    _rbox(ax, zx, zy, zw, zh, C_TEAL_TINT, C_TEAL_DARK, lw=1.75, r=0.12, zorder=2)
    ax.text(zx + 0.16, zy + zh - 0.08, r"C. $2\times$ Residual $\mathrm{SpectralNSBlock}$ ($d=32$)", fontsize=F_ZONE, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top", zorder=5)

    split_x, split_y = 0.68, 4.66
    _wire(
        ax,
        [h0_out, (h0_out[0], 6.56), (0.30, 6.56), (0.30, split_y), (split_x, split_y)],
        color=C_TEAL_DARK,
        lw=2.3,
        arrow=False,
    )
    ax.text(9.05, 6.60, r"Latent stream $\mathbf{h}^{(0)} \in \mathbb{R}^{64 \times 32}$", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="center", va="bottom", zorder=7)
    _dot(ax, split_x, split_y, color=C_TEAL_DARK)

    sum_x, sum_y = 10.26, split_y

    # 1. Top Residual Identity Skip h (spacious gap below Zone C title)
    _wire(ax, [(split_x, split_y), (split_x, 5.66), (sum_x, 5.66), (sum_x, sum_y + 0.21)], color=C_GREY_DARK, lw=1.95, arrow=True)
    ax.text(7.25, 5.71, r"Residual Identity Skip $\mathbf{h}$", fontsize=F_BODY, fontweight="bold", color=C_GREY_DARK, ha="center", va="bottom", zorder=6)

    # 2a. rFFT_t (clean single bottom shape line -> zero overlap!)
    fx, fy, fw, fh = 0.90, 3.92, 1.48, 1.50
    _arrow(ax, (split_x, split_y), (fx, split_y), color=C_TEAL_DARK, lw=2.2)
    _rbox(ax, fx, fy, fw, fh, C_WHITE, C_TEAL_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(fx + fw / 2.0, fy + fh - 0.08, r"$\mathrm{rFFT}_t$", fontsize=F_CARD, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    stem_x = np.linspace(fx + 0.16, fx + fw - 0.16, 7)
    stem_h = [0.42, 0.35, 0.28, 0.21, 0.15, 0.11, 0.08]
    ax.plot([fx + 0.12, fx + fw - 0.12], [fy + 0.56, fy + 0.56], color=C_GREY_LIGHT, lw=1.0, zorder=5)
    for sx_i, sh_i in zip(stem_x, stem_h):
        ax.plot([sx_i, sx_i], [fy + 0.56, fy + 0.56 + sh_i], color=C_TEAL_DARK, lw=2.1, zorder=6)
    ax.text(fx + fw / 2.0, fy + 0.10, r"$\hat{\mathbf{u}}\in\mathbb{C}^{33\times 32}$", fontsize=F_BODY, color=C_INK, ha="center", va="bottom", zorder=6)

    # 2b. Cayley Unitary Channel Mixer
    cx, cy, cw, ch = 2.60, 3.84, 2.74, 1.66
    _arrow(ax, (fx + fw, split_y), (cx, split_y), color=C_TEAL_DARK, lw=2.2)
    _rbox(ax, cx, cy, cw, ch, C_WHITE, C_PURPLE_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(cx + cw / 2.0, cy + ch - 0.08, "Cayley Mixer", fontsize=F_CARD, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)

    gx0, gy0, gs = cx + 0.18, cy + 0.50, 0.78
    cell = gs / 5.0
    for r_i in range(5):
        for c_i in range(5):
            rx, ry = gx0 + c_i * cell, gy0 + (4 - r_i) * cell
            if r_i == c_i:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_WHITE, edgecolor=C_GREY_DARK, lw=0.7, zorder=5))
                ax.plot([rx + 0.02, rx + cell - 0.02], [ry + cell - 0.02, ry + 0.02], color=C_GREY, lw=0.9, zorder=6)
            elif r_i < c_i:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_PURPLE_MID, edgecolor=C_WHITE, lw=0.7, zorder=5))
            else:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_TEAL_MID, edgecolor=C_WHITE, lw=0.7, zorder=5))
    ax.add_patch(Rectangle((gx0, gy0), gs, gs, facecolor="none", edgecolor=C_PURPLE_DARK, lw=1.1, zorder=7))
    ax.text(gx0 + gs + 0.16, cy + 1.06, r"$\mathbf{S}^\top = -\mathbf{S}$", fontsize=F_BODY, color=C_SUB, ha="left", va="center", zorder=6)
    ax.text(gx0 + gs + 0.16, cy + 0.66, r"$\mathbf{U}^\top\mathbf{U} = \mathbf{I}$", fontsize=F_BODY, fontweight="bold", color=C_PURPLE_DARK, ha="left", va="center", zorder=6)
    ax.text(cx + cw / 2.0, cy + 0.08, r"$\mathbf{U}=(\mathbf{I}+\mathbf{S})^{-1}(\mathbf{I}-\mathbf{S})$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=6)

    # 2c. Viscous Damper + Causal Wave Phase (spacious, zero text clipping!)
    vx, vy, vw, vh = 5.54, 4.74, 3.06, 0.80
    px_b, py_b, pw_b, ph_b = 5.54, 3.80, 3.06, 0.80
    _arrow(ax, (cx + cw, split_y + 0.24), (vx, vy + vh / 2.0), color=C_TEAL_DARK, lw=1.95)
    _arrow(ax, (cx + cw, split_y - 0.24), (px_b, py_b + ph_b / 2.0), color=C_TEAL_DARK, lw=1.95)

    _rbox(ax, vx, vy, vw, vh, C_WHITE, C_TEAL_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(vx + 0.78, vy + vh - 0.07, "Viscous Damper", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top", zorder=6)
    ax_x0, ax_x1, ax_y0, ax_y1 = vx + 0.12, vx + 0.66, vy + 0.16, vy + vh - 0.14
    ax.plot([ax_x0, ax_x1], [ax_y0, ax_y0], color=C_GREY_DARK, lw=1.0, zorder=5)
    ax.plot([ax_x0, ax_x0], [ax_y0, ax_y1], color=C_GREY_DARK, lw=1.0, zorder=5)
    w_grid = np.linspace(0.0, 1.0, 33)
    for nu_val, col_nu in [(0.15, C_TEAL_DARK), (0.85, C_PURPLE_DARK), (2.10, C_GREY_DARK)]:
        ax.plot(ax_x0 + (ax_x1 - ax_x0) * w_grid, ax_y0 + (ax_y1 - ax_y0) * np.exp(-nu_val * w_grid ** 2), color=col_nu, lw=1.7, zorder=6)
    ax.text(vx + 0.78, vy + 0.10, r"$\exp(-\nu\,\omega^2)$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="left", va="bottom", zorder=6)

    _rbox(ax, px_b, py_b, pw_b, ph_b, C_WHITE, C_TEAL_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(px_b + 0.78, py_b + ph_b - 0.07, "Causal Phase", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top", zorder=6)
    uc_x, uc_y, uc_r = px_b + 0.40, py_b + ph_b / 2.0, 0.24
    ax.add_patch(Circle((uc_x, uc_y), uc_r, facecolor=C_TEAL_TINT, edgecolor=C_TEAL_DARK, lw=1.15, zorder=5))
    ax.plot([uc_x - uc_r, uc_x + uc_r], [uc_y, uc_y], color=C_GREY_LIGHT, lw=0.8, zorder=5)
    ax.plot([uc_x, uc_x], [uc_y - uc_r, uc_y + uc_r], color=C_GREY_LIGHT, lw=0.8, zorder=5)
    _arrow(ax, (uc_x, uc_y), (uc_x + uc_r * 0.72, uc_y + uc_r * 0.68), color=C_PURPLE_DARK, lw=1.6, zorder=6)
    ax.text(px_b + 0.78, py_b + 0.10, r"$\exp(i\,\phi\,\omega)$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="left", va="bottom", zorder=6)

    # 2d. irFFT
    ix, iy, iw, ih = 8.82, 3.92, 1.10, 1.50
    _arrow(ax, (vx + vw, vy + vh / 2.0), (ix, split_y + 0.24), color=C_TEAL_DARK, lw=1.95)
    _arrow(ax, (px_b + pw_b, py_b + ph_b / 2.0), (ix, split_y - 0.24), color=C_TEAL_DARK, lw=1.95)
    _rbox(ax, ix, iy, iw, ih, C_WHITE, C_TEAL_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(ix + iw / 2.0, iy + ih - 0.12, r"$\mathrm{irFFT}$", fontsize=F_CARD, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax.text(ix + iw / 2.0, iy + 0.74, r"$\mathbf{h}_{\mathrm{spec}}$", fontsize=F_CARD, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)
    ax.text(ix + iw / 2.0, iy + 0.12, r"$\mathbb{R}^{64\times 32}$", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 3. Bottom Local Nonlinear Residual MLP(LayerNorm(h))
    ln_x, ln_y, ln_w, ln_h = 1.66, 3.10, 2.86, 0.56
    mlp_x, mlp_y, mlp_w, mlp_h = 4.98, 3.10, 4.38, 0.56
    _wire(ax, [(split_x, split_y), (split_x, ln_y + ln_h / 2.0), (ln_x, ln_y + ln_h / 2.0)], color=C_GREY_DARK, lw=1.95, arrow=True)
    _rbox(ax, ln_x, ln_y, ln_w, ln_h, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=4)
    ax.text(ln_x + ln_w / 2.0, ln_y + ln_h / 2.0, r"$\mathrm{LayerNorm}(32)$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)

    _arrow(ax, (ln_x + ln_w, ln_y + ln_h / 2.0), (mlp_x, ln_y + ln_h / 2.0), color=C_GREY_DARK, lw=1.95)
    _rbox(ax, mlp_x, mlp_y, mlp_w, mlp_h, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=4)
    ax.text(mlp_x + mlp_w / 2.0, mlp_y + mlp_h / 2.0, r"$\mathrm{MLP}: 32\!\to\!64\!\to\!32$ (SiLU)", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)

    _arrow(ax, (ix + iw, split_y), (sum_x - 0.21, sum_y), color=C_TEAL_DARK, lw=2.2)
    _wire(ax, [(mlp_x + mlp_w, ln_y + ln_h / 2.0), (sum_x, ln_y + ln_h / 2.0), (sum_x, sum_y - 0.21)], color=C_GREY_DARK, lw=1.95, arrow=True)
    _op_node(ax, sum_x, sum_y, r"$\oplus$", radius=0.21, fc=C_WHITE, ec=C_TEAL_DARK, txt_color=C_TEAL_DARK, fontsize=24.0)

    # --- Zone D: Output Head (Right of Row 2) ---
    hx, hy, hw, hh = 10.88, 2.98, 3.56, 3.42
    _rbox(ax, hx, hy, hw, hh, C_GREY_TINT, C_GREY, lw=1.3, r=0.12, ls="-", zorder=1)
    ax.text(hx + 0.16, hy + hh - 0.10, "D. Output Head", fontsize=F_ZONE, fontweight="bold", color=C_INK, ha="left", va="top", zorder=4)

    # Top box: Projection MLP
    px, py, pw, ph = 11.02, 4.54, 2.82, 1.24
    _wire(ax, [(zx + zw, sum_y), (px, sum_y)], color=C_TEAL_DARK, lw=2.3, arrow=True)
    _rbox(ax, px, py, pw, ph, C_WHITE, C_GREY_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(px + pw / 2.0, py + ph - 0.10, "Projection MLP", fontsize=F_CARD, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)
    ax.text(px + pw / 2.0, py + 0.52, r"$\mathrm{LN}(32)\!\to\!d_{\mathrm{bot}}\!\to\!K$", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text(px + pw / 2.0, py + 0.10, "(SiLU bottleneck)", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)

    # Bottom box: Zero-Mean Output
    cx_o, cy_o, cw_o, ch_o = 11.02, 3.16, 2.82, 1.08
    _arrow(ax, (px + pw / 2.0, py), (cx_o + cw_o / 2.0, cy_o + ch_o), color=C_TEAL_DARK, lw=2.2)
    _rbox(ax, cx_o, cy_o, cw_o, ch_o, C_WHITE, C_TEAL_DARK, lw=1.55, r=0.07, zorder=4)
    ax.text(cx_o + cw_o / 2.0, cy_o + ch_o - 0.10, "Zero-Mean Output", fontsize=F_CARD, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax.text(cx_o + cw_o / 2.0, cy_o + 0.14, r"$\hat{\mathbf{x}}_{\mathrm{osc}}=\mathbf{y}-\langle\mathbf{y}\rangle_t$", fontsize=F_BODY, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=6)

    # Unobstructed vertical dashed purple training tap -> Parseval Loss (clean pill label inside canvas!)
    _wire(
        ax,
        [(cx_o + cw_o, cy_o + ch_o / 2.0), (loss_tap[0], cy_o + ch_o / 2.0), loss_tap],
        color=C_PURPLE_DARK,
        lw=2.0,
        ls="--",
        arrow=True,
    )
    ax.text(
        loss_tap[0],
        7.82,
        r"$\hat{\mathbf{x}}_{\mathrm{osc}}$",
        fontsize=F_CARD,
        fontweight="bold",
        color=C_PURPLE_DARK,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": C_PURPLE_TINT, "edgecolor": C_PURPLE_DARK, "lw": 1.0, "ls": "--"},
        zorder=9,
    )

    return (cx_o + cw_o / 2.0, cy_o)


def _draw_row3_tail_and_shock_score(
    ax: plt.Axes,
    sig: dict[str, np.ndarray],
    xhat_out: tuple[float, float],
    osc_tap: tuple[float, float],
) -> None:
    """Row 3 (Bold Coral): Masked 8-step Tail Residual e_tail -> RMS + H^1 -> ShockOnly S(t)."""
    ex, ey, ew, eh = 0.40, 0.12, 14.04, 2.34
    _rbox(ax, ex, ey, ew, eh, C_CORAL_TINT, C_CORAL_DARK, lw=1.75, r=0.12, ls="-", zorder=1)
    _pill(
        ax,
        ex + 0.14,
        ey + eh - 0.40,
        11.95,
        0.34,
        "E. MASKED EDDY RESIDUAL (E = 8) & ShockOnly SCORE (0 post-hoc rules)",
        fc=C_CORAL_MID,
        ec=C_CORAL_DARK,
        txt_color=C_CORAL_DARK,
        fontsize=F_BODY,
    )

    box_y, box_h = 0.34, 1.50
    mid_y = box_y + box_h / 2.0

    # Comparator (-) receiving raw x_osc[:, -8:] from outer-left margin & x_hat_osc[:, -8:] from gutter
    comp_x, comp_y = 0.84, mid_y
    _wire(
        ax,
        [osc_tap, (osc_tap[0], 6.86), (0.12, 6.86), (0.12, comp_y), (comp_x - 0.21, comp_y)],
        color=C_TEAL_DARK,
        lw=2.2,
        arrow=True,
    )
    ax.text(2.85, 6.86, r"$\mathbf{x}_{\mathrm{osc}}[:,-8{:}]$ (true eddy tail)", fontsize=F_BODY, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", bbox={"boxstyle": "round,pad=0.06", "facecolor": C_WHITE, "edgecolor": "none"}, zorder=8)

    _wire(
        ax,
        [xhat_out, (xhat_out[0], 2.70), (comp_x, 2.70), (comp_x, comp_y + 0.21)],
        color=C_CORAL_DARK,
        lw=2.3,
        arrow=True,
    )
    ax.text(6.65, 2.70, r"Masked tail reconstruction $\hat{\mathbf{x}}_{\mathrm{osc}}[:,-8{:}]$", fontsize=F_BODY, fontweight="bold", color=C_CORAL_DARK, ha="center", va="center", bbox={"boxstyle": "round,pad=0.06", "facecolor": C_WHITE, "edgecolor": "none"}, zorder=8)
    _op_node(ax, comp_x, comp_y, r"$-$", radius=0.21, fc=C_WHITE, ec=C_CORAL_DARK, txt_color=C_CORAL_DARK, fontsize=24.0)

    # 1. Masked 8-Step Eddy Residual e_tail
    rx, rw = 1.28, 2.34
    _arrow(ax, (comp_x + 0.21, comp_y), (rx, comp_y), color=C_CORAL_DARK, lw=2.3)
    _rbox(ax, rx, box_y, rw, box_h, C_WHITE, C_CORAL_DARK, lw=1.55, r=0.07, zorder=4)
    ax.text(rx + rw / 2.0, box_y + box_h - 0.06, r"$\mathbf{e}_{\mathrm{tail}} \in \mathbb{R}^{8 \times K}$", fontsize=F_CARD, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    px0, px1 = rx + 0.16, rx + rw - 0.16
    xs_tail = px0 + (px1 - px0) * np.linspace(0.0, 1.0, 8)
    y_mid = box_y + 0.64
    y_true = y_mid + 0.34 * sig["x_osc"][56:, 2]
    y_pred = y_mid + 0.34 * sig["x_hat_tail"][:, 2]
    ax.fill_between(xs_tail, y_true, y_pred, facecolor=C_CORAL_TINT, edgecolor="none", zorder=5)
    ax.plot(xs_tail, y_true, color=C_CORAL_DARK, lw=2.0, zorder=6)
    ax.plot(xs_tail, y_pred, color=C_TEAL_DARK, lw=1.7, ls="--", zorder=6)
    ax.text(rx + rw / 2.0, box_y + 0.08, r"8-step tail error", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)

    # Parallel split into RMS Energy & H^1 Enstrophy
    sp_x = 3.82
    _wire(ax, [(rx + rw, mid_y), (sp_x, mid_y)], color=C_CORAL_DARK, lw=2.3, arrow=False)
    _dot(ax, sp_x, mid_y, color=C_CORAL_DARK)

    # 2. RMS Energy Card
    rm_x, rm_w = 4.04, 2.74
    _arrow(ax, (sp_x, mid_y), (rm_x, mid_y), color=C_CORAL_DARK, lw=2.2)
    _rbox(ax, rm_x, box_y, rm_w, box_h, C_WHITE, C_GREY_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(rm_x + rm_w / 2.0, box_y + box_h - 0.08, "RMS Energy", fontsize=F_CARD, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)
    ax.text(rm_x + rm_w / 2.0, box_y + 0.78, r"$\mathrm{RMS}(\mathbf{e}_{\mathrm{tail}})$", fontsize=F_CARD, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text(rm_x + rm_w / 2.0, box_y + 0.12, r"$\mathrm{mean}_\tau\,\|\mathbf{e}_{\mathrm{tail},\tau}\|_2\,/\,\sqrt{K}$", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 3. H^1 Enstrophy Card (clean spacing between spectrum bars and formula!)
    h1_x, h1_w = 7.00, 2.86
    _wire(ax, [(sp_x, mid_y), (sp_x, 1.98), (h1_x + h1_w / 2.0, 1.98), (h1_x + h1_w / 2.0, box_y + box_h)], color=C_CORAL_DARK, lw=2.1, arrow=True)
    _rbox(ax, h1_x, box_y, h1_w, box_h, C_WHITE, C_CORAL_DARK, lw=1.55, r=0.07, zorder=4)
    ax.text(h1_x + h1_w / 2.0, box_y + box_h - 0.06, r"$H^1$ Enstrophy", fontsize=F_CARD, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    bx0, bx1 = h1_x + 0.54, h1_x + h1_w - 0.52
    by0, by1 = box_y + 0.58, box_y + box_h - 0.44
    ax.plot([bx0, bx1], [by0, by0], color=C_GREY_DARK, lw=1.0, zorder=5)
    h1_vals = sig["h1_spec"]
    h1_norm = h1_vals / max(float(np.max(h1_vals)), 1e-8)
    bar_centers = np.linspace(bx0 + 0.18, bx1 - 0.18, len(h1_norm))
    bar_w = 0.24
    for idx, (bc, bv) in enumerate(zip(bar_centers, h1_norm)):
        fc_b, ec_b = (C_CORAL, C_CORAL_DARK) if idx >= 3 else (C_TEAL, C_TEAL_DARK)
        ax.add_patch(Rectangle((bc - bar_w / 2.0, by0), bar_w, max(0.05, (by1 - by0) * bv), facecolor=fc_b, edgecolor=ec_b, lw=0.95, zorder=6))
    ax.text(bx0 - 0.08, by0 + 0.02, r"$0$", fontsize=F_BODY, color=C_SUB, ha="right", va="bottom", zorder=6)
    ax.text(bx1 + 0.08, by0 + 0.02, r"$\omega$", fontsize=F_BODY, color=C_CORAL_DARK, fontweight="bold", ha="left", va="bottom", zorder=6)
    ax.text(h1_x + h1_w / 2.0, box_y + 0.06, r"$(\mathrm{mean}(\omega^2\,|\hat{\mathbf{e}}|^2))^{1/2}$", fontsize=F_BODY, color=C_INK, ha="center", va="bottom", zorder=6)

    # 4. Equal-Weight Fusion (+) with spacious side clearance for 0.5/0.5
    sum_x, sum_y = 10.42, mid_y
    _arrow(ax, (h1_x + h1_w, mid_y), (sum_x - 0.21, sum_y), color=C_CORAL_DARK, lw=2.2)
    _wire(ax, [(rm_x + rm_w / 2.0, box_y), (rm_x + rm_w / 2.0, 0.22), (sum_x, 0.22), (sum_x, sum_y - 0.21)], color=C_GREY_DARK, lw=2.0, arrow=True)
    _op_node(ax, sum_x, sum_y, r"$\oplus$", radius=0.21, fc=C_WHITE, ec=C_CORAL_DARK, txt_color=C_CORAL_DARK, fontsize=24.0)
    ax.text(sum_x, sum_y + 0.30, r"$0.5/0.5$", fontsize=F_BODY, fontweight="bold", color=C_CORAL_DARK, ha="center", va="bottom", zorder=8)

    # 5. Scalar Shock Score S(t) Live Causal Trace
    sx, sw = 10.98, 3.34
    _arrow(ax, (sum_x + 0.21, sum_y), (sx, sum_y), color=C_CORAL_DARK, lw=2.3)
    _rbox(ax, sx, box_y, sw, box_h, C_WHITE, C_CORAL_DARK, lw=1.6, r=0.07, zorder=4)
    ax.text(sx + sw / 2.0, box_y + box_h - 0.06, r"$S(t)=0.5\,\mathrm{RMS}+0.5\,H^1$", fontsize=F_BODY, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    t_sc = np.linspace(0.0, 1.0, 80)
    s_curve = 0.16 + 0.06 * np.sin(18.0 * t_sc) ** 2 + 0.68 * np.exp(-((t_sc - 0.72) / 0.08) ** 2)
    tau_thr = 0.48
    sx0, sx1 = sx + 0.16, sx + sw - 0.16
    sy0, sy1 = box_y + 0.38, box_y + box_h - 0.42
    xs_sc = sx0 + (sx1 - sx0) * t_sc
    ys_sc = sy0 + (sy1 - sy0) * s_curve
    y_thr = sy0 + (sy1 - sy0) * tau_thr
    ax.fill_between(xs_sc, y_thr, ys_sc, where=(s_curve >= tau_thr), facecolor=C_CORAL_TINT, edgecolor="none", zorder=5)
    ax.plot([sx0, sx1], [y_thr, y_thr], color=C_CORAL_DARK, lw=1.5, ls="--", zorder=6)
    ax.plot(xs_sc, ys_sc, color=C_INK, lw=2.0, zorder=7)
    pk_i = int(np.argmax(s_curve))
    ax.scatter([xs_sc[pk_i]], [ys_sc[pk_i]], s=60, facecolor=C_CORAL_DARK, edgecolor=C_WHITE, lw=1.0, zorder=8)
    ax.text(sx0 + 0.04, y_thr + 0.04, r"$\tau_{\mathrm{cal}}$", fontsize=F_BODY, fontweight="bold", color=C_CORAL_DARK, ha="left", va="bottom", zorder=8)
    ax.text(sx + sw / 2.0, box_y + 0.06, r"Causal $\mathbf{X}_{\mathrm{cal}}$ cutoff", fontsize=F_BODY, color=C_SUB, ha="center", va="bottom", zorder=6)


def build_figure(preview_png: Path | None = None) -> None:
    """Build and export pure-vector SVG, TrueType PDF, and optional PNG preview."""
    _configure_ieee_typography()
    sig = _synthesize_sample_signals()

    fig = plt.figure(figsize=(CANVAS_W, CANVAS_H), facecolor=C_WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, CANVAS_W)
    ax.set_ylim(0.0, CANVAS_H)
    ax.axis("off")

    _draw_top_legend(ax)
    dc_out, osc_out = _draw_zone_a_input_and_split(ax, sig)
    loss_tap = _draw_training_only_lane(ax, dc_out)
    h0_out, osc_tap = _draw_zone_b_masked_eddy_lift(ax, sig, osc_out)
    xhat_out = _draw_row2_spectral_and_head(ax, h0_out, loss_tap)
    _draw_row3_tail_and_shock_score(ax, sig, xhat_out, osc_tap)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, format="svg", facecolor=C_WHITE, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_PATH, format="pdf", facecolor=C_WHITE, bbox_inches="tight", pad_inches=0.04)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=220, facecolor=C_WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SpectralNS IEEE Figure 1 architecture diagram.")
    parser.add_argument("--preview-png", type=Path, default=None, help="Optional PNG preview path.")
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
