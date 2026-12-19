#!/usr/bin/env python3
"""Generate publication-grade IEEE TNNLS Figure 1 schematic for SpectralNSOperatorAD.

Produces a 100% pure-vector, two-column IEEE signal-processing and spectral-operator
architecture diagram (`.svg` and TrueType `.pdf`) faithful to
`src/models/fluid_ad/spectral_ns_operator.py`:
  - Row 1 (Input, Galilean Split, Train-Only DC Branch, Eddy Mask & Lift):
      * Multivariate telemetry window X_t in R^{64 x K} and train-only safe scaler
      * Exact Galilean split: flat DC trajectory x_dc in R^{1 x K} (dashed train-only
        dc_net MLP + 2-term Parseval objective L = L_L2 + 0.5 L_H1) vs. zero-mean
        oscillatory stream x_osc in R^{64 x K}
      * Contiguous trailing eddy window (last E=8 steps replaced by learnable m_mask,
        concatenated with binary indicator M_t -> Linear(K+1 -> 32) + SiLU)
  - Row 2 (2x SpectralNSBlock, Head, Eddy Residual & ShockOnly Scoring):
      * Explicit SpectralNSBlock internals: rFFT (33 bins omega in [0,1]), Cayley
        unitary channel mixer U=(I+S)^{-1}(I-S), plotted viscous wavenumber damper
        exp(-(softplus(nu_0)+1e-3)*omega^2), causal phase multiplier exp(i*phi*omega),
        irFFT, and residual MLP(LayerNorm(h))
      * Output projection (32 -> d_bot -> K) + zero-mean centering -> masked 8-step
        residual e_tail -> dual RMS energy + H1 enstrophy -> ShockOnly S(t) (0 post-hoc rules)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures"
SVG_PATH = FIG_DIR / "fig1_spectralns_architecture.svg"
PDF_PATH = FIG_DIR / "fig1_spectralns_architecture.pdf"

# Dr. Andrey Churkin harmonic categorical palette + restrained coral shock highlight
C_PURPLE = "#9671bd"
C_PURPLE_DARK = "#6a408d"
C_PURPLE_TINT = "#f4effa"
C_PURPLE_MID = "#d6c5eb"

C_GREY = "#7e7e7e"
C_GREY_DARK = "#4e4e4e"
C_GREY_TINT = "#f5f6f7"
C_GREY_LIGHT = "#d9dde2"

C_TEAL = "#77b5b6"
C_TEAL_DARK = "#378d94"
C_TEAL_TINT = "#eef7f7"
C_TEAL_MID = "#c4e2e2"

# Muted coral strictly for masked E=8 eddy tail and shock exceedance
C_CORAL = "#b85042"
C_CORAL_DARK = "#8c3327"
C_CORAL_TINT = "#fdf1ef"
C_CORAL_MID = "#ecc4be"

C_INK = "#1e2226"
C_SUB = "#4c525a"
C_WHITE = "#ffffff"


def _configure_ieee_typography() -> None:
    """Enforce zero DejaVu Sans, Type 42 PDF fonts, and editable SVG text."""
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 20.0,
            "axes.titlesize": 21.0,
            "axes.labelsize": 20.0,
            "xtick.labelsize": 19.3,
            "ytick.labelsize": 19.3,
            "legend.fontsize": 20.0,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.4,
    r: float = 0.09,
    ls: str = "-",
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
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
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_GREY_DARK,
    lw: float = 1.9,
    ls: str = "-",
    zorder: int = 7,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.4,head_width=3.7",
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
    color: str = C_GREY_DARK,
    lw: float = 1.9,
    ls: str = "-",
    zorder: int = 7,
    arrow: bool = True,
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
    if arrow:
        _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)
    else:
        ax.plot(
            [pts[-2][0], pts[-1][0]],
            [pts[-2][1], pts[-1][1]],
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            zorder=zorder,
        )


def _op_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    sym: str,
    radius: float = 0.22,
    fc: str = C_WHITE,
    ec: str = C_GREY_DARK,
    txt_color: str = C_INK,
    fontsize: float = 21.0,
    zorder: int = 9,
) -> None:
    ax.add_patch(Circle((cx, cy), radius, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=zorder))
    ax.text(cx, cy, sym, fontsize=fontsize, color=txt_color, fontweight="bold", ha="center", va="center", zorder=zorder + 1)


def _dot(ax: plt.Axes, cx: float, cy: float, color: str = C_TEAL_DARK, r: float = 0.055) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=color, edgecolor="none", zorder=10))


def _synthesize_sample_signals() -> dict[str, np.ndarray]:
    """Compute realistic 64-step telemetry, Galilean split, and H1 enstrophy spectrum."""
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
        Line2D([0], [0], color=C_TEAL_DARK, lw=2.8, linestyle="-"),
        Line2D([0], [0], color=C_PURPLE_DARK, lw=2.4, linestyle="--"),
        Line2D([0], [0], color=C_CORAL_DARK, lw=2.8, linestyle="-"),
        Line2D([0], [0], color=C_GREY_DARK, lw=2.6, linestyle="-"),
    ]
    labels = [
        r"Oscillatory Inference Path ($x_{\mathrm{osc}} \to \hat{x}_{\mathrm{osc}}$)",
        r"Train-Only Branch ($\mathrm{dc\_net}$ & $L$; bypassed at inference)",
        r"Masked Eddy ($E{=}8$) & Shock Score $S(t)$",
        r"Train-Stat Scaler & Linear / $\mathrm{LayerNorm}$",
    ]
    leg = ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.012),
        ncol=2,
        frameon=False,
        columnspacing=2.4,
        handlelength=2.4,
        handletextpad=0.6,
    )
    for txt in leg.get_texts():
        txt.set_color(C_INK)


def _draw_zone_a_input(ax: plt.Axes, sig: dict[str, np.ndarray]) -> tuple[float, float]:
    """Zone A (Row 1 Left): Telemetry X_t in R^{64 x K} and Safe Train-Only Scaler."""
    _rbox(ax, 0.20, 5.74, 3.46, 4.14, C_GREY_TINT, C_GREY, lw=1.2, r=0.12, ls="--", zorder=1)
    ax.text(0.36, 9.78, "A. Input & Safe Scaler", fontsize=21.0, fontweight="bold", color=C_GREY_DARK, ha="left", va="top", zorder=4)

    # 1. Sample Telemetry Window X_t in R^{64 x K}
    wx, wy, ww, wh = 0.36, 7.46, 3.14, 1.90
    _rbox(ax, wx, wy, ww, wh, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=3)
    ax.text(wx + ww / 2.0, wy + wh - 0.08, r"Telemetry $\mathbf{X}_t \in \mathbb{R}^{64 \times K}$", fontsize=19.8, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)

    px0, px1 = wx + 0.44, wx + ww - 0.16
    tx_eddy = px0 + (56.0 / 63.0) * (px1 - px0)
    ax.add_patch(Rectangle((tx_eddy, wy + 0.30), px1 - tx_eddy, wh - 0.68, facecolor=C_CORAL_TINT, edgecolor="none", zorder=4))
    ax.plot([tx_eddy, tx_eddy], [wy + 0.30, wy + wh - 0.38], color=C_CORAL, lw=1.0, ls=":", zorder=5)

    t_norm = sig["t"] / 63.0
    xs = px0 + (px1 - px0) * t_norm
    ch_cols = [C_PURPLE_DARK, C_GREY_DARK, C_TEAL_DARK]
    ch_lbls = [r"$c_1$", r"$c_2$", r"$c_K$"]
    x_norm = sig["x_norm"]
    baselines = [wy + 1.26, wy + 0.87, wy + 0.48]
    scales = [0.085, 0.105, 0.155]
    offsets = [2.35, -1.25, 0.08]
    for j in range(3):
        ys = baselines[j] + scales[j] * (x_norm[:, j] - offsets[j])
        ax.plot(xs, ys, color=ch_cols[j], lw=1.7, zorder=6)
        ax.text(wx + 0.10, baselines[j], ch_lbls[j], fontsize=19.3, color=ch_cols[j], fontweight="bold", ha="left", va="center", zorder=7)
    ax.text((px0 + px1) / 2.0, wy + 0.06, r"$64$ steps ($t{-}63 \to t$)", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 2. Safe Train-Only Scaler
    sx, sy, sw, sh = 0.36, 5.88, 3.14, 1.36
    _arrow(ax, (wx + ww / 2.0, wy), (sx + sw / 2.0, sy + sh), color=C_GREY_DARK, lw=1.9)
    _rbox(ax, sx, sy, sw, sh, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=3)
    ax.text(sx + sw / 2.0, sy + sh - 0.08, r"Safe Scaler ($\mu_{\mathrm{tr}},\sigma_{\mathrm{tr}}$ on $\mathbf{X}_{\mathrm{tr}}$)", fontsize=19.3, fontweight="bold", color=C_INK, ha="center", va="top", zorder=5)
    ax.text(sx + sw / 2.0, sy + 0.68, r"$\mathbf{X}_{\mathrm{n}} = (\mathbf{X}_t - \mu_{\mathrm{tr}}) / \sigma_{\mathrm{tr}}$", fontsize=19.5, color=C_INK, ha="center", va="center", zorder=5)
    ax.text(sx + sw / 2.0, sy + 0.14, r"$\sigma_{\mathrm{tr}} = \max(\sigma, 0.05)$ (flat$\to 1$)", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=5)

    return (sx + sw, sy + sh / 2.0)


def _draw_zone_b_galilean_mask_lift(
    ax: plt.Axes,
    sig: dict[str, np.ndarray],
    xn_out: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Zone B (Row 1 Middle): Galilean Split, Train-Only dc_net, Eddy Mask & Linear(K+1->32)+SiLU."""
    _rbox(ax, 3.82, 5.74, 8.30, 4.14, C_TEAL_TINT, C_TEAL_DARK, lw=1.25, r=0.12, ls="--", zorder=1)
    ax.text(3.98, 9.78, "B. Galilean Split, Eddy Mask & Input Lift", fontsize=21.0, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top", zorder=4)

    # Junction at (4.02, 6.56): branches up to Temporal Mean and right to Difference (-)
    j_pt = (4.02, xn_out[1])
    _wire(ax, [xn_out, j_pt], color=C_GREY_DARK, lw=2.0, arrow=False)
    _dot(ax, j_pt[0], j_pt[1], color=C_GREY_DARK)

    mx, my, mw, mh = 4.20, 8.08, 1.06, 1.06
    _wire(ax, [j_pt, (j_pt[0], my + mh / 2.0), (mx, my + mh / 2.0)], color=C_PURPLE_DARK, lw=1.9, arrow=True)
    _rbox(ax, mx, my, mw, mh, C_PURPLE_TINT, C_PURPLE_DARK, lw=1.45, r=0.07, zorder=4)
    ax.text(mx + mw / 2.0, my + 0.74, r"$\langle \mathbf{X}_{\mathrm{n}} \rangle_t$", fontsize=19.3, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="center", zorder=6)
    ax.text(mx + mw / 2.0, my + 0.30, r"$(1/64)\!\sum_t$", fontsize=19.3, color=C_PURPLE_DARK, ha="center", va="center", zorder=6)

    sub_x, sub_y = 4.73, xn_out[1]
    _arrow(ax, j_pt, (sub_x - 0.22, sub_y), color=C_GREY_DARK, lw=1.9)
    _arrow(ax, (mx + mw / 2.0, my), (sub_x, sub_y + 0.22), color=C_PURPLE_DARK, lw=1.8, ls="--")
    _op_node(ax, sub_x, sub_y, r"$-$", radius=0.22, fc=C_WHITE, ec=C_TEAL_DARK, txt_color=C_TEAL_DARK, fontsize=22.0)
    ax.text(sub_x - 0.28, sub_y + 0.22, r"$+$", fontsize=19.3, fontweight="bold", color=C_GREY_DARK, ha="center", va="center", zorder=8)
    ax.text(sub_x + 0.22, sub_y + 0.36, r"$-$", fontsize=19.3, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="center", zorder=8)

    # --- Upper Track (Dashed Purple): x_dc -> + 0.15 eps -> dc_net ---
    _rbox(ax, 5.36, 7.88, 6.68, 1.58, C_PURPLE_TINT, C_PURPLE, lw=1.25, r=0.09, ls="--", zorder=2)
    dx, dy, dw, dh = 5.44, 8.00, 2.30, 1.34
    _arrow(ax, (mx + mw, my + mh / 2.0), (dx, my + mh / 2.0), color=C_PURPLE_DARK, lw=1.9, ls="--")
    _rbox(ax, dx, dy, dw, dh, C_WHITE, C_PURPLE_DARK, lw=1.35, r=0.07, ls="--", zorder=3)
    ax.text(dx + dw / 2.0, dy + dh - 0.06, r"$\mathbf{x}_{\mathrm{dc}} \in \mathbb{R}^{1 \times K}$ (DC)", fontsize=19.3, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)
    dc_cols = [C_PURPLE_DARK, C_GREY_DARK, C_TEAL_DARK]
    for j, col in enumerate(dc_cols):
        yb = dy + 0.84 - j * 0.23
        ax.plot([dx + 0.18, dx + dw - 0.18], [yb, yb], color=col, lw=2.1, zorder=5)
    ax.text(dx + dw / 2.0, dy + 0.06, r"$\mathbf{X}_{\mathrm{n}}{+}\Delta \Rightarrow \mathbf{x}_{\mathrm{osc}}$ inv.", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # Noise node + 0.15 eps_dc
    nx, ny = 8.24, 8.66
    _arrow(ax, (dx + dw, ny), (nx - 0.20, ny), color=C_PURPLE_DARK, lw=1.9, ls="--")
    _op_node(ax, nx, ny, r"$+$", radius=0.20, fc=C_WHITE, ec=C_PURPLE_DARK, txt_color=C_PURPLE_DARK, fontsize=20.0)
    ax.text(nx, ny - 0.30, r"$0.15\,\epsilon_{\mathrm{dc}}$", fontsize=19.3, color=C_PURPLE_DARK, ha="center", va="top", zorder=7)

    # dc_net MLP
    cx, cy, cw, ch = 8.70, 8.00, 3.24, 1.34
    _arrow(ax, (nx + 0.20, ny), (cx, ny), color=C_PURPLE_DARK, lw=1.9, ls="--")
    _rbox(ax, cx, cy, cw, ch, C_WHITE, C_PURPLE_DARK, lw=1.35, r=0.07, ls="--", zorder=3)
    ax.text(cx + cw / 2.0, cy + ch - 0.06, r"$\mathrm{dc\_net}$ ($\mathrm{SiLU}$ MLP)", fontsize=19.5, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)
    bx_s = cx + 0.28
    for bh_i, fc_i in [(0.48, C_PURPLE_MID), (0.28, C_PURPLE), (0.48, C_PURPLE_MID)]:
        _rbox(ax, bx_s, cy + 0.62 - bh_i / 2.0, 0.15, bh_i, fc_i, C_PURPLE_DARK, lw=1.0, r=0.02, zorder=4)
        bx_s += 0.22
    ax.text(cx + 1.04, cy + 0.64, r"$K \to d_{\mathrm{dc}} \to K$", fontsize=19.3, color=C_INK, ha="left", va="center", zorder=6)
    ax.text(cx + cw / 2.0, cy + 0.06, r"$d_{\mathrm{dc}}{=}\mathrm{clip}(\lfloor(K{+}1)/2\rfloor,2,12)$", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # --- Lower Track (Solid Teal): Zero-Mean x_osc + Masked Tail + Binary M_t -> Linear(K+1->32)+SiLU ---
    ox, oy, ow, oh = 5.48, 5.86, 3.38, 1.88
    _arrow(ax, (sub_x + 0.22, sub_y), (ox, sub_y), color=C_TEAL_DARK, lw=2.0)
    _rbox(ax, ox, oy, ow, oh, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=3)
    ax.text(ox + ow / 2.0, oy + oh - 0.06, r"$\mathbf{x}_{\mathrm{osc}} \in \mathbb{R}^{64 \times K}$ & Mask ($E{=}8$)", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)

    px0, px1 = ox + 0.16, ox + ow - 0.16
    y_zero = oy + 1.08
    ax.plot([px0, px1], [y_zero, y_zero], color=C_GREY_LIGHT, lw=1.0, ls="--", zorder=4)
    # Show trailing E=8 masked zone cleanly with 24% visual slot so m_mask sits cleanly inside
    tx_eddy = px0 + 0.75 * (px1 - px0)
    ax.add_patch(Rectangle((tx_eddy, oy + 0.68), px1 - tx_eddy, 0.80, facecolor=C_CORAL_TINT, edgecolor=C_CORAL, lw=1.1, ls="--", zorder=5))
    ax.text((tx_eddy + px1) / 2.0, oy + 1.08, r"$\mathbf{m}_{\mathrm{mask}}$", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="center", va="center", zorder=7)

    xs_obs = px0 + (tx_eddy - px0) * (np.linspace(0.0, 1.0, 57))
    osc_cols = [C_PURPLE_DARK, C_GREY_DARK, C_TEAL_DARK]
    for j, col in enumerate(osc_cols):
        ys_obs = y_zero + 0.40 * sig["x_osc"][:57, j]
        ax.plot(xs_obs, ys_obs, color=col, lw=1.55, zorder=6)

    by0, by1 = oy + 0.14, oy + 0.48
    ax.add_patch(Rectangle((px0, by0), tx_eddy - px0, by1 - by0, facecolor=C_TEAL_MID, edgecolor=C_TEAL_DARK, lw=1.0, zorder=4))
    ax.add_patch(Rectangle((tx_eddy, by0), px1 - tx_eddy, 0.09, facecolor=C_CORAL_MID, edgecolor=C_CORAL_DARK, lw=1.0, zorder=4))
    ax.text((px0 + tx_eddy) / 2.0, (by0 + by1) / 2.0, r"$\mathbf{M}_t{=}1$ (56 obs.)", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text((tx_eddy + px1) / 2.0, by0 + 0.14, "0", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="center", va="bottom", zorder=6)

    # Lift Box: Concat + Linear(K+1 -> 32) + SiLU
    lx, ly, lw, lh = 9.10, 5.86, 2.94, 1.88
    _arrow(ax, (ox + ow, oy + oh / 2.0), (lx, oy + oh / 2.0), color=C_TEAL_DARK, lw=2.0)
    _rbox(ax, lx, ly, lw, lh, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=3)
    ax.text(lx + lw / 2.0, ly + lh - 0.10, r"$\mathrm{Concat}\,[\tilde{\mathbf{x}}_{\mathrm{in}} \,\|\, \mathbf{M}_t]$", fontsize=19.5, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)
    ax.text(lx + lw / 2.0, ly + 1.06, r"$\tilde{\mathbf{x}}_{\mathrm{in}}{=}\mathbf{M}_t\mathbf{x}_{\mathrm{osc}}{+}(1{-}\mathbf{M}_t)\mathbf{m}_{\mathrm{mask}}$", fontsize=19.3, color=C_SUB, ha="center", va="center", zorder=6)
    ax.text(lx + lw / 2.0, ly + 0.56, r"$\mathrm{Lin}(K{+}1\!\to\!32) + \mathrm{SiLU}$", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text(lx + lw / 2.0, ly + 0.10, r"$\mathbf{h}^{(0)} \in \mathbb{R}^{64 \times 32}$", fontsize=19.3, color=C_INK, ha="center", va="bottom", zorder=6)

    osc_tap = (ox + 1.90, oy)
    _dot(ax, osc_tap[0], osc_tap[1], color=C_TEAL_DARK)

    return (cx + cw, cy + ch / 2.0), (lx + lw / 2.0, ly), osc_tap


def _draw_zone_c_parseval_loss(
    ax: plt.Axes,
    dc_hat_out: tuple[float, float],
) -> tuple[float, float]:
    """Zone C (Row 1 Top-Right): Dashed Train-Only Parseval Training Objective."""
    zx, zy, zw, zh = 12.66, 7.80, 5.04, 2.08
    _rbox(ax, zx, zy, zw, zh, C_PURPLE_TINT, C_PURPLE_DARK, lw=1.35, r=0.12, ls="--", zorder=2)
    ax.text(zx + 0.16, zy + zh - 0.10, "C. Parseval Objective (Train-Only)", fontsize=20.5, fontweight="bold", color=C_PURPLE_DARK, ha="left", va="top", zorder=5)

    _arrow(ax, dc_hat_out, (zx, dc_hat_out[1]), color=C_PURPLE_DARK, lw=1.9, ls="--")
    ax.text(12.39, dc_hat_out[1] + 0.22, r"$\hat{\mathbf{x}}_{\mathrm{dc}}$", fontsize=19.5, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="bottom", zorder=7)

    cx, cy, cw, ch = zx + 0.06, zy + 0.12, zw - 0.12, 1.50
    _rbox(ax, cx, cy, cw, ch, C_WHITE, C_PURPLE_DARK, lw=1.3, r=0.07, ls="--", zorder=3)
    ax.text(cx + cw / 2.0, cy + ch - 0.08, r"$L = L_{\mathrm{L2}} + 0.5\,L_{\mathrm{H1}}$", fontsize=21.0, fontweight="bold", color=C_INK, ha="center", va="top", zorder=5)
    ax.text(cx + cw / 2.0, cy + 0.80, r"$L_{\mathrm{L2}} = \mathrm{MSE}(\hat{\mathbf{x}}_{\mathrm{dc}} + \hat{\mathbf{x}}_{\mathrm{osc}},\,\mathbf{X}_{\mathrm{n}})$", fontsize=19.3, color=C_SUB, ha="center", va="center", zorder=5)
    ax.text(cx + cw / 2.0, cy + 0.42, r"$L_{\mathrm{H1}}{=}\mathrm{mean}(\omega^2|\mathrm{rFFT}(\hat{\mathbf{x}}_{\mathrm{osc}}{-}\mathbf{x}_{\mathrm{osc}})/64|^2)$", fontsize=19.3, color=C_SUB, ha="center", va="center", zorder=5)
    ax.text(cx + cw / 2.0, cy + 0.06, r"Train: rand $8$-mask $+ 0.25\,\epsilon$ noise (AdamW)", fontsize=19.3, color=C_PURPLE_DARK, ha="center", va="bottom", zorder=5)

    return (zx + 0.80, zy)


def _draw_zone_d_spectral_blocks(
    ax: plt.Axes,
    h0_out: tuple[float, float],
) -> tuple[float, float]:
    """Zone D (Row 2 Left): 2x Residual SpectralNSBlock with explicit spectral-operator circuit."""
    zx, zy, zw, zh = 0.32, 0.42, 10.22, 4.54
    _rbox(ax, zx + 0.09, zy + 0.09, zw, zh, C_TEAL_MID, C_TEAL_DARK, lw=1.1, r=0.12, zorder=1)
    _rbox(ax, zx, zy, zw, zh, C_TEAL_TINT, C_TEAL_DARK, lw=1.7, r=0.12, zorder=2)
    ax.text(zx + 0.18, zy + zh - 0.10, r"D. $2\times$ Residual $\mathrm{SpectralNSBlock}$ ($\ell = 1, 2;\; d = 32$)", fontsize=21.0, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top", zorder=5)

    split_x, split_y = 0.62, 2.74
    _wire(ax, [h0_out, (h0_out[0], 5.26), (0.14, 5.26), (0.14, split_y), (split_x, split_y)], color=C_TEAL_DARK, lw=2.2, arrow=False)
    ax.text(4.80, 5.34, r"Latent stream $\mathbf{h}^{(0)} \in \mathbb{R}^{64 \times 32}$", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="bottom", zorder=6)
    _dot(ax, split_x, split_y, color=C_TEAL_DARK)

    sum_x, sum_y = 10.18, 2.74

    # 1. Top Residual Identity Skip h
    _wire(ax, [(split_x, split_y), (split_x, 4.24), (sum_x, 4.24), (sum_x, sum_y + 0.22)], color=C_GREY_DARK, lw=1.9, arrow=True)
    ax.text((split_x + sum_x) / 2.0, 4.30, r"Residual Identity Skip $\mathbf{h} \in \mathbb{R}^{64 \times 32}$", fontsize=19.3, fontweight="bold", color=C_GREY_DARK, ha="center", va="bottom", zorder=6)

    # 2a. rFFT_t
    fx, fy, fw, fh = 0.86, 1.92, 1.24, 1.64
    _arrow(ax, (split_x, split_y), (fx, split_y), color=C_TEAL_DARK, lw=2.0)
    _rbox(ax, fx, fy, fw, fh, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(fx + fw / 2.0, fy + fh - 0.08, r"$\mathrm{rFFT}_t$", fontsize=19.8, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    stem_x = np.linspace(fx + 0.16, fx + fw - 0.16, 7)
    stem_h = [0.46, 0.38, 0.30, 0.22, 0.16, 0.12, 0.08]
    ax.plot([fx + 0.12, fx + fw - 0.12], [fy + 0.72, fy + 0.72], color=C_GREY_LIGHT, lw=1.0, zorder=5)
    for sx_i, sh_i in zip(stem_x, stem_h):
        ax.plot([sx_i, sx_i], [fy + 0.72, fy + 0.72 + sh_i], color=C_TEAL_DARK, lw=2.0, zorder=6)
    ax.text(fx + fw / 2.0, fy + 0.42, r"$\hat{\mathbf{u}} \in \mathbb{C}^{33 \times 32}$", fontsize=19.3, color=C_INK, ha="center", va="center", zorder=6)
    ax.text(fx + fw / 2.0, fy + 0.08, r"$\omega \in [0, 1]$", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 2b. Cayley Unitary Channel Mixer U = (I+S)^{-1}(I-S)
    cx, cy, cw, ch = 2.28, 1.72, 2.66, 2.04
    _arrow(ax, (fx + fw, split_y), (cx, split_y), color=C_TEAL_DARK, lw=2.0)
    _rbox(ax, cx, cy, cw, ch, C_WHITE, C_PURPLE_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(cx + cw / 2.0, cy + ch - 0.08, "Cayley Unitary Mixer", fontsize=19.5, fontweight="bold", color=C_PURPLE_DARK, ha="center", va="top", zorder=6)

    gx0, gy0, gs = cx + 0.14, cy + 0.64, 0.88
    cell = gs / 5.0
    for r_i in range(5):
        for c_i in range(5):
            rx = gx0 + c_i * cell
            ry = gy0 + (4 - r_i) * cell
            if r_i == c_i:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_WHITE, edgecolor=C_GREY_DARK, lw=0.7, zorder=5))
                ax.plot([rx + 0.02, rx + cell - 0.02], [ry + cell - 0.02, ry + 0.02], color=C_GREY, lw=0.9, zorder=6)
            elif r_i < c_i:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_PURPLE_MID, edgecolor=C_WHITE, lw=0.7, zorder=5))
            else:
                ax.add_patch(Rectangle((rx, ry), cell, cell, facecolor=C_TEAL_MID, edgecolor=C_WHITE, lw=0.7, zorder=5))
    ax.add_patch(Rectangle((gx0, gy0), gs, gs, facecolor="none", edgecolor=C_PURPLE_DARK, lw=1.1, zorder=7))
    ax.text(gx0 + gs + 0.12, cy + 1.32, r"$\mathbf{S}^\top = -\mathbf{S}$", fontsize=19.3, color=C_SUB, ha="left", va="center", zorder=6)
    ax.text(gx0 + gs + 0.12, cy + 0.96, r"$\mathbf{U}^\top\mathbf{U} = \mathbf{I}$", fontsize=19.3, fontweight="bold", color=C_PURPLE_DARK, ha="left", va="center", zorder=6)
    ax.text(gx0 + gs + 0.12, cy + 0.62, r"$\mathbf{U} \in \mathrm{SO}(32)$", fontsize=19.3, color=C_PURPLE_DARK, ha="left", va="center", zorder=6)
    ax.text(cx + cw / 2.0, cy + 0.12, r"$\mathbf{U} = (\mathbf{I}+\mathbf{S})^{-1}(\mathbf{I}-\mathbf{S})$", fontsize=19.3, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=6)

    # 2c. Viscous Wavenumber Damper (plotted curve) + Causal Wave Phase Multiplier
    vx, vy, vw, vh = 5.08, 2.86, 3.38, 1.30
    px_b, py_b, pw_b, ph_b = 5.08, 1.54, 3.38, 1.12
    _arrow(ax, (cx + cw, split_y + 0.28), (vx, vy + vh / 2.0), color=C_TEAL_DARK, lw=1.85)
    _arrow(ax, (cx + cw, split_y - 0.28), (px_b, py_b + ph_b / 2.0), color=C_TEAL_DARK, lw=1.85)

    # Viscous Damper Card with real plotted curves
    _rbox(ax, vx, vy, vw, vh, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(vx + vw / 2.0, vy + vh - 0.06, "Viscous Damper", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax_x0, ax_x1 = vx + 0.10, vx + 0.78
    ax_y0, ax_y1 = vy + 0.28, vy + vh - 0.42
    ax.plot([ax_x0, ax_x1], [ax_y0, ax_y0], color=C_GREY_DARK, lw=1.0, zorder=5)
    ax.plot([ax_x0, ax_x0], [ax_y0, ax_y1], color=C_GREY_DARK, lw=1.0, zorder=5)
    w_grid = np.linspace(0.0, 1.0, 33)
    for nu_val, col_nu in [(0.15, C_TEAL_DARK), (0.85, C_PURPLE_DARK), (2.10, C_GREY_DARK)]:
        atten = np.exp(-nu_val * (w_grid ** 2))
        ax.plot(ax_x0 + (ax_x1 - ax_x0) * w_grid, ax_y0 + (ax_y1 - ax_y0) * atten, color=col_nu, lw=1.7, zorder=6)
    ax.text(ax_x1, ax_y0 - 0.04, r"$\omega$", fontsize=19.3, color=C_SUB, ha="right", va="top", zorder=6)
    ax.text(vx + 0.88, vy + 0.68, r"$\exp(-\nu\,\omega^2)$", fontsize=19.3, fontweight="bold", color=C_INK, ha="left", va="center", zorder=6)
    ax.text(vx + 0.88, vy + 0.24, r"$\nu{=}\mathrm{softplus}(\nu_0){+}10^{-3}$", fontsize=19.3, color=C_SUB, ha="left", va="center", zorder=6)

    # Causal Phase Multiplier Card
    _rbox(ax, px_b, py_b, pw_b, ph_b, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(px_b + pw_b / 2.0, py_b + ph_b - 0.06, "Causal Wave Phase", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    uc_x, uc_y, uc_r = px_b + 0.62, py_b + 0.44, 0.26
    ax.add_patch(Circle((uc_x, uc_y), uc_r, facecolor=C_TEAL_TINT, edgecolor=C_TEAL_DARK, lw=1.15, zorder=5))
    ax.plot([uc_x - uc_r, uc_x + uc_r], [uc_y, uc_y], color=C_GREY_LIGHT, lw=0.8, zorder=5)
    ax.plot([uc_x, uc_x], [uc_y - uc_r, uc_y + uc_r], color=C_GREY_LIGHT, lw=0.8, zorder=5)
    _arrow(ax, (uc_x, uc_y), (uc_x + uc_r * 0.72, uc_y + uc_r * 0.68), color=C_PURPLE_DARK, lw=1.55, zorder=6)
    ax.text(px_b + 1.14, py_b + 0.42, r"$\exp(i\,\phi_{\mathrm{slope}}\,\omega)$", fontsize=19.3, fontweight="bold", color=C_INK, ha="left", va="center", zorder=6)

    # 2d. irFFT_64
    ix, iy, iw, ih = 8.66, 1.92, 1.12, 1.64
    _arrow(ax, (vx + vw, vy + vh / 2.0), (ix, split_y + 0.28), color=C_TEAL_DARK, lw=1.85)
    _arrow(ax, (px_b + pw_b, py_b + ph_b / 2.0), (ix, split_y - 0.28), color=C_TEAL_DARK, lw=1.85)
    _rbox(ax, ix, iy, iw, ih, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(ix + iw / 2.0, iy + ih - 0.12, r"$\mathrm{irFFT}_{64}$", fontsize=19.5, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax.text(ix + iw / 2.0, iy + 0.80, r"$\mathbf{h}_{\mathrm{spec}}$", fontsize=19.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)
    ax.text(ix + iw / 2.0, iy + 0.22, r"$\mathbb{R}^{64 \times 32}$", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 3. Bottom Local Nonlinear Residual MLP(LayerNorm(h))
    ln_x, ln_y, ln_w, ln_h = 1.60, 0.58, 2.34, 0.82
    mlp_x, mlp_y, mlp_w, mlp_h = 4.52, 0.58, 4.10, 0.82
    _wire(ax, [(split_x, split_y), (split_x, 0.99), (ln_x, 0.99)], color=C_GREY_DARK, lw=1.9, arrow=True)
    _rbox(ax, ln_x, ln_y, ln_w, ln_h, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=4)
    ax.text(ln_x + ln_w / 2.0, ln_y + ln_h / 2.0, r"$\mathrm{LayerNorm}(32)$", fontsize=19.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)

    _arrow(ax, (ln_x + ln_w, 0.99), (mlp_x, 0.99), color=C_GREY_DARK, lw=1.9)
    _rbox(ax, mlp_x, mlp_y, mlp_w, mlp_h, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=4)
    ax.text(mlp_x + mlp_w / 2.0, mlp_y + 0.54, r"$\mathrm{MLP}: 32 \to 64 \to 32$", fontsize=19.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6)
    ax.text(mlp_x + mlp_w / 2.0, mlp_y + 0.14, r"$\mathrm{SiLU}$ residual FFN", fontsize=19.3, color=C_SUB, ha="center", va="center", zorder=6)

    # Summing junction (+)
    _arrow(ax, (ix + iw, split_y), (sum_x - 0.22, sum_y), color=C_TEAL_DARK, lw=2.0)
    _wire(ax, [(mlp_x + mlp_w, 0.99), (sum_x, 0.99), (sum_x, sum_y - 0.22)], color=C_GREY_DARK, lw=1.9, arrow=True)
    _op_node(ax, sum_x, sum_y, r"$\oplus$", radius=0.22, fc=C_WHITE, ec=C_TEAL_DARK, txt_color=C_TEAL_DARK, fontsize=22.0)

    return (zx + zw, sum_y)


def _draw_zone_e_head_residual(
    ax: plt.Axes,
    sig: dict[str, np.ndarray],
    blk_out: tuple[float, float],
    loss_tap_pt: tuple[float, float],
    osc_tap: tuple[float, float],
) -> tuple[float, float]:
    """Zone E (Row 2 Middle-Right): Output Head, Zero-Mean Centering, and Masked 8-Step e_tail."""
    ex, ey, ew, eh = 10.92, 0.42, 3.26, 4.54
    _rbox(ax, ex, ey, ew, eh, C_GREY_TINT, C_GREY, lw=1.2, r=0.12, ls="--", zorder=1)
    ax.text(ex + 0.12, ey + eh - 0.10, "E. Head & Tail Residual", fontsize=20.6, fontweight="bold", color=C_GREY_DARK, ha="left", va="top", zorder=4)

    # 1. Final Projection: LN(32) -> Lin(32->d_bot) -> SiLU -> Lin(d_bot->K)
    px, py, pw, ph = 11.06, 2.16, 2.98, 1.14
    _arrow(ax, blk_out, (px, blk_out[1]), color=C_TEAL_DARK, lw=2.1)
    _rbox(ax, px, py, pw, ph, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=4)
    ax.text(px + pw / 2.0, py + ph - 0.07, r"$\mathrm{LN}(32)\!\to\!\mathrm{Lin}(32\!\to\!d_{\mathrm{bot}})$", fontsize=19.3, fontweight="bold", color=C_INK, ha="center", va="top", zorder=6)
    ax.text(px + pw / 2.0, py + 0.56, r"$\to\!\mathrm{SiLU}\!\to\!\mathrm{Lin}(d_{\mathrm{bot}}\!\to\!K)$", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="center", va="center", zorder=6)
    ax.text(px + pw / 2.0, py + 0.08, r"$d_{\mathrm{bot}} = \mathrm{clip}(K, 4, 16)$", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    # 2. Zero-Mean Centering
    zx, zy, zw, zh = 11.06, 3.52, 2.98, 1.04
    _arrow(ax, (px + pw / 2.0, py + ph), (zx + zw / 2.0, zy), color=C_TEAL_DARK, lw=2.0)
    _rbox(ax, zx, zy, zw, zh, C_WHITE, C_TEAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(zx + zw / 2.0, zy + zh - 0.08, "Zero-Mean Centering", fontsize=19.4, fontweight="bold", color=C_TEAL_DARK, ha="center", va="top", zorder=6)
    ax.text(zx + zw / 2.0, zy + 0.28, r"$\hat{\mathbf{x}}_{\mathrm{osc}} = \mathbf{y} - \langle\mathbf{y}\rangle_t \in \mathbb{R}^{64 \times K}$", fontsize=19.3, color=C_INK, ha="center", va="center", zorder=6)

    # Dashed tap UP from Zero-Mean to Parseval Loss (label cleanly to the left of wire!)
    _wire(ax, [(loss_tap_pt[0], zy + zh), loss_tap_pt], color=C_PURPLE_DARK, lw=1.85, ls="--", arrow=True)
    ax.text(loss_tap_pt[0] - 0.14, 6.26, r"$\hat{\mathbf{x}}_{\mathrm{osc}}$" + "\n(train)", fontsize=19.3, fontweight="bold", color=C_PURPLE_DARK, ha="right", va="center", zorder=6)

    # 3. Clean inference bypass x_osc[:, -8:] with IEEE semicircular hop over h^{(0)} at y=5.26
    bx = 10.74
    _wire(ax, [osc_tap, (osc_tap[0], 5.54), (bx, 5.54), (bx, 5.38)], color=C_TEAL_DARK, lw=1.85, arrow=False)
    ax.add_patch(Arc((bx, 5.26), 0.24, 0.24, angle=0, theta1=270, theta2=90, color=C_TEAL_DARK, lw=1.85, zorder=9))
    _wire(ax, [(bx, 5.14), (bx, 1.38), (11.08, 1.38)], color=C_TEAL_DARK, lw=1.85, arrow=True)
    ax.text(bx + 0.14, 5.26, r"$\mathbf{x}_{\mathrm{osc}}[:,-8{:}]$", fontsize=19.3, fontweight="bold", color=C_TEAL_DARK, ha="left", va="center", zorder=8)

    # Comparator (-) between x_hat_osc[-8:] and x_osc[-8:]
    comp_x, comp_y = 11.30, 1.38
    _wire(ax, [(zx + zw, 4.04), (14.10, 4.04), (14.10, 1.98), (comp_x, 1.98), (comp_x, comp_y + 0.22)], color=C_TEAL_DARK, lw=1.85, arrow=True)
    _op_node(ax, comp_x, comp_y, r"$-$", radius=0.22, fc=C_CORAL_TINT, ec=C_CORAL_DARK, txt_color=C_CORAL_DARK, fontsize=22.0)

    # Masked 8-step eddy tail residual overlay plot
    rx, ry, rw, rh = 11.68, 0.56, 2.34, 1.34
    _arrow(ax, (comp_x + 0.22, comp_y), (rx, comp_y), color=C_CORAL_DARK, lw=1.9)
    _rbox(ax, rx, ry, rw, rh, C_WHITE, C_CORAL_DARK, lw=1.4, r=0.07, zorder=4)
    ax.text(rx + rw / 2.0, ry + rh - 0.06, r"$\mathbf{e}_{\mathrm{tail}} \in \mathbb{R}^{8 \times K}$", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    px0, px1 = rx + 0.16, rx + rw - 0.16
    tau = np.linspace(0.0, 1.0, 8)
    xs_tail = px0 + (px1 - px0) * tau
    y_mid = ry + 0.54
    y_true = y_mid + 0.34 * sig["x_osc"][56:, 2]
    y_pred = y_mid + 0.34 * sig["x_hat_tail"][:, 2]
    ax.fill_between(xs_tail, y_true, y_pred, facecolor=C_CORAL_TINT, edgecolor="none", zorder=5)
    ax.plot(xs_tail, y_true, color=C_CORAL_DARK, lw=1.85, zorder=6)
    ax.plot(xs_tail, y_pred, color=C_TEAL_DARK, lw=1.65, ls="--", zorder=6)
    ax.text(rx + rw / 2.0, ry + 0.06, r"$[-8{:}]$ tail residual", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)

    return (rx + rw, ry + rh / 2.0)


def _draw_zone_f_scoring(
    ax: plt.Axes,
    sig: dict[str, np.ndarray],
    etail_out: tuple[float, float],
) -> None:
    """Zone F (Row 2 Right, extending up cleanly): RMS Energy + H1 Enstrophy -> ShockOnly S(t)."""
    fx, fy, fw, fh = 14.34, 0.42, 3.42, 7.18
    _rbox(ax, fx, fy, fw, fh, C_CORAL_TINT, C_CORAL, lw=1.35, r=0.12, ls="--", zorder=1)
    ax.text(fx + 0.14, fy + fh - 0.10, "F. ShockOnly Score", fontsize=21.0, fontweight="bold", color=C_CORAL_DARK, ha="left", va="top", zorder=4)
    ax.text(fx + 0.14, fy + fh - 0.46, "(0 post-hoc rules)", fontsize=19.3, fontweight="bold", color=C_SUB, ha="left", va="top", zorder=4)

    sp_x, sp_y = 14.48, etail_out[1]
    _wire(ax, [etail_out, (sp_x, sp_y)], color=C_CORAL_DARK, lw=2.1, arrow=False)
    _dot(ax, sp_x, sp_y, color=C_CORAL_DARK)

    # 1. RMS Energy Card (bottom) - spacious 1.44 in height, clean \sqrt{K}
    rx, ry, rw, rh = 14.62, 0.56, 2.74, 1.44
    _arrow(ax, (sp_x, sp_y), (rx, sp_y), color=C_CORAL_DARK, lw=2.0)
    _rbox(ax, rx, ry, rw, rh, C_WHITE, C_GREY_DARK, lw=1.35, r=0.07, zorder=3)
    ax.text(rx + rw / 2.0, ry + rh - 0.10, "RMS Energy", fontsize=19.5, fontweight="bold", color=C_INK, ha="center", va="top", zorder=5)
    ax.text(rx + rw / 2.0, ry + 0.80, r"$\mathrm{RMS}(\mathbf{e}_{\mathrm{tail}}) =$", fontsize=19.3, color=C_INK, ha="center", va="center", zorder=5)
    ax.text(rx + rw / 2.0, ry + 0.28, r"$(1/8)\sum_\tau \|\mathbf{e}_{\mathrm{tail}}(\tau)\|_2 / \sqrt{K}$", fontsize=19.3, color=C_SUB, ha="center", va="center", zorder=5)

    # 2. H1 Wavenumber-Weighted Enstrophy Card (middle) - spacious 2.22 in height
    hx, hy, hw, hh = 14.62, 2.20, 2.74, 2.22
    _wire(ax, [(sp_x, sp_y), (sp_x, hy + hh / 2.0), (hx, hy + hh / 2.0)], color=C_CORAL_DARK, lw=2.0, arrow=True)
    _rbox(ax, hx, hy, hw, hh, C_WHITE, C_CORAL_DARK, lw=1.4, r=0.07, zorder=3)
    ax.text(hx + hw / 2.0, hy + hh - 0.08, r"$H^1$ Enstrophy ($\mathrm{rFFT}_8$)", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    bx0, bx1 = hx + 0.28, hx + hw - 0.24
    by0, by1 = hy + 0.80, hy + hh - 0.48
    ax.plot([bx0, bx1], [by0, by0], color=C_GREY_DARK, lw=1.0, zorder=5)
    h1_vals = sig["h1_spec"]
    h1_norm = h1_vals / max(float(np.max(h1_vals)), 1e-8)
    bar_centers = np.linspace(bx0 + 0.20, bx1 - 0.20, len(h1_norm))
    bar_w = 0.26
    for idx, (bc, bv) in enumerate(zip(bar_centers, h1_norm)):
        fc_bar = C_CORAL if idx >= 3 else C_TEAL
        ec_bar = C_CORAL_DARK if idx >= 3 else C_TEAL_DARK
        ax.add_patch(Rectangle((bc - bar_w / 2.0, by0), bar_w, max(0.05, (by1 - by0) * bv), facecolor=fc_bar, edgecolor=ec_bar, lw=0.9, zorder=6))
    ax.text(bx0, by0 - 0.05, r"$\omega{=}0$", fontsize=19.3, color=C_SUB, ha="left", va="top", zorder=6)
    ax.text(bx1, by0 - 0.05, r"$\omega{=}1$", fontsize=19.3, color=C_CORAL_DARK, fontweight="bold", ha="right", va="top", zorder=6)
    ax.text(hx + hw / 2.0, hy + 0.10, r"$H^1{=}(\mathrm{mean}(\omega^2\,|\hat{\mathbf{e}}|^2))^{1/2}$", fontsize=19.3, color=C_INK, ha="center", va="bottom", zorder=6)

    # 3. Equal-weight Fusion (+) -> S(t)
    sum_x, sum_y = 15.99, 4.84
    _arrow(ax, (sum_x, hy + hh), (sum_x, sum_y - 0.22), color=C_CORAL_DARK, lw=1.9)
    _wire(ax, [(rx + rw, ry + rh / 2.0), (17.56, ry + rh / 2.0), (17.56, sum_y), (sum_x + 0.22, sum_y)], color=C_GREY_DARK, lw=1.9, arrow=True)
    _op_node(ax, sum_x, sum_y, r"$\oplus$", radius=0.22, fc=C_WHITE, ec=C_CORAL_DARK, txt_color=C_CORAL_DARK, fontsize=22.0)
    ax.text(sum_x - 0.28, sum_y, r"$0.5 / 0.5$", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="right", va="center", zorder=8)

    # 4. Scalar Shock Score S(t) Live Causal Trace
    sx, sy, sw, sh = 14.54, 5.26, 2.98, 1.48
    _arrow(ax, (sum_x, sum_y + 0.22), (sum_x, sy), color=C_CORAL_DARK, lw=2.0)
    _rbox(ax, sx, sy, sw, sh, C_WHITE, C_CORAL_DARK, lw=1.45, r=0.07, zorder=3)
    ax.text(sx + sw / 2.0, sy + sh - 0.06, r"$S(t) = 0.5\,\mathrm{RMS} + 0.5\,H^1$", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="center", va="top", zorder=6)

    t_sc = np.linspace(0.0, 1.0, 80)
    s_curve = 0.16 + 0.06 * np.sin(18.0 * t_sc) ** 2 + 0.68 * np.exp(-((t_sc - 0.72) / 0.08) ** 2)
    tau_thr = 0.48
    px0, px1 = sx + 0.16, sx + sw - 0.16
    py0, py1 = sy + 0.34, sy + sh - 0.38
    xs_sc = px0 + (px1 - px0) * t_sc
    ys_sc = py0 + (py1 - py0) * s_curve
    y_thr = py0 + (py1 - py0) * tau_thr
    ax.fill_between(xs_sc, y_thr, ys_sc, where=(s_curve >= tau_thr), facecolor=C_CORAL_TINT, edgecolor="none", zorder=4)
    ax.plot([px0, px1], [y_thr, y_thr], color=C_CORAL_DARK, lw=1.4, ls="--", zorder=5)
    ax.plot(xs_sc, ys_sc, color=C_INK, lw=1.9, zorder=6)
    pk_i = int(np.argmax(s_curve))
    ax.scatter([xs_sc[pk_i]], [ys_sc[pk_i]], s=54, facecolor=C_CORAL_DARK, edgecolor=C_WHITE, lw=1.0, zorder=8)
    ax.text(px0 + 0.04, y_thr + 0.04, r"$\tau_{\mathrm{cal}}$", fontsize=19.3, fontweight="bold", color=C_CORAL_DARK, ha="left", va="bottom", zorder=7)
    ax.text(sx + sw / 2.0, sy + 0.06, r"Causal $\mathbf{X}_{\mathrm{cal}}$ cutoff", fontsize=19.3, color=C_SUB, ha="center", va="bottom", zorder=6)


def build_figure(preview_png: Path | None = None) -> None:
    """Build and export pure-vector SVG, TrueType PDF, and optional PNG preview."""
    _configure_ieee_typography()
    sig = _synthesize_sample_signals()

    fig = plt.figure(figsize=(17.9, 10.85), facecolor=C_WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 17.9)
    ax.set_ylim(0.0, 10.85)
    ax.axis("off")

    _draw_top_legend(ax)
    xn_out = _draw_zone_a_input(ax, sig)
    dc_hat_out, h0_out, osc_tap = _draw_zone_b_galilean_mask_lift(ax, sig, xn_out)
    loss_tap_pt = _draw_zone_c_parseval_loss(ax, dc_hat_out)
    blk_out = _draw_zone_d_spectral_blocks(ax, h0_out)
    etail_out = _draw_zone_e_head_residual(ax, sig, blk_out, loss_tap_pt, osc_tap)
    _draw_zone_f_scoring(ax, sig, etail_out)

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
