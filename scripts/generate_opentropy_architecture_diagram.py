"""Generate the true-vector IEEE TNNLS Figure 1 architecture diagram (Laminar-JEPA).

Draws an IEEE Transactions signal-flow schematic for Laminar-JEPA (M=3 horizons):
Stage 1 symmetric online & EMA encoders with shared healthy mean centering,
Stage 2 multi-horizon residual MLP + ZCA whitening, and Stages 3-4 as a 4-block
relational-transition head (128-dial split, causal clamped transition filter,
cross-dial peer attention, and softmax saliency threshold gate). Exports 100%
pure-vector SVG and TrueType PDF.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "NCAD_CS" / "figures"
SVG_PATH = FIG_DIR / "opentropy_jepa_architecture.svg"
PDF_PATH = FIG_DIR / "opentropy_jepa_architecture.pdf"

# Harmonious grayscale-safe editorial palette (Ink Navy / Deep Teal / Twilight Plum / Coral)
C_NAVY = "#1E2D3D"
C_PANEL_BG = "#FFFFFF"
C_PANEL_EDGE = "#D4DEE7"
C_DIVIDER = "#E3EAF1"
C_TEXT = "#18232F"
C_SUBTEXT = "#4B5F73"

C_CTX_FILL = "#5E7F99"
C_CTX_EDGE = "#2B465E"
C_CTX_TRACK = "#F2F6FA"
C_CTX_TRACK_EDGE = "#C3D3E2"
C_CTX_ENC = "#CDE0EE"

C_TGT_FILL = "#704E96"
C_TGT_EDGE = "#432766"
C_TGT_TRACK = "#F7F3FB"
C_TGT_TRACK_EDGE = "#D2C3E4"
C_TGT_ENC = "#583D7C"
C_PREF = ["#B89ED6", "#9371BC", "#6A4796"]

C_TEAL = "#0D7377"
C_TEAL_MID = "#2F7D80"
C_TEAL_LIGHT = "#F2FAFA"
C_TEAL_BADGE = "#E2F3F3"
C_TEAL_CELLS = ["#D4ECEC", "#9BD0D0", "#5FA8AA", "#0D7377"]

C_ALARM = "#C0394B"
C_ALARM_BG = "#FDF4F5"
C_OBJ_BG = "#F3F6FA"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.2,
    r: float = 0.08,
    ls: str = "-",
    zorder: int = 3,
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
    color: str = C_NAVY,
    lw: float = 1.6,
    ls: str = "-",
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.6,head_width=3.3",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _polyline_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = C_NAVY,
    lw: float = 1.6,
    ls: str = "-",
    zorder: int = 6,
) -> None:
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def _draw_stage_frames(ax: plt.Axes) -> None:
    stages = [
        (0.06, 4.22, "STAGE 1 \u00b7 SYMMETRIC JEPA ENCODERS", C_NAVY),
        (4.42, 2.86, "STAGE 2 \u00b7 PREDICT & WHITEN", C_NAVY),
        (7.46, 6.48, "STAGES 3\u20134 \u00b7 128-MONITOR RELATIONAL-TRANSITION HEAD", C_TEAL),
    ]
    for x, w, title, accent in stages:
        _rbox(ax, x, 0.08, w, 4.56, C_PANEL_BG, C_PANEL_EDGE, lw=1.0, r=0.08, zorder=1)
        ax.add_patch(Rectangle((x + 0.04, 4.58), w - 0.08, 0.06, facecolor=accent, edgecolor="none", zorder=4))
        ax.plot([x + 0.08, x + w - 0.08], [4.24, 4.24], color=C_DIVIDER, lw=0.9, zorder=2)
        ax.text(
            x + w / 2.0,
            4.41,
            title,
            ha="center",
            va="center",
            fontsize=11.6,
            fontweight="bold",
            color=accent,
            zorder=4,
        )


def _draw_stage1(ax: plt.Axes) -> tuple[tuple[float, float], tuple[float, float]]:
    # Left vertical time rail
    _arrow(ax, (0.26, 3.92), (0.26, 0.48), color=C_SUBTEXT, lw=1.2, zorder=5)
    ax.text(0.16, 2.20, "Time", ha="center", va="center", rotation=90, fontsize=12.2, color=C_SUBTEXT, fontweight="bold", zorder=5)

    # Context window (top vertical block, Slate Blue)
    _rbox(ax, 0.37, 2.12, 0.82, 1.84, C_CTX_FILL, C_CTX_EDGE, lw=1.5, r=0.06, zorder=4)
    ax.text(0.78, 3.50, "Context", ha="center", va="center", fontsize=12.6, fontweight="bold", color="white", zorder=5)
    ax.text(0.78, 3.19, "Window", ha="center", va="center", fontsize=12.6, fontweight="bold", color="white", zorder=5)
    ax.text(0.78, 2.77, r"$\mathbf{x}_{\mathrm{ctx}}$", ha="center", va="center", fontsize=14.0, color="white", zorder=5)
    ax.text(0.78, 2.41, r"($C\!=\!256$)", ha="center", va="center", fontsize=11.8, color="#ECF3FA", zorder=5)

    # Split boundary at index t
    ax.plot([0.31, 1.58], [2.03, 2.03], color=C_NAVY, lw=1.3, ls="--", zorder=5)
    ax.text(
        0.30,
        2.03,
        r"$t$",
        ha="right",
        va="center",
        fontsize=13.4,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.05", fc=C_PANEL_BG, ec="none"),
        zorder=6,
    )

    # Target (Suspect) window (bottom vertical block, Plum Purple)
    _rbox(ax, 0.37, 0.48, 0.82, 1.46, C_TGT_FILL, C_TGT_EDGE, lw=1.5, r=0.06, zorder=4)
    ax.text(0.78, 1.62, "Target", ha="center", va="center", fontsize=12.6, fontweight="bold", color="white", zorder=5)
    ax.text(0.78, 1.32, "(Suspect)", ha="center", va="center", fontsize=11.6, color="#F0E8FA", zorder=5)
    ax.text(0.78, 0.96, r"$\mathbf{x}_{\mathrm{tgt}}$", ha="center", va="center", fontsize=14.0, color="white", zorder=5)
    ax.text(0.78, 0.67, r"($S\!=\!64$)", ha="center", va="center", fontsize=11.6, color="#F0E8FA", zorder=5)

    # Nested M=3 vertical prefix bars starting at y=1.94 downward
    bar_specs = [
        (1.24, 0.365, C_PREF[0]),
        (1.34, 0.730, C_PREF[1]),
        (1.44, 1.460, C_PREF[2]),
    ]
    for bx, bh, col in bar_specs:
        ax.add_patch(Rectangle((bx, 1.94 - bh), 0.08, bh, facecolor=col, edgecolor=C_TGT_EDGE, linewidth=0.9, zorder=4))

    ax.text(
        0.94,
        0.22,
        r"$W\!=\!320 \;\vert\; M\!=\!3\!:\!\{16,32,64\}$",
        ha="center",
        va="center",
        fontsize=10.6,
        color=C_TGT_EDGE,
        fontweight="bold",
        zorder=5,
    )

    # Top track container (Past Context / Online)
    _rbox(ax, 1.88, 2.36, 2.30, 1.68, C_CTX_TRACK, C_CTX_TRACK_EDGE, lw=1.0, r=0.08, zorder=2)
    ax.text(3.03, 3.86, "PAST CONTEXT (Online)", ha="center", va="center", fontsize=11.2, fontweight="bold", color=C_CTX_EDGE, zorder=4)

    _arrow(ax, (1.19, 3.06), (1.94, 3.06), color=C_CTX_EDGE, lw=1.7, zorder=6)

    trap = Polygon(
        [(1.94, 2.56), (2.78, 2.68), (2.78, 3.44), (1.94, 3.56)],
        closed=True,
        facecolor=C_CTX_ENC,
        edgecolor=C_CTX_EDGE,
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(trap)
    ax.text(2.36, 3.21, r"Online $E_\theta$", ha="center", va="center", fontsize=11.8, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(2.36, 2.88, "rFFT + TCN", ha="center", va="center", fontsize=10.8, color=C_CTX_EDGE, zorder=5)

    _arrow(ax, (2.78, 3.06), (2.91, 3.06), color=C_CTX_EDGE, lw=1.45, zorder=6)
    _rbox(ax, 2.91, 2.67, 0.66, 0.78, C_TEAL_MID, "#1F585A", lw=1.3, r=0.06, zorder=4)
    ax.text(3.24, 3.20, r"$-\bar{\mu}_{\mathrm{ctx}}$", ha="center", va="center", fontsize=12.0, fontweight="bold", color="white", zorder=5)
    ax.text(3.24, 2.86, "LN", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#D9F2F2", zorder=5)

    _arrow(ax, (3.57, 3.06), (3.78, 3.06), color=C_TEAL_MID, lw=1.45, zorder=6)
    z_ctx_pos = (3.92, 3.06)
    ax.add_patch(Circle(z_ctx_pos, 0.12, fc=C_TEAL_MID, ec="#1B4D4F", lw=1.4, zorder=5))
    ax.text(3.92, 3.38, r"$z_{\mathrm{ctx}}$", ha="center", va="center", fontsize=13.0, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(3.92, 2.72, "32D", ha="center", va="center", fontsize=11.2, color=C_SUBTEXT, zorder=5)

    # Training sync dashed arrows: weight EMA + mean-vector copy
    _arrow(ax, (2.36, 2.56), (2.36, 1.69), color=C_SUBTEXT, lw=1.35, ls="--", zorder=5)
    ax.text(
        2.25,
        2.14,
        "Weight EMA (train)",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=C_SUBTEXT,
        bbox=dict(boxstyle="round,pad=0.06", fc=C_PANEL_BG, ec="none"),
        zorder=6,
    )
    _arrow(ax, (3.24, 2.67), (3.24, 1.61), color=C_TEAL_MID, lw=1.3, ls="--", zorder=5)
    ax.text(
        3.56,
        2.14,
        r"Copy $\bar{\mu}_{\mathrm{ctx}}$",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=C_TEAL_MID,
        bbox=dict(boxstyle="round,pad=0.06", fc=C_PANEL_BG, ec="none"),
        zorder=6,
    )

    # Bottom track container (Actual Future / Weight EMA)
    _rbox(ax, 1.88, 0.34, 2.30, 1.54, C_TGT_TRACK, C_TGT_TRACK_EDGE, lw=1.0, r=0.08, zorder=2)
    ax.text(3.03, 0.50, "ACTUAL FUTURE (Weight EMA)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_TGT_EDGE, zorder=4)

    _arrow(ax, (1.52, 1.22), (1.94, 1.22), color=C_TGT_EDGE, lw=1.7, zorder=6)
    ax.plot([1.63, 1.69], [1.12, 1.32], color=C_TGT_EDGE, lw=1.6, zorder=7)
    ax.plot([1.71, 1.77], [1.12, 1.32], color=C_TGT_EDGE, lw=1.6, zorder=7)
    ax.text(1.70, 0.88, "stop-\ngrad", ha="center", va="center", fontsize=9.8, linespacing=0.92, color=C_TGT_EDGE, zorder=6)

    trap_ema = Polygon(
        [(1.94, 0.75), (2.78, 0.85), (2.78, 1.59), (1.94, 1.69)],
        closed=True,
        facecolor=C_TGT_ENC,
        edgecolor=C_TGT_EDGE,
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(trap_ema)
    ax.text(2.36, 1.37, r"Target $E_\phi$", ha="center", va="center", fontsize=11.8, fontweight="bold", color="white", zorder=5)
    ax.text(2.36, 1.05, "rFFT + TCN", ha="center", va="center", fontsize=10.8, color="#E8DCF8", zorder=5)

    _arrow(ax, (2.78, 1.22), (2.91, 1.22), color=C_TGT_EDGE, lw=1.45, zorder=6)
    _rbox(ax, 2.91, 0.84, 0.66, 0.76, C_TEAL_MID, "#1F585A", lw=1.3, r=0.06, zorder=4)
    ax.text(3.24, 1.36, r"$-\bar{\mu}_{\mathrm{ctx}}$", ha="center", va="center", fontsize=12.0, fontweight="bold", color="white", zorder=5)
    ax.text(3.24, 1.03, "LN", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#D9F2F2", zorder=5)

    _arrow(ax, (3.57, 1.22), (3.78, 1.22), color=C_TGT_EDGE, lw=1.55, zorder=6)
    for dy, col in zip([0.18, 0.0, -0.18], C_PREF):
        ax.add_patch(Circle((3.92, 1.22 + dy), 0.072, fc=col, ec=C_TGT_EDGE, lw=1.1, zorder=5))
    ax.text(3.92, 1.66, r"$z_{\mathrm{tgt}}^{(1..3)}$", ha="center", va="center", fontsize=12.4, fontweight="bold", color=C_TGT_EDGE, zorder=5)
    ax.text(3.92, 0.80, r"$3{\times}32$D", ha="center", va="center", fontsize=11.0, color=C_SUBTEXT, zorder=5)

    return z_ctx_pos, (4.00, 1.22)


def _draw_stage2(
    ax: plt.Axes,
    z_ctx_pos: tuple[float, float],
    z_tgt_pos: tuple[float, float],
) -> tuple[float, float]:
    # Parallel Multi-Horizon Predictor (sleek Residual MLP pill)
    _rbox(ax, 4.56, 3.14, 2.58, 0.88, "#1F3244", C_NAVY, lw=1.4, r=0.08, zorder=4)
    ax.text(5.85, 3.72, "Parallel Predictor", ha="center", va="center", fontsize=13.0, fontweight="bold", color="white", zorder=5)
    ax.text(5.85, 3.37, r"Residual MLP ($z_{\mathrm{ctx}}\!+\!\mathbf{p}_m,\,M\!=\!3$)", ha="center", va="center", fontsize=11.2, color="#DCE8F2", zorder=5)

    _polyline_arrow(ax, [(z_ctx_pos[0] + 0.12, z_ctx_pos[1]), (4.35, 3.06), (4.35, 3.58), (4.56, 3.58)], color=C_CTX_EDGE, lw=1.65)

    # Subtraction node (-)
    sub_pos = (4.92, 2.16)
    ax.add_patch(Circle(sub_pos, 0.18, fc="white", ec=C_NAVY, lw=1.55, zorder=5))
    ax.text(sub_pos[0], sub_pos[1], r"$-$", ha="center", va="center", fontsize=16.0, fontweight="bold", color=C_NAVY, zorder=6)

    _arrow(ax, (4.92, 3.14), (4.92, 2.34), color=C_NAVY, lw=1.65, zorder=6)
    ax.text(5.30, 2.75, r"$\hat{z}_{\mathrm{tgt}}^{(1..3)}$", ha="center", va="center", fontsize=12.6, fontweight="bold", color=C_TEXT, zorder=6)

    _polyline_arrow(ax, [z_tgt_pos, (4.92, z_tgt_pos[1]), (4.92, 1.98)], color=C_TGT_EDGE, lw=1.65)

    # Whitening arrow (-) -> E_tilde
    _arrow(ax, (5.10, 2.16), (5.80, 2.16), color=C_TEAL, lw=1.8, zorder=6)
    ax.text(5.45, 2.42, r"$\mathbf{\Omega}^{1/2}$", ha="center", va="center", fontsize=13.4, fontweight="bold", color=C_TEAL, zorder=6)
    ax.text(5.45, 1.90, "Eqs. (3\u20134)", ha="center", va="center", fontsize=11.0, color=C_SUBTEXT, zorder=6)

    # Whitened residual tensor grid (3x8 tiles representing 3x32)
    gx, gy, gw, gh = 5.84, 1.64, 1.32, 1.04
    _rbox(ax, gx - 0.04, gy - 0.04, gw + 0.08, gh + 0.08, "white", C_TEAL, lw=1.4, r=0.05, zorder=3)
    pattern = [
        [0, 1, 2, 1, 0, 2, 1, 0],
        [1, 2, 3, 2, 1, 1, 2, 1],
        [0, 1, 2, 3, 2, 1, 3, 2],
    ]
    cw, ch = gw / 8.0, gh / 3.0
    for r_idx in range(3):
        for c_idx in range(8):
            ax.add_patch(
                Rectangle(
                    (gx + c_idx * cw, gy + (2 - r_idx) * ch),
                    cw,
                    ch,
                    facecolor=C_TEAL_CELLS[pattern[r_idx][c_idx]],
                    edgecolor="white",
                    linewidth=0.85,
                    zorder=4,
                )
            )
    ax.text(gx + gw / 2.0, 2.86, r"Whitened $\tilde{\mathbf{E}}$", ha="center", va="center", fontsize=12.8, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(gx + gw / 2.0, 1.38, r"$3{\times}32$ residual tensor", ha="center", va="center", fontsize=11.2, color=C_SUBTEXT, zorder=5)

    # Training Objective pill
    _rbox(ax, 4.58, 0.24, 2.54, 0.76, C_OBJ_BG, "#8BA0B5", lw=1.2, r=0.07, zorder=4)
    ax.text(5.85, 0.76, "Training Objective (Eqs. 1\u20132)", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_NAVY, zorder=5)
    ax.text(5.85, 0.44, r"MSE + Anti-Collapse ($\mathcal{R}_\gamma$)", ha="center", va="center", fontsize=11.6, color=C_TEXT, zorder=5)
    ax.plot([5.04, 5.25, 5.25], [2.02, 1.78, 1.00], color="#8498AC", lw=1.2, ls=":", zorder=3)

    return (gx + gw + 0.04, 2.16)


def _draw_sum_junction(ax: plt.Axes, center: tuple[float, float], r: float = 0.16, color: str = C_TEAL) -> None:
    """Draw a standard signal-flow summing junction with '+' left and '-' bottom."""
    cx, cy = center
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=1.45, zorder=6))
    ax.text(cx, cy + 0.005, r"$\Sigma$", ha="center", va="center", fontsize=12.4, fontweight="bold", color=color, zorder=7)
    ax.text(cx - r - 0.08, cy + 0.14, r"$+$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=color, zorder=7)
    ax.text(cx - 0.13, cy - r - 0.08, r"$-$", ha="center", va="center", fontsize=11.4, fontweight="bold", color=color, zorder=7)


def _draw_decision_head(ax: plt.Axes, e_out: tuple[float, float]) -> None:
    # Single solid teal mainline from Stage 2 E_tilde -> Monitor Split (Stage 3)
    _arrow(ax, e_out, (7.56, e_out[1]), color=C_TEAL, lw=1.9, zorder=6)

    # ------------------------------------------------------------------
    # Block 1: Monitor Split (Eq. 5) -> d(t) in R^{128}_{>=0}
    # ------------------------------------------------------------------
    _rbox(ax, 7.56, 0.24, 1.04, 3.84, "#F5F2FA", "#704E96", lw=1.35, r=0.07, zorder=3)
    ax.text(8.08, 3.84, "Monitor Split", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TGT_EDGE, zorder=5)
    ax.text(8.08, 3.58, "(Eq. 5)", ha="center", va="center", fontsize=10.6, color=C_SUBTEXT, zorder=5)

    # Symmetric left fork bracket into 96 pos. (y=2.72) & 32 drift (y=1.60)
    ax.plot([7.56, 7.66], [2.16, 2.16], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.add_patch(Circle((7.66, 2.16), 0.036, fc=C_TGT_EDGE, ec="none", zorder=6))
    ax.plot([7.66, 7.66], [1.60, 2.72], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.plot([7.66, 7.76], [2.72, 2.72], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.plot([7.66, 7.76], [1.60, 1.60], color=C_TGT_EDGE, lw=1.25, zorder=5)

    _rbox(ax, 7.76, 2.40, 0.64, 0.64, "white", "#9E87BF", lw=1.0, r=0.05, zorder=4)
    ax.text(8.08, 2.84, r"$|\tilde{e}_{m,c}|$", ha="center", va="center", fontsize=11.0, color=C_TEXT, zorder=5)
    ax.text(8.08, 2.55, "96 pos.", ha="center", va="center", fontsize=10.0, color=C_SUBTEXT, zorder=5)

    _rbox(ax, 7.76, 1.28, 0.64, 0.64, "white", "#9E87BF", lw=1.0, r=0.05, zorder=4)
    ax.text(8.08, 1.72, r"$|\bar{e}_c|$", ha="center", va="center", fontsize=11.0, color=C_TEXT, zorder=5)
    ax.text(8.08, 1.43, "32 drift", ha="center", va="center", fontsize=10.0, color=C_SUBTEXT, zorder=5)

    # Symmetric right concat bracket merging at y=2.16 -> (8.60, 2.16)
    ax.plot([8.40, 8.50], [2.72, 2.72], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.plot([8.40, 8.50], [1.60, 1.60], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.plot([8.50, 8.50], [1.60, 2.72], color=C_TGT_EDGE, lw=1.25, zorder=5)
    ax.add_patch(Circle((8.50, 2.16), 0.036, fc=C_TGT_EDGE, ec="none", zorder=6))
    ax.plot([8.50, 8.60], [2.16, 2.16], color=C_TGT_EDGE, lw=1.25, zorder=5)

    _rbox(ax, 7.64, 0.40, 0.88, 0.60, "white", "#B8A5D4", lw=0.95, r=0.05, zorder=4)
    ax.text(8.08, 0.79, r"$\mathbf{d}(t)\!\in\!\mathbb{R}_{\geq 0}^{128}$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_TGT_EDGE, zorder=5)
    ax.text(8.08, 0.54, "Nonneg. monitors", ha="center", va="center", fontsize=8.8, color=C_SUBTEXT, zorder=5)

    # Wire 1->2: clean single elbow in open gap
    _polyline_arrow(ax, [(8.60, 2.16), (8.69, 2.16), (8.69, 2.86), (8.88, 2.86)], color=C_TEAL, lw=1.65, zorder=6)
    ax.text(8.77, 3.06, r"$\mathbf{d}$", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TEAL, zorder=6)

    # ------------------------------------------------------------------
    # Block 2: Causal Clamped Transition Filter (Eq. 6) -> d_hat(t)
    # ------------------------------------------------------------------
    _rbox(ax, 8.88, 0.24, 1.68, 3.84, C_TEAL_LIGHT, C_TEAL, lw=1.45, r=0.07, zorder=3)
    ax.text(9.72, 3.84, "Transition Filter", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(9.72, 3.58, "(Eq. 6)", ha="center", va="center", fontsize=10.6, color=C_SUBTEXT, zorder=5)

    # Top main rail y=2.86 -> summing junction at (10.15, 2.86)
    ax.plot([8.88, 9.29], [2.86, 2.86], color=C_NAVY, lw=1.45, zorder=5)
    ax.add_patch(Circle((9.29, 2.86), 0.044, fc=C_TEAL, ec="none", zorder=6))
    _arrow(ax, (9.29, 2.86), (9.99, 2.86), color=C_NAVY, lw=1.45, zorder=5)
    _draw_sum_junction(ax, (10.15, 2.86), r=0.16, color=C_TEAL)
    ax.plot([10.31, 10.56], [2.86, 2.86], color=C_NAVY, lw=1.45, zorder=5)

    # Tap down into Saturation/Clamp block (x=8.98..9.60, y=1.48..2.24)
    _arrow(ax, (9.29, 2.86), (9.29, 2.24), color=C_TEAL, lw=1.35, zorder=5)
    _rbox(ax, 8.98, 1.48, 0.62, 0.76, "white", C_TEAL_MID, lw=1.05, r=0.05, zorder=4)
    # True-vector saturation glyph inside Clamp box
    ax.plot([9.05, 9.53], [1.60, 1.60], color="#9EB2C2", lw=0.85, zorder=5)
    ax.plot([9.08, 9.08], [1.56, 2.14], color="#9EB2C2", lw=0.85, zorder=5)
    ax.plot([9.05, 9.53], [2.00, 2.00], color=C_ALARM, lw=1.0, ls="--", zorder=5)
    ax.plot([9.08, 9.31, 9.51], [1.60, 2.00, 2.00], color=C_NAVY, lw=1.7, zorder=6)
    ax.text(9.29, 1.24, r"$\min(\cdot,\tau^{\mathrm{drift}})$", ha="center", va="center", fontsize=10.2, color=C_TEXT, zorder=5)

    # Arrow right into EMA Delay block (x=9.84..10.46, y=1.48..2.24) -> up to summing junction (10.15, 2.70)
    _arrow(ax, (9.60, 1.86), (9.84, 1.86), color=C_TEAL, lw=1.35, zorder=5)
    _rbox(ax, 9.84, 1.48, 0.62, 0.76, "white", C_TEAL_MID, lw=1.05, r=0.05, zorder=4)
    ax.text(10.15, 1.99, "EMA", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(10.15, 1.70, r"$\beta,\,z^{-1}$", ha="center", va="center", fontsize=10.6, color=C_TEXT, zorder=5)
    ax.text(10.15, 1.24, r"$\Delta\bar{d}_j(t)$", ha="center", va="center", fontsize=10.2, color=C_SUBTEXT, zorder=5)
    _arrow(ax, (10.15, 2.24), (10.15, 2.70), color=C_TEAL, lw=1.35, zorder=5)

    _rbox(ax, 8.98, 0.40, 1.48, 0.60, "white", "#7CB3B5", lw=0.95, r=0.05, zorder=4)
    ax.text(9.72, 0.79, r"$\hat{d}_j = [d_j - \Delta\bar{d}_j]_+$", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(9.72, 0.54, "Drift-adjusted monitors", ha="center", va="center", fontsize=9.0, color=C_SUBTEXT, zorder=5)

    # Wire 2->3
    _arrow(ax, (10.56, 2.86), (10.78, 2.86), color=C_TEAL, lw=1.65, zorder=6)
    ax.text(10.67, 3.06, r"$\hat{\mathbf{d}}$", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TEAL, zorder=6)

    # ------------------------------------------------------------------
    # Block 3: Cross-Dial Peer Attention (Eq. 7) -> u(t)
    # ------------------------------------------------------------------
    _rbox(ax, 10.78, 0.24, 1.68, 3.84, C_TEAL_LIGHT, C_TEAL, lw=1.45, r=0.07, zorder=3)
    ax.text(11.62, 3.84, "Peer Attention", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(11.62, 3.58, "(Eq. 7)", ha="center", va="center", fontsize=10.6, color=C_SUBTEXT, zorder=5)

    # Top main rail y=2.86 -> summing junction at (12.14, 2.86)
    ax.plot([10.78, 10.98], [2.86, 2.86], color=C_NAVY, lw=1.45, zorder=5)
    ax.add_patch(Circle((10.98, 2.86), 0.044, fc=C_TEAL, ec="none", zorder=6))
    _arrow(ax, (10.98, 2.86), (11.98, 2.86), color=C_NAVY, lw=1.45, zorder=5)
    _draw_sum_junction(ax, (12.14, 2.86), r=0.16, color=C_TEAL)
    ax.plot([12.30, 12.46], [2.86, 2.86], color=C_ALARM, lw=1.55, zorder=5)

    # Tap down to y=1.86 and into Zero-Diagonal Peer Matrix W (x=11.14..11.86, y=1.50..2.22)
    _polyline_arrow(ax, [(10.98, 2.86), (10.98, 1.86), (11.14, 1.86)], color=C_TEAL, lw=1.35, zorder=5)
    _rbox(ax, 11.14, 1.50, 0.72, 0.72, "white", C_TEAL_MID, lw=1.05, r=0.05, zorder=4)
    # 4x4 zero-diagonal attention matrix glyph
    m_x0, m_y0, m_s = 11.185, 1.545, 0.63
    cell = m_s / 4.0
    off_diag = [
        [0, 2, 1, 0],
        [2, 0, 3, 1],
        [1, 3, 0, 2],
        [0, 1, 2, 0],
    ]
    for r_i in range(4):
        for c_i in range(4):
            cx_i = m_x0 + c_i * cell
            cy_i = m_y0 + (3 - r_i) * cell
            if r_i == c_i:
                ax.add_patch(Rectangle((cx_i, cy_i), cell, cell, fc="white", ec="#D5E0E8", lw=0.65, zorder=5))
                ax.plot([cx_i + 0.025, cx_i + cell - 0.025], [cy_i + cell - 0.025, cy_i + 0.025], color="#A6B7C6", lw=0.85, zorder=6)
            else:
                ax.add_patch(Rectangle((cx_i, cy_i), cell, cell, fc=C_TEAL_CELLS[off_diag[r_i][c_i]], ec="white", lw=0.65, zorder=5))
    ax.text(11.50, 1.24, r"$\mathbf{W}\,(W_{jj}\!=\!0)$", ha="center", va="center", fontsize=10.4, color=C_TEXT, zorder=5)

    # Matrix output W*d_hat -> UP into summing junction (12.14, 2.70)
    _polyline_arrow(ax, [(11.86, 1.86), (12.14, 1.86), (12.14, 2.70)], color=C_TEAL, lw=1.35, zorder=5)

    _rbox(ax, 10.88, 0.40, 1.48, 0.60, "white", "#7CB3B5", lw=0.95, r=0.05, zorder=4)
    ax.text(11.62, 0.79, r"$u_j = r_j[\hat{d}_j - \hat{d}_j^{\mathrm{peer}} - \tau_j^{\mathrm{peer}}]_+$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(11.62, 0.54, "Peer-breaking surprise", ha="center", va="center", fontsize=9.4, color=C_SUBTEXT, zorder=5)

    # Wire 3->4
    _arrow(ax, (12.46, 2.86), (12.74, 2.86), color=C_ALARM, lw=1.75, zorder=6)
    ax.text(12.56, 3.06, r"$\mathbf{u}$", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_ALARM, zorder=6)

    # ------------------------------------------------------------------
    # Block 4: Softmax Saliency & Threshold Gate (Eq. 10) -> y_hat(tau)
    # ------------------------------------------------------------------
    _rbox(ax, 12.66, 0.24, 1.18, 3.84, C_ALARM_BG, C_ALARM, lw=1.45, r=0.07, zorder=3)
    ax.text(13.25, 3.84, "Saliency & Gate", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#8F1D2C", zorder=5)
    ax.text(13.25, 3.58, "(Eq. 10)", ha="center", va="center", fontsize=10.6, color=C_SUBTEXT, zorder=5)

    _rbox(ax, 12.74, 2.50, 1.02, 0.72, "white", "#C97C86", lw=1.05, r=0.05, zorder=4)
    ax.text(13.25, 2.99, "Softmax RMS", ha="center", va="center", fontsize=10.6, fontweight="bold", color=C_NAVY, zorder=5)
    ax.text(13.25, 2.68, r"$S_{\tau_s,\alpha}(\mathbf{u})$", ha="center", va="center", fontsize=11.4, fontweight="bold", color=C_TEXT, zorder=5)

    _arrow(ax, (13.25, 2.50), (13.25, 2.24), color=C_ALARM, lw=1.4, zorder=5)

    _rbox(ax, 12.74, 1.38, 1.02, 0.86, "white", C_ALARM, lw=1.1, r=0.05, zorder=4)
    # Crisp vector step-comparator transfer glyph
    ax.plot([12.84, 13.66], [1.74, 1.74], color="#A8BAC9", lw=0.85, zorder=5)
    ax.plot([13.25, 13.25], [1.70, 2.14], color=C_ALARM, lw=0.95, ls="--", zorder=5)
    ax.plot([12.88, 13.25, 13.25, 13.62], [1.74, 1.74, 2.08, 2.08], color=C_NAVY, lw=1.65, zorder=6)
    ax.text(12.91, 1.88, "0", ha="center", va="center", fontsize=9.2, color=C_SUBTEXT, zorder=6)
    ax.text(13.59, 1.93, "1", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_ALARM, zorder=6)
    ax.text(13.25, 1.52, r"$> q_{0.995}^+$", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#8F1D2C", zorder=5)

    _arrow(ax, (13.25, 1.38), (13.25, 1.00), color=C_ALARM, lw=1.4, zorder=5)

    _rbox(ax, 12.74, 0.40, 1.02, 0.60, "white", "#D18690", lw=0.95, r=0.05, zorder=4)
    ax.text(13.25, 0.79, r"$\hat{y}(\tau)\!\in\!\{0,1\}$", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#5C2029", zorder=5)
    ax.text(13.25, 0.54, r"$\tau\!=\!t{+}S{-}1$", ha="center", va="center", fontsize=9.8, color=C_SUBTEXT, zorder=5)


def _draw_partition_strip(ax: plt.Axes) -> None:
    """Draw compact bottom strip showing chronological data splits & isolation gaps."""
    _rbox(ax, 0.06, -0.78, 13.88, 0.72, C_PANEL_BG, C_PANEL_EDGE, lw=1.0, r=0.07, zorder=1)
    ax.text(
        0.18, -0.32, "CHRONOLOGICAL\nDATA SPLITS:", ha="left", va="center",
        fontsize=9.8, fontweight="bold", color=C_NAVY, zorder=4,
    )
    blocks = [
        (1.62, 2.38, C_CTX_TRACK, C_CTX_EDGE, r"$\mathbf{X}_{\mathrm{fit}}\;(\approx 43\%)$", "Train: Enc., ZCA, Scaler"),
        (4.42, 2.38, C_TGT_TRACK, C_TGT_EDGE, r"$\mathbf{X}_{\mathrm{sel}},\,\mathbf{X}_q\;(22\%)$", r"Val / Panel: Ckpt, $w_{m,c}$, $\mathbf{W}$"),
        (7.22, 2.08, C_TEAL_LIGHT, C_TEAL, r"$\mathbf{X}_{\mathrm{cal}}\;(17.5\%)$", r"Calibrate: Cutoff $p_{99.5}$"),
        (9.72, 1.94, C_OBJ_BG, C_NAVY, r"$\mathbf{X}_{\mathrm{hold}}\;(17.5\%)$", r"Audit: Clean hFPR / $D_{\mathrm{KS}}$"),
        (11.98, 1.86, C_ALARM_BG, C_ALARM, r"$\mathbf{X}_{\mathrm{test}}$ (Labeled)", r"Test: Causal $\tau{=}t{+}S{-}1$"),
    ]
    for bx, bw, fc, ec, title, sub in blocks:
        _rbox(ax, bx, -0.53, bw, 0.41, fc, ec, lw=1.05, r=0.05, zorder=3)
        ax.text(bx + bw / 2.0, -0.25, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=ec, zorder=5)
        ax.text(bx + bw / 2.0, -0.43, sub, ha="center", va="center", fontsize=9.0, color=C_SUBTEXT, zorder=5)

    gaps = [
        (4.00, 4.42, r"$\geq W$"),
        (6.80, 7.22, r"$S{=}64$"),
        (9.30, 9.72, r"$S{=}64$"),
    ]
    for x0, x1, glbl in gaps:
        xm = 0.5 * (x0 + x1)
        _arrow(ax, (x0 + 0.02, -0.32), (x1 - 0.02, -0.32), color=C_SUBTEXT, lw=1.1, zorder=5)
        ax.text(xm, -0.19, glbl, ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_SUBTEXT, zorder=5)
    _arrow(ax, (11.68, -0.32), (11.96, -0.32), color=C_ALARM, lw=1.25, zorder=5)

    ax.text(
        7.00, -0.67,
        r"Healthy history $\mathbf{X}_{\mathrm{nom}}$ splits chronologically into five parts "
        r"($\mathbf{X}_{\mathrm{fit}}$ shares zero raw samples downstream; $S{=}64$ gaps isolate $\mathbf{X}_{\mathrm{cal}}$ from panel fit), separate from labeled $\mathbf{X}_{\mathrm{test}}$.",
        ha="center", va="center", fontsize=9.1, color=C_SUBTEXT, zorder=5,
    )


def build_architecture_figure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig = plt.figure(figsize=(14.0, 5.56), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(-0.84, 4.72)
    ax.axis("off")

    _draw_stage_frames(ax)
    z_ctx_pos, z_tgt_pos = _draw_stage1(ax)
    e_out = _draw_stage2(ax, z_ctx_pos, z_tgt_pos)
    _draw_decision_head(ax, e_out)
    _draw_partition_strip(ax)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, format="svg", facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PDF_PATH, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved true-vector SVG: {SVG_PATH}")
    print(f"[OK] Saved true-vector PDF: {PDF_PATH}")


if __name__ == "__main__":
    build_architecture_figure()
