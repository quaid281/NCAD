#!/usr/bin/env python3
"""Generate crisp 5-panel whiteboard schematic: Telemetry -> 3x4 Error Grids -> Labeled W -> Scalar Score.

Illustrates the end-to-end transformation across Stages 1-4 on 3 channels x 4 monitor groups:
  (a) Raw Telemetry: ch1-ch2 show a benign coupled rise; ch3 has a localized fault spike
  (b) Stage 3 Error Grid D (3 coordinates x [H1, H2, H3, Mean])
  (c) After Clamped Filter D_hat (Eq. 6): subtracts Delta_bar <= 0.8 (benign drops; c3 hits cap)
  [Between c & d]: Explicit labeled 3x3 Peer Correlation Matrix W (c1 <-> c2 peers; c3 = 0)
  (d) After Peer + Deadzone U (Eq. 7): c1-c2 cancel to 0.0; c3 survives
  (e) Pooled Scalar Score s(tau) (Eq. 9): 0.5*L2 + 0.5*Peak-RMS blend
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

from src.scoring.relational_dial_panel import scale_normalized_saliency_rms

FIG_DIR = ROOT / "paper" / "NCAD_CS" / "figures"
SVG_PATH = FIG_DIR / "stage34_signal_walkthrough.svg"
PDF_PATH = FIG_DIR / "stage34_signal_walkthrough.pdf"
PREVIEW_PATH = Path(
    r"C:\Users\andre\.gemini\antigravity\brain\786b7102-b392-4e9d-bba7-7733d09e137d\stage34_signal_walkthrough_preview.png"
)

C_NAVY = "#1E2D3D"
C_SLATE = "#5E7F99"
C_TEXT = "#18232F"
C_SUBTEXT = "#4B5F73"
C_BORDER = "#B5C4D3"
C_TEAL = "#0D7377"
C_TEAL_BG = "#E6F4F4"
C_TEAL_CELL = "#CBE9E9"
C_ALARM = "#C0394B"
C_ALARM_BG = "#FDF2F4"

C_CELL_ZERO = "#FFFFFF"
C_CELL_DRIFT_LOW = "#E4EDF6"
C_CELL_DRIFT_HI = "#BFD3E6"
C_CELL_FAULT_MED = "#F4C2C9"
C_CELL_FAULT_HI = "#C0394B"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.1,
    r: float = 0.07,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=zorder,
        )
    )


def _cell_style(val: float, is_fault_row: bool, stage: int) -> tuple[str, str]:
    if val < 1e-6:
        return C_CELL_ZERO, "#9AAAB9"
    if is_fault_row:
        return (C_CELL_FAULT_HI, "white") if val >= 3.6 else (C_CELL_FAULT_MED, "#6E1622")
    return (C_CELL_DRIFT_HI, C_TEXT) if stage == 0 else (C_CELL_DRIFT_LOW, C_TEXT)


def _draw_telemetry(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    ax.text(x0 + w / 2.0, y0 + h + 0.44, "(a) Raw Telemetry", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEXT)
    ax.text(x0 + w / 2.0, y0 + h + 0.25, "3 input sensors over time", ha="center", va="bottom", fontsize=8.1, color=C_SUBTEXT)

    _rbox(ax, x0, y0, w, h, "#FFFFFF", C_NAVY, lw=1.1, r=0.05, zorder=2)

    tx_eval0 = x0 + w * 0.72
    tx_eval1 = x0 + w * 0.94
    ax.add_patch(Rectangle((tx_eval0, y0 + 0.03), tx_eval1 - tx_eval0, h - 0.06, facecolor="#FBECEF", edgecolor="none", zorder=2))
    ax.text(0.5 * (tx_eval0 + tx_eval1), y0 + h + 0.05, r"$t$", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_ALARM)

    xs = np.linspace(x0 + 0.08, x0 + w - 0.08, 120)
    u = np.linspace(0.0, 1.0, 120)
    rng = np.random.default_rng(7)

    row_h = h / 3.0
    for r in range(3):
        yc = y0 + (2 - r + 0.28) * row_h
        is_fault = (r == 2)
        ax.text(x0 - 0.06, yc + 0.07, rf"$\mathrm{{ch}}_{r+1}$", ha="right", va="center", fontsize=8.4, fontweight="bold", color=(C_ALARM if is_fault else C_SUBTEXT))
        jitter = 0.018 * rng.standard_normal(len(xs))
        if not is_fault:
            drift = 0.14 * (1.0 / (1.0 + np.exp(-14.0 * (u - 0.42))))
            ax.plot(xs, yc + drift + jitter, color=C_SLATE, lw=1.35, zorder=4)
        else:
            spike = 0.26 * np.exp(-((u - 0.83) / 0.045) ** 2)
            ax.plot(xs, yc + spike + jitter, color=C_ALARM, lw=1.45, zorder=4)

    ax.text(x0 + w * 0.36, y0 + h * 0.92, "Coupled rise", ha="center", va="center", fontsize=7.8, color=C_SLATE, fontweight="bold", zorder=5)
    ax.text(x0 + w * 0.38, y0 + h * 0.22, "Fault spike", ha="center", va="center", fontsize=7.8, color=C_ALARM, fontweight="bold", zorder=5)


def _draw_grid(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    mat: np.ndarray,
    title: str,
    subtitle: str,
    stage: int,
    show_row_labels: bool = False,
) -> None:
    ax.text(x0 + w / 2.0, y0 + h + 0.44, title, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEXT)
    ax.text(x0 + w / 2.0, y0 + h + 0.25, subtitle, ha="center", va="bottom", fontsize=8.1, color=C_SUBTEXT)

    col_labels = [r"$H_1$", r"$H_2$", r"$H_3$", "Mean"]
    row_labels = [r"$c_1$ (benign)", r"$c_2$ (benign)", r"$c_3$ (fault)"]

    n_rows, n_cols = mat.shape
    cw = w / n_cols
    ch = h / n_rows

    for c in range(n_cols):
        ax.text(x0 + (c + 0.5) * cw, y0 + h + 0.05, col_labels[c], ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_SUBTEXT)

    for r in range(n_rows):
        ry = y0 + (n_rows - 1 - r) * ch
        is_fault = (r == 2)
        if show_row_labels:
            r_col = C_ALARM if is_fault else C_SUBTEXT
            ax.text(x0 - 0.06, ry + ch / 2.0, row_labels[r], ha="right", va="center", fontsize=8.0, fontweight="bold", color=r_col)

        for c in range(n_cols):
            val = float(mat[r, c])
            fc, tc = _cell_style(val, is_fault_row=is_fault, stage=stage)
            cx = x0 + c * cw
            ax.add_patch(Rectangle((cx, ry), cw, ch, facecolor=fc, edgecolor=C_BORDER, lw=0.85, zorder=3))
            ax.text(cx + cw / 2.0, ry + ch / 2.0, f"{val:.1f}", ha="center", va="center", fontsize=8.9, fontweight="bold", color=tc, zorder=4)

    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor=C_NAVY, lw=1.15, zorder=5))
    ax.plot([x0, x0 + w], [y0 + ch, y0 + ch], color=C_ALARM, lw=1.0, ls="--", zorder=5)


def _draw_w_matrix(ax: plt.Axes, xc: float, y0: float, size: float, w_mat: np.ndarray) -> None:
    """Draw explicit labeled 3x3 peer correlation matrix W between Panels (c) and (d)."""
    x0 = xc - size / 2.0 + 0.08
    ax.text(xc + 0.04, y0 + size + 0.20, r"Peer corr. $\mathbf{W}$", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TEAL, zorder=5)
    n = w_mat.shape[0]
    cell = size / n
    lbls = [r"$c_1$", r"$c_2$", r"$c_3$"]
    for c in range(n):
        ax.text(x0 + (c + 0.5) * cell, y0 + size + 0.03, lbls[c], ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_SUBTEXT, zorder=5)
    for r in range(n):
        ry = y0 + (n - 1 - r) * cell
        ax.text(x0 - 0.05, ry + cell / 2.0, lbls[r], ha="right", va="center", fontsize=7.0, fontweight="bold", color=(C_ALARM if r == 2 else C_SUBTEXT), zorder=5)
        for c in range(n):
            v = int(round(w_mat[r, c]))
            fc = C_TEAL_CELL if v == 1 else "#FFFFFF"
            tc = C_TEAL if v == 1 else "#A3B2C2"
            cx = x0 + c * cell
            ax.add_patch(Rectangle((cx, ry), cell, cell, facecolor=fc, edgecolor="#9CB5B6", lw=0.75, zorder=4))
            ax.text(cx + cell / 2.0, ry + cell / 2.0, str(v), ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc, zorder=5)
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="none", edgecolor=C_TEAL, lw=1.0, zorder=6))
    ax.text(xc + 0.04, y0 - 0.06, r"$c_1\!\leftrightarrow\!c_2$ peers; $c_3{=}0$", ha="center", va="top", fontsize=7.1, color=C_SUBTEXT, zorder=5)


def build_grid_walkthrough() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    # 3x4 grid: rows = c1, c2 (correlated benign peers), c3 (uncorrelated fault); cols = H1, H2, H3, Mean
    d_mat = np.array(
        [
            [2.4, 2.5, 2.3, 2.4],
            [2.5, 2.4, 2.4, 2.4],
            [4.8, 5.0, 4.6, 4.8],
        ],
        dtype=np.float64,
    )
    d_hat = np.maximum(0.0, d_mat - 0.8)

    w_peer = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    peer_hat = w_peer @ d_hat
    tau_peer = 0.7
    u_mat = np.maximum(0.0, d_hat - peer_hat - tau_peer)

    u_flat = u_mat.reshape(-1)
    l2_norm = float(np.linalg.norm(u_flat))
    s_fault = float(scale_normalized_saliency_rms(u_flat[None, :], tau_s=0.5, alpha=0.5)[0])
    s_peak_rms = 2.0 * s_fault - l2_norm
    s_benign_only = float(scale_normalized_saliency_rms(u_mat[:2].reshape(1, -1), tau_s=0.5, alpha=0.5)[0])

    fig = plt.figure(figsize=(15.2, 2.82), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 15.2)
    ax.set_ylim(0.0, 2.82)
    ax.axis("off")

    gy = 0.40
    gh = 1.56

    tx, tw = 0.42, 1.56
    _draw_telemetry(ax, tx, gy, tw, gh)

    gx = [3.24, 5.98, 9.68]
    gw = 2.16
    _draw_grid(
        ax, gx[0], gy, gw, gh, d_mat,
        title=r"(b) Error Grid $\mathbf{D}$",
        subtitle="Stage 3 monitors",
        stage=0, show_row_labels=True,
    )
    _draw_grid(
        ax, gx[1], gy, gw, gh, d_hat,
        title=r"(c) Clamped Filter $\hat{\mathbf{D}}$",
        subtitle=r"Absorbs $0.8$ ($\Delta_{\mathrm{cap}}{=}0.8$)",
        stage=1, show_row_labels=False,
    )
    _draw_grid(
        ax, gx[2], gy, gw, gh, u_mat,
        title=r"(d) Peer + Deadzone $\mathbf{U}$",
        subtitle=r"Benign wiped; $c_3$ survives",
        stage=2, show_row_labels=False,
    )

    # (e) Pooled Scalar Score card
    dx, dw = 12.44, 2.68
    ax.text(dx + dw / 2.0, gy + gh + 0.44, r"(e) Pooled Scalar $s(\tau)$", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEXT)
    ax.text(dx + dw / 2.0, gy + gh + 0.25, "50/50 L2 + Peak-RMS blend", ha="center", va="bottom", fontsize=8.1, color=C_SUBTEXT)

    _rbox(ax, dx, gy + 0.66, dw, 0.90, C_ALARM_BG, C_ALARM, lw=1.25, r=0.07, zorder=3)
    ax.text(dx + 0.12, gy + 1.38, "Full Grid (with $c_3$ fault):", ha="left", va="center", fontsize=8.1, fontweight="bold", color=C_TEXT, zorder=4)
    ax.text(dx + 0.12, gy + 1.13, rf"$0.5({l2_norm:.2f}) + 0.5({s_peak_rms:.2f}) = {s_fault:.2f}$", ha="left", va="center", fontsize=8.0, color=C_SUBTEXT, zorder=4)
    ax.text(dx + 0.12, gy + 0.85, rf"$s(\tau) = {s_fault:.2f} > q_{{0.995}}^+ (1.00)$", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_ALARM, zorder=4)
    _rbox(ax, dx + dw - 0.74, gy + 0.75, 0.64, 0.30, C_ALARM, C_ALARM, lw=0.8, r=0.05, zorder=4)
    ax.text(dx + dw - 0.42, gy + 0.90, "ALARM", ha="center", va="center", fontsize=7.7, fontweight="bold", color="white", zorder=5)

    _rbox(ax, dx, gy, dw, 0.56, C_TEAL_BG, C_TEAL, lw=1.15, r=0.07, zorder=3)
    ax.text(dx + 0.12, gy + 0.39, r"Benign Only ($c_1$–$c_2$ only):", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_TEXT, zorder=4)
    ax.text(dx + 0.12, gy + 0.16, rf"$s(\tau) = {s_benign_only:.2f} \leq q_{{0.995}}^+ (1.00)$", ha="left", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL, zorder=4)
    _rbox(ax, dx + dw - 0.84, gy + 0.08, 0.74, 0.26, C_TEAL, C_TEAL, lw=0.8, r=0.05, zorder=4)
    ax.text(dx + dw - 0.47, gy + 0.21, "NO ALARM", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white", zorder=5)

    # Inter-panel arrows
    ym = gy + gh * 0.50
    ax.add_patch(
        FancyArrowPatch((tx + tw + 0.04, ym), (tx + tw + 0.46, ym), arrowstyle="-|>,head_length=4.5,head_width=2.8", color=C_TEAL, lw=1.45, zorder=6)
    )
    ax.text(tx + tw + 0.25, ym + 0.10, "Stages\n1–3", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL, zorder=6)

    # Arrow b -> c
    ax.add_patch(
        FancyArrowPatch((gx[0] + gw + 0.04, ym), (gx[1] - 0.04, ym), arrowstyle="-|>,head_length=4.5,head_width=2.8", color=C_TEAL, lw=1.45, zorder=6)
    )
    ax.text(0.5 * (gx[0] + gw + gx[1]), ym + 0.10, "Eq. (6)\n" + r"$-\Delta\bar{\mathbf{d}}$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=6)

    # Arrow c -> d + explicit labeled 3x3 W matrix underneath
    ym_hi = gy + gh * 0.82
    x_c1, x_d0 = gx[1] + gw, gx[2]
    xm_w = 0.5 * (x_c1 + x_d0)
    ax.add_patch(
        FancyArrowPatch((x_c1 + 0.06, ym_hi), (x_d0 - 0.06, ym_hi), arrowstyle="-|>,head_length=4.5,head_width=2.8", color=C_TEAL, lw=1.45, zorder=6)
    )
    ax.text(xm_w, ym_hi + 0.06, "Eq. (7)\n" + r"$-\mathbf{W}\hat{\mathbf{D}}{-}\tau^{\mathrm{p}}$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=6)
    _draw_w_matrix(ax, xm_w, gy + 0.08, size=0.69, w_mat=w_peer)

    # Arrow d -> e
    ax.add_patch(
        FancyArrowPatch((gx[2] + gw + 0.04, ym), (dx - 0.04, ym), arrowstyle="-|>,head_length=4.5,head_width=2.8", color=C_TEAL, lw=1.45, zorder=6)
    )
    ax.text(0.5 * (gx[2] + gw + dx), ym + 0.10, "Eq. (10)\n" + r"$S_{\tau_s,\alpha}$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=6)

    ax.text(
        7.60, 0.10,
        r"$3\times 4$ slice (3 coordinates $\times$ [$H_1, H_2, H_3$, Mean]): $\mathbf{W}$ pairs correlated peers $c_1\leftrightarrow c_2$ so benign drift cancels ($\tau^{\mathrm{peer}}{=}0.7$), while $c_3$ retains its fault.",
        ha="center", va="center", fontsize=8.2, color=C_SUBTEXT,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, format="svg", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(PDF_PATH, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREVIEW_PATH, format="png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] Saved SVG: {SVG_PATH}")
    print(f"[OK] Saved PDF: {PDF_PATH}")
    print(f"[OK] Saved PNG preview: {PREVIEW_PATH}")
    print(f"l2={l2_norm:.2f}, peak_rms={s_peak_rms:.2f}, s_fault={s_fault:.2f}, s_benign_only={s_benign_only:.2f}")


if __name__ == "__main__":
    build_grid_walkthrough()
