"""Generate true-vector IEEE TNNLS Figure 1 schematic for NeuralBTSP.

Draws the four-stage causal inference flow (Leave-One-Out CA3 Encoder,
Two-Population CA1 Readout, Apical Dendritic Plateau Gate & Bounded BTSP
Loop, and Somatic Resolvent Whitening & Cutoff) plus the two-phase training
banner. Exports 100% vector SVG (editable <text>) and TrueType PDF.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "BTSP Inspired NN" / "figures"
SVG_PATH = FIG_DIR / "neural_btsp_architecture.svg"
PDF_PATH = FIG_DIR / "neural_btsp_architecture.pdf"

# Grayscale-safe editorial palette
C_NAVY = "#1E2D3D"
C_SLATE = "#2B465E"
C_PANEL_BG = "#FFFFFF"
C_PANEL_EDGE = "#CBD7E3"
C_TEXT = "#16212C"
C_SUB = "#46586B"

C_CTX_BG = "#EEF4F9"
C_CTX_EDGE = "#355C7D"
C_TEAL = "#0D7377"
C_TEAL_BG = "#EDF7F7"
C_PLUM = "#583D7C"
C_PLUM_BG = "#F5EFFA"
C_AMBER = "#9A5B13"
C_AMBER_BG = "#FDF6EC"
C_CORAL = "#B83344"
C_CORAL_BG = "#FDF1F3"
C_BOT_BG = "#F4F6F9"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.35,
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


def _txt(
    ax: plt.Axes,
    x: float,
    y: float,
    s: str,
    size: float = 13.0,
    color: str = C_TEXT,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    bbox: dict | None = None,
    zorder: int = 8,
) -> None:
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, bbox=bbox, zorder=zorder)


def build_figure(preview_png: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 13,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(14.0, 6.3))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 6.3)
    ax.axis("off")

    # Stage containers (panel top y = 5.50, leaving y = 5.50..6.15 clear for upper signal rail)
    panels = [
        (0.16, 1.56, 3.16, 3.94, "Stage 1: LOO CA3", C_SLATE),
        (3.62, 1.56, 3.24, 3.94, "Stage 2: Dual CA1", C_TEAL),
        (7.16, 1.56, 3.36, 3.94, "Stage 3: Dendritic BTSP", C_PLUM),
        (10.82, 1.56, 3.02, 3.94, "Stage 4: Somatic Score", C_NAVY),
    ]
    for px, py, pw, ph, title, hdr_c in panels:
        _rbox(ax, px, py, pw, ph, C_PANEL_BG, C_PANEL_EDGE, lw=1.3, r=0.10, zorder=1)
        _rbox(ax, px, py + ph - 0.50, pw, 0.50, hdr_c, hdr_c, lw=1.0, r=0.08, zorder=2)
        _txt(ax, px + pw * 0.5, py + ph - 0.25, title, size=13.0, color="#FFFFFF", weight="bold")

    # === STAGE 1 ===
    _rbox(ax, 0.34, 4.18, 2.80, 0.64, C_CTX_BG, C_CTX_EDGE)
    _txt(ax, 1.74, 4.61, "Input & EC3 Target", size=12.8, weight="bold")
    _txt(ax, 1.74, 4.35, r"$y_t = \mathrm{asinh}(\tilde{x}_t) \in \mathbb{R}^K$", size=12.5, color=C_SUB)

    _rbox(ax, 0.34, 3.30, 2.80, 0.64, "#FFFFFF", C_CTX_EDGE)
    _txt(ax, 1.74, 3.74, "Node Embed & MLP", size=12.8, weight="bold")
    _txt(ax, 1.74, 3.46, r"$h_{t,k} = \mathrm{MLP}([y_{t,k}, c_k])$", size=12.5, color=C_SUB)

    _rbox(ax, 0.34, 2.40, 2.80, 0.66, C_CTX_BG, C_CTX_EDGE)
    _txt(ax, 1.74, 2.85, "LOO Peer Mixing", size=12.8, weight="bold")
    _txt(ax, 1.74, 2.56, r"$M \odot (1 - I_K)$ | $K=1$: EMA", size=12.2, color=C_SUB)

    _rbox(ax, 0.34, 1.70, 2.80, 0.48, C_TEAL_BG, C_TEAL)
    _txt(ax, 1.74, 1.94, r"CA3 Basis $\phi_{t,k}$ (zero self)", size=12.2, color=C_TEAL, weight="bold")

    _arrow(ax, (1.74, 4.18), (1.74, 3.94), C_CTX_EDGE)
    _arrow(ax, (1.74, 3.30), (1.74, 3.06), C_CTX_EDGE)
    _arrow(ax, (1.74, 2.40), (1.74, 2.18), C_TEAL)

    # === STAGE 2 ===
    _rbox(ax, 3.80, 4.02, 2.88, 0.80, C_CTX_BG, C_CTX_EDGE)
    _txt(ax, 5.24, 4.58, r"Stabilized ($w_{\mathrm{base}}, b_{\mathrm{base}}$)", size=12.8, color=C_CTX_EDGE, weight="bold")
    _txt(ax, 5.24, 4.24, r"$d_t^{\mathrm{st}} = y_t - \hat{y}_t^{\mathrm{base}}$ (frozen)", size=12.5)

    _rbox(ax, 3.80, 2.86, 2.88, 0.88, C_PLUM_BG, C_PLUM)
    _txt(ax, 5.24, 3.49, r"Plastic ($W_{\mathrm{btsp}}(t), b(t)$)", size=12.8, color=C_PLUM, weight="bold")
    _txt(ax, 5.24, 3.12, r"$d_t^{\mathrm{pl}} = d_t^{\mathrm{st}} - (W(t)\phi_t + b(t))$", size=12.2)

    _rbox(ax, 3.80, 1.70, 2.88, 0.88, C_TEAL_BG, C_TEAL, lw=1.6)
    _txt(ax, 5.24, 2.32, r"Somatic Gate $\gamma_t \in (0, 1)$", size=12.8, color=C_TEAL, weight="bold")
    _txt(ax, 5.24, 1.94, r"$d_t^{\mathrm{eff}} = (1-\gamma_t)d_t^{\mathrm{st}} + \gamma_t d_t^{\mathrm{pl}}$", size=12.5)

    # Inter-stage 1 -> 2 routing
    _polyline_arrow(ax, [(3.14, 1.94), (3.44, 1.94), (3.44, 4.42), (3.80, 4.42)], C_CTX_EDGE)
    _polyline_arrow(ax, [(3.44, 3.30), (3.80, 3.30)], C_PLUM)
    # Within Stage 2 arrows
    _arrow(ax, (4.35, 4.02), (4.35, 3.74), C_CTX_EDGE, lw=1.4)
    _polyline_arrow(ax, [(6.68, 4.42), (6.78, 4.42), (6.78, 2.26), (6.68, 2.26)], C_TEAL, lw=1.4)
    _arrow(ax, (5.24, 2.86), (5.24, 2.58), C_TEAL, lw=1.4)

    # === STAGE 3 ===
    _rbox(ax, 7.34, 4.02, 3.00, 0.80, C_AMBER_BG, C_AMBER)
    _txt(ax, 8.84, 4.58, "Apical Gate (Internal)", size=12.8, color=C_AMBER, weight="bold")
    _txt(ax, 8.84, 4.24, r"$V_d(t) \rightarrow g_{\mathrm{plat}}(t)$ (not scored)", size=12.2)

    _rbox(ax, 7.34, 2.94, 3.00, 0.82, C_PLUM_BG, C_PLUM)
    _txt(ax, 8.84, 3.51, "Behavioral Traces", size=12.8, color=C_PLUM, weight="bold")
    _txt(ax, 8.84, 3.16, r"$e_t$ (from $\phi_t$) & $q_t$ ($g_{\mathrm{plat}} d_t^{\mathrm{pl}}$)", size=12.5)

    _rbox(ax, 7.34, 1.70, 3.00, 0.96, C_CORAL_BG, C_CORAL, lw=1.6)
    _txt(ax, 8.84, 2.38, "Bounded Synaptic Rule", size=12.8, color=C_CORAL, weight="bold")
    _txt(ax, 8.84, 1.98, r"$|W_{\mathrm{btsp}}(t+1)| \leq W_{\max}$", size=12.8)

    _arrow(ax, (8.84, 4.02), (8.84, 3.76), C_AMBER, lw=1.5)
    _arrow(ax, (8.84, 2.94), (8.84, 2.66), C_PLUM, lw=1.5)

    # Stage 2 -> Stage 3 input to V_d
    _polyline_arrow(ax, [(6.68, 2.02), (7.00, 2.02), (7.00, 4.42), (7.34, 4.42)], C_TEAL, lw=1.6)

    # Causal feedback loop t -> t+1 cleanly below panels in y = 1.32 gap
    _polyline_arrow(
        ax,
        [(7.34, 2.16), (7.08, 2.16), (7.08, 1.32), (3.54, 1.32), (3.54, 3.04), (3.80, 3.04)],
        C_CORAL,
        lw=1.7,
        ls="--",
    )
    _txt(
        ax,
        5.31,
        1.32,
        r"causal update ($t \rightarrow t+1$)",
        size=12.5,
        color=C_CORAL,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none"),
    )

    # === STAGE 4 ===
    _rbox(ax, 11.00, 4.02, 2.66, 0.80, C_TEAL_BG, C_TEAL)
    _txt(ax, 12.33, 4.58, "Resolvent Whitener", size=12.8, color=C_TEAL, weight="bold")
    _txt(ax, 12.33, 4.24, r"Centered $(\mu_d, W_d)$", size=12.5)

    _rbox(ax, 11.00, 2.92, 2.66, 0.84, "#FFFFFF", C_NAVY)
    _txt(ax, 12.33, 3.50, "Causal Somatic Score", size=12.8, weight="bold")
    _txt(ax, 12.33, 3.14, r"$s_t = \|(d_t^{\mathrm{eff}} - \mu_d) W_d\|_2$", size=12.5, color=C_SUB)

    _rbox(ax, 11.00, 1.70, 2.66, 0.92, C_CORAL_BG, C_CORAL, lw=1.6)
    _txt(ax, 12.33, 2.34, r"Disjoint $X_{\mathrm{cal}}$ Cutoff", size=12.8, color=C_CORAL, weight="bold")
    _txt(ax, 12.33, 1.94, r"$s_t > \tau_{99.5} \rightarrow$ Alert", size=12.8)

    _arrow(ax, (12.33, 4.02), (12.33, 3.76), C_NAVY)
    _arrow(ax, (12.33, 2.92), (12.33, 2.62), C_CORAL)

    # Upper bypass rail Stage 2 d_eff -> Stage 4 Somatic Score cleanly above all stage headers (y = 5.72)
    _polyline_arrow(
        ax,
        [(7.00, 4.42), (7.00, 5.72), (10.67, 5.72), (10.67, 3.34), (11.00, 3.34)],
        C_TEAL,
        lw=1.7,
    )
    _txt(
        ax,
        8.84,
        5.96,
        r"somatic residual $d_t^{\mathrm{eff}}$ (no $V_d$ leakage)",
        size=12.5,
        color=C_TEAL,
        weight="bold",
    )

    # === BOTTOM TRAINING BANNER ===
    _rbox(ax, 0.16, 0.14, 6.70, 0.92, C_BOT_BG, C_CTX_EDGE, lw=1.3, r=0.08)
    _txt(ax, 3.51, 0.78, r"Phase 1: Offline Backbone ($X_{\mathrm{tr}}$, early-stop $X_{\mathrm{sel}}$)", size=12.8, color=C_CTX_EDGE, weight="bold")
    _txt(ax, 3.51, 0.40, r"Train LOO CA3 encoder + stabilized $w_{\mathrm{base}}, b_{\mathrm{base}}$; then freeze", size=12.4)

    _rbox(ax, 7.16, 0.14, 6.68, 0.92, C_BOT_BG, C_PLUM, lw=1.3, r=0.08)
    _txt(ax, 10.50, 0.78, r"Phase 2: Scale-Free Meta-BPTT (Disjoint $X_{\mathrm{sel}}, X_q$)", size=12.8, color=C_PLUM, weight="bold")
    _txt(ax, 10.50, 0.40, r"Meta-learn $(\lambda_d, \lambda_p, \lambda_e, \eta, \theta_{\mathrm{plat}}, \rho)$ via relative MSE", size=12.4)

    _arrow(ax, (6.86, 0.60), (7.16, 0.60), C_NAVY, lw=1.7)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_PATH, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.06)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP Figure 1 vector schematic.")
    parser.add_argument("--preview-png", type=Path, default=None)
    args = parser.parse_args()
    build_figure(preview_png=args.preview_png)
    print(f"Saved {SVG_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
