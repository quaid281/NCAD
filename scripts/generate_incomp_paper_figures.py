#!/usr/bin/env python3
"""Publication-grade pure-vector IEEE TNNLS figures for Multi-Horizon Incompressible Flow.

CPU-only Matplotlib script producing 4 double-column (7.16 in) pure-vector (.pdf + .svg)
figures in ``paper/Fluid Dynamic Inspired NN/figures/`` from verified JSON/CSV reports:
  1. fig1_incomp_architecture               (pipeline schematic + Cauchy-Stokes vs NICE contrast)
  2. fig2_volume_collapse_audit             (K={9,38,86} log|det J|, 8-sigma PR, 0->1 flip PR)
  3. fig3_hai234_detection_localization     (untouched 3-seed HAI test2..4 detection + 51-atk RCA)
  4. fig4_main118_holdout131_generalization (parametric Main-118 + Holdout-131 generalization)
"""

from __future__ import annotations

import argparse, json, os, shutil, subprocess, tempfile
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

ROOT = Path(__file__).resolve().parent.parent
REPORTS, OUT_DIR, IEEE_W = ROOT / "reports", ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures", 7.16
ARM_ORDER = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly")
LOC_ARM_ORDER = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "UnconstrainedConv_ResOnly")
ARM_STYLE: dict[str, dict[str, Any]] = {
    "IncompQuantile_MH": {"label": "Incomp-Quantile", "abbr": "InQ", "fc": "#0072B2", "ec": "#004670", "tint": "#E6F2FA", "hatch": "", "marker": "o", "ls": "-"},
    "IncompRaw_MH": {"label": "Incomp-Raw", "abbr": "InR", "fc": "#009E73", "ec": "#006348", "tint": "#E6F7F1", "hatch": "", "marker": "s", "ls": "-"},
    "AdditiveNICE_Quantile_MH": {"label": "NICE-Quantile", "abbr": "NICE", "fc": "#D55E00", "ec": "#8A3B00", "tint": "#FDF0E6", "hatch": "///", "marker": "D", "ls": "--"},
    "UnconstrainedQuantileConv": {"label": "Free-Quantile", "abbr": "FrQ", "fc": "#CC79A7", "ec": "#804065", "tint": "#FAF0F5", "hatch": "\\\\\\", "marker": "^", "ls": "-."},
    "UnconstrainedMomentConv": {"label": "Free-Moment", "abbr": "FrM", "fc": "#E69F00", "ec": "#966500", "tint": "#FEF6E4", "hatch": "...", "marker": "v", "ls": ":"},
    "UnconstrainedConv_ResOnly": {"label": "Res-Only", "abbr": "Res", "fc": "#888888", "ec": "#3B3B3B", "tint": "#F2F2F2", "hatch": "xxx", "marker": "P", "ls": ":"},
    "UnconstrainedEnc_Trained": {"label": "Unconstrained-Enc (Tr.)", "abbr": "EncT", "fc": "#B2182B", "ec": "#6E0B17", "tint": "#FBEAEA", "hatch": "+++", "marker": "X", "ls": "-"},
    "UnconstrainedEnc_Untrained": {"label": "Unconstrained-Enc (Untr.)", "abbr": "EncU", "fc": "#56B4E9", "ec": "#1B6B99", "tint": "#EDF7FD", "hatch": "---", "marker": "d", "ls": "--"},
}


def setup_style() -> None:
    """Configure editable TrueType vector fonts and IEEE TNNLS typography (>= 7.5 pt)."""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.0, "axes.titlesize": 8.3, "axes.titleweight": "bold",
        "axes.labelsize": 8.0, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.6,
        "figure.titlesize": 8.6, "mathtext.fontset": "stix", "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333", "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "hatch.linewidth": 0.55,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def style_ax(ax: plt.Axes, grid_axis: str = "y", minor: bool = True) -> None:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.set_axisbelow(True)
    ax.grid(True, which="major", axis=grid_axis, ls="-", lw=0.6, alpha=0.25, color="#666666")
    if minor:
        ax.minorticks_on(); ax.grid(True, which="minor", axis=grid_axis, ls="-", lw=0.3, alpha=0.12, color="#666666")
        if grid_axis == "y":
            ax.tick_params(axis="x", which="minor", bottom=False)


def load_json(name: str) -> Any:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _find_inkscape() -> str:
    for cand in (shutil.which("inkscape"), r"C:\Program Files\Inkscape\bin\inkscape.com", r"C:\Program Files\Inkscape\bin\inkscape.exe"):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("Inkscape executable not found for PDF raster crop/preview.")


def render_pdf_rgb(pdf_path: Path, dpi: int = 240) -> np.ndarray:
    try:
        import pymupdf  # type: ignore
        with pymupdf.open(str(pdf_path)) as doc:
            pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    except ImportError:
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "page.png"
            subprocess.run([_find_inkscape(), str(pdf_path), "--export-type=png", "--export-area-page", f"--export-dpi={dpi}",
                            "--export-background=#ffffff", "--export-background-opacity=1.0", f"--export-filename={png}"],
                           check=True, capture_output=True, text=True)
            with Image.open(png) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)


def tight_crop_pdf(pdf_path: Path, pad_pt: float = 1.5, dpi: int = 240) -> dict[str, float]:
    arr = render_pdf_rgb(pdf_path, dpi=dpi); h, w, _ = arr.shape
    ys, xs = np.nonzero(np.any(arr < 248, axis=2))
    if ys.size == 0:
        raise RuntimeError(f"Empty PDF render: {pdf_path}")
    page = PdfReader(str(pdf_path)).pages[0]; b = page.cropbox
    x0, y0, x1, y1 = float(b.left), float(b.bottom), float(b.right), float(b.top)
    pw, ph = x1 - x0, y1 - y0
    nx0, ny0 = x0 + (float(xs.min()) / w) * pw - pad_pt, y1 - (float(ys.max() + 1) / h) * ph - pad_pt
    nx1, ny1 = x0 + (float(xs.max() + 1) / w) * pw + pad_pt, y1 - (float(ys.min()) / h) * ph + pad_pt
    page.add_transformation(Transformation().translate(-nx0, -ny0))
    page.mediabox = page.cropbox = page.trimbox = page.bleedbox = page.artbox = RectangleObject((0.0, 0.0, nx1 - nx0, ny1 - ny0))
    writer = PdfWriter(); writer.add_page(page); tmp = pdf_path.with_suffix(f".{os.getpid()}.tmp.pdf")
    try:
        with open(tmp, "wb") as f:
            writer.write(f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, pdf_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    arr2 = render_pdf_rgb(pdf_path, dpi=dpi); h2, w2, _ = arr2.shape
    ys2, xs2 = np.nonzero(np.any(arr2 < 248, axis=2))
    return {"w_in": round((nx1 - nx0) / 72.0, 2), "h_in": round((ny1 - ny0) / 72.0, 2),
            "left_pct": round(100.0 * int(xs2.min()) / w2, 2), "right_pct": round(100.0 * int(w2 - 1 - xs2.max()) / w2, 2),
            "top_pct": round(100.0 * int(ys2.min()) / h2, 2), "bottom_pct": round(100.0 * int(h2 - 1 - ys2.max()) / h2, 2)}


def export_figure(fig: plt.Figure, stem: str, scratch_dir: Path | None = None) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for obj in list(getattr(ax, "collections", [])) + list(getattr(ax, "patches", [])):
            obj.set_rasterized(False)
    svg_p, pdf_p = OUT_DIR / f"{stem}.svg", OUT_DIR / f"{stem}.pdf"
    t_svg, t_pdf = OUT_DIR / f".{stem}.{os.getpid()}.tmp.svg", OUT_DIR / f".{stem}.{os.getpid()}.tmp.pdf"
    try:
        fig.savefig(t_svg, format="svg", bbox_inches="tight", pad_inches=0.02); fig.savefig(t_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
        os.replace(t_svg, svg_p); os.replace(t_pdf, pdf_p)
    finally:
        plt.close(fig)
        for p in (t_svg, t_pdf):
            if p.exists():
                p.unlink()
    info = tight_crop_pdf(pdf_p, pad_pt=1.5, dpi=240)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True); Image.fromarray(render_pdf_rgb(pdf_p, dpi=240)).save(scratch_dir / f"{stem}_preview.png")
    return {"stem": stem, **info}


def _rbox(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str = "white", ec: str = "#222222", lw: float = 0.85, ls: str = "-", rad: float = 0.25, z: int = 3) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}", facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _arr(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#222222", lw: float = 0.9, ls: str = "-", z: int = 5) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.6,head_width=2.1", color=color, linewidth=lw, linestyle=ls, zorder=z))


def _wire(ax: plt.Axes, pts: Sequence[tuple[float, float]], color: str = "#222222", lw: float = 0.9, ls: str = "-", arrow: bool = True, z: int = 4) -> None:
    if len(pts) > 2:
        xs, ys = [p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
    if arrow:
        _arr(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z + 1)
    else:
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)


def _junc(ax: plt.Axes, cx: float, cy: float, sym: str = "\u2212", r: float = 1.35, ec: str = "#222222", fc: str = "white", z: int = 6) -> None:
    ax.add_patch(mpatches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=z))
    ax.text(cx, cy - 0.05, sym, ha="center", va="center", fontsize=8.5, fontweight="bold", color=ec, zorder=z + 1)


def _dot(ax: plt.Axes, x: float, y: float, color: str = "#222222", r: float = 0.36, z: int = 6) -> None:
    ax.add_patch(mpatches.Circle((x, y), r, facecolor=color, edgecolor="none", zorder=z))


def _phase_glyph(ax: plt.Axes, cx: float, cy: float, mode: str, ec: str, fc: str) -> None:
    """Draw exact equal-area (Area = pi, det = 1) 2D phase-space geometry glyph on hairline axes."""
    ax.plot([cx - 3.2, cx + 3.2], [cy, cy], color="#BBBBBB", lw=0.55, zorder=2)
    ax.plot([cx, cx], [cy - 3.0, cy + 3.0], color="#BBBBBB", lw=0.55, zorder=2)
    th, r0 = np.linspace(0.0, 2.0 * np.pi, 72), 2.0
    ax.plot(cx + r0 * np.cos(th), cy + r0 * np.sin(th), color="#AAAAAA", lw=0.65, ls=":", zorder=3)
    if mode == "rot":
        u, v = r0 * np.cos(th), r0 * np.sin(th)
        ang = np.linspace(0.25, 1.35, 24)
        ax.plot(cx + 1.32 * np.cos(ang), cy + 1.32 * np.sin(ang), color=ec, lw=0.85, zorder=5)
        _arr(ax, (cx + 1.32 * np.cos(1.22), cy + 1.32 * np.sin(1.22)), (cx + 1.32 * np.cos(1.42), cy + 1.32 * np.sin(1.42)), color=ec, lw=0.8, z=6)
        ax.plot([cx, cx + 1.75 * np.cos(0.45)], [cy, cy + 1.75 * np.sin(0.45)], color=ec, lw=0.75, zorder=5)
    elif mode == "strain":
        a, b = r0 * 1.44, r0 / 1.44
        u, v = a * np.cos(th), b * np.sin(th)
        _arr(ax, (cx + 1.75, cy), (cx + 3.05, cy), color=ec, lw=0.75, z=5)
        _arr(ax, (cx, cy + 2.35), (cx, cy + 1.42), color=ec, lw=0.75, z=5)
    elif mode == "shear":
        a, b = r0 * 1.44, r0 / 1.44
        u0, v0 = a * np.cos(th), b * np.sin(th)
        u, v = u0 + 0.62 * v0, v0
    else:
        a, b = r0 * 1.38, r0 / 1.38
        u0, v0 = a * np.cos(th), b * np.sin(th)
        ca, sa = np.cos(-0.22), np.sin(-0.22)
        u, v = ca * u0 - sa * v0, sa * u0 + ca * v0
        ax.plot([cx - 2.8, cx + 2.8], [cy, cy], color=ec, lw=0.65, ls="--", zorder=5)
    ax.add_patch(mpatches.Polygon(np.column_stack([cx + u, cy + v]), closed=True, facecolor=fc, edgecolor=ec, lw=0.95, zorder=4))


def _jac_matrix(ax: plt.Axes, x0: float, y0: float, size: float, mat: np.ndarray, base_rgb: tuple[float, float, float], ec: str, split: bool = False, hi_col: int | None = None) -> None:
    """Render an 8x8 Jacobian magnitude matrix using 100% pure-vector <rect> cells."""
    n, cell = mat.shape[0], size / float(mat.shape[0])
    for r in range(n):
        for c in range(n):
            val = float(np.clip(mat[r, c], 0.0, 1.0))
            col = tuple(1.0 - val * (1.0 - ch) for ch in base_rgb)
            ax.add_patch(mpatches.Rectangle((x0 + c * cell, y0 + (n - 1 - r) * cell), cell, cell, facecolor=col, edgecolor="#E5E8EC", linewidth=0.25, zorder=3))
    ax.add_patch(mpatches.Rectangle((x0, y0), size, size, facecolor="none", edgecolor="#333333", linewidth=0.75, zorder=5))
    if hi_col is not None:
        ax.add_patch(mpatches.Rectangle((x0 + hi_col * cell, y0), cell, size, facecolor="none", edgecolor=ec, linewidth=0.85, ls="--", zorder=6))
    if split:
        mid = size / 2.0
        ax.plot([x0 + mid, x0 + mid], [y0, y0 + size], color=ec, lw=0.85, ls="--", zorder=6)
        ax.plot([x0, x0 + size], [y0 + mid, y0 + mid], color=ec, lw=0.85, ls="--", zorder=6)
        ax.add_patch(mpatches.Rectangle((x0, y0), mid, mid, facecolor="none", edgecolor=ec, linewidth=1.05, zorder=7))
        ax.text(x0 + mid * 1.5, y0 + mid * 1.5, "0", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#777777", zorder=6)
        ax.text(x0 + mid * 0.5, y0 + mid * 0.5, "$M$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=8)


def _arm_handles(arms: Sequence[str], kind: str = "bar") -> list[Any]:
    if kind == "bar":
        return [mpatches.Patch(facecolor=ARM_STYLE[a]["fc"], edgecolor=ARM_STYLE[a]["ec"], hatch=ARM_STYLE[a]["hatch"], linewidth=0.75, label=ARM_STYLE[a]["label"]) for a in arms]
    return [Line2D([0], [0], color=ARM_STYLE[a]["fc"], marker=ARM_STYLE[a]["marker"], linestyle=ARM_STYLE[a]["ls"], linewidth=1.45, markersize=4.8, markeredgecolor=ARM_STYLE[a]["ec"], markeredgewidth=0.65, label=ARM_STYLE[a]["label"]) for a in arms]


# ============================================================================
# FIGURE 1: Technical IEEE Signal-Flow, Tensor Bus & Jacobian Geometry Diagram
# ============================================================================
def build_fig1_architecture(scratch_dir: Path | None = None) -> dict[str, Any]:
    fig = plt.figure(figsize=(IEEE_W, 4.48))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0); ax.set_ylim(0.0, 62.55); ax.axis("off")

    c_iq, c_ir, c_nc, c_ce = ARM_STYLE["IncompQuantile_MH"], ARM_STYLE["IncompRaw_MH"], ARM_STYLE["AdditiveNICE_Quantile_MH"], ARM_STYLE["UnconstrainedEnc_Trained"]
    ax.text(0.4, 61.2, "(a) Strictly Causal Multi-Horizon Incompressible Flow Architecture (Incomp-Raw & Incomp-Quantile)", fontsize=8.2, fontweight="bold", color="#1A1A1A", va="center")

    # 1. Input multi-channel waveform glyph + Causal Float64 Boxcar + Constant-Channel Bypass Rail
    _rbox(ax, 0.6, 42.8, 8.0, 8.8, fc="white", ec="#333333", lw=0.8, rad=0.2, z=2)
    tx = np.linspace(1.1, 8.1, 45)
    ax.plot(tx, 49.2 + 1.1 * np.sin(1.4 * tx) + 0.32 * np.cos(3.1 * tx), color=c_iq["fc"], lw=0.9, zorder=4)
    ax.plot(tx, 46.8 + 0.85 * np.cos(1.1 * tx - 0.6), color="#444444", lw=0.8, zorder=4)
    ax.plot([1.1, 5.2, 5.25, 8.1], [44.1, 44.1, 45.4, 45.4], color=c_ir["fc"], lw=1.0, zorder=4)
    ax.text(4.6, 53.0, r"$X \in \mathbb{R}^{T\times K}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    ax.text(4.6, 41.1, "Input Stream", ha="center", va="center", fontsize=7.5, color="#333333")

    _wire(ax, [(8.6, 47.2), (10.5, 47.2)])
    _rbox(ax, 10.5, 43.8, 7.8, 6.8, fc="white", ec="#222222", lw=0.9, rad=0.2, z=3)
    ax.text(14.4, 47.2, "Float64\nBoxcar\n" + r"$W_c{=}64$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _wire(ax, [(18.3, 47.2), (19.6, 47.2)], arrow=False); _dot(ax, 19.6, 47.2)
    _wire(ax, [(19.6, 47.2), (19.6, 57.8), (22.2, 57.8)], color=c_ir["ec"], lw=0.9)
    ax.text(20.5, 53.0, r"$K_c$", ha="left", va="center", fontsize=7.5, color=c_ir["ec"])
    _rbox(ax, 22.2, 56.0, 10.4, 3.6, fc="#F0F9F6", ec=c_ir["ec"], lw=0.85, rad=0.2, z=3)
    ax.text(27.4, 57.8, r"$\Delta$-step ($0{\to}1$)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"])
    _wire(ax, [(32.6, 57.8), (97.3, 57.8), (97.3, 49.2)], color=c_ir["ec"], lw=0.9)
    ax.text(64.5, 59.0, "Constant-Channel Bypass Rail", ha="center", va="center", fontsize=7.5, color=c_ir["ec"])

    # 2. Main Active-State Bus + Explicit-Euler Continuity + Causal Conv1d Pyramid + Quantile Curve
    _wire(ax, [(19.6, 47.2), (26.2, 47.2)]); _dot(ax, 21.4, 47.2)
    ax.text(22.9, 49.2, r"$x_t \in \mathbb{R}^{K_s}$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _rbox(ax, 26.2, 45.0, 5.8, 4.4, fc="white", ec="#222222", lw=0.85, rad=0.2, z=3)
    ax.text(29.1, 47.2, r"$\Delta_h x_t$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A1A1A")
    ax.text(29.1, 51.0, r"$H{=}\{1,8,64\}$", ha="center", va="center", fontsize=7.5, color="#333333")
    _wire(ax, [(32.0, 47.2), (34.4, 47.2)]); _junc(ax, 35.8, 47.2, "\u2212", r=1.35, ec=c_ir["ec"])
    _wire(ax, [(37.15, 47.2), (49.2, 47.2)], color="#222222", lw=0.95)
    ax.text(42.3, 49.4, r"$r_f^{(h)} [K_s{\times}3]$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"])

    # Miniature Causal Dilated Conv1d Pyramid (d=1, 2) + z^{-1} 1-step delay
    _wire(ax, [(21.4, 47.2), (21.4, 39.6), (22.6, 39.6)], color="#444444", lw=0.8)
    _rbox(ax, 22.6, 36.0, 10.2, 7.6, fc="white", ec="#555555", lw=0.75, rad=0.2, z=2)
    b_xs, m_xs = [23.7, 25.6, 27.5, 29.4, 31.3], [25.6, 29.4, 31.3]
    for mx, srcs in zip(m_xs, ([23.7, 25.6], [27.5, 29.4], [29.4, 31.3])):
        for sx in srcs:
            ax.plot([sx, mx], [37.1, 39.3], color="#888888", lw=0.65, zorder=3)
    for mx in m_xs:
        ax.plot([mx, 31.3], [39.3, 41.5], color=c_iq["fc"], lw=0.8, zorder=3)
    for bx in b_xs:
        _dot(ax, bx, 37.1, color="#555555", r=0.38, z=4)
    for mx in m_xs:
        _dot(ax, mx, 39.3, color="#333333", r=0.40, z=4)
    _dot(ax, 31.3, 41.5, color=c_iq["fc"], r=0.48, z=5)
    ax.text(25.9, 41.6, "Conv1d\n$d{=}1,2$", ha="center", va="center", fontsize=7.5, color="#333333")
    _wire(ax, [(31.3, 41.9), (35.8, 41.9), (35.8, 45.8)], color=c_ir["ec"], lw=0.8)
    ax.text(37.2, 43.8, r"$\Sigma_{s<t}(v_0{+}g_f)$", ha="left", va="center", fontsize=7.5, color=c_ir["ec"])
    _wire(ax, [(32.8, 39.4), (34.8, 39.4)], color="#444444", lw=0.8)
    _rbox(ax, 34.8, 37.7, 3.8, 3.4, fc="#F5F6F8", ec="#333333", lw=0.85, rad=0.2, z=3)
    ax.text(36.7, 39.4, r"$z^{-1}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A1A1A")
    ax.text(42.8, 36.8, r"$\partial h_{t-1}/\partial x_t{=}0$", ha="center", va="center", fontsize=7.5, color="#444444")
    _wire(ax, [(38.6, 39.4), (72.0, 39.4)], color="#555555", lw=0.8, ls="-.", arrow=False)
    ax.text(42.8, 40.9, r"$h_{t-1}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#444444")
    for tap_x in (53.2, 62.5, 72.0):
        _dot(ax, tap_x, 39.4, color="#555555", r=0.33, z=6)
        _wire(ax, [(tap_x, 39.4), (tap_x, 43.7)], color="#555555", lw=0.75, ls="-.")

    # Miniature Monotone Quantile Curve Q_t(u) (M=9, W_q=32) -> Incomp-Quantile branch
    _wire(ax, [(21.4, 39.6), (21.4, 31.0), (22.6, 31.0)], color=c_iq["ec"], lw=0.8, ls="--")
    _rbox(ax, 22.6, 27.8, 10.2, 6.4, fc="white", ec=c_iq["ec"], lw=0.75, ls="--", rad=0.2, z=2)
    qu = np.linspace(0.05, 0.95, 9)
    qy = 0.5 + 0.42 * np.tanh(3.0 * (qu - 0.5))
    ax.plot(23.4 + 8.6 * qu, 28.4 + 5.1 * qy, color=c_iq["fc"], lw=1.0, zorder=4)
    ax.scatter(23.4 + 8.6 * qu, 28.4 + 5.1 * qy, s=8.5, facecolor="white", edgecolor=c_iq["ec"], linewidths=0.75, zorder=5)
    ax.text(27.7, 26.2, r"$Q_t(u_1{\dots}u_9),\; W_q{=}32$", ha="center", va="center", fontsize=7.5, color=c_iq["ec"])
    _wire(ax, [(32.8, 31.0), (35.4, 31.0)], color=c_iq["ec"], lw=0.85, ls="--")
    _junc(ax, 36.8, 31.0, "\u2212", r=1.35, ec=c_iq["ec"])
    _wire(ax, [(31.3, 36.0), (31.3, 34.5), (36.8, 34.5), (36.8, 32.4)], color=c_iq["ec"], lw=0.75, ls="--")
    _wire(ax, [(38.2, 31.0), (47.0, 31.0), (47.0, 47.2)], color=c_iq["ec"], lw=0.85, ls="--")
    ax.add_patch(mpatches.Circle((47.0, 39.4), 0.72, facecolor="white", edgecolor="none", zorder=5))
    ax.plot([46.3, 47.7], [39.4, 39.4], color="#555555", lw=0.8, ls="-.", zorder=6)
    _dot(ax, 47.0, 47.2, color=c_iq["ec"], r=0.45, z=7)
    ax.text(42.5, 29.3, r"$r_q^{(h)} [K_s{\times}9{\times}3]$", ha="center", va="center", fontsize=7.5, color=c_iq["ec"])

    # 3. Expanded x2 Cauchy-Stokes Volume-Preserving Block (sleek dashed technical enclosure)
    _rbox(ax, 48.2, 26.3, 37.4, 29.0, fc="#FAFBFD", ec=c_iq["ec"], lw=0.85, ls="--", rad=0.4, z=1)
    ax.text(66.9, 55.3, r"$\times 2$ Cauchy-Stokes Volume-Preserving Block  ($\det J = 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_iq["ec"],
            bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor="none"), zorder=6)
    ops = [(49.1, 8.0, "Cayley\nVorticity\n" + r"$Q_0 Q_{\mathrm{dyn}}$", "white", "rot", "Rotate"),
           (58.4, 8.0, "Traceless\nStrain\n" + r"$\mathrm{diag}(e^\eta)$", "white", "strain", r"$\sum\eta_j{=}0$"),
           (67.7, 8.3, "", "white", "shear", "Shear"),
           (77.2, 7.8, "Inverse\nPullback\n" + r"$Q_0^\top$", "#EDF5FB", "pull", "Aligned")]
    for idx, (ox, ow, txt, ofc, gmode, glbl) in enumerate(ops):
        _rbox(ax, ox, 43.8, ow, 6.8, fc=ofc, ec=c_iq["ec"], lw=0.9, rad=0.22, z=3)
        if txt:
            ax.text(ox + ow / 2.0, 47.2, txt, ha="center", va="center", fontsize=7.5, fontweight="bold" if idx == 3 else "normal", color=c_iq["ec"] if idx == 3 else "#1A1A1A")
        else:
            ax.text(ox + ow / 2.0, 52.1, "Symplectic Shear", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
            ax.plot([ox + 0.6, ox + ow - 0.6], [48.7, 48.7], color="#333333", lw=0.8, zorder=4)
            ax.plot([ox + 0.6, ox + ow - 0.6], [45.5, 45.5], color="#333333", lw=0.8, zorder=4)
            ax.text(ox + 0.8, 49.6, "$q$", fontsize=7.5, color="#1A1A1A", va="center")
            ax.text(ox + 0.8, 44.6, "$p$", fontsize=7.5, color="#1A1A1A", va="center")
            _arr(ax, (ox + 3.2, 48.7), (ox + 3.2, 45.6), color=c_iq["ec"], lw=0.8, z=5)
            _arr(ax, (ox + 5.1, 45.5), (ox + 5.1, 48.6), color=c_iq["ec"], lw=0.8, z=5)
            ax.text(ox + 2.8, 47.1, r"$\nabla V$", ha="right", va="center", fontsize=7.5, color=c_iq["ec"])
            ax.text(ox + 5.5, 47.1, r"$\nabla T$", ha="left", va="center", fontsize=7.5, color=c_iq["ec"])
        if idx < 3:
            _wire(ax, [(ox + ow, 47.2), (ops[idx + 1][0], 47.2)], color=c_iq["ec"], lw=0.9)
        _phase_glyph(ax, ox + ow / 2.0, 34.7, gmode, c_iq["ec"], "#D6E8F6")
        ax.text(ox + ow / 2.0, 30.6, glbl, ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(66.9, 27.9, r"Exact Liouville: $|\log|\det(\partial z_t/\partial x_t)|| \leq 2.4{\times}10^{-6}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_iq["ec"])

    # 4. Output Terminal: Score Norm + Max Gate + Train Loss (zero crossings)
    _wire(ax, [(85.0, 47.2), (88.0, 47.2)], color="#222222", lw=0.95); _dot(ax, 86.7, 47.2)
    ax.text(86.8, 49.4, r"$z_t$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    _rbox(ax, 88.0, 44.2, 6.0, 6.0, fc="white", ec="#222222", lw=0.85, rad=0.2, z=3)
    ax.text(91.0, 47.2, r"$\max_{h,m}$" + "\n" + r"$|z_k|/\sigma_k$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _wire(ax, [(94.0, 47.2), (95.1, 47.2)])
    _rbox(ax, 95.1, 45.2, 4.4, 4.0, fc="#F0F9F6", ec=c_ir["ec"], lw=0.9, rad=0.45, z=4)
    ax.text(97.3, 47.2, "max", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"], zorder=6)
    _wire(ax, [(97.3, 45.2), (97.3, 42.6)], color="#222222", lw=0.9)
    _rbox(ax, 88.2, 37.6, 11.3, 5.0, fc="white", ec="#222222", lw=0.9, rad=0.22, z=3)
    ax.text(93.85, 40.1, "Alarm &\nSensor RCA", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    _wire(ax, [(86.7, 47.2), (86.7, 31.6), (88.2, 31.6)], color="#444444", lw=0.85)
    _rbox(ax, 88.2, 28.4, 11.3, 6.4, fc="#F7F8FA", ec="#444444", lw=0.85, rad=0.22, z=3)
    ax.text(93.85, 31.6, "Train Loss\n" + r"$\mathcal{L}{=}\frac{1}{2}\mathbb{E}\|z\|^2$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")

    # PANEL (b): Three Sleek Technical Geometry & Jacobian Attribution Mini-Panels
    ax.text(0.4, 24.0, "(b) Feature-Space Volume Collapse vs. Jacobian Attribution Structure (Synthetic Audit & HAI 51-Attack RCA)", fontsize=8.2, fontweight="bold", color="#1A1A1A", va="center")
    for px in (0.6, 34.1, 67.6):
        _rbox(ax, px, 0.7, 31.8, 21.8, fc="white", ec="#CCCCCC", lw=0.7, rad=0.3, z=1)

    # (b1) Compressible Encoder (det J << 1)
    ax.text(16.5, 20.8, r"(b1) Compressible Enc. ($\det J \ll 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_ce["ec"])
    cx1, cy1, cx2, cy2 = 7.4, 11.7, 25.0, 11.7
    for cx, cy in ((cx1, cy1), (cx2, cy2)):
        ax.plot([cx - 5.1, cx + 5.1], [cy, cy], color="#CCCCCC", lw=0.6, zorder=2)
        ax.plot([cx, cx], [cy - 5.0, cy + 5.0], color="#CCCCCC", lw=0.6, zorder=2)
    ax.add_patch(mpatches.Circle((cx1, cy1), 3.25, facecolor="#EFEFEF", edgecolor="#555555", lw=0.85, zorder=3))
    _arr(ax, (cx1, cy1), (cx1, cy1 + 5.6), color=c_ce["fc"], lw=1.3, z=5)
    ax.text(cx1 + 0.9, cy1 + 5.2, r"$\delta e_{k^*}$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=c_ce["ec"])
    _arr(ax, (12.8, cy1), (18.4, cy1), color="#444444", lw=1.0, z=5)
    ax.text(15.6, cy1 + 1.5, r"$f_\theta$", ha="center", va="center", fontsize=7.6, color="#222222")
    th, ang = np.linspace(0.0, 2.0 * np.pi, 64), np.deg2rad(22.0)
    u0, v0 = 4.6 * np.cos(th), 0.42 * np.sin(th)
    ax.add_patch(mpatches.Polygon(np.column_stack([cx2 + np.cos(ang) * u0 - np.sin(ang) * v0, cy2 + np.sin(ang) * u0 + np.cos(ang) * v0]), closed=True, facecolor=c_ce["tint"], edgecolor=c_ce["fc"], lw=0.95, zorder=4))
    _arr(ax, (cx2, cy2), (cx2 + 0.65, cy2 + 1.05), color=c_ce["ec"], lw=1.2, z=6)
    ax.text(cx2 + 0.2, cy2 + 4.0, "1D collapse\n(fault crushed)", ha="center", va="center", fontsize=7.5, color=c_ce["ec"])
    ax.text(16.5, 2.8, r"$\log|\det J|{=}{-}244.6$  |  $K{=}86$ PR: 0.10", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ce["ec"])

    # (b2) Coordinate-Free Cauchy-Stokes 8x8 Jacobian
    ax.text(50.0, 20.8, r"(b2) Cauchy-Stokes ($\det J = 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_iq["ec"])
    j_cs = np.full((8, 8), 0.04)
    for i in range(8):
        j_cs[i, i] = 1.0 if i == 2 else 0.90
        if i > 0:
            j_cs[i, i - 1] = 0.14
        if i < 7:
            j_cs[i, i + 1] = 0.14
    _jac_matrix(ax, 36.4, 5.0, 12.8, j_cs, (0.0, 0.447, 0.698), c_iq["ec"], split=False, hi_col=2)
    ax.text(42.8, 3.2, r"Input $x$ (col $k^*$)", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(35.3, 11.4, r"$z$", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(57.8, 13.4, r"$J{=}Q_0^\top S D Q_0 Q_{\mathrm{dyn}}$" + "\nDiagonal-dominant\npullback preserves\nsensor " + r"$k^*$" + " peak", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    ax.plot([51.6, 64.0], [8.1, 8.1], color="#D0D7DE", lw=0.7, zorder=2)
    ax.text(57.8, 4.8, "HAI Top-3: 60.8%\nMRR: 48.8%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_iq["ec"])

    # (b3) Axis-Aligned NICE Half-Split 8x8 block-lower-triangular Jacobian
    ax.text(83.5, 20.8, r"(b3) NICE Half-Split ($\det J = 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_nc["ec"])
    j_nc = np.zeros((8, 8))
    np.fill_diagonal(j_nc, 0.90)
    j_nc[4:, :4] = np.array([[0.58, 0.44, 0.66, 0.48], [0.46, 0.62, 0.54, 0.58], [0.64, 0.50, 0.68, 0.45], [0.48, 0.60, 0.52, 0.62]])
    _jac_matrix(ax, 69.9, 5.0, 12.8, j_nc, (0.835, 0.369, 0.0), c_nc["ec"], split=True)
    ax.text(73.1, 3.2, r"$y_A$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_nc["ec"])
    ax.text(79.5, 3.2, r"$y_B$", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(68.8, 14.6, r"$y_A$", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(68.8, 8.2, r"$y_B$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_nc["ec"])
    ax.text(91.3, 13.4, r"$J{=}[I,\,0;\,M,\,I]$" + "\nDense off-diag. " + r"$M$" + "\nsmears " + r"$y_A{\to}y_B$" + "\nattribution", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    ax.plot([85.1, 97.5], [8.1, 8.1], color="#E5D5C8", lw=0.7, zorder=2)
    ax.text(91.3, 4.6, "HAI Top-3: 44.4%\n(-16.34 pp)\nMRR: 39.8%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_nc["ec"])

    return export_figure(fig, "fig1_incomp_architecture", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 2: Synthetic K={9,38,86} Volume Collapse & Constant-Channel Flip Audit
# ============================================================================
def build_fig2_volume_collapse(scratch_dir: Path | None = None) -> dict[str, Any]:
    mh_probe, fl_probe = load_json("incomp_quantile_mh_audit_probe.json"), load_json("incompressible_flow_audit_probe.json")
    ks, x_k = [9, 38, 86], np.arange(3, dtype=float)
    fig = plt.figure(figsize=(IEEE_W, 2.82))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.12], wspace=0.33)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # Panel (a): Post-training log|det J| collapse vs width K
    ld_series = {
        **{a: [mh_probe["single_sensor_8sigma_12step"][f"K={k}"]["logabsdet_J_end2end"][a] for k in ks]
           for a in ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH")},
        **{a: [fl_probe["single_sensor_8sigma_12step"][f"K={k}"]["logabsdet_J"][a] for k in ks]
           for a in ("UnconstrainedEnc_Trained", "UnconstrainedEnc_Untrained")},
    }
    ax_a.axhline(0.0, color="#444444", lw=0.8, ls=":", zorder=1)
    for arm, vals in ld_series.items():
        st = ARM_STYLE[arm]
        ax_a.plot(x_k, vals, color=st["fc"], marker=st["marker"], ls=st["ls"], lw=1.6, ms=5.2, markeredgecolor=st["ec"], markeredgewidth=0.7, zorder=3)
    ax_a.annotate(r"$|\log|\det J|| \leq 2.4{\times}10^{-6}$" + "\n(exact Liouville)", xy=(1.55, -2.0), xytext=(0.98, -68.0),
                  fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"],
                  arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["IncompQuantile_MH"]["ec"], lw=0.85))
    ax_a.annotate(r"$-244.6$" + "\n(trained collapse)", xy=(1.96, ld_series["UnconstrainedEnc_Trained"][-1]), xytext=(-0.15, -238.0),
                  fontsize=7.5, fontweight="bold", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"],
                  arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], lw=0.85))
    ax_a.set_xticks(x_k); ax_a.set_xticklabels([f"K={k}" for k in ks]); ax_a.set_xlim(-0.25, 2.30); ax_a.set_ylim(-285.0, 26.0)
    ax_a.set_ylabel(r"Post-Training $\log|\det J|$"); ax_a.set_xlabel("Channel Width $K$"); ax_a.set_title("(a) Jacobian Volume Collapse")
    style_ax(ax_a, grid_axis="y", minor=True)

    # Panel (b): 8-sigma single-sensor 12-step Point Recall across widths K
    pr_series = {
        **{a: [mh_probe["single_sensor_8sigma_12step"][f"K={k}"]["arms"][a]["point_recall"] for k in ks]
           for a in ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedMomentConv")},
        **{a: [fl_probe["single_sensor_8sigma_12step"][f"K={k}"]["arms"][a]["point_recall"] for k in ks]
           for a in ("UnconstrainedEnc_Untrained", "UnconstrainedEnc_Trained")},
    }
    jitter = {"IncompQuantile_MH": 0.012, "IncompRaw_MH": 0.0, "AdditiveNICE_Quantile_MH": -0.012}
    for arm, vals in pr_series.items():
        st = ARM_STYLE[arm]
        ax_b.plot(x_k, [v + jitter.get(arm, 0.0) for v in vals], color=st["fc"], marker=st["marker"], ls=st["ls"], lw=1.6, ms=5.2,
                  markeredgecolor=st["ec"], markeredgewidth=0.7, zorder=4 if "Incomp" in arm else 3)
    ax_b.text(1.0, 1.06, "All 3 flows: 1.00", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_b.annotate("0.10 (-90 pp)", xy=(1.96, 0.10), xytext=(0.15, 0.18), fontsize=7.5, fontweight="bold",
                  color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"],
                  arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], lw=0.85))
    ax_b.set_xticks(x_k); ax_b.set_xticklabels([f"K={k}" for k in ks]); ax_b.set_xlim(-0.25, 2.30); ax_b.set_ylim(0.0, 1.18)
    ax_b.set_ylabel("Point Recall (cal0.005)"); ax_b.set_xlabel("Channel Width $K$"); ax_b.set_title(r"(b) $8\sigma$ Single-Sensor Recall")
    style_ax(ax_b, grid_axis="y", minor=True)

    # Panel (c): Constant-channel 0 -> 1 flip Point Recall (K=86, 12-step & 200-step)
    c_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly", "UnconstrainedEnc_Trained")
    scens = [("flip_12step", "12-step\nFlip"), ("flip_200step", "200-step\nFlip")]
    x_s, bw = np.arange(2, dtype=float), 0.108
    offsets = (np.arange(len(c_arms)) - (len(c_arms) - 1) / 2.0) * bw
    for i, arm in enumerate(c_arms):
        st = ARM_STYLE[arm]
        vals = [(fl_probe if arm == "UnconstrainedEnc_Trained" else mh_probe)["const_channel_0to1_flip"][sk][arm]["point_recall"] for sk, _ in scens]
        ax_c.bar(x_s + offsets[i], vals, width=bw * 0.90, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.7, zorder=3)
    for gx in (0.0, 1.0):
        ax_c.text(gx - 0.19, 1.04, "1.00", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
        ax_c.text(gx + 0.19, 0.06, r"$\leq 0.02$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"])
    ax_c.set_xticks(x_s); ax_c.set_xticklabels([lbl for _, lbl in scens]); ax_c.set_ylim(0.0, 1.18)
    ax_c.set_ylabel("Point Recall (cal0.005)"); ax_c.set_xlabel("Constant-Channel Probe ($K{=}86$)"); ax_c.set_title(r"(c) Const-Channel $0{\to}1$ Flip")
    style_ax(ax_c, grid_axis="y", minor=True)

    leg_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedEnc_Trained",
                "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly", "UnconstrainedEnc_Untrained")
    fig.legend(handles=_arm_handles(leg_arms, kind="line"), loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=4, frameon=False, handlelength=1.7, columnspacing=0.95, handletextpad=0.4)
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.08, right=0.99)
    return export_figure(fig, "fig2_volume_collapse_audit", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 3: Untouched 3-Seed HAI 22.04 test2..4 Detection & 51-Attack Localization
# ============================================================================
def build_fig3_hai234(scratch_dir: Path | None = None) -> dict[str, Any]:
    df_res = pd.read_csv(REPORTS / "incomp_quantile_mh_hai234_results.csv")
    df_loc = pd.read_csv(REPORTS / "incomp_quantile_mh_hai234_loc.csv")
    hcal = df_res[df_res["rule"] == "cal0.005"]

    pooled = hcal[hcal["stream"] == "HAI_22_04:pooled_51"].groupby("arm")[["vus_pr", "vus_roc", "f1"]].agg(["mean", "std"])
    files3 = hcal[hcal["stream"].isin(["HAI_22_04:test2", "HAI_22_04:test3", "HAI_22_04:test4"])].groupby(["arm", "seed"])[["vus_pr", "vus_roc", "f1"]].mean().reset_index().groupby("arm")[["vus_pr", "vus_roc", "f1"]].agg(["mean", "std"])
    loc_agg = df_loc.groupby(["arm", "seed"])[["top1_hit", "top3_hit", "top5_hit", "mrr"]].mean().reset_index().groupby("arm")[["top1_hit", "top3_hit", "top5_hit", "mrr"]].agg(["mean", "std"])

    fig = plt.figure(figsize=(IEEE_W, 3.30))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.0], wspace=0.23)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[0.78, 1.0], hspace=0.38)
    ax_roc, ax_prf, ax_loc = fig.add_subplot(left_gs[0]), fig.add_subplot(left_gs[1]), fig.add_subplot(outer[1])

    # Panel (a-top): VUS-ROC
    x_r, bw_r = np.arange(2, dtype=float), 0.125
    offs_r = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * bw_r
    for i, arm in enumerate(ARM_ORDER):
        st = ARM_STYLE[arm]
        means = [float(pooled.loc[arm, ("vus_roc", "mean")]), float(files3.loc[arm, ("vus_roc", "mean")])]
        stds = [float(pooled.loc[arm, ("vus_roc", "std")]), float(files3.loc[arm, ("vus_roc", "std")])]
        ax_roc.bar(x_r + offs_r[i], means, width=bw_r * 0.88, yerr=stds, capsize=1.6, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, error_kw=dict(ecolor="#222222", lw=0.75, capthick=0.75), zorder=3)
    ax_roc.set_xticks(x_r); ax_roc.set_xticklabels(["Pooled-51", "3-File Mean"]); ax_roc.set_ylim(0.865, 0.912)
    ax_roc.set_ylabel("VUS-ROC"); ax_roc.set_title("(a) Untouched HAI test2..4 Detection (3 seeds)")
    ax_roc.text(0.0 + offs_r[0], 0.9005, "0.897", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_roc.text(1.0 + offs_r[0], 0.9022, "0.899", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    style_ax(ax_roc, grid_axis="y", minor=True)

    # Panel (a-bottom): VUS-PR & F1
    groups = [("Pooled\nVUS-PR", pooled, "vus_pr"), ("3-File\nVUS-PR", files3, "vus_pr"), ("Pooled\nF1", pooled, "f1"), ("3-File\nF1", files3, "f1")]
    x_p, bw_p = np.arange(len(groups), dtype=float), 0.132
    offs_p = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * bw_p
    for i, arm in enumerate(ARM_ORDER):
        st = ARM_STYLE[arm]
        means = [float(tbl.loc[arm, (m, "mean")]) for _, tbl, m in groups]
        stds = [float(tbl.loc[arm, (m, "std")]) for _, tbl, m in groups]
        ax_prf.bar(x_p + offs_p[i], means, width=bw_p * 0.88, yerr=stds, capsize=1.3, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.6, error_kw=dict(ecolor="#222222", lw=0.7, capthick=0.7), zorder=3)
    for gx, (_, tbl, m) in enumerate(groups):
        v_ir, s_ir = float(tbl.loc["IncompRaw_MH", (m, "mean")]), float(tbl.loc["IncompRaw_MH", (m, "std")])
        ax_prf.text(gx + offs_p[1], v_ir + s_ir + 0.006, f"{v_ir:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompRaw_MH"]["ec"])
    ax_prf.set_xticks(x_p); ax_prf.set_xticklabels([g[0] for g in groups]); ax_prf.set_ylim(0.42, 0.605); ax_prf.set_ylabel("Score (cal0.005)")
    style_ax(ax_prf, grid_axis="y", minor=True)

    # Panel (b): 51-Attack Root-Cause Localization
    l_metrics = [("top1_hit", "Top-1"), ("top3_hit", "Top-3"), ("top5_hit", "Top-5"), ("mrr", "MRR")]
    x_l, bw_l = np.arange(len(l_metrics), dtype=float), 0.152
    offs_l = (np.arange(len(LOC_ARM_ORDER)) - (len(LOC_ARM_ORDER) - 1) / 2.0) * bw_l
    for i, arm in enumerate(LOC_ARM_ORDER):
        st = ARM_STYLE[arm]
        means = [100.0 * float(loc_agg.loc[arm, (m, "mean")]) for m, _ in l_metrics]
        stds = [100.0 * float(loc_agg.loc[arm, (m, "std")]) for m, _ in l_metrics]
        ax_loc.bar(x_l + offs_l[i], means, width=bw_l * 0.88, yerr=stds, capsize=1.6, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, error_kw=dict(ecolor="#222222", lw=0.75, capthick=0.75), zorder=3)
    for gx, m_key, y_br, tx in ((1.0, "top3_hit", 74.8, 1.0 + (offs_l[0] + offs_l[2]) / 2.0), (3.0, "mrr", 57.2, 3.04)):
        x1, x2 = gx + offs_l[0], gx + offs_l[2]
        y1, s1 = 100.0 * float(loc_agg.loc["IncompQuantile_MH", (m_key, "mean")]), 100.0 * float(loc_agg.loc["IncompQuantile_MH", (m_key, "std")])
        y2, s2 = 100.0 * float(loc_agg.loc["AdditiveNICE_Quantile_MH", (m_key, "mean")]), 100.0 * float(loc_agg.loc["AdditiveNICE_Quantile_MH", (m_key, "std")])
        ax_loc.plot([x1, x1, x2, x2], [y1 + s1 + 1.5, y_br, y_br, y2 + s2 + 1.5], color="#1A1A1A", lw=0.9, zorder=6)
        ax_loc.text(tx, y_br + 1.5, f"+{y1 - y2:.2f} pp\n({y1:.1f}% vs {y2:.1f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_loc.set_xticks(x_l); ax_loc.set_xticklabels([lbl for _, lbl in l_metrics]); ax_loc.set_xlim(-0.55, 3.66); ax_loc.set_ylim(0.0, 88.0)
    ax_loc.set_ylabel("Localization Accuracy / MRR (%)"); ax_loc.set_xlabel("Root-Cause Metric (86 Sensors, 51 Attacks)"); ax_loc.set_title("(b) 51-Attack Root-Cause Localization")
    style_ax(ax_loc, grid_axis="y", minor=True)

    fig.legend(handles=_arm_handles(ARM_ORDER, kind="bar"), loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=1.4, handletextpad=0.45)
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.08, right=0.99)
    return export_figure(fig, "fig3_hai234_detection_localization", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 4: Parametric Main-118 (+ Holdout-131) Generalization
# ============================================================================
def _by_arm(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["arm"]): r for r in rows}


def _plot_cohort_row(axes: tuple[plt.Axes, plt.Axes, plt.Axes], summary: dict[str, Any], cohort_label: str, tags: tuple[str, str, str]) -> None:
    ax_fpr, ax_mac, ax_wid = axes
    cal = summary["rules"]["cal0.005"]
    overall = _by_arm(cal["overall_stream_mean"])
    macro_key = next(k for k in cal.keys() if k.startswith("macro") and k.endswith("_dataset_mean"))
    macro, n_ds, n_st = _by_arm(cal[macro_key]), len({r["dataset"] for r in cal["per_dataset"]}), int(summary["n_streams"])

    # Panel 1: Holdout FPR (%)
    x_f, fprs = np.arange(len(ARM_ORDER), dtype=float), [100.0 * float(overall[a]["hold_fpr"]) for a in ARM_ORDER]
    y_top_fpr = max(max(fprs) * 1.48, 1.85) if max(fprs) < 2.5 else max(max(fprs) * 1.34, 3.0)
    for i, arm in enumerate(ARM_ORDER):
        st = ARM_STYLE[arm]
        ax_fpr.bar(x_f[i], fprs[i], width=0.68, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.75, zorder=3)
        ax_fpr.text(x_f[i], fprs[i] + y_top_fpr * 0.02, f"{fprs[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=st["ec"])
    ax_fpr.axhline(0.5, color="#444444", lw=0.85, ls="--", zorder=2); ax_fpr.axvline(2.5, color="#888888", lw=0.8, ls=":", zorder=2)
    ax_fpr.text(1.0, y_top_fpr * 0.94, r"$\det J{=}1$ flows", ha="center", va="top", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_fpr.text(4.0, y_top_fpr * 0.94, "Unconstrained", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#444444")
    ax_fpr.set_xticks(x_f); ax_fpr.set_xticklabels([ARM_STYLE[a]["abbr"] for a in ARM_ORDER]); ax_fpr.set_ylim(0.0, y_top_fpr)
    ax_fpr.set_ylabel("Holdout FPR (%)"); ax_fpr.set_title(f"{tags[0]} {cohort_label}: Holdout FPR")
    style_ax(ax_fpr, grid_axis="y", minor=True)

    # Panel 2: Overall Stream-Mean vs Dataset-Macro VUS-PR
    x_m, bw_m, v_all = np.arange(2, dtype=float), 0.132, []
    offs_m = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * bw_m
    for i, arm in enumerate(ARM_ORDER):
        st, vals = ARM_STYLE[arm], [float(overall[arm]["vus_pr"]), float(macro[arm]["vus_pr"])]
        v_all.extend(vals)
        ax_mac.bar(x_m + offs_m[i], vals, width=bw_m * 0.88, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, zorder=3)
    for gx, tbl in ((0, overall), (1, macro)):
        bi = int(np.argmax([float(tbl[a]["vus_pr"]) for a in ARM_ORDER]))
        ba, bv = ARM_ORDER[bi], float(tbl[ARM_ORDER[bi]]["vus_pr"])
        ax_mac.text(gx + offs_m[bi], bv + max(v_all) * 0.02, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE[ba]["ec"])
    ax_mac.set_xticks(x_m); ax_mac.set_xticklabels([f"Stream Mean\n(n={n_st})", f"Dataset Macro\n({n_ds} datasets)"])
    ax_mac.set_ylim(max(0.0, min(v_all) - 0.06), max(v_all) + 0.055); ax_mac.set_ylabel("VUS-PR"); ax_mac.set_title(f"{tags[1]} {cohort_label}: Macro VUS-PR")
    style_ax(ax_mac, grid_axis="y", minor=True)

    # Panel 3: Width-Stratified VUS-PR (auto-skips empty strata)
    strata_order = [("K<=10", r"$K{\leq}10$"), ("11<=K<=35", r"$11{\leq}K{\leq}35$"), ("K>=36", r"$K{\geq}36$")]
    active = [(k, lbl, cal["width_strata"][k]) for k, lbl in strata_order if k in cal["width_strata"] and int(cal["width_strata"][k]["n_streams"]) > 0]
    x_w, bw_w, w_all = np.arange(len(active), dtype=float), (0.132 if len(active) >= 3 else 0.125), []
    offs_w = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * bw_w
    for i, arm in enumerate(ARM_ORDER):
        st, vals = ARM_STYLE[arm], [float(_by_arm(blk["means"])[arm]["vus_pr"]) for _, _, blk in active]
        w_all.extend(vals)
        ax_wid.bar(x_w + offs_w[i], vals, width=bw_w * 0.88, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, zorder=3)
    for gx, (_, _, blk) in enumerate(active):
        bm = _by_arm(blk["means"])
        bi = int(np.argmax([float(bm[a]["vus_pr"]) for a in ARM_ORDER]))
        ba, bv = ARM_ORDER[bi], float(bm[ARM_ORDER[bi]]["vus_pr"])
        ax_wid.text(gx + offs_w[bi], bv + max(w_all) * 0.02, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE[ba]["ec"])
    ax_wid.set_xticks(x_w); ax_wid.set_xticklabels([f"{lbl}\n(n={int(blk['n_streams'])})" for _, lbl, blk in active])
    ax_wid.set_ylim(0.0, max(w_all) * 1.18); ax_wid.set_ylabel("VUS-PR"); ax_wid.set_title(f"{tags[2]} {cohort_label}: Width Strata")
    style_ax(ax_wid, grid_axis="y", minor=True)


def build_fig4_generalization(include_holdout: bool = True, scratch_dir: Path | None = None) -> dict[str, Any]:
    main_sum = load_json("incomp_quantile_mh_main118_summary.json")
    hold_path = REPORTS / "incomp_quantile_mh_holdout131_summary.json"
    hold_sum = load_json(hold_path.name) if (include_holdout and hold_path.exists()) else None
    if hold_sum is not None and int(hold_sum.get("n_streams", 0)) != 131:
        hold_sum = None
    n_rows = 2 if hold_sum is not None else 1
    fig = plt.figure(figsize=(IEEE_W, 4.35 if n_rows == 2 else 2.72))
    gs = gridspec.GridSpec(n_rows, 3, width_ratios=[1.10, 0.96, 1.12], wspace=0.32, hspace=0.50)
    _plot_cohort_row((fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])), main_sum, "Main-118", ("(a)", "(b)", "(c)"))
    if hold_sum is not None:
        _plot_cohort_row((fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])), hold_sum, "Holdout-131", ("(d)", "(e)", "(f)"))
    fig.legend(handles=_arm_handles(ARM_ORDER, kind="bar"), loc="upper center", bbox_to_anchor=(0.5, 1.032 if n_rows == 2 else 1.08),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=1.4, handletextpad=0.45)
    fig.subplots_adjust(top=0.885 if n_rows == 2 else 0.79, bottom=0.095 if n_rows == 2 else 0.14, left=0.075, right=0.99)
    return {**export_figure(fig, "fig4_main118_holdout131_generalization", scratch_dir=scratch_dir), "has_holdout131": hold_sum is not None}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate pure-vector IEEE TNNLS figures for Incompressible Flow.")
    ap.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3, 4], choices=(1, 2, 3, 4))
    ap.add_argument("--scratch-dir", type=Path, default=None); ap.add_argument("--no-holdout", action="store_true")
    args = ap.parse_args(argv); setup_style()
    builders = {1: lambda: build_fig1_architecture(args.scratch_dir), 2: lambda: build_fig2_volume_collapse(args.scratch_dir),
                3: lambda: build_fig3_hai234(args.scratch_dir), 4: lambda: build_fig4_generalization(not args.no_holdout, args.scratch_dir)}
    print(json.dumps([builders[k]() for k in args.figures], indent=2))


if __name__ == "__main__":
    main()
