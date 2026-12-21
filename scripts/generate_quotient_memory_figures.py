#!/usr/bin/env python3
"""Generate all 5 pure-vector IEEE TNNLS figures for Galilean Quotient Normal-Memory.

Reads verified metrics strictly from ``reports/quotient_memory_ground_truth.json``,
``reports/quotient_memory_clean_contrasts.json``, and
``reports/quotient_memory_probes_latency.json``, enforces Dr. Andrey Churkin's
pure-vector publication rules, and trims PDF borders to <= 1.5% on all 4 sides.
"""
from __future__ import annotations

import json, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures"
IEEE_FULL_W = 7.16

PAL = {
    "zca": "#6a408d", "zca_fill": "#9671bd", "zca_tint": "#f4effa",
    "dsm": "#1f7279", "dsm_fill": "#5faeb5", "dsm_tint": "#edf6f7",
    "zcarand": "#3a557c", "zcarand_fill": "#7c9bc0", "zcarand_tint": "#eef3f9",
    "fdsm": "#1f7279", "fdsm_fill": "#b9e0e3",
    "multilag": "#c75b12", "multilag_fill": "#e48947", "multilag_dark": "#8f3b07",
    "neutral": "#444444", "neutral_fill": "#b5b5b5", "neutral_tint": "#f3f3f4",
    "muted": "#8a8a8a", "muted_light": "#cfcfcf",
    "sota": "#a63a50", "sota_fill": "#cc6d80", "sota_tint": "#faecef",
    "ink": "#1f1f1f", "grid": "#666666", "amber_tint": "#fdf5ec",
}


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.4, "axes.titlesize": 8.7, "axes.titleweight": "bold",
        "axes.labelsize": 8.3, "xtick.labelsize": 7.9, "ytick.labelsize": 7.9, "legend.fontsize": 7.8,
        "figure.titlesize": 9.0, "mathtext.fontset": "stix", "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333", "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def style_axes(ax: plt.Axes, grid_axis: str = "both", minor: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis=grid_axis, ls="-", lw=0.6, alpha=0.24, color=PAL["grid"])
    if minor:
        ax.minorticks_on()
        ax.grid(True, which="minor", axis=grid_axis, ls="-", lw=0.3, alpha=0.12, color=PAL["grid"])


def _find_inkscape() -> str:
    for cand in (shutil.which("inkscape"), r"C:\Program Files\Inkscape\bin\inkscape.com",
                 r"C:\Program Files\Inkscape\bin\inkscape.exe"):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("Inkscape executable not found for PDF raster border audit.")


def _render_pdf_to_rgb(pdf_path: Path, dpi: int = 300) -> np.ndarray:
    try:
        import pymupdf  # type: ignore
        doc = pymupdf.open(str(pdf_path))
        try:
            pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        finally:
            doc.close()
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as td:
        png_path = Path(td) / "page.png"
        subprocess.run(
            [_find_inkscape(), str(pdf_path), "--export-type=png", "--export-area-page",
             f"--export-dpi={dpi}", "--export-background=#ffffff", "--export-background-opacity=1.0",
             f"--export-filename={png_path}"], check=True, capture_output=True, text=True)
        with Image.open(png_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)


def measure_pdf_borders(pdf_path: Path, dpi: int = 300, white_thresh: int = 250) -> Dict[str, float]:
    arr = _render_pdf_to_rgb(pdf_path, dpi=dpi)
    h, w, _ = arr.shape
    ys, xs = np.nonzero(np.any(arr < white_thresh, axis=2))
    if ys.size == 0:
        raise RuntimeError(f"Empty PDF ink render: {pdf_path}")
    return {
        "top_pct": round(100.0 * int(ys.min()) / h, 3), "bottom_pct": round(100.0 * int(h - 1 - ys.max()) / h, 3),
        "left_pct": round(100.0 * int(xs.min()) / w, 3), "right_pct": round(100.0 * int(w - 1 - xs.max()) / w, 3),
    }


def tight_crop_pdf(pdf_path: Path, pad_pt: float = 1.6, dpi: int = 300) -> Dict[str, float]:
    arr = _render_pdf_to_rgb(pdf_path, dpi=dpi)
    h, w, _ = arr.shape
    ys, xs = np.nonzero(np.any(arr < 250, axis=2))
    if ys.size == 0:
        raise RuntimeError(f"Empty PDF ink render: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    page = reader.pages[0]
    box = page.cropbox
    x0_b, y0_b, x1_b, y1_b = float(box.left), float(box.bottom), float(box.right), float(box.top)
    pw, ph = x1_b - x0_b, y1_b - y0_b
    nx0 = x0_b + (float(xs.min()) / w) * pw - pad_pt
    ny0 = y1_b - (float(ys.max() + 1) / h) * ph - pad_pt
    nx1 = x0_b + (float(xs.max() + 1) / w) * pw + pad_pt
    ny1 = y1_b - (float(ys.min()) / h) * ph + pad_pt
    page.add_transformation(Transformation().translate(-nx0, -ny0))
    rect = RectangleObject((0.0, 0.0, nx1 - nx0, ny1 - ny0))
    page.mediabox = page.cropbox = page.trimbox = page.bleedbox = page.artbox = rect
    writer = PdfWriter()
    writer.add_page(page)
    tmp_path = pdf_path.with_suffix(f".{os.getpid()}.tmp.pdf")
    with open(tmp_path, "wb") as f:
        writer.write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, pdf_path)
    return measure_pdf_borders(pdf_path, dpi=dpi)


def save_vector_pair(fig: plt.Figure, stem: str) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for obj in list(getattr(ax, "collections", [])) + list(getattr(ax, "patches", [])):
            obj.set_rasterized(False)
    svg_path, pdf_path = OUT_DIR / f"{stem}.svg", OUT_DIR / f"{stem}.pdf"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    borders = tight_crop_pdf(pdf_path, pad_pt=1.6, dpi=300)
    box = PdfReader(str(pdf_path)).pages[0].cropbox
    return {"stem": stem, "w_in": round(float(box.right - box.left) / 72.0, 2),
            "h_in": round(float(box.top - box.bottom) / 72.0, 2), **borders}


def load_json(name: str) -> Any:
    with open(REPORTS / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _by_model(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r["model"]: r for r in rows}


def _rbox(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str,
          lw: float = 0.9, ls: str = "-", rad: float = 0.65, z: int = 2) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _arrow(ax: plt.Axes, p0: Tuple[float, float], p1: Tuple[float, float], color: str,
           lw: float = 1.1, ls: str = "-", rad: float = 0.0, z: int = 5, hl: float = 3.5, hw: float = 2.0) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                 connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, linestyle=ls, zorder=z))


def _node_minus(ax: plt.Axes, x: float, y: float, ec: str) -> None:
    ax.add_patch(mpatches.Ellipse((x, y), 2.25, 2.35, fc="white", ec=ec, lw=1.1, zorder=6))
    ax.text(x, y - 0.05, "\u2212", ha="center", va="center", fontsize=9.6, fontweight="bold", color=ec, zorder=7)


def _vec_strip(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str, n: int = 5, z: int = 4) -> None:
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.85, rad=0.22, z=z)
    for k in range(1, n):
        ax.plot([x + 0.08, x + w - 0.08], [y + h * k / n] * 2, color=ec, lw=0.45, alpha=0.55, zorder=z + 1)


def _card(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, sub: str, ec: str,
          fc: str = "white", tc: str = "", sc: str = "", lw: float = 0.95, ls: str = "-",
          ts: float = 7.7, ss: float = 7.5, rad: float = 0.45) -> None:
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, rad=rad, z=3)
    cx = x + w / 2.0
    ax.text(cx, y + h * 0.67, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc or ec, zorder=4)
    ax.text(cx, y + h * 0.28, sub, ha="center", va="center", fontsize=ss, color=sc or PAL["ink"], zorder=4)


def _draw_sphere(ax: plt.Axes, cx: float, cy: float, rx: float, ry: float, ec: str, fc: str) -> None:
    ax.add_patch(mpatches.Ellipse((cx, cy), 2 * rx, 2 * ry, fc=fc, ec=ec, lw=0.85, zorder=5))
    ax.add_patch(mpatches.Ellipse((cx, cy), 2 * rx, 0.70 * ry, fc="none", ec=ec, lw=0.55, ls="--", alpha=0.72, zorder=6))
    ax.add_patch(mpatches.Ellipse((cx, cy), 0.72 * rx, 2 * ry, fc="none", ec=ec, lw=0.45, ls=":", alpha=0.55, zorder=6))
    ax.scatter([cx + 0.34 * rx], [cy + 0.40 * ry], s=10, fc=PAL["zca"], ec="white", lw=0.4, zorder=7)


# ============================================================================
# FIGURE 1: Galilean Quotient Normal-Memory Architecture (3-Stage Airy Style)
# ============================================================================
def build_fig1_architecture() -> Dict[str, Any]:
    fig, ax = plt.subplots(figsize=(IEEE_FULL_W, 2.72))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.006, top=0.905)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 35.6)
    ax.axis("off")

    fig.legend(handles=[
        Line2D([0], [0], color=PAL["zca"], lw=1.55, ls="-", label="Frozen Causal Deployment (0 Post-Hoc Transforms)"),
        Line2D([0], [0], color=PAL["multilag"], lw=1.45, ls="--", label="Offline Training Only (Frozen at Test)"),
    ], loc="upper center", bbox_to_anchor=(0.50, 0.998), ncol=2, frameon=False, fontsize=8.0, handlelength=2.2, columnspacing=2.0)

    for bx, bw, bg, hbg, ec, title, fs in (
        (0.2, 23.0, "#fbf9fe", "#ede4f8", PAL["zca"], "Stage 1: Galilean Quotient Frame", 7.1),
        (25.0, 39.2, "#f5fbfb", "#dff0f1", PAL["dsm"], r"Stage 2: Multiscale Quotient Encoder $\psi_\theta$", 7.8),
        (66.0, 33.8, "#f8f8f9", "#eaebed", "#4f4f4f", "Stage 3: Permanent Normal-Memory Heads", 7.6),
    ):
        _rbox(ax, bx, 0.4, bw, 34.6, fc=bg, ec=ec, lw=0.85, rad=0.85, z=1)
        _rbox(ax, bx, 31.8, bw, 3.2, fc=hbg, ec=ec, lw=0.75, rad=0.7, z=2)
        ax.text(bx + bw / 2.0, 33.4, title, ha="center", va="center",
                color=ec if ec != "#4f4f4f" else PAL["ink"], fontsize=fs, fontweight="bold", zorder=3)

    # --- Stage 1: Galilean Quotient Frame (W = 64) ---
    ax.text(11.7, 29.4, r"Causal Window $X_t \in \mathbb{R}^{64 \times K}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ink"], zorder=4)
    _rbox(ax, 1.0, 11.4, 11.0, 9.6, fc="white", ec="#555555", lw=0.85, rad=0.35, z=3)
    ax.add_patch(mpatches.Rectangle((1.06, 11.46), 10.88, 9.48, fc="#f6f1fc", ec="none", zorder=3))
    tx = np.linspace(1.35, 11.65, 65)
    ax.plot(tx, 17.5 + 0.62 * np.sin(2.5 * tx) + 0.20 * np.cos(5.0 * tx) + 1.15 * np.exp(-((tx - 10.2) / 0.48) ** 2), color=PAL["zca"], lw=1.05, zorder=5)
    ax.plot(tx, 14.9 + 0.46 * np.cos(2.1 * tx + 0.6) - 0.78 * np.exp(-((tx - 10.2) / 0.48) ** 2), color=PAL["dsm"], lw=0.95, zorder=5)
    ax.plot([1.35, 11.65], [17.7, 17.7], color=PAL["zca"], lw=0.8, ls="--", zorder=5)
    ax.text(2.8, 19.65, r"$\mu_W$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["zca"], zorder=6)
    ax.text(6.5, 12.6, r"$W = 64$ (causal)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["zca"], zorder=5)

    _card(ax, 13.0, 13.0, 5.2, 6.2, r"$\mu_W$", "float64", PAL["zca"], sc="#555555", ts=8.3, ss=7.5)
    _node_minus(ax, 20.9, 24.4, PAL["zca"])
    ax.plot([6.5, 6.5, 19.4], [21.0, 24.4, 24.4], color=PAL["zca"], lw=1.15, zorder=4)
    _arrow(ax, (18.7, 24.4), (19.75, 24.4), PAL["zca"], lw=1.15)
    ax.scatter([15.6], [24.4], s=14, color=PAL["zca"], zorder=6)
    _arrow(ax, (15.6, 24.4), (15.6, 19.2), PAL["zca"], lw=1.05)
    ax.plot([18.2, 20.9], [16.1, 16.1], color=PAL["zca"], lw=1.05, zorder=4)
    _arrow(ax, (20.9, 16.1), (20.9, 23.15), PAL["zca"], lw=1.05)

    _rbox(ax, 1.4, 5.0, 20.6, 4.4, fc="white", ec=PAL["zca"], lw=0.75, rad=0.4, z=3)
    ax.text(11.7, 7.2, r"$\tilde{X}_t = X_t - \mathbf{1}_W \mu_W^\top$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(11.7, 2.35, r"Zero leakage $\cdot$ $+15\sigma$ invariant", ha="center", va="center", fontsize=7.5, color=PAL["zca"], style="italic", zorder=4)
    _arrow(ax, (22.05, 24.4), (25.8, 24.4), PAL["zca"], lw=1.2)
    ax.text(24.0, 26.5, r"$\tilde{X}_t$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["zca"])

    # --- Stage 2: Multiscale Quotient Encoder ---
    _card(ax, 25.8, 19.4, 5.6, 9.6, r"$1\!\times\!1$ Lift", r"$K \!\to\! 32$", PAL["dsm"], ts=7.4, ss=7.5)
    _arrow(ax, (31.4, 24.2), (32.3, 24.2), PAL["dsm"], lw=1.05, hl=3.0, hw=1.8)

    _rbox(ax, 32.3, 19.4, 13.4, 9.6, fc="white", ec=PAL["dsm"], lw=0.95, rad=0.45, z=3)
    ax.text(39.0, 27.6, r"$3\times$ Causal DS-Conv", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["dsm"], zorder=4)
    for k, (bw_bar, d_lbl) in enumerate(((2.0, "d=1"), (3.8, "d=4"), (6.0, "d=16"))):
        yb = 24.9 - 1.55 * k
        ax.add_patch(mpatches.Rectangle((44.9 - bw_bar, yb), bw_bar, 0.85, fc=PAL["dsm_fill"], ec=PAL["dsm"], lw=0.5, zorder=5))
        ax.text(44.5 - bw_bar, yb + 0.42, d_lbl, ha="right", va="center", fontsize=7.3, color=PAL["dsm"], fontweight="bold", zorder=6)
    ax.text(39.0, 20.5, r"$R = 43 \leq 64$", ha="center", va="center", fontsize=7.3, color="#555555", zorder=4)
    _arrow(ax, (45.7, 24.2), (46.6, 24.2), PAL["dsm"], lw=1.05, hl=3.0, hw=1.8)

    _card(ax, 46.6, 19.4, 5.4, 9.6, "7-Stat", "Pool", PAL["dsm"], ts=7.5, ss=7.5)
    _arrow(ax, (52.0, 24.2), (52.9, 24.2), PAL["dsm"], lw=1.05, hl=3.0, hw=1.8)

    _rbox(ax, 52.9, 19.4, 7.6, 9.6, fc="white", ec=PAL["dsm"], lw=0.95, rad=0.45, z=3)
    ax.text(56.7, 27.6, "Inv.-Gnom.", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["dsm"], zorder=4)
    _draw_sphere(ax, 56.7, 23.6, 1.95, 2.1, PAL["dsm"], PAL["dsm_tint"])
    ax.text(56.7, 20.5, r"Lift $\to \mathbb{S}^{31}$", ha="center", va="center", fontsize=7.2, color=PAL["ink"], zorder=4)

    _arrow(ax, (60.5, 24.2), (61.5, 24.2), PAL["dsm"], lw=1.05, hl=2.9, hw=1.7)
    _vec_strip(ax, 61.6, 20.8, 1.45, 6.8, fc="#dfd0f3", ec=PAL["zca"], n=5)
    ax.text(62.2, 29.8, r"$z_t\!\in\!\mathbb{S}^{31}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["zca"], zorder=5)

    _card(ax, 34.0, 4.4, 18.8, 7.6, "Offline VICReg (6 ep)", r"$\mathcal{L}_{\mathrm{VICReg}}$ on $\mathcal{X}_{\mathrm{tr}}$ ($u_t$)",
          PAL["multilag"], fc=PAL["amber_tint"], ls="--", ts=7.7, ss=7.5)
    ax.plot([49.3, 49.3], [19.4, 13.0], color=PAL["multilag"], lw=1.1, ls="--", zorder=4)
    _arrow(ax, (49.3, 13.4), (49.3, 12.0), PAL["multilag"], lw=1.1, ls="--", hl=3.2, hw=1.9)
    ax.text(50.0, 15.8, r"$u_t$", ha="left", va="center", fontsize=7.7, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.plot([39.0, 39.0], [12.0, 18.4], color=PAL["multilag"], lw=1.1, ls="--", zorder=4)
    _arrow(ax, (39.0, 18.0), (39.0, 19.4), PAL["multilag"], lw=1.1, ls="--", hl=3.2, hw=1.9)
    ax.text(38.2, 15.8, r"$\nabla_\theta$", ha="right", va="center", fontsize=7.8, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.text(44.6, 2.35, "Frozen after Stage 1 (0-ep Rand skips VICReg)", ha="center", va="center", fontsize=7.4, color=PAL["dsm"], style="italic", zorder=4)

    # --- Stage 3: Permanent Normal-Memory Heads (Parallel Fork) ---
    ax.plot([63.05, 67.1], [24.2, 24.2], color=PAL["zca"], lw=1.2, zorder=4)
    ax.scatter([67.1], [24.2], s=14, color=PAL["zca"], zorder=6)
    _arrow(ax, (67.1, 24.2), (68.3, 24.2), PAL["zca"], lw=1.2, hl=3.1, hw=1.8)
    ax.plot([67.1, 67.1], [24.2, 13.8], color=PAL["dsm"], lw=1.2, zorder=4)
    _arrow(ax, (67.1, 13.8), (68.3, 13.8), PAL["dsm"], lw=1.2, hl=3.1, hw=1.8)

    _rbox(ax, 68.3, 19.6, 20.4, 9.8, fc="white", ec=PAL["zca"], lw=1.05, rad=0.5, z=3)
    ax.text(78.5, 27.6, "Head A: Quotient-ZCA (11.7k)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(78.5, 24.5, r"Closed-form $\Omega^{1/2}$ on frozen $\mathcal{Z}_{\mathrm{tr}}$", ha="center", va="center", fontsize=6.9, color="#444444", zorder=4)
    ax.text(78.5, 21.4, r"$s_t^{\mathrm{ZCA}} = \|\Omega^{1/2}(z_t - \bar{z})\|_2$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["ink"], zorder=4)

    _rbox(ax, 68.3, 9.2, 20.4, 9.2, fc="white", ec=PAL["dsm"], lw=1.05, rad=0.5, z=3)
    ax.text(78.5, 16.6, "Head B: Quotient-DSM (20.1k)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["dsm"], zorder=4)
    ax.text(78.5, 13.7, r"2-Layer SiLU MLP $s_\phi$ (8.4k)", ha="center", va="center", fontsize=7.3, color="#444444", zorder=4)
    ax.text(78.5, 10.9, r"$s_t^{\mathrm{DSM}} = \|s_\phi(z_t, \sigma_{\min})\|_2$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["ink"], zorder=4)

    _card(ax, 68.3, 1.5, 20.4, 5.4, "Offline Multi-Scale DSM", r"$\mathcal{L}_{\mathrm{DSM}}$ on frozen $\mathcal{Z}_{\mathrm{tr}}$",
          PAL["multilag"], fc=PAL["amber_tint"], ls="--", ts=7.4, ss=7.4, rad=0.4)
    _arrow(ax, (78.5, 6.9), (78.5, 9.2), PAL["multilag"], lw=1.1, ls="--", hl=3.1, hw=1.8)
    ax.text(79.3, 8.05, r"$\nabla_\phi$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=PAL["multilag"], zorder=5)

    _arrow(ax, (88.7, 24.5), (90.1, 24.5), PAL["zca"], lw=1.2, hl=3.1, hw=1.8)
    _arrow(ax, (88.7, 13.8), (90.1, 13.8), PAL["dsm"], lw=1.2, hl=3.1, hw=1.8)
    _rbox(ax, 90.1, 10.4, 8.9, 17.8, fc="#ebe0f7", ec=PAL["zca"], lw=1.25, rad=0.55, z=3)
    ax.text(94.55, 25.4, "Frozen", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(94.55, 23.0, "Cutoff", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(94.55, 19.0, r"$s_t > \tau_{\mathrm{cal}}$", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PAL["ink"], zorder=4)
    ax.text(94.55, 15.2, "cal0.005 /", ha="center", va="center", fontsize=7.3, color="#444444", zorder=4)
    ax.text(94.55, 12.9, "static SPOT", ha="center", va="center", fontsize=7.3, color="#444444", zorder=4)
    _rbox(ax, 90.3, 2.4, 8.5, 5.0, fc="white", ec="#666666", lw=0.7, rad=0.35, z=3)
    ax.text(94.55, 4.9, "0 post-hoc\ntransforms", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#444444", zorder=4)
    return save_vector_pair(fig, "fig1_quotient_memory_arch")


# ============================================================================
# FIGURE 2: Archive-118 & Holdout-131 Regime Pareto Frontier
# ============================================================================
def build_fig2_regime_pareto(gt: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 3.04))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.148, top=0.795, wspace=0.23)

    arch = _by_model(gt["archive118"]["rules"]["cal0.005"]["overall"])
    hold = _by_model(gt["holdout131"]["rules"]["cal0.005"]["overall"])
    meta_map = {
        "Control_QuotientGaussian": ("Quotient-ZCA", "zca", "*", 145, PAL["zca_fill"], PAL["zca"]),
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM", "dsm", "D", 66, PAL["dsm_fill"], PAL["dsm"]),
        "Control_QuotientGaussian_FrozenEnc": ("Quotient-ZCA-Rand", "zcarand", "o", 58, PAL["zcarand_fill"], PAL["zcarand"]),
        "Gem1_FrozenEnc": ("Quotient-FrozenDSM", "fdsm", "v", 58, PAL["fdsm_fill"], PAL["fdsm"]),
        "Gem1_Untrained_DSM": ("DSM-Rand", "centered", "d", 42, "#dcdcdc", "#555555"),
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", "multilag", "^", 60, PAL["multilag_fill"], PAL["multilag_dark"]),
        "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhit.-MultiLag", "multilag", "P", 44, PAL["multilag_fill"], PAL["multilag"]),
        "Centered_AE": ("Centered-AE", "centered", "h", 44, "#bdbdbd", "#555555"),
        "Centered_BrenierFlow": ("Cent.-Brenier", "centered", "H", 42, "#cfcfcf", "#555555"),
        "Centered_HelmholtzFluid": ("Cent.-Helmholtz", "centered", "8", 38, "#dadada", "#666666"),
        "NCAD": ("NCAD", "sota", "X", 48, PAL["sota_fill"], PAL["sota"]),
        "DCdetector": ("DCdetector", "sota", "d", 42, "#d89aa7", PAL["sota"]),
        "PCA-LinPred-LN": ("PCA-LinPred", "sota", "o", 38, "#cccccc", "#666666"),
        "AnomalyTransformer": ("AT", "sota", "s", 42, PAL["sota_fill"], PAL["sota"]),
        "TimesNet": ("TimesNet", "sota", "s", 48, PAL["sota_fill"], PAL["sota"]),
        "CATCH": ("CATCH", "sota", "X", 48, PAL["sota_fill"], PAL["sota"]),
        "TranAD": ("TranAD", "sota", "d", 42, PAL["sota_fill"], PAL["sota"]),
        "Centered_TimesNet": ("Centered-TimesNet", "csota", "s", 50, "white", PAL["sota"]),
        "Centered_CATCH": ("Centered-CATCH", "csota", "X", 50, "white", PAL["sota"]),
    }
    assert sum(1 for k in meta_map if k in arch) == 19
    assert sum(1 for k in meta_map if k in hold) == 14

    style_axes(ax1, grid_axis="both", minor=False)
    ax1.set_xscale("log")
    ax1.axvspan(15.0, 56.0, color=PAL["sota_tint"], alpha=0.65, zorder=0)
    ax1.axvline(15.0, color=PAL["sota"], lw=0.75, ls=":", alpha=0.75, zorder=1)
    ax1.text(32.0, 0.655, "Drift collapse\n(>15% tFPR)", ha="center", va="top", fontsize=7.6, color=PAL["sota"], fontweight="bold")

    pareto_a, best_y = [], -1.0
    for x, y in sorted((100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"]) for k in meta_map if k in arch):
        if y > best_y:
            pareto_a.append((x, y)); best_y = y
    ax1.plot([p[0] for p in pareto_a], [p[1] for p in pareto_a], color="#555555", lw=1.0, ls="--", zorder=2)

    for k, (_, fam, mk, sz, fc, ec) in meta_map.items():
        if k in arch:
            ax1.scatter(100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"], s=sz, marker=mk, facecolor=fc,
                        edgecolor=ec, lw=1.3 if fam == "csota" else 1.0, zorder=6 if fam in ("zca", "dsm", "zcarand") else 4)
    _arrow(ax1, (100.0 * arch["TimesNet"]["test_fpr"], arch["TimesNet"]["pauc_er_05"]),
           (100.0 * arch["Centered_TimesNet"]["test_fpr"], arch["Centered_TimesNet"]["pauc_er_05"]),
           PAL["sota"], lw=0.85, ls=":", rad=0.18, z=3, hl=3.0, hw=1.8)

    labels_a = {
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM (#1, 0.821)", (20, 10), "left"),
        "Control_QuotientGaussian": ("Quotient-ZCA (#2, 0.809)", (-18, 16), "center"),
        "Control_QuotientGaussian_FrozenEnc": ("ZCA-Rand (0.804)", (-12, -2), "right"),
        "Gem1_FrozenEnc": ("FrozenDSM", (7, 2), "left"),
        "Centered_MultiLagDiff_ZeroPred": ("Cent.-MultiLag (0.750)", (9, 3), "left"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (-9, 2), "right"),
        "Centered_AE": ("Cent.-AE", (7, -2), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (-8, 8), "right"),
        "NCAD": ("NCAD", (-2, -13), "center"),
        "DCdetector": ("DCdetector", (6, 4), "left"),
        "PCA-LinPred-LN": ("PCA-LinPred", (-6, -12), "right"),
        "Centered_TimesNet": ("Cent.-TimesNet", (7, 23), "left"),
        "AnomalyTransformer": ("AT", (-13, -12), "right"),
        "Centered_CATCH": ("Cent.-CATCH", (-1, -17), "center"),
        "CATCH": ("CATCH", (-1, 19), "center"),
        "TranAD": ("TranAD", (9, -14), "left"),
        "TimesNet": ("TimesNet", (7, 13), "left"),
    }
    bold_a = {"Gem1_QuotientScoreAttractor", "Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc"}
    halo_a = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88)
    for k, (txt, (dx, dy), ha) in labels_a.items():
        x, y = 100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"]
        fw = "bold" if k in bold_a else "normal"
        use_halo = k in ("Centered_MultiLagDiff_ZeroPred", "Gem1_FrozenEnc", "Centered_BrenierFlow")
        ax1.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                     fontweight=fw, color=meta_map[k][5] if fw == "bold" else "#2a2a2a", ha=ha, va="center", zorder=7,
                     bbox=halo_a if use_halo else None,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3) if (abs(dy) > 8 or abs(dx) > 10) else None)

    ax1.set_xlim(1.48, 55.0); ax1.set_ylim(0.215, 0.912)
    ax1.set_xticks([2, 3, 5, 10, 20, 40]); ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel("Mean Test FPR, tFPR (%, log scale; lower better)")
    ax1.set_ylabel("Archive-118 pA@5 (higher better)")
    ax1.set_title("(a) Archive-118 (n = 118, 19 models): pA@5 vs. tFPR", pad=6)

    style_axes(ax2, grid_axis="both", minor=True)
    pareto_b, best_y = [], -1.0
    for x, y in sorted(((hold[k]["pr_auc"], hold[k]["pauc_er_05"]) for k in meta_map if k in hold), reverse=True):
        if y > best_y:
            pareto_b.append((x, y)); best_y = y
    pareto_b.reverse()
    ax2.plot([p[0] for p in pareto_b], [p[1] for p in pareto_b], color=PAL["zca"], lw=1.0, ls="--", zorder=2)

    for k, (_, fam, mk, sz, fc, ec) in meta_map.items():
        if k in hold:
            ax2.scatter(hold[k]["pr_auc"], hold[k]["pauc_er_05"], s=sz, marker=mk, facecolor=fc,
                        edgecolor=ec, lw=1.3 if fam == "csota" else 1.0, zorder=6 if fam in ("zca", "dsm", "zcarand", "fdsm") else 4)

    labels_b = {
        "Control_QuotientGaussian": ("Quotient-ZCA\n(#1 pA@5 0.846)", (-12, 18), "right"),
        "Control_QuotientGaussian_FrozenEnc": ("Quotient-ZCA-Rand\n(#1 PR-AUC 0.303)", (6, 20), "right"),
        "Gem1_FrozenEnc": ("FrozenDSM\n(0.821 / 0.303)", (6, -34), "right"),
        "Centered_AE": ("Cent.-AE", (-15, 9), "right"),
        "Gem1_QuotientScoreAttractor": ("Quotient-DSM", (-2, -23), "center"),
        "Centered_HelmholtzFluid": ("Cent.-Helmholtz", (-10, 10), "center"),
        "Centered_BrenierFlow": ("Cent.-Brenier", (10, -16), "left"),
        "Centered_MultiLagDiff_ZeroPred": ("Cent.-MultiLag", (-10, 32), "left"),
        "Gem1_Untrained_DSM": ("DSM-Rand", (8, -2), "left"),
        "NCAD": ("NCAD", (8, -3), "left"),
        "PCA-LinPred-LN": ("PCA-LinPred", (8, 2), "left"),
        "Centered_CATCH": ("Cent.-CATCH (10.6% FPR)", (-10, 14), "right"),
        "CATCH": ("CATCH (10.7% FPR)", (-10, -11), "right"),
    }
    bold_b = {"Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc", "Gem1_FrozenEnc", "Gem1_QuotientScoreAttractor"}
    for k, (txt, (dx, dy), ha) in labels_b.items():
        x, y = hold[k]["pr_auc"], hold[k]["pauc_er_05"]
        fw = "bold" if k in bold_b else "normal"
        ax2.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                     fontweight=fw, color=meta_map[k][5] if fw == "bold" else "#2a2a2a", ha=ha, va="center", zorder=7,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3) if (abs(dy) > 8 or abs(dx) > 9) else None)

    ax2.set_xlim(0.150, 0.326); ax2.set_ylim(0.485, 0.945)
    ax2.set_xlabel("Holdout-131 PR-AUC (higher better)")
    ax2.set_ylabel("Holdout-131 pA@5 (higher better)")
    ax2.set_title("(b) Holdout-131 (n = 131, 14 models): pA@5 vs. PR-AUC", pad=6)

    fam_handles = [
        Line2D([0], [0], marker="*", color="w", mfc=PAL["zca_fill"], mec=PAL["zca"], ms=10, label="Quotient-ZCA"),
        Line2D([0], [0], marker="D", color="w", mfc=PAL["dsm_fill"], mec=PAL["dsm"], ms=6.0, label="Quotient-DSM"),
        Line2D([0], [0], marker="o", color="w", mfc=PAL["zcarand_fill"], mec=PAL["zcarand"], ms=6.0, label="Quotient-ZCA-Rand"),
        Line2D([0], [0], marker="v", color="w", mfc=PAL["fdsm_fill"], mec=PAL["fdsm"], ms=6.0, label="Quotient-FrozenDSM"),
        Line2D([0], [0], marker="^", color="w", mfc=PAL["multilag_fill"], mec=PAL["multilag_dark"], ms=6.0, label="MultiLag (0-param)"),
        Line2D([0], [0], marker="h", color="w", mfc="#bdbdbd", mec="#555555", ms=6.0, label="Centered 64-step / Rand"),
        Line2D([0], [0], marker="s", color="w", mfc=PAL["sota_fill"], mec=PAL["sota"], ms=5.8, label="SOTA (hollow=Centered)"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", label="Pareto frontier"),
    ]
    fig.legend(handles=fam_handles, loc="upper center", bbox_to_anchor=(0.50, 0.996),
               ncol=4, frameon=False, fontsize=7.6, columnspacing=0.9, handletextpad=0.32)
    return save_vector_pair(fig, "fig2_regime_pareto")


# ============================================================================
# FIGURE 3: 249-Stream Component Attribution + Dev-19 Ablations
# ============================================================================
def build_fig3_ablation_attribution(gt: Dict[str, Any], cc: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 3.06), gridspec_kw={"width_ratios": [1.08, 1.02]})
    fig.subplots_adjust(left=0.150, right=0.988, bottom=0.145, top=0.785, wspace=0.52)

    style_axes(ax1, grid_axis="x", minor=False)
    ax1.axvspan(0.0, 41.0, color=PAL["zca_tint"], alpha=0.45, zorder=0)
    ax1.axvline(0.0, color="#333333", lw=0.9, ls="--", zorder=2)

    def _get_c(suite: str, focal: str, comp: str, metric: str) -> Dict[str, Any]:
        for c in cc[suite]["rules"]["cal0.005"]["contrasts"]:
            if c["focal"] == focal and c["comparator"] == comp and c["metric"] == metric:
                return c
        raise KeyError(f"Missing clean contrast: {suite} {focal} vs {comp} [{metric}]")

    rows_a = [
        ("Quotient-ZCA\n− NCAD", "Control_QuotientGaussian", "NCAD"),
        ("DSM Training\n(DSM − Rand)", "Gem1_QuotientScoreAttractor", "Gem1_Untrained_DSM"),
        ("Quotient-ZCA\n− Cent.-MultiLag", "Control_QuotientGaussian", "Centered_MultiLagDiff_ZeroPred"),
        ("VICReg\n(ZCA − Rand)", "Control_QuotientGaussian", "Control_QuotientGaussian_FrozenEnc"),
        ("Head Choice\n(DSM − ZCA)", "Gem1_QuotientScoreAttractor", "Control_QuotientGaussian"),
    ]
    series_a = [
        ("archive118", "pauc_er_05", "Arch-118 ΔpA@5", +0.27, "s", PAL["zca_fill"], PAL["zca"]),
        ("archive118", "pauc_er_01", "Arch-118 ΔpA@1", +0.09, "s", "white", PAL["zca"]),
        ("holdout131", "pauc_er_01", "Hold-131 ΔpA@1", -0.09, "D", "white", PAL["dsm"]),
        ("holdout131", "pauc_er_05", "Hold-131 ΔpA@5", -0.27, "D", PAL["dsm_fill"], PAL["dsm"]),
    ]
    y_base = np.arange(len(rows_a))[::-1].astype(float)
    halo = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88)
    for idx, (_, focal, comp) in enumerate(rows_a):
        for suite, m_key, s_lbl, dy, mk, fc, ec in series_a:
            c = _get_c(suite, focal, comp, m_key)
            val, lo, hi = 100.0 * c["diff_mean"], 100.0 * c["ci95_low"], 100.0 * c["ci95_high"]
            yv = y_base[idx] + dy
            ax1.errorbar(val, yv, xerr=[[val - lo], [hi - val]], fmt=mk, color=ec, mfc=fc, mec=ec,
                         mew=1.15, ms=4.3, elinewidth=1.15, capsize=1.9, capthick=0.95, zorder=4,
                         label=s_lbl if idx == 0 else "_nolegend_")
            if m_key == "pauc_er_05":
                p = c["p_wilcoxon"]
                stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else ""))
                v_disp = math.copysign(math.floor(abs(val) * 10.0 + 0.500001) / 10.0, val)
                x_txt = hi + 0.8 if val >= 0 else lo - 0.8
                ax1.text(x_txt, yv, f"{v_disp:+.1f}pp{stars}",
                         ha="left" if val >= 0 else "right", va="center", fontsize=7.5, color=ec, fontweight="bold", bbox=halo, zorder=6)

    ax1.set_yticks(y_base); ax1.set_yticklabels([r[0] for r in rows_a], fontsize=7.5, fontweight="bold")
    ax1.set_xlim(-19.5, 40.5); ax1.set_ylim(-0.58, 4.62); ax1.set_xticks([-10, 0, 10, 20, 30, 40])
    ax1.set_xlabel("Paired Metric Difference (pp, 95% CI)")
    ax1.set_title("(a) 249-Stream Component Attribution", pad=6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.46, 1.10), ncol=2, frameon=False, fontsize=7.5, handletextpad=0.25, columnspacing=0.8)

    style_axes(ax2, grid_axis="x", minor=False)
    dev3 = _by_model(gt["dev19"]["rules"]["cal0.005"]["overall"])
    dev42 = _by_model(gt["dev19"]["gem23_ablation_seed42"]["rules"]["cal0.005"])
    dev_rows = [
        ("Gem 2 GaugeSubspace†", dev42["Gem2_GaugeSubspaceLevel"]["pauc_er_05"], 100.0 * dev42["Gem2_GaugeSubspaceLevel"]["test_fpr"], PAL["sota_fill"], PAL["sota"], True),
        ("Gem 3 Fusion†", dev42["Gem3_Fusion_G1_G2_RMS"]["pauc_er_05"], 100.0 * dev42["Gem3_Fusion_G1_G2_RMS"]["test_fpr"], PAL["sota_fill"], PAL["sota"], True),
        ("Centered-MultiLag", dev3["Centered_MultiLagDiff_ZeroPred"]["pauc_er_05"], 100.0 * dev3["Centered_MultiLagDiff_ZeroPred"]["test_fpr"], PAL["multilag_fill"], PAL["multilag_dark"], False),
        ("Quotient-DSM-Rand", dev3["Gem1_Untrained_DSM"]["pauc_er_05"], 100.0 * dev3["Gem1_Untrained_DSM"]["test_fpr"], PAL["muted_light"], "#666666", False),
        ("Quotient-ZCA-Rand", dev3["Control_QuotientGaussian_FrozenEnc"]["pauc_er_05"], 100.0 * dev3["Control_QuotientGaussian_FrozenEnc"]["test_fpr"], PAL["zcarand_fill"], PAL["zcarand"], False),
        ("Quotient-FrozenDSM", dev3["Gem1_FrozenEnc"]["pauc_er_05"], 100.0 * dev3["Gem1_FrozenEnc"]["test_fpr"], PAL["fdsm_fill"], PAL["fdsm"], False),
        ("Quotient-ZCA", dev3["Control_QuotientGaussian"]["pauc_er_05"], 100.0 * dev3["Control_QuotientGaussian"]["test_fpr"], PAL["zca_fill"], PAL["zca"], False),
        ("Quotient-DSM", dev3["Gem1_QuotientScoreAttractor"]["pauc_er_05"], 100.0 * dev3["Gem1_QuotientScoreAttractor"]["test_fpr"], PAL["dsm_fill"], PAL["dsm"], False),
    ]
    ax2.axvline(dev3["Centered_MultiLagDiff_ZeroPred"]["pauc_er_05"], color=PAL["multilag_dark"], lw=0.85, ls=":", zorder=2)
    for i, (name, pa5, fpr, fc, ec, is_neg) in enumerate(dev_rows):
        ax2.barh(i, pa5, height=0.66, color=fc, edgecolor=ec, lw=0.85, hatch="///" if is_neg else None, zorder=3)
        fw = "bold" if (name in ("Quotient-ZCA", "Quotient-DSM") or is_neg) else "normal"
        ax2.text(pa5 + 0.014, i, f"{pa5:.3f} ({fpr:.1f}%)", ha="left", va="center",
                 fontsize=7.5, fontweight=fw, color=ec if fw == "bold" else "#2a2a2a", bbox=halo, zorder=5)

    ax2.set_yticks(np.arange(len(dev_rows))); ax2.set_yticklabels([r[0] for r in dev_rows], fontsize=7.6)
    ax2.set_xlim(0.0, 1.09); ax2.set_ylim(-0.6, len(dev_rows) - 0.35)
    ax2.set_xlabel("Dev-19 pA@5 (tFPR% in parens; †=seed-42)")
    ax2.set_title("(b) Dev-19 Ablations & Honest Negatives", pad=6)
    ax2.legend(handles=[
        mpatches.Patch(fc=PAL["zca_fill"], ec=PAL["zca"], lw=0.8, label="Quotient-ZCA"),
        mpatches.Patch(fc=PAL["dsm_fill"], ec=PAL["dsm"], lw=0.8, label="Quotient-DSM"),
        mpatches.Patch(fc=PAL["multilag_fill"], ec=PAL["multilag_dark"], lw=0.8, label="Centered-MultiLag"),
        mpatches.Patch(fc=PAL["sota_fill"], ec=PAL["sota"], lw=0.8, hatch="///", label="Pruned Gems 2–3"),
    ], loc="lower center", bbox_to_anchor=(0.45, 1.10), ncol=2, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=0.7)
    return save_vector_pair(fig, "fig3_ablation_attribution")


# ============================================================================
# FIGURE 4: Long-Horizon Synthetic Stress Envelope + Streaming Efficiency Pareto
# ============================================================================
def build_fig4_probes_latency(gt: Dict[str, Any], pl: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 2.98), gridspec_kw={"width_ratios": [1.18, 0.92]})
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.165, top=0.785, wspace=0.33)

    style_axes(ax1, grid_axis="y", minor=False)
    pa = {(r["scenario"], r["model"]): r for r in pl["synthetic_probes"]["probe_a"]["cal0.005"]}
    pa_cpu = {(r["scenario"], r["model"]): r for r in gt["dev19"]["synthetic_part_a_cpu_ref"]["probe_a"]["cal0.005"]}
    pb2 = {(r["model"], float(r["step_sigma"])): r for r in pl["synthetic_probes"]["probe_b2_step"]["agg_mean"]}
    arms_a = [
        ("Control_QuotientGaussian", "Quotient-ZCA", PAL["zca_fill"], PAL["zca"], None),
        ("Control_QuotientGaussian_FrozenEnc", "Quotient-ZCA-Rand", PAL["zcarand_fill"], PAL["zcarand"], None),
        ("Gem1_QuotientScoreAttractor", "Quotient-DSM", PAL["dsm_fill"], PAL["dsm"], None),
        ("Gem1_FrozenEnc", "Quotient-FrozenDSM", PAL["fdsm_fill"], PAL["fdsm"], None),
        ("Gem2_GaugeSubspaceLevel", "GaugeSubspaceLevel", PAL["sota_fill"], PAL["sota"], "///"),
    ]
    def _pa_val(scen: str, m: str, field: str) -> float:
        return float((pa_cpu if m == "Gem2_GaugeSubspaceLevel" else pa)[(scen, m)][field])

    left_groups = [
        ("A1 Impulse\nPR-AUC", lambda m: _pa_val("A1_impulse_12", m, "pr_auc")),
        ("A2 DC Onset\nER (0–64)", lambda m: _pa_val("A2_single_ch_dc_800", m, "onset_er_cal005")),
        ("A3 2× Freq\nPost-320", lambda m: _pa_val("A3_freq_shift_800", m, "plateau_recall_320_800_cal005")),
    ]

    x_left, x_right, bw = np.array([0.0, 1.14, 2.28]), 3.50, 0.165
    halo = dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.86)
    for m_i, (m_key, m_lbl, fc, ec, h_pat) in enumerate(arms_a):
        off = (m_i - 2) * bw
        ys = [fn(m_key) for _, fn in left_groups]
        ax1.bar(x_left + off, ys, width=bw * 0.90, color=fc, edgecolor=ec, lw=0.75, hatch=h_pat, zorder=3, label=m_lbl)
        for g_i, (xv, yv) in enumerate(zip(x_left + off, ys)):
            if g_i == 0 and m_i in (0, 1, 4):
                ax1.text(xv + (0.04 if m_i == 1 else 0.0), yv + 0.028, f"{yv:.2f}", ha="center", va="bottom",
                         fontsize=7.5, color=ec, fontweight="bold" if m_i in (0, 4) else "normal", bbox=halo, zorder=5)
            elif g_i == 2 and m_i in (1, 3, 4):
                dx_n = -0.14 if m_i == 1 else (0.00 if m_i == 3 else 0.12)
                dy_n = 0.032 if m_i != 3 else 0.125
                ax1.text(xv + dx_n, yv + dy_n, f"{100*yv:.1f}%", ha="center", va="bottom",
                         fontsize=7.5, color=ec, fontweight="bold", bbox=halo, zorder=5)

    ax1.text(x_left[1], 1.035, "All 5 = 1.00", ha="center", va="bottom", fontsize=7.5, color=PAL["zca"], fontweight="bold")
    ax1.text(x_left[1], 0.055, "Post-320 DC:\nQuot. ≤0.7%\nGem 2: 100%", ha="center", va="bottom", fontsize=7.5, color="#333333",
             style="italic", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#bbbbbb", lw=0.6, alpha=0.94), zorder=6)

    ax1.axvspan(2.86, 4.16, color=PAL["neutral_tint"], alpha=0.60, zorder=0)
    ax1.axvline(2.86, color="#777777", lw=0.85, ls=":", zorder=2)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False); ax1_r.spines["right"].set_color("#555555"); ax1_r.spines["right"].set_linewidth(0.75)
    ax1_r.plot([2.86, 4.16], [64.0, 64.0], color=PAL["zca"], lw=0.8, ls="--", alpha=0.65, zorder=2)
    for m_i, (m_key, _, fc, ec, _) in enumerate(arms_a[:4]):
        xv = x_right + (m_i - 1.5) * bw
        rec = pb2[(m_key, 10.0)]["recovery_steps"]
        ax1_r.bar([xv], [rec], width=bw * 0.90, color=fc, edgecolor=ec, lw=0.75, hatch="//", zorder=3)
    ax1_r.text(x_right, 74.0, "65–68 st\n(≈ W = 64)", ha="center", va="bottom", fontsize=7.5, color=PAL["zca"], fontweight="bold", zorder=6)
    ax1_r.text(x_right, 8.0, "Gem 2: N/A\n(DC level)", ha="center", va="bottom", fontsize=7.5, color=PAL["sota"],
               style="italic", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["sota"], lw=0.55, alpha=0.92), zorder=6)

    ax1.set_xticks(list(x_left) + [x_right])
    ax1.set_xticklabels([g[0] for g in left_groups] + ["B2 +10σ\nSettle (st↓)"], fontsize=7.6)
    ax1.set_xlim(-0.56, 4.12); ax1.set_ylim(0.0, 1.18)
    ax1_r.set_ylim(0.0, 104.0); ax1_r.set_yticks([0, 32, 64, 96]); ax1_r.tick_params(axis="y", labelsize=7.5, colors="#444444")
    ax1.set_ylabel("Probe Score / Recall (0–1, ↑)")
    ax1_r.set_ylabel("Settle Steps (↓)", fontsize=7.7, color="#444444", labelpad=3)
    ax1.set_title("(a) Synthetic Stress Envelope (K=9, 3 seeds)", pad=6)

    style_axes(ax2, grid_axis="both", minor=False)
    ax2.set_xscale("log")
    arch = _by_model(gt["archive118"]["rules"]["cal0.005"]["overall"])
    lat = _by_model(pl["latency_memory_k9"]["models"])
    lat_map = [
        ("Centered-MultiLag", "Centered_MultiLagDiff_ZeroPred", "Cent.-MultiLag (0P)", "^", PAL["multilag_fill"], PAL["multilag_dark"], (8, -11), "left"),
        ("Centered-AE", "Centered_AE", "Cent.-AE (12.6k)", "h", "#bdbdbd", "#555555", (8, -4), "left"),
        ("Control_QuotientGaussian_FrozenEnc", "Control_QuotientGaussian_FrozenEnc", "ZCA-Rand", "o", PAL["zcarand_fill"], PAL["zcarand"], (-10, 6), "right"),
        ("Control_QuotientGaussian", "Control_QuotientGaussian", "Quotient-ZCA\n(0.61ms, 11.0k)", "*", PAL["zca_fill"], PAL["zca"], (-14, 22), "center"),
        ("Gem1_QuotientScoreAttractor", "Gem1_QuotientScoreAttractor", "Quotient-DSM\n(0.76ms, 19.5k)", "D", PAL["dsm_fill"], PAL["dsm"], (15, 11), "left"),
        ("Centered-CATCH", "Centered_CATCH", "Cent.-CATCH\n(48.1k)", "X", "white", PAL["sota"], (-9, 0), "right"),
        ("Centered-TimesNet", "Centered_TimesNet", "Cent.-TimesNet\n(19.0ms, 647k)", "s", "white", PAL["sota"], (-12, 2), "right"),
    ]
    pts_b = []
    for l_key, a_key, lbl, mk, fc, ec, (dx, dy), ha in lat_map:
        x, y = lat[l_key]["cpu_1t_mean_ms"], arch[a_key]["pauc_er_05"]
        n_p = lat[l_key]["n_params"] or 0.0
        sz = 150 if mk == "*" else (45 + 14.0 * math.log10(1.0 + n_p / 1000.0))
        pts_b.append((x, y))
        ax2.scatter(x, y, s=sz, marker=mk, fc=fc, ec=ec, lw=1.3 if fc == "white" else 1.0,
                    zorder=6 if l_key.startswith(("Control_", "Gem1_")) else 4)
        fw = "bold" if l_key in ("Control_QuotientGaussian", "Gem1_QuotientScoreAttractor") else "normal"
        ax2.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                     fontweight=fw, color=ec if fw == "bold" else "#2a2a2a", ha=ha, va="center", zorder=7,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3) if (abs(dy) > 9 or abs(dx) > 8) else None)

    pareto_lat, best_y = [], -1.0
    for x, y in sorted(pts_b):
        if y > best_y:
            pareto_lat.append((x, y)); best_y = y
    ax2.plot([p[0] for p in pareto_lat], [p[1] for p in pareto_lat], color=PAL["zca"], lw=1.0, ls="--", zorder=2)
    _arrow(ax2, (lat["Centered-TimesNet"]["cpu_1t_mean_ms"] * 0.88, arch["Centered_TimesNet"]["pauc_er_05"] + 0.045),
           (lat["Control_QuotientGaussian"]["cpu_1t_mean_ms"] * 1.48, arch["Control_QuotientGaussian"]["pauc_er_05"] - 0.032),
           PAL["zca"], lw=1.0, ls=":", rad=0.14, z=3, hl=3.4, hw=2.0)
    ax2.text(9.8, 0.70, "31× faster CPU\n59× smaller", ha="center", va="center", fontsize=7.5, color=PAL["zca"], fontweight="bold", zorder=6)

    ax2.set_xlim(0.115, 36.0); ax2.set_ylim(0.24, 0.955)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20]); ax2.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax2.set_xlabel("Batch-1 CPU-1t Latency (ms/step, log)")
    ax2.set_ylabel("Archive-118 pA@5 (↑)")
    ax2.set_title("(b) Streaming Efficiency Pareto (GECCO K=9)", pad=6)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.50, 0.996), ncol=5, frameon=False, fontsize=7.5, columnspacing=0.75, handletextpad=0.28)
    return save_vector_pair(fig, "fig4_probes_latency")


# ============================================================================
# FIGURE 5: Per-Dataset pA@5 (12 Unseen) + Per-Stream tFPR Quantiles
# ============================================================================
def build_fig5_datasets_calibration(gt: Dict[str, Any], cc: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 3.30), gridspec_kw={"width_ratios": [1.04, 1.06]})
    fig.subplots_adjust(left=0.12, right=0.988, bottom=0.132, top=0.795, wspace=0.41)

    style_axes(ax1, grid_axis="x", minor=False)
    ds_lookup = {(r["dataset"], r["model"]): float(r["pauc_er_05"])
                 for suite in ("archive118", "holdout131") for r in gt[suite]["rules"]["cal0.005"]["per_dataset"]}
    ds_order = [
        ("SMD", "SMD"), ("MSL", "MSL"), ("GECCO", "GECCO"), ("SMAP", "SMAP"),
        ("Daphnet", "Daphnet"), ("Exathlon", "Exathlon"), ("OPPORTUNITY", "OPPORTUNITY"),
        ("PSM", "PSM"), ("creditcard", "CreditCard"),
        ("MITDB", "MITDB (ECG)"), ("SVDB", "SVDB (ECG)"), ("cicids", "CICIDS"),
    ]
    y_coords = np.array([13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 2.7, 1.7, 0.7])
    comp_models = [
        ("Control_QuotientGaussian", "Quotient-ZCA", "*", 102, PAL["zca_fill"], PAL["zca"], 6),
        ("Gem1_QuotientScoreAttractor", "Quotient-DSM", "D", 44, PAL["dsm_fill"], PAL["dsm"], 5),
        ("Control_QuotientGaussian_FrozenEnc", "Quotient-ZCA-Rand", "o", 38, PAL["zcarand_fill"], PAL["zcarand"], 5),
        ("Centered_MultiLagDiff_ZeroPred", "Centered-MultiLag", "^", 44, PAL["multilag_fill"], PAL["multilag_dark"], 4),
        ("NCAD", "NCAD", "X", 40, PAL["sota_fill"], PAL["sota"], 3),
    ]
    for (ds_key, _), yc in zip(ds_order, y_coords):
        vals = [ds_lookup[(ds_key, m[0])] for m in comp_models]
        ax1.plot([min(vals), max(vals)], [yc, yc], color="#c8c8c8", lw=1.2, zorder=2)
    for m_key, m_lbl, mk, sz, fc, ec, z in comp_models:
        ax1.scatter([ds_lookup[(d, m_key)] for d, _ in ds_order], y_coords, s=sz, marker=mk, fc=fc, ec=ec, lw=0.85, zorder=z, label=m_lbl)

    ax1.axhline(3.75, color="#555555", lw=0.85, ls="--", zorder=2)
    ax1.text(0.99, 3.88, "Archive-118 (9 datasets)", ha="right", va="bottom", fontsize=7.5, color="#444444", fontweight="bold")
    ax1.text(0.02, 3.58, "Holdout-131 (3 datasets)", ha="left", va="top", fontsize=7.5, color=PAL["zca"], fontweight="bold")
    ax1.set_yticks(y_coords); ax1.set_yticklabels([lbl for _, lbl in ds_order], fontsize=7.7)
    ax1.set_xlim(-0.02, 1.03); ax1.set_ylim(0.1, 13.6)
    ax1.set_xlabel("Dataset Mean pA@5 (cal0.005, 3 seeds)")
    ax1.set_title("(a) Per-Dataset pA@5 (12 Unseen Benchmarks)", pad=6)

    style_axes(ax2, grid_axis="x", minor=False)
    ax2.set_xscale("log")
    ops_arch = _by_model(cc["ops_fpr_quantiles"]["cal0.005"]["archive118"])
    ops_hold = _by_model(cc["ops_fpr_quantiles"]["cal0.005"]["holdout131"])
    q_specs = [
        ("Quotient-ZCA", ops_arch, "Control_QuotientGaussian", PAL["zca"], PAL["zca_fill"]),
        ("Quotient-DSM", ops_arch, "Gem1_QuotientScoreAttractor", PAL["dsm"], PAL["dsm_fill"]),
        ("Quotient-ZCA-Rand", ops_arch, "Control_QuotientGaussian_FrozenEnc", PAL["zcarand"], PAL["zcarand_fill"]),
        ("Centered-MultiLag", ops_arch, "Centered_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("Centered-AE", ops_arch, "Centered_AE", "#555555", "#bdbdbd"),
        ("NCAD", ops_arch, "NCAD", PAL["sota"], "#d89aa7"),
        ("Centered-TimesNet", ops_arch, "Centered_TimesNet", PAL["sota"], PAL["sota_fill"]),
        ("Centered-CATCH", ops_arch, "Centered_CATCH", PAL["sota"], PAL["sota_fill"]),
        ("Quotient-ZCA ", ops_hold, "Control_QuotientGaussian", PAL["zca"], PAL["zca_fill"]),
        ("Quotient-DSM ", ops_hold, "Gem1_QuotientScoreAttractor", PAL["dsm"], PAL["dsm_fill"]),
        ("Quotient-ZCA-Rand ", ops_hold, "Control_QuotientGaussian_FrozenEnc", PAL["zcarand"], PAL["zcarand_fill"]),
        ("Centered-MultiLag ", ops_hold, "Centered_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("Centered-AE ", ops_hold, "Centered_AE", "#555555", "#bdbdbd"),
        ("NCAD ", ops_hold, "NCAD", PAL["sota"], "#d89aa7"),
        ("Centered-CATCH ", ops_hold, "Centered_CATCH", PAL["sota"], PAL["sota_fill"]),
    ]
    yq = np.array([16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0])

    ax2.axvline(0.5, color="#222222", lw=0.95, ls="--", zorder=2)
    ax2.axvline(5.0, color=PAL["zca"], lw=0.75, ls=":", alpha=0.75, zorder=2)
    ax2.text(0.55, 17.35, "0.5% nom.", ha="left", va="top", fontsize=7.5, color="#222222", fontweight="bold")
    ax2.text(5.5, 17.35, "5% cap", ha="left", va="top", fontsize=7.5, color=PAL["zca"], fontweight="bold")

    for (_, ops_dict, m_key, ec, fc), yv in zip(q_specs, yq):
        r = ops_dict[m_key]
        p25, p50, p75, p90, p95 = [max(float(r[k]), 0.22) for k in ("q25_fpr_pct", "median_fpr_pct", "q75_fpr_pct", "p90_fpr_pct", "p95_fpr_pct")]
        ax2.plot([p75, p95], [yv, yv], color=ec, lw=0.95, alpha=0.85, zorder=3)
        ax2.plot([p95, p95], [yv - 0.17, yv + 0.17], color=ec, lw=0.95, zorder=3)
        ax2.scatter([p90], [yv], s=18, marker="|", color=ec, lw=1.25, zorder=4)
        ax2.plot([p25, p75], [yv, yv], color=fc, lw=4.0, solid_capstyle="butt", zorder=4)
        ax2.scatter([p50], [yv], s=24, marker="o", fc="white", ec=ec, lw=1.35, zorder=5)
        if m_key == "Control_QuotientGaussian":
            ax2.text(max(p95 * 1.18, 5.8), yv, f"{r['pct_le_5p0']:.1f}% ≤5%", ha="left", va="center",
                     fontsize=7.5, fontweight="bold", color=PAL["zca"], zorder=6)

    halo_q = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90)
    ax2.axhline(7.55, color="#555555", lw=0.85, ls="--", zorder=2)
    ax2.text(0.55, 7.72, "Archive-118 (n=118)", ha="left", va="bottom", fontsize=7.5, color="#444444", fontweight="bold", bbox=halo_q, zorder=6)
    ax2.text(235.0, 7.38, "Holdout-131 (n=131)", ha="right", va="top", fontsize=7.5, color=PAL["zca"], fontweight="bold", zorder=6)
    ax2.set_yticks(yq); ax2.set_yticklabels([q[0].strip() for q in q_specs], fontsize=7.5)
    ax2.set_xlim(0.22, 245.0); ax2.set_ylim(-0.65, 17.65)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 25, 50, 100]); ax2.get_xaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax2.set_xlabel("Per-Stream Test FPR (%, log scale)")
    ax2.set_title("(b) Per-Stream tFPR Quantiles (cal0.005)", pad=6)

    h1, l1 = ax1.get_legend_handles_labels()
    extra_q = [
        Line2D([0], [0], color="#666666", lw=4.0, label="p25–p75 IQR"),
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="#333333", mew=1.2, ms=5.0, label="p50 median"),
        Line2D([0], [0], color="#444444", lw=1.0, marker="|", ms=6, label="p90 / p95 tail"),
    ]
    fig.legend(h1 + extra_q, l1 + [e.get_label() for e in extra_q], loc="upper center",
               bbox_to_anchor=(0.50, 0.998), ncol=4, frameon=False, fontsize=7.5, columnspacing=1.05, handletextpad=0.32)
    return save_vector_pair(fig, "fig5_datasets_calibration")


def clean_stale_figures() -> List[str]:
    removed: List[str] = []
    if OUT_DIR.exists():
        for p in sorted(OUT_DIR.glob("fig*_*.*")):
            if p.suffix.lower() in (".pdf", ".svg"):
                p.unlink(); removed.append(p.name)
    return removed


def main() -> int:
    setup_ieee_style()
    removed = clean_stale_figures()
    if removed:
        print(f"Removed {len(removed)} stale figure files: {removed}", file=sys.stderr)
    gt = load_json("quotient_memory_ground_truth.json")
    cc = load_json("quotient_memory_clean_contrasts.json")
    pl = load_json("quotient_memory_probes_latency.json")
    results = [
        build_fig1_architecture(), build_fig2_regime_pareto(gt),
        build_fig3_ablation_attribution(gt, cc), build_fig4_probes_latency(gt, pl),
        build_fig5_datasets_calibration(gt, cc),
    ]
    print(json.dumps(results, indent=2))
    failed = [r["stem"] for r in results if max(r["top_pct"], r["bottom_pct"], r["left_pct"], r["right_pct"]) > 1.5]
    if failed:
        print(f"ERROR: Border margin exceeded 1.5% on: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
