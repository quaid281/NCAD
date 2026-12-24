#!/usr/bin/env python3
"""Shared styling, verified-data IO, vector export, and Figure 1 architecture.

Extracted from ``scripts/generate_quotient_memory_figures.py`` to satisfy
``[INV-800LOC]`` while enforcing pure-vector IEEE TNNLS typography and tight
<= 1.5% outer PDF border margins on all 4 sides.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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
IEEE_COL_W = 3.50

PAL: Dict[str, str] = {
    "zca": "#5e3582", "zca_fill": "#9470bc", "zca_tint": "#f4effa",
    "dsm": "#1a6e75", "dsm_fill": "#5eaeb5", "dsm_tint": "#ecf6f7",
    "zcarand": "#35537a", "zcarand_fill": "#7c9cc2", "zcarand_tint": "#eef3f9",
    "fdsm": "#267c83", "fdsm_fill": "#b5dfe3",
    "multilag": "#c25910", "multilag_fill": "#e48c4c", "multilag_dark": "#8c3a06",
    "amber_tint": "#fdf5ec",
    "neutral": "#444444", "neutral_fill": "#b8b8b8", "neutral_tint": "#f3f4f5",
    "muted": "#7a7a7a", "muted_light": "#d4d4d4",
    "sota": "#a3334c", "sota_fill": "#cf6f84", "sota_tint": "#faecef",
    "ink": "#1c1c1c", "grid": "#666666",
}


def setup_ieee_style() -> None:
    """Configure editable TrueType vector fonts and clean IEEE sizing."""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.2, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "axes.labelsize": 8.1, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.8, "figure.titlesize": 8.8,
        "mathtext.fontset": "stix", "axes.linewidth": 0.75, "axes.edgecolor": "#333333",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def style_axes(
    ax: plt.Axes, grid_axis: str = "both", minor: bool = True,
    hide_top: bool = True, hide_right: bool = True,
) -> None:
    """Apply subtle dual-hierarchy gridlines strictly behind data artists."""
    if hide_top:
        ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis=grid_axis, ls="-", lw=0.6, alpha=0.24, color=PAL["grid"])
    if minor:
        ax.minorticks_on()
        ax.grid(True, which="minor", axis=grid_axis, ls="-", lw=0.3, alpha=0.12, color=PAL["grid"])


def load_json(name: str) -> Any:
    """Read a verified JSON report from ``reports/`` (read-only)."""
    with open(REPORTS / name, "r", encoding="utf-8") as f:
        return json.load(f)


def by_model(rows: Sequence[Dict[str, Any]], key: str = "model") -> Dict[str, Dict[str, Any]]:
    return {r[key]: r for r in rows}


def _find_inkscape() -> str:
    for cand in (shutil.which("inkscape"), r"C:\Program Files\Inkscape\bin\inkscape.com",
                 r"C:\Program Files\Inkscape\bin\inkscape.exe"):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("Inkscape executable not found for PDF raster border audit.")


def render_pdf_to_rgb(pdf_path: Path, dpi: int = 300) -> np.ndarray:
    """Render page 0 of a PDF to an RGB uint8 array via PyMuPDF (or Inkscape)."""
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
             f"--export-filename={png_path}"], check=True, capture_output=True, text=True,
        )
        with Image.open(png_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)


def measure_pdf_borders(pdf_path: Path, dpi: int = 300, white_thresh: int = 250) -> Dict[str, float]:
    arr = render_pdf_to_rgb(pdf_path, dpi=dpi)
    h, w, _ = arr.shape
    ys, xs = np.nonzero(np.any(arr < white_thresh, axis=2))
    if ys.size == 0:
        raise RuntimeError(f"Empty PDF ink render: {pdf_path}")
    return {
        "top_pct": round(100.0 * int(ys.min()) / h, 3),
        "bottom_pct": round(100.0 * int(h - 1 - ys.max()) / h, 3),
        "left_pct": round(100.0 * int(xs.min()) / w, 3),
        "right_pct": round(100.0 * int(w - 1 - xs.max()) / w, 3),
    }


def tight_crop_pdf(pdf_path: Path, pad_pt: float = 1.5, dpi: int = 300) -> Dict[str, float]:
    """Crop PDF page boxes tightly around ink bounds and atomically replace PDF."""
    arr = render_pdf_to_rgb(pdf_path, dpi=dpi)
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
    """Export pure-vector SVG and tight-cropped PDF pair and report border metrics."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for obj in list(getattr(ax, "collections", [])) + list(getattr(ax, "patches", [])):
            obj.set_rasterized(False)
    svg_path, pdf_path = OUT_DIR / f"{stem}.svg", OUT_DIR / f"{stem}.pdf"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    borders = tight_crop_pdf(pdf_path, pad_pt=1.5, dpi=300)
    box = PdfReader(str(pdf_path)).pages[0].cropbox
    return {
        "stem": stem,
        "w_in": round(float(box.right - box.left) / 72.0, 2),
        "h_in": round(float(box.top - box.bottom) / 72.0, 2),
        **borders,
    }


def clean_stale_figures() -> List[str]:
    removed: List[str] = []
    if OUT_DIR.exists():
        for p in sorted(OUT_DIR.glob("fig*_*.*")):
            if p.suffix.lower() in (".pdf", ".svg"):
                p.unlink()
                removed.append(p.name)
    return removed


def rbox(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str,
         lw: float = 0.9, ls: str = "-", rad: float = 0.65, z: int = 2) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    ))


def arrow(ax: plt.Axes, p0: Tuple[float, float], p1: Tuple[float, float], color: str,
          lw: float = 1.1, ls: str = "-", rad: float = 0.0, z: int = 5,
          hl: float = 3.5, hw: float = 2.0) -> None:
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, linestyle=ls, zorder=z,
    ))


def node_minus(ax: plt.Axes, x: float, y: float, ec: str) -> None:
    ax.add_patch(mpatches.Ellipse((x, y), 2.1, 2.35, fc="white", ec=ec, lw=1.1, zorder=6))
    ax.text(x, y - 0.05, "\u2212", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=ec, zorder=7)


def vec_strip(ax: plt.Axes, x: float, y: float, w: float, h: float,
              fc: str, ec: str, n: int = 5, z: int = 4) -> None:
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.85, rad=0.22, z=z)
    for k in range(1, n):
        ax.plot([x + 0.08, x + w - 0.08], [y + h * k / n] * 2,
                color=ec, lw=0.45, alpha=0.55, zorder=z + 1)


def card(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, sub: str,
         ec: str, fc: str = "white", tc: str = "", sc: str = "", lw: float = 0.95,
         ls: str = "-", ts: float = 7.6, ss: float = 7.5, rad: float = 0.45) -> None:
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, rad=rad, z=3)
    cx = x + w / 2.0
    ax.text(cx, y + h * 0.67, title, ha="center", va="center",
            fontsize=ts, fontweight="bold", color=tc or ec, zorder=4)
    ax.text(cx, y + h * 0.28, sub, ha="center", va="center",
            fontsize=ss, color=sc or PAL["ink"], zorder=4)


def draw_sphere_lift(ax: plt.Axes, cx: float, cy: float, rx: float, ry: float,
                     ec: str, fc: str) -> None:
    ax.add_patch(mpatches.Ellipse((cx, cy), 2 * rx, 2 * ry, fc=fc, ec=ec, lw=0.95, zorder=5))
    ax.add_patch(mpatches.Ellipse((cx, cy), 2 * rx, 0.62 * ry, fc="none", ec=ec,
                                  lw=0.6, ls="--", alpha=0.75, zorder=6))
    ax.add_patch(mpatches.Ellipse((cx, cy), 0.66 * rx, 2 * ry, fc="none", ec=ec,
                                  lw=0.45, ls=":", alpha=0.55, zorder=6))
    ax.scatter([cx], [cy + ry], s=14, fc="white", ec=ec, lw=0.9, zorder=7)
    zx, zy = cx + 0.56 * rx, cy + 0.42 * ry
    ax.plot([cx, zx], [cy, zy], color=PAL["zca"], lw=0.85, zorder=7)
    ax.scatter([zx], [zy], s=18, fc=PAL["zca"], ec="white", lw=0.5, zorder=8)


# ============================================================================
# FIGURE 1: Four-Stage Quotient Normal-Memory Architecture (2-Phase vs Frozen)
# ============================================================================
def build_fig1_architecture(ctrl: Dict[str, Any] | None = None) -> Dict[str, Any]:
    fig, ax = plt.subplots(figsize=(IEEE_FULL_W, 2.14))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.006, top=0.900)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 41.2)
    ax.axis("off")

    ceil_val = float(ctrl["meta"]["theoretical_ceiling_1e3"]) if ctrl else 31.622776601683796

    fig.legend(
        handles=[
            Line2D([0], [0], color=PAL["zca"], lw=1.6, ls="-",
                   label="Frozen Causal Inference (No Post-Processing)"),
            Line2D([0], [0], color=PAL["multilag"], lw=1.45, ls="--",
                   label=r"Offline Fit Only ($\mathcal{X}_{\mathrm{tr}}$, $\mathcal{X}_{\mathrm{cal}}$; Frozen at Test)"),
        ],
        loc="upper center", bbox_to_anchor=(0.50, 0.998), ncol=2,
        frameon=False, fontsize=7.9, handlelength=2.2, columnspacing=1.8,
    )

    stages = (
        (0.2, 18.6, "#fbf9fe", "#ece3f7", PAL["zca"], "Stage A: Quotient Map"),
        (20.0, 25.3, "#f5fbfb", "#ddf0f1", PAL["dsm"], "Stage B: Multiscale Causal Encoder"),
        (46.5, 18.1, "#f4f7fb", "#dfe9f5", PAL["zcarand"], "Stage C: Inv.-Gnom. Lift"),
        (66.2, 33.6, "#f8f8f9", "#e9eaec", "#4a4a4a", "Stage D: Permanent Normal Memory"),
    )
    for bx, bw, bg, hbg, ec, title in stages:
        rbox(ax, bx, 0.4, bw, 40.2, fc=bg, ec=ec, lw=0.85, rad=0.85, z=1)
        rbox(ax, bx, 37.0, bw, 3.6, fc=hbg, ec=ec, lw=0.75, rad=0.7, z=2)
        ax.text(bx + bw / 2.0, 38.8, title, ha="center", va="center",
                color=ec if ec != "#4a4a4a" else PAL["ink"], fontsize=7.5, fontweight="bold", zorder=3)

    # --- Stage A: Quotient Map ---
    ax.text(9.5, 34.2, r"Window $\mathbf{X}_t \in \mathbb{R}^{64 \times K}$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ink"], zorder=4)
    rbox(ax, 0.85, 14.5, 9.3, 10.2, fc="white", ec="#555555", lw=0.8, rad=0.35, z=3)
    ax.add_patch(mpatches.Rectangle((0.91, 14.56), 9.18, 10.08, fc="#f6f1fc", ec="none", zorder=3))
    tx = np.linspace(1.20, 9.85, 65)
    ax.plot(tx, 21.1 + 0.56 * np.sin(2.6 * tx) + 0.18 * np.cos(5.2 * tx)
            + 1.0 * np.exp(-((tx - 8.6) / 0.45) ** 2), color=PAL["zca"], lw=1.05, zorder=5)
    ax.plot(tx, 18.3 + 0.40 * np.cos(2.2 * tx + 0.6)
            - 0.70 * np.exp(-((tx - 8.6) / 0.45) ** 2), color=PAL["dsm"], lw=0.95, zorder=5)
    ax.plot([1.20, 9.85], [21.3, 21.3], color=PAL["zca"], lw=0.75, ls="--", zorder=5)
    ax.text(5.5, 15.8, r"$W=64$ causal", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["zca"], zorder=5)

    card(ax, 10.75, 15.8, 4.65, 7.2, r"$\boldsymbol{\mu}_W$", "f64", PAL["zca"], sc="#444444", ts=8.0, ss=7.4)
    node_minus(ax, 17.1, 28.6, PAL["zca"])
    ax.plot([5.5, 5.5, 15.7], [24.7, 28.6, 28.6], color=PAL["zca"], lw=1.15, zorder=4)
    arrow(ax, (15.2, 28.6), (16.05, 28.6), PAL["zca"], lw=1.15)
    ax.scatter([13.08], [28.6], s=14, color=PAL["zca"], zorder=6)
    arrow(ax, (13.08, 28.6), (13.08, 23.0), PAL["zca"], lw=1.05)
    ax.plot([15.4, 17.1], [19.4, 19.4], color=PAL["zca"], lw=1.05, zorder=4)
    arrow(ax, (17.1, 19.4), (17.1, 27.3), PAL["zca"], lw=1.05)

    rbox(ax, 0.85, 5.1, 17.3, 7.2, fc="white", ec=PAL["zca"], lw=0.8, rad=0.4, z=3)
    ax.text(9.5, 10.2, r"$\mathbf{P}_W \mathbf{X}_t = \mathbf{X}_t - \mathbf{1}_W\boldsymbol{\mu}_W^\top$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(9.5, 6.7, "Maximal additive invariant", ha="center", va="center", fontsize=7.3, color="#333333", zorder=4)
    ax.text(9.5, 2.5, r"$+15\sigma$ inv. (tol. ≤ 1.4e-6)", ha="center", va="center",
            fontsize=7.3, color=PAL["zca"], style="italic", zorder=4)

    wire_halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.92)
    arrow(ax, (18.15, 28.6), (20.6, 28.6), PAL["zca"], lw=1.2, hl=3.2, hw=1.8)
    ax.text(19.4, 31.4, r"$\tilde{\mathbf{X}}_t$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=PAL["zca"], bbox=wire_halo, zorder=7)

    # --- Stage B: Multiscale Causal Encoder ---
    card(ax, 20.6, 20.6, 4.9, 13.8, r"$1\!\times\!1$", r"$K\!\to\!32$", PAL["dsm"], ts=7.6, ss=7.4)
    arrow(ax, (25.5, 28.6), (26.25, 28.6), PAL["dsm"], lw=1.05, hl=3.0, hw=1.8)

    rbox(ax, 26.25, 20.6, 12.0, 13.8, fc="white", ec=PAL["dsm"], lw=0.95, rad=0.45, z=3)
    ax.text(32.25, 32.8, r"$3\times$ Causal Conv", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=PAL["dsm"], zorder=4)
    for k, (bw_bar, d_lbl) in enumerate(((1.8, "d=1"), (3.4, "d=4"), (5.3, "d=16"))):
        yb = 29.5 - 2.35 * k
        ax.add_patch(mpatches.Rectangle((37.45 - bw_bar, yb), bw_bar, 1.05,
                                        fc=PAL["dsm_fill"], ec=PAL["dsm"], lw=0.5, zorder=5))
        ax.text(37.00 - bw_bar, yb + 0.52, d_lbl, ha="right", va="center",
                fontsize=7.1, color=PAL["dsm"], fontweight="bold", zorder=6)
    ax.text(32.25, 22.1, r"$R = 43 \leq 64$", ha="center", va="center", fontsize=7.2, color="#444444", zorder=4)
    arrow(ax, (38.25, 28.6), (39.0, 28.6), PAL["dsm"], lw=1.05, hl=3.0, hw=1.8)

    card(ax, 39.0, 20.6, 5.6, 13.8, "7-Stat", "Pool", PAL["dsm"], ts=7.6, ss=7.4)

    card(ax, 21.0, 5.1, 23.3, 9.2, r"Offline VICReg on $\mathcal{X}_{\mathrm{tr}}$ (6 ep)",
         r"Train $\psi_\theta$ on $\mathbf{u}_t$; freeze & std. $\to \mathbf{u}_t^s$",
         PAL["multilag"], fc=PAL["amber_tint"], ls="--", ts=7.5, ss=7.3)
    ax.plot([41.8, 41.8], [20.6, 15.3], color=PAL["multilag"], lw=1.1, ls="--", zorder=4)
    arrow(ax, (41.8, 15.7), (41.8, 14.3), PAL["multilag"], lw=1.1, ls="--", hl=3.2, hw=1.9)
    ax.text(42.35, 17.5, r"$\mathbf{u}_t$", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.plot([32.25, 32.25], [14.3, 19.6], color=PAL["multilag"], lw=1.1, ls="--", zorder=4)
    arrow(ax, (32.25, 19.2), (32.25, 20.6), PAL["multilag"], lw=1.1, ls="--", hl=3.2, hw=1.9)
    ax.text(31.45, 17.5, r"$\nabla_\theta$", ha="right", va="center",
            fontsize=7.7, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.text(32.65, 2.5, "ZCA-Rand skips VICReg (0 ep)", ha="center", va="center",
            fontsize=7.3, color=PAL["dsm"], style="italic", zorder=4)

    # --- Stage C: Anchored Inverse-Gnomonic Lift ---
    arrow(ax, (44.6, 28.6), (47.05, 28.6), PAL["zcarand"], lw=1.2, hl=3.2, hw=1.8)
    ax.text(45.9, 31.4, r"$\mathbf{u}_t^s$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=PAL["zcarand"], bbox=wire_halo, zorder=7)

    rbox(ax, 47.05, 18.8, 17.0, 15.6, fc="white", ec=PAL["zcarand"], lw=1.0, rad=0.5, z=3)
    ax.text(55.55, 32.6, r"$\mathbf{u}_t^s \in \mathbb{R}^{31} \mapsto \mathbf{z}_t \in \mathbb{S}^{31}$",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["zcarand"], zorder=4)
    draw_sphere_lift(ax, 52.35, 26.0, 2.70, 3.05, PAL["zcarand"], PAL["zcarand_tint"])
    ax.text(59.55, 28.7, r"$\mathbf{e}_{32}$ pole", ha="center", va="center",
            fontsize=7.3, color=PAL["zcarand"], fontweight="bold", zorder=6)
    ax.text(59.75, 24.7, r"$\phi(\|\mathbf{u}_t^s\|_2)$", ha="center", va="center",
            fontsize=7.3, color=PAL["zca"], fontweight="bold", zorder=6)
    ax.text(55.55, 20.6, r"$[\mathbf{u}_t^s; \sqrt{31}],\ \|\mathbf{z}_t\|_2=1$", ha="center", va="center",
            fontsize=7.3, color="#444444", zorder=4)

    rbox(ax, 47.05, 5.1, 17.0, 11.4, fc=PAL["zcarand_tint"], ec=PAL["zcarand"], lw=0.8, rad=0.45, z=3)
    ax.text(55.55, 14.3, "Pre-Sphere Latent Norm", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["zcarand"], zorder=4)
    ax.text(55.55, 10.8, r"Latitude tracks $\|\mathbf{u}_t^s\|_2$", ha="center", va="center",
            fontsize=7.3, color=PAL["ink"], zorder=4)
    ax.text(55.55, 7.3, "(not raw input amp.)", ha="center", va="center",
            fontsize=7.2, color="#444444", style="italic", zorder=4)
    ax.text(55.55, 2.5, "Keeps radial surge scale", ha="center", va="center",
            fontsize=7.3, color=PAL["zcarand"], style="italic", zorder=4)

    # --- Stage D: Permanent Normal Memory ---
    arrow(ax, (64.05, 28.6), (64.88, 28.6), PAL["zca"], lw=1.1, hl=2.6, hw=1.5)
    vec_strip(ax, 64.92, 24.8, 0.98, 7.6, fc="#dfd0f3", ec=PAL["zca"], n=5)
    ax.text(65.41, 34.0, r"$\mathbf{z}_t$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=PAL["zca"], zorder=7)
    ax.plot([65.90, 66.95], [28.6, 28.6], color=PAL["zca"], lw=1.2, zorder=4)
    ax.scatter([66.95], [28.6], s=14, color=PAL["zca"], zorder=6)
    arrow(ax, (66.95, 28.6), (67.8, 28.6), PAL["zca"], lw=1.2, hl=3.0, hw=1.8)
    ax.plot([66.95, 66.95], [28.6, 16.4], color=PAL["dsm"], lw=1.2, zorder=4)
    arrow(ax, (66.95, 16.4), (67.8, 16.4), PAL["dsm"], lw=1.2, hl=3.0, hw=1.8)

    rbox(ax, 67.8, 22.1, 21.9, 13.7, fc="white", ec=PAL["zca"], lw=1.35, rad=0.5, z=3)
    ax.text(78.75, 34.1, "Ref.: Quotient-ZCA", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(78.75, 31.0, r"Closed-form $\Omega^{1/2}$ (11.7k)", ha="center", va="center",
            fontsize=7.3, color="#444444", zorder=4)
    ax.text(78.75, 27.8, r"$s_t = \|\Omega^{1/2}(\mathbf{z}_t - \bar{\mathbf{z}})\|_2$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["ink"], zorder=4)
    rbox(ax, 70.25, 22.9, 17.0, 3.1, fc=PAL["zca_tint"], ec=PAL["zca"], lw=0.65, rad=0.35, z=4)
    ax.text(78.75, 24.45, r"$s_t \leq 1/\sqrt{u} = " + f"{ceil_val:.1f}$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["zca"], zorder=5)

    rbox(ax, 67.8, 11.4, 21.9, 9.8, fc="white", ec=PAL["dsm"], lw=1.0, rad=0.5, z=3)
    ax.text(78.75, 19.6, "Alt.: Quotient-DSM (20.1k)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=PAL["dsm"], zorder=4)
    ax.text(78.75, 16.4, "2-Hidden-Layer SiLU MLP (8.4k)", ha="center", va="center",
            fontsize=7.3, color="#444444", zorder=4)
    ax.text(78.75, 13.1, r"$s_t = \sigma_{\min}^{-1}\|\mathbf{f}_\phi(\mathbf{z}_t, \sigma_{\min})\|_2$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["ink"], zorder=4)

    rbox(ax, 67.2, 1.0, 31.85, 7.2, fc=PAL["amber_tint"], ec=PAL["multilag"], lw=0.95, ls="--", rad=0.4, z=3)
    ax.text(83.125, 6.45, r"Offline Fit ($\mathcal{X}_{\mathrm{tr}}, \mathcal{X}_{\mathrm{cal}}$)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["multilag"], zorder=4)
    ax.text(83.125, 2.75, r"Fit $\Omega^{1/2}$ or $\mathcal{L}_{\mathrm{DSM}}$ on $\mathcal{Z}_{\mathrm{tr}}$; freeze $\tau_{\mathrm{cal}}$",
            ha="center", va="center", fontsize=7.0, color=PAL["ink"], zorder=4)
    arrow(ax, (78.75, 8.2), (78.75, 11.4), PAL["multilag"], lw=1.1, ls="--", hl=3.0, hw=1.8)
    arrow(ax, (94.85, 8.2), (94.85, 11.4), PAL["multilag"], lw=1.1, ls="--", hl=3.0, hw=1.8)
    ax.text(79.55, 9.65, r"$\mathcal{Z}_{\mathrm{tr}}$", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.text(95.55, 9.65, r"$\tau_{\mathrm{cal}}$", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=PAL["multilag"], zorder=5)

    arrow(ax, (89.7, 28.6), (90.65, 28.6), PAL["zca"], lw=1.2, hl=3.0, hw=1.7)
    arrow(ax, (89.7, 16.4), (90.65, 16.4), PAL["dsm"], lw=1.2, hl=3.0, hw=1.7)
    rbox(ax, 90.65, 11.4, 8.4, 24.4, fc="#ebe0f7", ec=PAL["zca"], lw=1.25, rad=0.55, z=3)
    ax.text(94.85, 32.8, "Frozen", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(94.85, 29.7, "Cutoff", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["zca"], zorder=4)
    ax.text(94.85, 24.8, r"$s_t > \tau_{\mathrm{cal}}$", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=PAL["ink"], zorder=4)
    ax.text(94.85, 19.6, "cal0.005 /", ha="center", va="center", fontsize=7.3, color="#333333", zorder=4)
    ax.text(94.85, 16.7, "static SPOT", ha="center", va="center", fontsize=7.3, color="#333333", zorder=4)
    ax.text(94.85, 13.4, "no filters", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["zca"], zorder=4)
    return save_vector_pair(fig, "fig1_quotient_memory_arch")
