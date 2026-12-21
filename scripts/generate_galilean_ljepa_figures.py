#!/usr/bin/env python3
"""Generate all 5 pure-vector IEEE TNNLS figures for Galilean-JEPA.

Reads verified ground-truth metrics directly from ``reports/*.{json,csv}``,
enforces Dr. Andrey Churkin's publication figure principles (100% vector,
Type-42 TrueType fonts, editable SVG text, external-only frameless legends,
grayscale-safe purple-teal-ochre palette), and applies automated 300-DPI
tight-crop PDF box trimming (<= 1.5% border whitespace on all 4 sides).
"""
from __future__ import annotations

import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT_DIR = ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures"
IEEE_FULL_W = 7.16  # IEEE Transactions two-column \textwidth in inches

PAL = {
    "ljepa": "#6a408d", "ljepa_fill": "#9671bd", "ljepa_tint": "#f4effa",
    "rand": "#2b7c83", "rand_fill": "#6eb0b5", "rand_tint": "#edf6f7",
    "multilag": "#c75b12", "multilag_fill": "#e48947", "multilag_dark": "#8f3b07",
    "fluid": "#3d5a80", "fluid_fill": "#7c99ba", "ae": "#4f4f4f", "ae_fill": "#868686",
    "muted": "#8a8a8a", "muted_light": "#cfcfcf", "sota": "#a63a50", "sota_fill": "#cc6d80",
    "ink": "#1f1f1f", "grid": "#666666", "box_grey": "#f5f5f6", "amber_tint": "#fdf5ec",
}


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 8.8, "axes.titleweight": "bold",
        "axes.labelsize": 8.4, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
        "figure.titlesize": 9.2, "mathtext.fontset": "stix", "axes.linewidth": 0.75,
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
            [_find_inkscape(), str(pdf_path), "--export-type=png", f"--export-dpi={dpi}",
             "--export-background=#ffffff", "--export-background-opacity=1.0", f"--export-filename={png_path}"],
            check=True, capture_output=True, text=True,
        )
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
    rect = RectangleObject((
        x0_b + (float(xs.min()) / w) * pw - pad_pt, y1_b - (float(ys.max() + 1) / h) * ph - pad_pt,
        x0_b + (float(xs.max() + 1) / w) * pw + pad_pt, y1_b - (float(ys.min()) / h) * ph + pad_pt,
    ))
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


def _index_rules(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r["model"]: r for r in rows}


def _rbox(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str,
          lw: float = 0.9, ls: str = "-", rad: float = 0.65, z: int = 2) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _arrow(ax: plt.Axes, p0: Tuple[float, float], p1: Tuple[float, float], color: str,
           lw: float = 1.1, ls: str = "-", rad: float = 0.0, z: int = 5, hl: float = 3.8, hw: float = 2.2) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                 connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, linestyle=ls, zorder=z))


def _node_op(ax: plt.Axes, x: float, y: float, ec: str) -> None:
    ax.add_patch(mpatches.Ellipse((x, y), 2.32, 2.40, fc="white", ec=ec, lw=1.1, zorder=6))
    ax.text(x, y - 0.05, "\u2212", ha="center", va="center", fontsize=9.6, fontweight="bold", color=ec, zorder=7)


def _vec_strip(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, ec: str, n: int = 5, z: int = 4) -> None:
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.85, rad=0.22, z=z)
    for k in range(1, n):
        ax.plot([x + 0.08, x + w - 0.08], [y + h * k / n] * 2, color=ec, lw=0.45, alpha=0.55, zorder=z + 1)


def _card(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, sub: str, ec: str,
          fc: str = "white", tc: str = "", sc: str = "", lw: float = 1.0, ls: str = "-",
          ts: float = 8.0, ss: float = 7.6, tbold: bool = True, sbold: bool = False, rad: float = 0.5) -> None:
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, rad=rad, z=3)
    cx = x + w / 2.0
    ax.text(cx, y + h * 0.69, title, ha="center", va="center", fontsize=ts, fontweight="bold" if tbold else "normal", color=tc or ec, zorder=4)
    ax.text(cx, y + h * 0.28, sub, ha="center", va="center", fontsize=ss, fontweight="bold" if sbold else "normal", color=sc or PAL["ink"], zorder=4)


# ============================================================================
# FIGURE 1: Galilean-JEPA 3-Box IEEE Technical System Diagram
# ============================================================================
def build_fig1_architecture() -> Dict[str, Any]:
    fig, ax = plt.subplots(figsize=(IEEE_FULL_W, 2.74))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.006, top=0.908)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 35.6)
    ax.axis("off")

    fig.legend(handles=[
        Line2D([0], [0], color=PAL["ljepa"], lw=1.55, ls="-", label="Frozen Causal Inference (Deployment)"),
        Line2D([0], [0], color=PAL["multilag"], lw=1.45, ls="--", label="Offline Training & EMA Only (Frozen at Test)"),
    ], loc="upper center", bbox_to_anchor=(0.50, 0.998), ncol=2, frameon=False, fontsize=8.1, handlelength=2.2, columnspacing=2.2)

    for bx, bw, bg, hbg, ec, title in (
        (0.2, 24.0, "#fbf9fe", "#ede4f8", PAL["ljepa"], "Box 1: Galilean Prefix Frame"),
        (27.5, 32.7, "#f5fbfb", "#dff0f1", PAL["rand"], "Box 2: Multiscale Causal Encoders"),
        (62.6, 37.2, "#f8f8f9", "#eaebed", "#4f4f4f", "Box 3: Predictor & Frozen Scoring"),
    ):
        _rbox(ax, bx, 0.4, bw, 34.6, fc=bg, ec=ec, lw=0.85, rad=0.85, z=1)
        _rbox(ax, bx, 31.8, bw, 3.2, fc=hbg, ec=ec, lw=0.75, rad=0.7, z=2)
        ax.text(bx + bw / 2.0, 33.4, title, ha="center", va="center",
                color=ec if ec != "#4f4f4f" else PAL["ink"], fontsize=8.1, fontweight="bold", zorder=3)

    # --- Box 1: Visual Causal Window Waveform + Planar Prefix Centering ---
    ax.text(12.2, 29.4, r"Causal Window $X_t \in \mathbb{R}^{320 \times K}$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["ink"], zorder=4)
    _rbox(ax, 0.9, 11.4, 12.2, 9.2, fc="white", ec="#555555", lw=0.85, rad=0.35, z=3)
    ax.add_patch(mpatches.Rectangle((0.95, 11.45), 8.35, 9.1, fc="#f2eafb", ec="none", zorder=3))
    ax.add_patch(mpatches.Rectangle((9.30, 11.45), 3.75, 9.1, fc="#e2f3f4", ec="none", zorder=3))
    ax.plot([9.3, 9.3], [11.45, 20.55], color="#555555", lw=0.75, ls="--", zorder=4)
    tx = np.linspace(1.2, 12.85, 70)
    ax.plot(tx, 17.7 + 0.72 * np.sin(2.5 * tx) + 0.25 * np.cos(5.3 * tx) + 1.15 * np.exp(-((tx - 11.6) / 0.52) ** 2), color=PAL["ljepa"], lw=1.0, zorder=5)
    ax.plot(tx, 15.1 + 0.55 * np.cos(2.0 * tx + 0.7) - 0.85 * np.exp(-((tx - 11.6) / 0.52) ** 2), color=PAL["rand"], lw=0.95, zorder=5)
    ax.plot([1.2, 9.1], [17.7, 17.7], color=PAL["ljepa"], lw=0.75, ls=":", zorder=5)
    ax.text(5.1, 12.65, r"$X_{\mathrm{ctx}}$ (256)", ha="center", va="center", fontsize=7.6, color=PAL["ljepa"], fontweight="bold", zorder=5)
    ax.text(11.2, 12.65, r"$X_{\mathrm{tgt}}$", ha="center", va="center", fontsize=7.6, color=PAL["rand"], fontweight="bold", zorder=5)

    _card(ax, 14.1, 13.1, 5.5, 5.9, r"$\mu_{\mathrm{ctx}}$", "float64", PAL["ljepa"], sc="#555555", lw=0.95, ts=8.4, rad=0.45)
    _node_op(ax, 22.0, 25.6, PAL["ljepa"])
    _node_op(ax, 22.0, 8.2, PAL["rand"])
    ax.plot([5.1, 5.1, 20.4], [20.6, 25.6, 25.6], color=PAL["ljepa"], lw=1.15, zorder=4)
    _arrow(ax, (19.6, 25.6), (20.8, 25.6), PAL["ljepa"], lw=1.15)
    ax.scatter([16.85], [25.6], s=14, color=PAL["ljepa"], zorder=6)
    _arrow(ax, (16.85, 25.6), (16.85, 19.0), PAL["ljepa"], lw=1.05)
    ax.plot([19.6, 22.0], [16.0, 16.0], color=PAL["ljepa"], lw=1.05, zorder=4)
    _arrow(ax, (22.0, 16.0), (22.0, 24.35), PAL["ljepa"], lw=1.05)
    _arrow(ax, (22.0, 16.0), (22.0, 9.45), PAL["ljepa"], lw=1.05)
    ax.plot([11.2, 11.2, 20.4], [11.4, 8.2, 8.2], color=PAL["rand"], lw=1.15, zorder=4)
    _arrow(ax, (19.6, 8.2), (20.8, 8.2), PAL["rand"], lw=1.15)
    ax.text(12.2, 2.5, "Past-only mean (zero leakage)", ha="center", va="center", fontsize=7.6, color=PAL["ljepa"], style="italic", zorder=4)

    _arrow(ax, (23.2, 25.6), (28.5, 25.6), PAL["ljepa"], lw=1.2)
    ax.text(25.85, 27.6, r"$\tilde{X}_{\mathrm{ctx}}$", ha="center", va="center", fontsize=7.8, color=PAL["ljepa"], fontweight="bold")
    _arrow(ax, (23.2, 8.2), (28.6, 8.2), PAL["rand"], lw=1.2)
    ax.text(25.85, 6.0, r"$\tilde{X}_{\mathrm{tgt}}$", ha="center", va="center", fontsize=7.8, color=PAL["rand"], fontweight="bold")

    # --- Box 2: Dual-Track Multiscale Causal Encoders ---
    _rbox(ax, 28.5, 20.8, 24.3, 9.4, fc="white", ec=PAL["ljepa"], lw=1.05, rad=0.55, z=3)
    ax.text(40.65, 28.75, r"Online Context Encoder $\psi_\theta$", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PAL["ljepa"], zorder=4)
    _card(ax, 29.3, 21.8, 5.4, 5.2, "Causal", "Stem", PAL["ljepa"], fc=PAL["ljepa_tint"], tc=PAL["ink"], lw=0.75, ts=7.6, tbold=False, rad=0.35)
    _arrow(ax, (34.7, 24.4), (36.4, 24.4), PAL["ljepa"], lw=0.95, hl=3.0, hw=1.8)
    _rbox(ax, 36.4, 21.8, 8.8, 5.2, fc="#faf7fe", ec=PAL["ljepa"], lw=0.75, rad=0.35, z=4)
    ax.text(40.8, 25.95, "Causal TCN", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ljepa"], zorder=5)
    for k, bw_bar in enumerate((2.0, 3.6, 5.5, 7.4)):
        ax.add_patch(mpatches.Rectangle((44.5 - bw_bar, 24.45 - 0.72 * k), bw_bar, 0.44, fc=PAL["ljepa_fill"], ec="none", alpha=0.88, zorder=5))
    _arrow(ax, (45.2, 24.4), (46.8, 24.4), PAL["ljepa"], lw=0.95, hl=3.0, hw=1.8)
    _card(ax, 46.8, 21.8, 5.2, 5.2, "Pool", "+ LN", PAL["ljepa"], fc=PAL["ljepa_tint"], tc=PAL["ink"], lw=0.75, ts=7.6, tbold=False, rad=0.35)

    _arrow(ax, (52.8, 25.6), (55.1, 25.6), PAL["ljepa"], lw=1.15, hl=3.4, hw=2.0)
    _vec_strip(ax, 55.2, 22.3, 1.5, 6.2, fc="#dfd0f3", ec=PAL["ljepa"], n=5)
    ax.text(56.0, 29.85, r"$z_{\mathrm{ctx}}\!\in\!\mathbb{S}^{31}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ljepa"], zorder=5)
    _arrow(ax, (56.7, 25.6), (63.6, 25.6), PAL["ljepa"], lw=1.2)

    _arrow(ax, (40.8, 20.8), (40.8, 12.7), PAL["multilag"], lw=1.2, ls="--")
    ax.text(39.9, 16.8, r"EMA ($\tau\!=\!0.996$)", ha="right", va="center", fontsize=7.6, fontweight="bold", color=PAL["multilag"], zorder=5)
    ax.plot([63.6, 49.0, 49.0], [16.2, 16.2, 20.1], color=PAL["multilag"], lw=1.15, ls="--", zorder=4)
    _arrow(ax, (49.0, 19.6), (49.0, 20.8), PAL["multilag"], lw=1.15, ls="--")
    ax.text(54.5, 17.8, r"$\nabla_\theta$ (train)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["multilag"], zorder=5)

    for y_b, w_b, lbl in ((9.8, 2.2, "16"), (7.4, 4.1, "32"), (5.0, 7.2, "64")):
        _rbox(ax, 28.9, y_b, w_b, 1.75, fc="#b7e0e2", ec=PAL["rand"], lw=0.8, rad=0.25, z=4)
        ax.text(28.9 + (w_b + 0.45 if w_b < 5.0 else w_b / 2.0), y_b + 0.88, lbl,
                ha="left" if w_b < 5.0 else "center", va="center", fontsize=7.6, fontweight="bold", color=PAL["rand"], zorder=5)
    ax.text(33.3, 2.5, "Nested prefixes", ha="center", va="center", fontsize=7.6, color=PAL["rand"], zorder=4)
    _arrow(ax, (36.2, 8.2), (38.2, 8.2), PAL["rand"], lw=1.15, hl=3.4, hw=2.0)

    _rbox(ax, 38.2, 4.0, 14.6, 8.6, fc="white", ec=PAL["rand"], lw=1.05, rad=0.55, z=3)
    ax.text(45.5, 11.0, r"EMA Encoder $\psi_{\bar{\theta}}$", ha="center", va="center", fontsize=8.1, fontweight="bold", color=PAL["rand"], zorder=4)
    ax.text(45.5, 8.3, "Shared TCN + Pool", ha="center", va="center", fontsize=7.6, color=PAL["ink"], zorder=4)
    _rbox(ax, 41.1, 4.75, 8.8, 2.2, fc=PAL["rand_tint"], ec=PAL["rand"], lw=0.7, rad=0.45, z=4)
    ax.text(45.5, 5.85, "stop-grad", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["rand"], zorder=5)

    _arrow(ax, (52.8, 8.2), (54.9, 8.2), PAL["rand"], lw=1.15, hl=3.4, hw=2.0)
    for idx, dx in enumerate((0.0, 1.1, 2.2)):
        _vec_strip(ax, 55.0 + dx, 5.2 + 0.35 * idx, 1.12, 5.7, fc="#c7e8ea", ec=PAL["rand"], n=4, z=4 + idx)
    ax.text(56.7, 2.6, r"$z_{\mathrm{tgt}}^{(1:3)}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["rand"], zorder=5)

    # --- Box 3: Predictor, Offline Loss & Frozen Deployment Scoring ---
    _card(ax, 63.6, 21.8, 13.1, 7.6, r"Residual MLP $g_\phi$", r"2-layer ($+e_m$)", "#444444", tc=PAL["ink"], sc="#555555", lw=1.05)
    _card(ax, 63.6, 12.8, 13.1, 6.6, "Offline Loss", r"$\mathcal{L}_{\mathrm{MSE}} + \mathcal{L}_{\mathrm{orth}}$",
          PAL["multilag"], fc=PAL["amber_tint"], ls="--", ss=7.8)
    _arrow(ax, (70.15, 19.4), (70.15, 21.8), PAL["multilag"], lw=1.1, ls="--", hl=3.4, hw=2.0)
    ax.text(71.0, 20.55, r"$\nabla_\phi$", ha="left", va="center", fontsize=7.9, fontweight="bold", color=PAL["multilag"], zorder=5)

    _node_op(ax, 80.1, 16.2, PAL["ljepa"])
    ax.plot([76.7, 80.1, 80.1], [25.6, 25.6, 18.0], color=PAL["ljepa"], lw=1.15, zorder=4)
    _arrow(ax, (80.1, 18.4), (80.1, 17.45), PAL["ljepa"], lw=1.15)
    ax.text(78.4, 27.4, r"$\hat{z}_{\mathrm{tgt}}$", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["ljepa"])
    ax.text(81.25, 18.4, "\u2212", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["ljepa"])

    ax.plot([58.35, 80.1, 80.1], [8.2, 8.2, 14.4], color=PAL["rand"], lw=1.2, zorder=4)
    _arrow(ax, (80.1, 14.0), (80.1, 14.95), PAL["rand"], lw=1.2)
    ax.text(81.25, 13.8, "+", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["rand"])

    _arrow(ax, (78.9, 16.2), (76.7, 16.2), PAL["multilag"], lw=1.1, ls="--", hl=3.4, hw=2.0)
    ax.plot([81.3, 83.0, 83.0], [16.2, 16.2, 25.6], color=PAL["ljepa"], lw=1.2, zorder=4)
    _arrow(ax, (83.0, 25.6), (85.0, 25.6), PAL["ljepa"], lw=1.2)
    ax.text(83.0, 27.4, r"$r_t$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["ljepa"])

    _card(ax, 85.0, 21.8, 13.8, 7.6, "Resolvent ZCA", r"$\Omega^{1/2}$ (fit on $\mathcal{X}_{\mathrm{tr}}$)", PAL["ljepa"])
    _arrow(ax, (91.9, 21.8), (91.9, 19.6), PAL["ljepa"], lw=1.15, hl=3.4, hw=2.0)
    _card(ax, 85.0, 12.6, 13.8, 7.0, r"Var. Stab. ($\mathcal{X}_q$)", r"Softmax-RMS $\to s_t$", PAL["ljepa"], ts=7.9)
    _arrow(ax, (91.9, 12.6), (91.9, 10.2), PAL["ljepa"], lw=1.15, hl=3.4, hw=2.0)
    _card(ax, 85.0, 3.2, 13.8, 7.0, "Frozen Alarm", r"$s_t > \tau_{\mathrm{cal}}$", PAL["ljepa"],
          fc="#ebe0f7", lw=1.25, ts=8.1, ss=8.2, sbold=True, rad=0.55)
    return save_vector_pair(fig, "fig1_galilean_jepa_arch")


# ============================================================================
# FIGURE 2: Archive-118 & Holdout-131 Regime Pareto Frontier
# ============================================================================
def build_fig2_regime_pareto(frozen: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 2.98))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.148, top=0.795, wspace=0.23)

    arch = _index_rules(frozen["archive118"]["rules"]["cal0.005"])
    hold = _index_rules(frozen["holdout131"]["rules"]["cal0.005"])
    csota = load_json("centered_sota_summary.json")
    for r in csota["archive118"]["rules"]["cal0.005"]["overall"]:
        if r["model"] in ("Centered_TimesNet", "Centered_CATCH"):
            arch[r["model"]] = r
    for r in csota["holdout131"]["rules"]["cal0.005"]["overall"]:
        if r["model"] == "Centered_CATCH":
            hold[r["model"]] = r
    meta_map = {
        "Galilean_LJEPA_Base_ZCA": ("Galilean-JEPA", "ljepa", "*", 135, PAL["ljepa_fill"], PAL["ljepa"]),
        "Galilean_LJEPA_Untrained_Rand": ("Galilean-JEPA-Rand", "rand", "D", 54, PAL["rand_fill"], PAL["rand"]),
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", "multilag", "^", 62, PAL["multilag_fill"], PAL["multilag_dark"]),
        "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhitened-MultiLag", "multilag", "v", 58, PAL["multilag_fill"], PAL["multilag"]),
        "FluidFlow_RelTrans": ("FluidFlow-RelTrans", "fluid", "o", 48, PAL["fluid_fill"], PAL["fluid"]),
        "FluidFlow_ZCA_Softmax": ("FluidFlow-ZCA", "fluid", "P", 50, PAL["fluid_fill"], PAL["fluid"]),
        "Centered_AE": ("Centered-AE", "centered", "s", 46, "#9c9c9c", PAL["ae"]),
        "SpectralNS_ShockOnly": ("SpectralNS", "centered", "h", 46, "#bdbdbd", "#555555"),
        "Centered_BrenierFlow": ("Centered-Brenier", "centered", "p", 44, "#c9c9c9", "#555555"),
        "Centered_HelmholtzFluid": ("Centered-Helmholtz", "centered", "H", 44, "#d4d4d4", "#666666"),
        "NCAD": ("NCAD", "sota", "X", 50, PAL["sota_fill"], PAL["sota"]),
        "DCdetector": ("DCdetector", "sota", "d", 44, "#d89aa7", PAL["sota"]),
        "AnomalyTransformer": ("AT", "sota", "s", 44, PAL["sota_fill"], PAL["sota"]),
        "TimesNet": ("TimesNet", "sota", "s", 52, PAL["sota_fill"], PAL["sota"]),
        "CATCH": ("CATCH", "sota", "X", 54, PAL["sota_fill"], PAL["sota"]),
        "Centered_TimesNet": ("Centered-TimesNet", "csota", "s", 52, "white", PAL["sota"]),
        "Centered_CATCH": ("Centered-CATCH", "csota", "X", 54, "white", PAL["sota"]),
        "TranAD": ("TranAD", "sota", "d", 44, PAL["sota_fill"], PAL["sota"]),
        "PCA-LinPred-LN": ("PCA-LinPred", "sota", "o", 40, "#cccccc", "#666666"),
    }

    # Panel (a): Archive-118 pA@5 vs tFPR (%)
    style_axes(ax1, grid_axis="both", minor=False)
    ax1.set_xscale("log")
    ax1.axvspan(15.0, 50.0, color="#faecef", alpha=0.65, zorder=0)
    ax1.axvline(15.0, color=PAL["sota"], lw=0.75, ls=":", alpha=0.75, zorder=1)
    ax1.text(29.0, 0.805, "Drift collapse\n(>15% tFPR)", ha="center", va="top", fontsize=7.6, color=PAL["sota"], fontweight="bold")

    pareto_a, best_y = [], -1.0
    for x, y in sorted((100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"]) for k in meta_map if k in arch):
        if y > best_y:
            pareto_a.append((x, y))
            best_y = y
    ax1.plot([p[0] for p in pareto_a], [p[1] for p in pareto_a], color="#555555", lw=1.0, ls="--", zorder=2)

    for k, (_, fam, mk, sz, fc, ec) in meta_map.items():
        if k in arch:
            ax1.scatter(100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"], s=sz, marker=mk, facecolor=fc,
                        edgecolor=ec, lw=1.3 if fam == "csota" else 1.05, zorder=5 if fam in ("ljepa", "rand", "csota") else 4)
    _arrow(ax1, (100.0 * arch["TimesNet"]["test_fpr"], arch["TimesNet"]["pauc_er_05"]),
           (100.0 * arch["Centered_TimesNet"]["test_fpr"], arch["Centered_TimesNet"]["pauc_er_05"]), PAL["sota"], lw=0.8, ls=":", rad=0.16, z=3, hl=3.0, hw=1.8)
    labels_a = {
        "Centered_MultiLagDiff_ZeroPred": ("Centered-MultiLag", (6, 9), "left"), "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhit.-MultiLag", (-2, 13), "right"),
        "Galilean_LJEPA_Untrained_Rand": ("G-JEPA-Rand", (-5, -13), "right"), "Galilean_LJEPA_Base_ZCA": ("Galilean-JEPA", (7, 4), "left"),
        "FluidFlow_RelTrans": ("FluidFlow-RT", (8, -2), "left"), "Centered_AE": ("Centered-AE", (6, -3), "left"),
        "SpectralNS_ShockOnly": ("SpectralNS", (0, -16), "center"), "NCAD": ("NCAD", (-2, -13), "center"),
        "DCdetector": ("DCdetector", (6, 2), "left"), "PCA-LinPred-LN": ("PCA-LinPred", (6, -2), "left"),
        "AnomalyTransformer": ("AT", (-7, -11), "right"), "TimesNet": ("TimesNet", (0, 14), "center"),
        "Centered_TimesNet": ("Cent.-TimesNet", (10, 26), "left"), "Centered_CATCH": ("Cent.-CATCH", (-11, -13), "right"),
        "CATCH": ("CATCH", (0, -16), "center"), "TranAD": ("TranAD", (9, -11), "left"),
    }
    for k, (txt, (dx, dy), ha) in labels_a.items():
        x, y = 100.0 * arch[k]["test_fpr"], arch[k]["pauc_er_05"]
        fw = "bold" if k in ("Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "Centered_MultiLagDiff_ZeroPred") else "normal"
        ax1.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6,
                     fontweight=fw, color=meta_map[k][5] if fw == "bold" else "#2a2a2a", ha=ha, va="center", zorder=6,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3) if abs(dy) > 9 else None)

    ax1.set_xlim(1.95, 48.0)
    ax1.set_ylim(0.24, 0.84)
    ax1.set_xticks([2, 3, 5, 10, 20, 35])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Mean Test FPR, tFPR (%, log scale; lower better)")
    ax1.set_ylabel("Archive-118 pA@5 (higher better)")
    ax1.set_title("(a) Archive-118 (n = 118): pA@5 vs. Test FPR", pad=6)

    # Panel (b): Holdout-131 pA@5 vs PR-AUC
    style_axes(ax2, grid_axis="both", minor=True)
    pareto_b, best_y = [], -1.0
    for x, y in sorted(((hold[k]["pr_auc"], hold[k]["pauc_er_05"]) for k in meta_map if k in hold), reverse=True):
        if y > best_y:
            pareto_b.append((x, y))
            best_y = y
    pareto_b.reverse()
    ax2.plot([p[0] for p in pareto_b], [p[1] for p in pareto_b], color=PAL["ljepa"], lw=1.05, ls="--", zorder=2)

    for k, (_, fam, mk, sz, fc, ec) in meta_map.items():
        if k in hold:
            ax2.scatter(hold[k]["pr_auc"], hold[k]["pauc_er_05"], s=sz, marker=mk, facecolor=fc,
                        edgecolor=ec, lw=1.3 if fam == "csota" else 1.05, zorder=5 if fam in ("ljepa", "rand", "csota") else 4)

    xr, yr = hold["Galilean_LJEPA_Untrained_Rand"]["pr_auc"], hold["Galilean_LJEPA_Untrained_Rand"]["pauc_er_05"]
    xt, yt = hold["Galilean_LJEPA_Base_ZCA"]["pr_auc"], hold["Galilean_LJEPA_Base_ZCA"]["pauc_er_05"]
    _arrow(ax2, (xr + 0.005, yr - 0.004), (xt - 0.004, yt + 0.005), PAL["ljepa"], lw=1.0, rad=-0.18, z=5)
    ax2.text(0.292, 0.875, f"{xt - xr:+.3f} PR-AUC\n(JEPA train)", ha="center", va="bottom", fontsize=7.6, color=PAL["ljepa"], fontweight="bold")

    labels_b = {
        "Galilean_LJEPA_Base_ZCA": ("Galilean-JEPA\n(#1 Macro3 PR)", (-18, -28), "center"),
        "Galilean_LJEPA_Untrained_Rand": ("G-JEPA-Rand\n(#1 pA@5)", (-9, 6), "right"),
        "FluidFlow_RelTrans": ("FluidFlow-RT", (-14, 17), "center"), "FluidFlow_ZCA_Softmax": ("FluidFlow-ZCA", (9, -14), "center"),
        "Centered_AE": ("Centered-AE", (-12, -1), "right"), "Centered_HelmholtzFluid": ("Helmholtz", (8, 1), "left"),
        "Centered_BrenierFlow": ("Brenier", (8, -4), "left"), "SpectralNS_ShockOnly": ("SpectralNS", (8, -13), "left"),
        "Centered_MultiLagDiff_ZeroPred": ("Cent.-MultiLag", (-2, 12), "center"), "Unwhitened_MultiLagDiff_ZeroPred": ("Unwhit.-MultiLag", (0, -13), "center"),
        "NCAD": ("NCAD", (7, -1), "left"), "PCA-LinPred-LN": ("PCA-LinPred", (7, 1), "left"),
        "Centered_CATCH": ("Cent.-CATCH (10.6% FPR)", (-10, 16), "right"), "CATCH": ("CATCH (10.7% FPR)", (-8, -9), "right"),
    }
    for k, (txt, (dx, dy), ha) in labels_b.items():
        x, y = hold[k]["pr_auc"], hold[k]["pauc_er_05"]
        fw = "bold" if k in ("Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand") else "normal"
        use_arr = abs(dy) > 9 or abs(dx) > 10
        ax2.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6,
                     fontweight=fw, color=meta_map[k][5] if fw == "bold" else "#2a2a2a", ha=ha, va="center", zorder=6,
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888", shrinkA=0, shrinkB=3) if use_arr else None)

    ax2.set_xlim(0.145, 0.318)
    ax2.set_ylim(0.47, 0.945)
    ax2.set_xlabel("Holdout-131 PR-AUC (higher better)")
    ax2.set_ylabel("Holdout-131 pA@5 (higher better)")
    ax2.set_title("(b) Holdout-131 (n = 131): pA@5 vs. PR-AUC", pad=6)

    fam_handles = [
        Line2D([0], [0], marker="*", color="w", mfc=PAL["ljepa_fill"], mec=PAL["ljepa"], ms=10, label="Galilean-JEPA"),
        Line2D([0], [0], marker="D", color="w", mfc=PAL["rand_fill"], mec=PAL["rand"], ms=6.2, label="Galilean-JEPA-Rand"),
        Line2D([0], [0], marker="^", color="w", mfc=PAL["multilag_fill"], mec=PAL["multilag_dark"], ms=6.2, label="MultiLag (0-param)"),
        Line2D([0], [0], marker="o", color="w", mfc=PAL["fluid_fill"], mec=PAL["fluid"], ms=6.2, label="FluidFlow / Centered"),
        Line2D([0], [0], marker="s", color="w", mfc=PAL["sota_fill"], mec=PAL["sota"], ms=6.2, label="Published SOTA"),
        Line2D([0], [0], marker="s", color="w", mfc="white", mec=PAL["sota"], mew=1.3, ms=6.2, label="Centered SOTA"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", label="Pareto frontier"),
    ]
    fig.legend(handles=fam_handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=4, frameon=False, fontsize=7.8, columnspacing=1.05, handletextpad=0.35)
    return save_vector_pair(fig, "fig2_regime_pareto")


# ============================================================================
# FIGURE 3: What Training Adds (Forest CI) + Dev-19 12-Architecture Audit
# ============================================================================
def build_fig3_training_and_audit(frozen: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 3.05), gridspec_kw={"width_ratios": [1.04, 1.06]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.14, top=0.775, wspace=0.41)

    style_axes(ax1, grid_axis="x", minor=False)
    ax1.axvspan(0.0, 0.16, color=PAL["ljepa_tint"], alpha=0.45, zorder=0)
    ax1.axvline(0.0, color="#333333", lw=0.9, ls="--", zorder=2)

    metrics = [("pauc_er_05", "ΔpA@5"), ("pr_auc", "ΔPR-AUC"), ("er_excess_perm", "ΔExc.ER"), ("f1", "ΔPt-F1")]
    suites = [
        ("dev19", "Galilean_LJEPA_Prefix", "Dev-19 (n=19)", -0.24, "o", PAL["fluid_fill"], PAL["fluid"]),
        ("archive118", "Galilean_LJEPA_Base_ZCA", "Arch-118 (n=118)", 0.0, "s", PAL["rand_fill"], PAL["rand"]),
        ("holdout131", "Galilean_LJEPA_Base_ZCA", "Hold-131 (n=131)", 0.24, "D", PAL["ljepa_fill"], PAL["ljepa"]),
    ]

    def _get_contrast(suite_key: str, focal_name: str, metric: str) -> Dict[str, Any]:
        for c in frozen[suite_key]["contrasts"]["cal0.005"]:
            if c["focal"] == focal_name and c["comparator"] == "Galilean_LJEPA_Untrained_Rand" and c["metric"] == metric:
                return c
        raise KeyError(f"Missing contrast {suite_key}/{focal_name}/{metric}")

    y_base = np.arange(len(metrics))[::-1]
    for s_key, focal, s_lbl, dy, mk, fc, ec in suites:
        for idx, (m_key, _) in enumerate(metrics):
            c = _get_contrast(s_key, focal, m_key)
            y, val, lo, hi = y_base[idx] + dy, c["diff_mean"], c["ci95_low"], c["ci95_high"]
            ax1.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt=mk, color=ec, mfc=fc, mec=ec,
                         ms=5.0, elinewidth=1.25, capsize=2.2, capthick=1.0, zorder=4,
                         label=s_lbl if idx == 0 else "_nolegend_")
            p = c["p_wilcoxon"]
            stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else ""))
            if s_key in ("archive118", "holdout131"):
                ax1.text(hi + 0.003 if val >= 0 else lo - 0.003, y, f"{val:+.3f}{stars}",
                         ha="left" if val >= 0 else "right", va="center", fontsize=7.6, color=ec, fontweight="bold")

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([m[1] for m in metrics], fontweight="bold", fontsize=8.0)
    ax1.set_xlim(-0.118, 0.160)
    ax1.set_ylim(-0.55, 3.72)
    ax1.set_xlabel("Paired Diff. (Trained − 0-Epoch Rand, 95% CI)")
    ax1.set_title("(a) What Backpropagation Adds", pad=6)
    ax1.text(-0.112, 3.63, "← Rand leads", ha="left", va="top", fontsize=7.6, color="#555555", style="italic")
    ax1.text(0.155, 3.63, "Training improves →", ha="right", va="top", fontsize=7.6, color=PAL["ljepa"], style="italic")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.11), ncol=3, frameon=False,
               fontsize=7.6, handletextpad=0.22, columnspacing=0.6)

    # Panel (b): Dev-19 Physics-Operator & Loss Audit
    style_axes(ax2, grid_axis="x", minor=False)
    dev_lj = _index_rules(load_json("galilean_ljepa_dev19.json")["rules"]["cal0.005"])
    dev_rc = _index_rules(load_json("fluid_v3_rootcause_dev19.json")["rules"]["cal0.005"])
    dev_31 = _index_rules(load_json("fluid_v3_1_dev19.json")["rules"]["cal0.005"])
    dev_v2 = _index_rules(load_json("fluid_v2_dev19.json")["rules"]["cal0.005"])
    dev_i2 = _index_rules(load_json("fluid_v2_iter2_dev19.json")["rules"]["cal0.005"])

    audit_rows = sorted([
        ("Galilean-JEPA", dev_lj["Galilean_LJEPA_Prefix"]["pauc_er_05"], PAL["ljepa_fill"], PAL["ljepa"]),
        ("Galilean-FluidFlow", dev_rc["Galilean_FluidFlow_ZCA"]["pauc_er_05"], PAL["fluid_fill"], PAL["fluid"]),
        ("Galilean-JEPA-Rand", dev_lj["Galilean_LJEPA_Untrained_Rand"]["pauc_er_05"], PAL["rand_fill"], PAL["rand"]),
        ("Base-MSE-MLP", dev_31["Base_MSE_MLP"]["pauc_er_05"], "#a8a8a8", "#4d4d4d"),
        ("Unwhitened-MultiLag", dev_lj["Unwhitened_MultiLagDiff_ZeroPred"]["pauc_er_05"], PAL["multilag_fill"], PAL["multilag_dark"]),
        ("Longhorn-SSM", dev_31["Longhorn_OnlineSSM"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("HeteroSpherical-vMF", dev_31["HeteroSpherical_vMF"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("KoopmanIMEX", dev_v2["KoopmanIMEX"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("MoriZwanzigGLE", dev_v2["MoriZwanzigGLE"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("SpontStoch-ES", dev_31["SpontStoch_ES"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("GenericFlowAD", dev_v2["GenericFlowAD"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
        ("GalileanLESClosure", dev_i2["GalileanLESClosure"]["pauc_er_05"], PAL["muted_light"], "#6e6e6e"),
    ], key=lambda r: r[1])

    y_pos = np.arange(len(audit_rows))
    ax2.barh(y_pos, [r[1] for r in audit_rows], height=0.68, color=[r[2] for r in audit_rows],
             edgecolor=[r[3] for r in audit_rows], lw=0.85, zorder=3)
    ml_val, lj_val = dev_lj["Unwhitened_MultiLagDiff_ZeroPred"]["pauc_er_05"], dev_lj["Galilean_LJEPA_Prefix"]["pauc_er_05"]
    ax2.axvline(ml_val, color=PAL["multilag"], lw=0.95, ls="--", zorder=4)
    ax2.axvline(lj_val, color=PAL["ljepa"], lw=0.95, ls=":", zorder=4)
    ax2.text(ml_val + 0.008, 0.3, "0-param\n0.620", ha="left", va="bottom",
             fontsize=7.6, color=PAL["multilag_dark"], fontweight="bold")
    halo_b = dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88)
    for i, (name, v, _, ec) in enumerate(audit_rows):
        fw = "bold" if name in ("Galilean-JEPA", "Galilean-JEPA-Rand", "Unwhitened-MultiLag") else "normal"
        ax2.text(v + 0.008, i, f"{v:.3f}", ha="left", va="center", fontsize=7.6,
                 fontweight=fw, color=ec if fw == "bold" else "#2a2a2a", bbox=halo_b, zorder=6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in audit_rows], fontsize=7.8)
    ax2.set_xlim(0.35, 0.785)
    ax2.set_ylim(-0.6, len(audit_rows) - 0.35)
    ax2.set_xlabel("Dev-19 pA@5 (n = 19, 3 seeds, cal0.005)")
    ax2.set_title("(b) Dev-19 Physics-Operator & Loss Audit", pad=6)

    b_handles = [
        mpatches.Patch(fc=PAL["ljepa_fill"], ec=PAL["ljepa"], lw=0.8, label="Galilean-JEPA"),
        mpatches.Patch(fc=PAL["rand_fill"], ec=PAL["rand"], lw=0.8, label="0-Epoch Rand"),
        mpatches.Patch(fc=PAL["multilag_fill"], ec=PAL["multilag_dark"], lw=0.8, label="MultiLag"),
        mpatches.Patch(fc=PAL["muted_light"], ec="#6e6e6e", lw=0.8, label="Physics/Loss Audit"),
    ]
    ax2.legend(handles=b_handles, loc="lower center", bbox_to_anchor=(0.45, 1.11),
               ncol=2, frameon=False, fontsize=7.6, handletextpad=0.35, columnspacing=0.85)
    return save_vector_pair(fig, "fig3_training_vs_random")


# ============================================================================
# FIGURE 4: Probe A Operating Envelope + GECCO & Probe B Step/Offset
# ============================================================================
def build_fig4_probes_and_gecco(frozen: Dict[str, Any]) -> Dict[str, Any]:
    probes = load_json("galilean_ljepa_probes.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 2.85), gridspec_kw={"width_ratios": [1.14, 0.96]})
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.16, top=0.805, wspace=0.25)

    style_axes(ax1, grid_axis="y", minor=False)
    pa_rows = {(r["scenario"], r["model"]): r for r in probes["probe_a"]["cal0.005"]}
    gecco_rows = {r["model"]: r for r in frozen["archive118"]["per_dataset"]["cal0.005"] if r["dataset"] == "GECCO"}

    models_a = [
        ("Galilean_LJEPA_Base_ZCA", "Galilean-JEPA", PAL["ljepa_fill"], PAL["ljepa"]),
        ("Galilean_LJEPA_Untrained_Rand", "Galilean-JEPA-Rand", PAL["rand_fill"], PAL["rand"]),
        ("Unwhitened_MultiLagDiff_ZeroPred", "Unwhitened-MultiLag", PAL["multilag_fill"], PAL["multilag_dark"]),
    ]
    groups = [
        ("Impulse\nER (12-st)", lambda m: pa_rows[("A1_Impulse_5sigma_12step", m)]["onset_er_cal005"]),
        ("Shift Onset\nER (+5σ)", lambda m: pa_rows[("A2_LevelShift_5sigma_800step", m)]["onset_er_cal005"]),
        ("Post-W\nPlateau ER", lambda m: pa_rows[("A2_LevelShift_5sigma_800step", m)]["plateau_recall_cal005"]),
        ("2× Freq\nOnset ER", lambda m: pa_rows[("A3_Frequency_2x_256step", m)]["onset_er_cal005"]),
        ("GECCO\n1 − tFPR", lambda m: 1.0 - gecco_rows[m]["test_fpr"]),
    ]

    x_idx, bw = np.arange(len(groups), dtype=float), 0.24
    halo = dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.82)
    for m_i, (m_key, m_lbl, fc, ec) in enumerate(models_a):
        ys = [fn(m_key) for _, fn in groups]
        xs = x_idx + (m_i - 1) * bw
        xs[-1] = x_idx[-1] - 0.30 + m_i * 0.19
        ax1.bar(xs, ys, width=[bw * 0.94] * 4 + [0.18], color=fc, edgecolor=ec, lw=0.8, zorder=3, label=m_lbl)
        for j, (xv, yv) in enumerate(zip(xs, ys)):
            if j == 2:
                if m_i == 1:
                    ax1.text(x_idx[2], 0.055, "0.006–0.009\n(invariance\nboundary)", ha="center", va="bottom",
                             fontsize=7.6, color="#444444", style="italic")
            elif j < 4:
                ax1.text(xv, yv + 0.025, f"{yv:.2f}", ha="center", va="bottom", fontsize=7.6,
                         color=ec, fontweight="bold" if m_i == 0 else "normal", bbox=halo, zorder=5)
            elif m_i == 1:
                ax1.text(x_idx[4] - 0.11, 1.03, "0.98–0.99", ha="center", va="bottom",
                         fontsize=7.6, color=PAL["ljepa"], fontweight="bold")

    tn_x = x_idx[4] + 0.31
    tn_val = max(1.0 - gecco_rows["TimesNet"]["test_fpr"], 0.0)
    ax1.bar([tn_x], [tn_val], width=0.18, color=PAL["sota_fill"], edgecolor=PAL["sota"],
            lw=0.85, hatch="///", zorder=3, label="TimesNet (GECCO ref.)")
    ax1.scatter([tn_x], [tn_val + 0.005], s=26, marker="v", fc=PAL["sota_fill"], ec=PAL["sota"], lw=0.9, zorder=5)
    ax1.text(tn_x + 0.02, 0.05, "0.00\n(100%\nFPR)", ha="center", va="bottom",
             fontsize=7.6, color=PAL["sota"], fontweight="bold", bbox=halo, zorder=5)

    ax1.axvline(3.5, color="#999999", lw=0.75, ls=":", zorder=1)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax1.set_xlim(-0.52, 4.62)
    ax1.set_ylim(0.0, 1.16)
    ax1.set_ylabel("Recall / Drift Suppression (0–1)")
    ax1.set_title("(a) Probe A Operating Envelope & GECCO Drift", pad=6)

    # Panel (b): Probe B Step Recovery & +15σ Parity
    style_axes(ax2, grid_axis="y", minor=False)
    step_rows = {(r["model"], float(r["step_sigma"])): r for r in probes["ProbeB_Step"]["agg"]}
    off_rows = {r["model"]: r for r in probes["ProbeB_Offset15"]["agg"]}

    x_b, bw_b = np.array([0.0, 1.18]), 0.30
    for m_i, (m_key, _, fc, ec) in enumerate(models_a):
        rec_vals = [step_rows[(m_key, 5.0)]["recovery_steps"], step_rows[(m_key, 10.0)]["recovery_steps"]]
        peaks = [step_rows[(m_key, 5.0)]["peak_score_to_cutoff"], step_rows[(m_key, 10.0)]["peak_score_to_cutoff"]]
        xs = x_b + (m_i - 1) * bw_b
        ax2.bar(xs, rec_vals, width=bw_b * 0.84, color=fc, edgecolor=ec, lw=0.85, zorder=3)
        for xv, rv, pk in zip(xs, rec_vals, peaks):
            ax2.text(xv, rv + 7.0, f"{rv:.0f} st\n{pk:.2f}×τ", ha="center", va="bottom",
                     fontsize=7.6, color=ec, fontweight="bold" if m_i == 0 else "normal")

    ax2.axhline(320.0, color="#444444", lw=0.95, ls="--", zorder=2)
    lj_s5, lj_s10 = step_rows[("Galilean_LJEPA_Base_ZCA", 5.0)], step_rows[("Galilean_LJEPA_Base_ZCA", 10.0)]
    max_ds = max(lj_s5["post_W_max_abs_diff_vs_ref"], lj_s10["post_W_max_abs_diff_vs_ref"])
    ax2.text(-0.48, 327.0, f"Shift vanishes at W = 320 (|Δs| ≤ {max_ds:.4f}, τ≈{lj_s5['tau_cal005']:.1f})", ha="left", va="bottom",
             fontsize=7.6, color="#333333", fontweight="bold")
    lj_o, ml_o = off_rows["Galilean_LJEPA_Base_ZCA"], off_rows["Unwhitened_MultiLagDiff_ZeroPred"]
    callout = (f"+15σ Offset (max seed):\nG-JEPA: {100*lj_o['fpr_nominal']:.2f}%→{100*lj_o['fpr_post_shift15']:.2f}%\n"
               f"MultiLag: {100*ml_o['fpr_nominal']:.2f}%→{100*ml_o['fpr_post_shift15']:.2f}%\n"
               f"Post-W: {lj_s5['fa_steps_post_W']:.1f}/320 ({100*lj_s5['fa_steps_post_W']/320 + 1e-9:.2f}%)")
    ax2.text(0.025, 0.80, callout, transform=ax2.transAxes, ha="left", va="top", fontsize=7.6, color=PAL["ink"],
             bbox=dict(boxstyle="round,pad=0.30", fc=PAL["ljepa_tint"], ec=PAL["ljepa"], lw=0.75), zorder=5)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["+5σ Step", "+10σ Step"], fontsize=8.0)
    ax2.set_xlim(-0.52, 1.70)
    ax2.set_ylim(0.0, 385.0)
    ax2.set_ylabel("Empirical Recovery Time (steps)")
    ax2.set_title("(b) Probe B: Step Recovery & +15σ Parity", pad=6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=4, frameon=False, fontsize=7.9, columnspacing=1.05, handletextpad=0.38)
    return save_vector_pair(fig, "fig4_probes_and_gecco")


# ============================================================================
# FIGURE 5: Per-Dataset pA@5 (12 Unseen) + Per-Stream FPR Quantiles
# ============================================================================
def _load_per_stream_fpr(paths: Sequence[Path], model: str, rule: str = "cal0.005") -> np.ndarray:
    df = pd.concat([pd.read_csv(p, usecols=["dataset", "channel", "model", "rule", "test_fpr"]) for p in paths], ignore_index=True)
    sub = df[(df["rule"] == rule) & (df["model"] == model)]
    if sub.empty:
        raise ValueError(f"No rows found for model={model} in {paths}")
    return 100.0 * sub.groupby(["dataset", "channel"], as_index=False)["test_fpr"].mean()["test_fpr"].to_numpy(dtype=float)


def build_fig5_dataset_and_calibration(frozen: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 3.15), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.135, top=0.785, wspace=0.38)

    style_axes(ax1, grid_axis="x", minor=False)
    all_df = pd.concat([pd.DataFrame(frozen["archive118"]["per_dataset"]["cal0.005"]),
                        pd.DataFrame(frozen["holdout131"]["per_dataset"]["cal0.005"])], ignore_index=True)
    ds_order = [
        ("Daphnet", "Daphnet"), ("OPPORTUNITY", "OPPORTUNITY"), ("Exathlon", "Exathlon"),
        ("SMAP", "SMAP"), ("MSL", "MSL"), ("PSM", "PSM"), ("SMD", "SMD"),
        ("GECCO", "GECCO"), ("creditcard", "CreditCard"),
        ("MITDB", "MITDB (ECG)"), ("SVDB", "SVDB (ECG)"), ("cicids", "CICIDS"),
    ]
    y_coords = np.array([12.6, 11.6, 10.6, 9.6, 8.6, 7.6, 6.6, 5.6, 4.6, 2.7, 1.7, 0.7])
    comp_models = [
        ("Galilean_LJEPA_Base_ZCA", "Galilean-JEPA", "*", 92, PAL["ljepa_fill"], PAL["ljepa"], 6),
        ("Galilean_LJEPA_Untrained_Rand", "Galilean-JEPA-Rand", "D", 38, PAL["rand_fill"], PAL["rand"], 5),
        ("Unwhitened_MultiLagDiff_ZeroPred", "Unwhitened-MultiLag", "^", 44, PAL["multilag_fill"], PAL["multilag_dark"], 5),
        ("FluidFlow_RelTrans", "FluidFlow-RelTrans", "o", 36, PAL["fluid_fill"], PAL["fluid"], 4),
        ("Centered_AE", "Centered-AE", "s", 34, "#b8b8b8", PAL["ae"], 3),
    ]

    piv = all_df.pivot(index="dataset", columns="model", values="pauc_er_05")
    for (ds_key, _), yc in zip(ds_order, y_coords):
        vals = [float(piv.loc[ds_key, m[0]]) for m in comp_models]
        ax1.plot([min(vals), max(vals)], [yc, yc], color="#c8c8c8", lw=1.2, zorder=2)
    for m_key, m_lbl, mk, sz, fc, ec, z in comp_models:
        ax1.scatter([float(piv.loc[d, m_key]) for d, _ in ds_order], y_coords,
                    s=sz, marker=mk, fc=fc, ec=ec, lw=0.85, zorder=z, label=m_lbl)

    ax1.axhline(3.65, color="#555555", lw=0.85, ls="--", zorder=2)
    ax1.text(0.99, 3.85, "Archive-118 (9 datasets)", ha="right", va="bottom", fontsize=7.6, color="#444444", fontweight="bold")
    ax1.text(0.02, 3.45, "Holdout-131 (3 datasets)", ha="left", va="top", fontsize=7.6, color=PAL["ljepa"], fontweight="bold")
    ax1.set_yticks(y_coords)
    ax1.set_yticklabels([lbl for _, lbl in ds_order], fontsize=7.7)
    ax1.set_xlim(-0.02, 1.03)
    ax1.set_ylim(0.1, 13.2)
    ax1.set_xlabel("Dataset Mean pA@5 (cal0.005, 3 seeds)")
    ax1.set_title("(a) Per-Dataset pA@5 Across 12 Unseen Benchmarks", pad=6)

    # Panel (b): Per-Stream Test FPR Quantiles
    style_axes(ax2, grid_axis="x", minor=False)
    ax2.set_xscale("log")
    a_lj, a_opt = [REPORTS / "galilean_ljepa_arch118.csv"], [REPORTS / "option_a_arch118.csv"]
    a_fl = sorted(REPORTS.glob("fluid_sota_arch118_shard*.csv"))
    a_r6, a_r7 = sorted(REPORTS.glob("r6_external_shard*.csv")), sorted(REPORTS.glob("r7_recent_ext_shard*.csv"))
    h_lj, h_opt = [REPORTS / "galilean_ljepa_holdout131.csv"], [REPORTS / "option_a_holdout131.csv"]
    h_fl, h_r8 = sorted(REPORTS.glob("fluid_sota_holdout131_shard*.csv")), sorted(REPORTS.glob("r8_prospective_ext_shard*.csv"))

    q_specs = [
        ("Unwhit.-MultiLag", a_lj, "Unwhitened_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("G-JEPA-Rand", a_lj, "Galilean_LJEPA_Untrained_Rand", PAL["rand"], PAL["rand_fill"]),
        ("Galilean-JEPA", a_lj, "Galilean_LJEPA_Base_ZCA", PAL["ljepa"], PAL["ljepa_fill"]),
        ("FluidFlow-RT", a_fl, "FluidFlow_RelTrans", PAL["fluid"], PAL["fluid_fill"]),
        ("Centered-AE", a_opt, "Centered_AE", PAL["ae"], "#9c9c9c"),
        ("CATCH", a_r7, "CATCH", PAL["sota"], PAL["sota_fill"]),
        ("TimesNet", a_r6, "TimesNet", PAL["sota"], PAL["sota_fill"]),
        ("Unwhit.-MultiLag ", h_lj, "Unwhitened_MultiLagDiff_ZeroPred", PAL["multilag_dark"], PAL["multilag_fill"]),
        ("Centered-AE ", h_opt, "Centered_AE", PAL["ae"], "#9c9c9c"),
        ("FluidFlow-RT ", h_fl, "FluidFlow_RelTrans", PAL["fluid"], PAL["fluid_fill"]),
        ("G-JEPA-Rand ", h_lj, "Galilean_LJEPA_Untrained_Rand", PAL["rand"], PAL["rand_fill"]),
        ("Galilean-JEPA ", h_lj, "Galilean_LJEPA_Base_ZCA", PAL["ljepa"], PAL["ljepa_fill"]),
        ("CATCH ", h_r8, "CATCH", PAL["sota"], PAL["sota_fill"]),
    ]
    yq = np.array([13.2, 12.2, 11.2, 10.2, 9.2, 8.2, 7.2, 5.2, 4.2, 3.2, 2.2, 1.2, 0.2])

    ax2.axvline(0.5, color="#222222", lw=0.95, ls="--", zorder=2)
    ax2.text(0.54, 14.22, "0.5% nominal", ha="left", va="top", fontsize=7.6, color="#222222", fontweight="bold")
    for (_, paths, m_key, ec, fc), yv in zip(q_specs, yq):
        p25, p50, p75, p90, p95 = [max(v, 0.22) for v in np.percentile(_load_per_stream_fpr(paths, m_key), [25, 50, 75, 90, 95])]
        ax2.plot([p75, p95], [yv, yv], color=ec, lw=0.95, alpha=0.85, zorder=3)
        ax2.plot([p95, p95], [yv - 0.17, yv + 0.17], color=ec, lw=0.95, zorder=3)
        ax2.scatter([p90], [yv], s=18, marker="|", color=ec, lw=1.25, zorder=4)
        ax2.plot([p25, p75], [yv, yv], color=fc, lw=4.2, solid_capstyle="butt", zorder=4)
        ax2.scatter([p50], [yv], s=26, marker="o", fc="white", ec=ec, lw=1.35, zorder=5)

    ax2.axhline(6.2, color="#555555", lw=0.85, ls="--", zorder=2)
    ax2.text(0.58, 6.45, "Archive-118 (n=118)", ha="left", va="bottom", fontsize=7.6, color="#444444", fontweight="bold")
    ax2.text(105.0, 5.95, "Holdout-131 (n=131)", ha="right", va="top", fontsize=7.6, color=PAL["ljepa"], fontweight="bold")
    ax2.set_yticks(yq)
    ax2.set_yticklabels([q[0].strip() for q in q_specs], fontsize=7.6)
    ax2.set_xlim(0.22, 118.0)
    ax2.set_ylim(-0.45, 14.5)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 25, 50, 100])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax2.set_xlabel("Per-Stream Test FPR (%, log scale)")
    ax2.set_title("(b) Per-Stream Test FPR Quantiles (cal0.005)", pad=6)

    h1, l1 = ax1.get_legend_handles_labels()
    extra_q = [
        Line2D([0], [0], color="#666666", lw=4.0, label="p25–p75 IQR"),
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="#333333", mew=1.2, ms=5.2, label="p50 median"),
        Line2D([0], [0], color="#444444", lw=1.0, marker="|", ms=6, label="p90 / p95 tail"),
    ]
    fig.legend(h1 + extra_q, l1 + [e.get_label() for e in extra_q], loc="upper center",
               bbox_to_anchor=(0.50, 0.998), ncol=4, frameon=False, fontsize=7.6, columnspacing=1.35, handletextpad=0.35)
    return save_vector_pair(fig, "fig5_dataset_calibration")


def main() -> int:
    setup_ieee_style()
    frozen = load_json("galilean_ljepa_frozen_summary.json")
    results = [
        build_fig1_architecture(),
        build_fig2_regime_pareto(frozen),
        build_fig3_training_and_audit(frozen),
        build_fig4_probes_and_gecco(frozen),
        build_fig5_dataset_and_calibration(frozen),
    ]
    print(json.dumps(results, indent=2))
    failed = [r["stem"] for r in results if max(r["top_pct"], r["bottom_pct"], r["left_pct"], r["right_pct"]) > 1.5]
    if failed:
        print(f"ERROR: Border margin exceeded 1.5% on: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
