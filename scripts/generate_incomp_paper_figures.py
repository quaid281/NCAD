#!/usr/bin/env python3
"""Publication-grade pure-vector IEEE TNNLS figures for Multi-Horizon Incompressible Flow.

CPU-only Matplotlib script producing 4 double-column (7.16 in) pure-vector (.pdf + .svg)
figures in ``paper/Fluid Dynamic Inspired NN/figures/`` from verified Phase 1/2A R1 reports:
  1. fig1_incomp_architecture               (3-space pipeline + real HAI 8x8 Jacobian contrast)
  2. fig2_volume_collapse_audit             (K={9,38,86} log|det J|, 4s/8s recall, guard probe)
  3. fig3_hai234_detection_localization     (3-seed guard=ALL HAI det + external + loc/L_off)
  4. fig4_main118_holdout131_generalization (matched guard=ALL Main-118 + Holdout-131)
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

ROOT = Path(__file__).resolve().parent.parent
REPORTS, OUT_DIR, IEEE_W = ROOT / "reports", ROOT / "paper" / "Fluid Dynamic Inspired NN" / "figures", 7.16
ARM_ORDER = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly")
EXT_DET_ORDER = ("Mahalanobis_LW", "Conditional_RealNVP", "TimesNet_Causal")
ARM_STYLE: dict[str, dict[str, Any]] = {
    "IncompQuantile_MH": {"label": "Incomp-Quantile", "abbr": "InQ", "fc": "#0072B2", "ec": "#004670", "tint": "#C9E3F5", "hatch": "", "marker": "o", "ls": "-"},
    "IncompRaw_MH": {"label": "Incomp-Raw", "abbr": "InR", "fc": "#009E73", "ec": "#006348", "tint": "#C5ECE0", "hatch": "", "marker": "s", "ls": "-"},
    "AdditiveNICE_Quantile_MH": {"label": "NICE-Quantile", "abbr": "NICE", "fc": "#D55E00", "ec": "#8A3B00", "tint": "#F8D7BD", "hatch": "///", "marker": "D", "ls": "--"},
    "UnconstrainedQuantileConv": {"label": "Free-Quantile", "abbr": "FrQ", "fc": "#CC79A7", "ec": "#804065", "tint": "#F1D4E5", "hatch": "\\\\\\", "marker": "^", "ls": "-."},
    "UnconstrainedMomentConv": {"label": "Free-Moment", "abbr": "FrM", "fc": "#E69F00", "ec": "#966500", "tint": "#FCE3AF", "hatch": "...", "marker": "v", "ls": ":"},
    "UnconstrainedConv_ResOnly": {"label": "Res-Only", "abbr": "Res", "fc": "#888888", "ec": "#3B3B3B", "tint": "#DCDCDC", "hatch": "xxx", "marker": "P", "ls": ":"},
    "UnconstrainedEnc_Trained": {"label": "Unconstrained-Enc (Tr.)", "abbr": "EncT", "fc": "#B2182B", "ec": "#6E0B17", "tint": "#FBEAEA", "hatch": "+++", "marker": "X", "ls": "-"},
    "UnconstrainedEnc_Untrained": {"label": "Unconstrained-Enc (Untr.)", "abbr": "EncU", "fc": "#56B4E9", "ec": "#1B6B99", "tint": "#D8EFFB", "hatch": "---", "marker": "d", "ls": "--"},
    "Mahalanobis_LW": {"label": "Mahalanobis-LW", "abbr": "Mah", "fc": "#332288", "ec": "#1A114A", "tint": "#CFCBE8", "hatch": "|||", "marker": "h", "ls": "-"},
    "Conditional_RealNVP": {"label": "Cond.-RealNVP", "abbr": "RNVP", "fc": "#8C564B", "ec": "#543029", "tint": "#E3CFCB", "hatch": "---", "marker": "p", "ls": "--"},
    "TimesNet_Causal": {"label": "TimesNet-Causal", "abbr": "TNet", "fc": "#56B4E9", "ec": "#1B6B99", "tint": "#D8EFFB", "hatch": "+++", "marker": "*", "ls": ":"},
    "Orthogonally_Framed_NICE": {"label": "Framed-NICE\u2020", "abbr": "FNICE", "fc": "#E67E22", "ec": "#8E4B0C", "tint": "#FBE0C3", "hatch": "///", "marker": "d", "ls": "--"},
}


def setup_style() -> None:
    """Configure editable TrueType vector fonts and IEEE TNNLS typography (>= 7.5 pt)."""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.0, "axes.titlesize": 8.2, "axes.titleweight": "bold",
        "axes.labelsize": 7.9, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.6,
        "figure.titlesize": 8.5, "mathtext.fontset": "stix", "axes.linewidth": 0.75,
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
        elif grid_axis == "x":
            ax.tick_params(axis="y", which="minor", left=False)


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
        fig.savefig(t_svg, format="svg", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(t_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
        os.replace(t_svg, svg_p); os.replace(t_pdf, pdf_p)
    finally:
        plt.close(fig)
        for p in (t_svg, t_pdf):
            if p.exists():
                p.unlink()
    info = tight_crop_pdf(pdf_p, pad_pt=1.5, dpi=240)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(render_pdf_rgb(pdf_p, dpi=240)).save(scratch_dir / f"{stem}_preview.png")
    return {"stem": stem, **info}


def _rbox(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str = "white", ec: str = "#222222", lw: float = 0.85, ls: str = "-", rad: float = 0.25, z: int = 3) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}", facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _arr(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#222222", lw: float = 0.9, ls: str = "-", z: int = 5) -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.6,head_width=2.1", color=color, linewidth=lw, linestyle=ls, zorder=z))


def _wire(ax: plt.Axes, pts: Sequence[tuple[float, float]], color: str = "#222222", lw: float = 0.9, ls: str = "-", arrow: bool = True, z: int = 4) -> None:
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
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
    """Draw exact equal-area (Area = pi, det = 1) 2D phase-space geometry glyph."""
    ax.plot([cx - 3.2, cx + 3.2], [cy, cy], color="#BBBBBB", lw=0.55, zorder=2)
    ax.plot([cx, cx], [cy - 2.9, cy + 2.9], color="#BBBBBB", lw=0.55, zorder=2)
    th, r0 = np.linspace(0.0, 2.0 * np.pi, 72), 1.95
    ax.plot(cx + r0 * np.cos(th), cy + r0 * np.sin(th), color="#AAAAAA", lw=0.65, ls=":", zorder=3)
    if mode == "rot":
        u, v = r0 * np.cos(th), r0 * np.sin(th)
        ang = np.linspace(0.25, 1.35, 24)
        ax.plot(cx + 1.30 * np.cos(ang), cy + 1.30 * np.sin(ang), color=ec, lw=0.85, zorder=5)
        _arr(ax, (cx + 1.30 * np.cos(1.22), cy + 1.30 * np.sin(1.22)), (cx + 1.30 * np.cos(1.42), cy + 1.30 * np.sin(1.42)), color=ec, lw=0.8, z=6)
        ax.plot([cx, cx + 1.72 * np.cos(0.45)], [cy, cy + 1.72 * np.sin(0.45)], color=ec, lw=0.75, zorder=5)
    elif mode == "strain":
        a, b = r0 * 1.44, r0 / 1.44; u, v = a * np.cos(th), b * np.sin(th)
        _arr(ax, (cx + 1.72, cy), (cx + 3.00, cy), color=ec, lw=0.75, z=5)
        _arr(ax, (cx, cy + 2.30), (cx, cy + 1.40), color=ec, lw=0.75, z=5)
    elif mode == "shear":
        a, b = r0 * 1.44, r0 / 1.44; u0, v0 = a * np.cos(th), b * np.sin(th); u, v = u0 + 0.62 * v0, v0
    else:
        a, b = r0 * 1.38, r0 / 1.38; u0, v0 = a * np.cos(th), b * np.sin(th); ca, sa = np.cos(-0.22), np.sin(-0.22)
        u, v = ca * u0 - sa * v0, sa * u0 + ca * v0
        ax.plot([cx - 2.75, cx + 2.75], [cy, cy], color=ec, lw=0.65, ls="--", zorder=5)
    ax.add_patch(mpatches.Polygon(np.column_stack([cx + u, cy + v]), closed=True, facecolor=fc, edgecolor=ec, lw=0.95, zorder=4))


def _jac_matrix(ax: plt.Axes, x0: float, y0: float, size: float, mat: np.ndarray, base_rgb: tuple[float, float, float]) -> None:
    """Render a real 8x8 normalized Jacobian submatrix using 100% pure-vector <rect> cells."""
    n, cell = mat.shape[0], size / float(mat.shape[0])
    for r in range(n):
        for c in range(n):
            val = float(np.clip(mat[r, c], 0.0, 1.0))
            col = tuple(1.0 - val * (1.0 - ch) for ch in base_rgb)
            ax.add_patch(mpatches.Rectangle((x0 + c * cell, y0 + (n - 1 - r) * cell), cell, cell, facecolor=col, edgecolor="#E5E8EC", linewidth=0.25, zorder=3))
    ax.add_patch(mpatches.Rectangle((x0, y0), size, size, facecolor="none", edgecolor="#333333", linewidth=0.75, zorder=5))


def _arm_handles(arms: Sequence[str]) -> list[Any]:
    return [mpatches.Patch(facecolor=ARM_STYLE[a]["fc"], edgecolor=ARM_STYLE[a]["ec"], hatch=ARM_STYLE[a]["hatch"], linewidth=0.75, label=ARM_STYLE[a]["label"]) for a in arms]


# ============================================================================
# FIGURE 1: Technical 3-Space IEEE Signal-Flow + Real HAI 8x8 Jacobian Contrast
# ============================================================================
def build_fig1_architecture(scratch_dir: Path | None = None) -> dict[str, Any]:
    jm, hai_sum = load_json("tnnls_r1_hai234_jacobian_matrices.json"), load_json("tnnls_r1_hai234_guard_parity_summary.json")
    ms = load_json("tnnls_r1_math_sensitivity_audit.json")["deliverable_2_directional_sensitivity_and_sweep"]
    j_cs = np.asarray(jm["arms"]["IncompQuantile_MH"]["seed_mean_row_norm_abs_J_nominal_top8x8"], dtype=float)
    j_nc = np.asarray(jm["arms"]["AdditiveNICE_Quantile_MH"]["seed_mean_row_norm_abs_J_nominal_top8x8"], dtype=float)
    jl, loc_all = hai_sum["jacobian_leakage"]["seed_mean"], hai_sum["guard_modes"]["ALL"]["localization_51"]
    l_cs, d_cs = float(jl["IncompQuantile_MH"]["nominal_64"]["L_off_mean"]), 100.0 * float(jl["IncompQuantile_MH"]["nominal_64"]["diag_share_mean"])
    l_nc = float(jl["AdditiveNICE_Quantile_MH"]["nominal_64"]["L_off_mean"])
    t3_cs, t3_cs32 = 100.0 * float(loc_all["IncompQuantile_MH"]["windows"]["w_full"]["top3_hit"]), 100.0 * float(loc_all["IncompQuantile_MH"]["windows"]["w_plus32_alarm"]["top3_hit"])
    t3_nc, t3_nc32 = 100.0 * float(loc_all["AdditiveNICE_Quantile_MH"]["windows"]["w_full"]["top3_hit"]), 100.0 * float(loc_all["AdditiveNICE_Quantile_MH"]["windows"]["w_plus32_alarm"]["top3_hit"])
    enc_ld = float(ms["jacobian_spectra"]["K=86"]["UnconstrainedEnc_Trained"]["at_t100"]["logabsdet_J"])
    enc_rec = 100.0 * float(ms["amplitude_sweep_exact_table2_enc_protocol"]["K=86"]["8.0sigma"]["UnconstrainedEnc_Trained"]["point_recall"])

    fig = plt.figure(figsize=(IEEE_W, 4.78))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.set_xlim(0.0, 100.0); ax.set_ylim(0.0, 66.8); ax.axis("off")
    c_iq, c_ir, c_nc, c_ce = ARM_STYLE["IncompQuantile_MH"], ARM_STYLE["IncompRaw_MH"], ARM_STYLE["AdditiveNICE_Quantile_MH"], ARM_STYLE["UnconstrainedEnc_Trained"]
    ax.text(0.4, 65.5, "(a) Strictly Causal Multi-Horizon Incompressible Flow Architecture (Incomp-Raw & Incomp-Quantile)", fontsize=8.2, fontweight="bold", color="#1A1A1A", va="center")

    for sx, sw, slbl, sfc, sec, stc in (
        (0.6, 24.0, "1. Raw Sensor Space $x_t$", "#F4F5F7", "#666666", "#222222"),
        (25.2, 22.3, "2. Residual Feature Space $r_h$", "#EDF7F3", c_ir["ec"], c_ir["ec"]),
        (48.2, 37.4, r"3. Volume-Preserving Flow Space $z_h$ ($\det(\partial z_h/\partial r_h){=}1$)", "#EAF3FA", c_iq["ec"], c_iq["ec"]),
        (86.3, 13.2, "Score & Loss", "#F4F5F7", "#666666", "#222222"),
    ):
        _rbox(ax, sx, 61.3, sw, 2.75, fc=sfc, ec=sec, lw=0.7, rad=0.25, z=2)
        ax.text(sx + sw / 2.0, 62.68, slbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color=stc, zorder=4)
    for vx in (24.9, 47.85, 85.95):
        ax.plot([vx, vx], [25.7, 61.1], color="#D6DBE0", lw=0.65, ls=":", zorder=0)

    # 1. Input waveform + Float64 Boxcar + Bypass Rail
    _rbox(ax, 0.6, 43.2, 8.0, 8.8, fc="white", ec="#333333", lw=0.8, rad=0.2, z=2)
    tx = np.linspace(1.1, 8.1, 45)
    ax.plot(tx, 49.6 + 1.1 * np.sin(1.4 * tx) + 0.32 * np.cos(3.1 * tx), color=c_iq["fc"], lw=0.9, zorder=4)
    ax.plot(tx, 47.2 + 0.85 * np.cos(1.1 * tx - 0.6), color="#444444", lw=0.8, zorder=4)
    ax.plot([1.1, 5.2, 5.25, 8.1], [44.5, 44.5, 45.8, 45.8], color=c_ir["fc"], lw=1.0, zorder=4)
    ax.text(4.6, 53.4, r"$X \in \mathbb{R}^{T\times K}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    ax.text(4.6, 41.5, "Input Stream", ha="center", va="center", fontsize=7.5, color="#333333")
    _wire(ax, [(8.6, 47.6), (10.5, 47.6)])
    _rbox(ax, 10.5, 44.2, 7.8, 6.8, fc="white", ec="#222222", lw=0.9, rad=0.2, z=3)
    ax.text(14.4, 47.6, "Float64\nBoxcar\n" + r"$W_c{=}64$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _wire(ax, [(18.3, 47.6), (19.6, 47.6)], arrow=False); _dot(ax, 19.6, 47.6)
    _wire(ax, [(19.6, 47.6), (19.6, 57.9), (22.2, 57.9)], color=c_ir["ec"], lw=0.9)
    ax.text(20.5, 53.3, r"$K_c$", ha="left", va="center", fontsize=7.5, color=c_ir["ec"])
    _rbox(ax, 22.2, 56.1, 10.4, 3.6, fc="#F0F9F6", ec=c_ir["ec"], lw=0.85, rad=0.2, z=3)
    ax.text(27.4, 57.9, r"$\Delta$-step ($0{\to}1$)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"])
    _wire(ax, [(32.6, 57.9), (97.3, 57.9), (97.3, 49.6)], color=c_ir["ec"], lw=0.9)
    ax.text(64.5, 59.3, "Constant-Channel Bypass Rail", ha="center", va="center", fontsize=7.5, color=c_ir["ec"])

    # 2. Active-State Bus + Continuity + Causal Conv1d + Quantile Curve
    _wire(ax, [(19.6, 47.6), (26.2, 47.6)]); _dot(ax, 21.4, 47.6)
    ax.text(22.9, 49.6, r"$\tilde{x}_t \in \mathbb{R}^{K_s}$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _rbox(ax, 26.2, 45.4, 5.8, 4.4, fc="white", ec="#222222", lw=0.85, rad=0.2, z=3)
    ax.text(29.1, 47.6, r"$\Delta_h \tilde{x}_t$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A1A1A")
    ax.text(29.1, 51.4, r"$H{=}\{1,8,64\}$", ha="center", va="center", fontsize=7.5, color="#333333")
    _wire(ax, [(32.0, 47.6), (34.4, 47.6)]); _junc(ax, 35.8, 47.6, "\u2212", r=1.35, ec=c_ir["ec"])
    _wire(ax, [(37.15, 47.6), (49.1, 47.6)], color="#222222", lw=0.95)
    ax.text(42.4, 49.8, r"$r_f^{(h)} [K_s{\times}3]$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"])

    _wire(ax, [(21.4, 47.6), (21.4, 40.0), (22.6, 40.0)], color="#444444", lw=0.8)
    _rbox(ax, 22.6, 36.4, 10.2, 7.6, fc="white", ec="#555555", lw=0.75, rad=0.2, z=2)
    b_xs, m_xs = [23.7, 25.6, 27.5, 29.4, 31.3], [25.6, 29.4, 31.3]
    for mx, srcs in zip(m_xs, ([23.7, 25.6], [27.5, 29.4], [29.4, 31.3])):
        for sx in srcs:
            ax.plot([sx, mx], [37.5, 39.7], color="#888888", lw=0.65, zorder=3)
    for mx in m_xs:
        ax.plot([mx, 31.3], [39.7, 41.9], color=c_iq["fc"], lw=0.8, zorder=3)
    for bx in b_xs:
        _dot(ax, bx, 37.5, color="#555555", r=0.38, z=4)
    for mx in m_xs:
        _dot(ax, mx, 39.7, color="#333333", r=0.40, z=4)
    _dot(ax, 31.3, 41.9, color=c_iq["fc"], r=0.48, z=5)
    ax.text(25.9, 42.0, "Conv1d\n$d{=}1,2$", ha="center", va="center", fontsize=7.5, color="#333333")
    _wire(ax, [(31.3, 42.3), (35.8, 42.3), (35.8, 46.2)], color=c_ir["ec"], lw=0.8)
    ax.text(37.2, 44.2, r"$\Sigma_{s<t}(v_0{+}g_f)$", ha="left", va="center", fontsize=7.5, color=c_ir["ec"])
    _wire(ax, [(32.8, 39.8), (34.8, 39.8)], color="#444444", lw=0.8)
    _rbox(ax, 34.8, 38.1, 3.8, 3.4, fc="#F5F6F8", ec="#333333", lw=0.85, rad=0.2, z=3)
    ax.text(36.7, 39.8, r"$z^{-1}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A1A1A")
    ax.text(42.8, 37.2, r"$\partial h_{t-1}/\partial \tilde{x}_t{=}0$", ha="center", va="center", fontsize=7.5, color="#444444")
    _wire(ax, [(38.6, 39.8), (72.0, 39.8)], color="#555555", lw=0.8, ls="-.", arrow=False)
    ax.text(42.8, 41.3, r"$h_{t-1}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#444444")
    for tap_x in (53.1, 62.4, 71.9):
        _dot(ax, tap_x, 39.8, color="#555555", r=0.33, z=6); _wire(ax, [(tap_x, 39.8), (tap_x, 44.1)], color="#555555", lw=0.75, ls="-.")

    _wire(ax, [(21.4, 40.0), (21.4, 31.3), (22.6, 31.3)], color=c_iq["ec"], lw=0.8, ls="--")
    _rbox(ax, 22.6, 28.1, 10.2, 6.4, fc="white", ec=c_iq["ec"], lw=0.75, ls="--", rad=0.2, z=2)
    qu = np.linspace(0.05, 0.95, 9); qy = 0.5 + 0.42 * np.tanh(3.0 * (qu - 0.5))
    ax.plot(23.4 + 8.6 * qu, 28.7 + 5.1 * qy, color=c_iq["fc"], lw=1.0, zorder=4)
    ax.scatter(23.4 + 8.6 * qu, 28.7 + 5.1 * qy, s=8.5, facecolor="white", edgecolor=c_iq["ec"], linewidths=0.75, zorder=5)
    ax.text(27.7, 26.5, r"$Q_t(u_1{\dots}u_9),\; W_q{=}32$", ha="center", va="center", fontsize=7.5, color=c_iq["ec"])
    _wire(ax, [(32.8, 31.3), (35.4, 31.3)], color=c_iq["ec"], lw=0.85, ls="--"); _junc(ax, 36.8, 31.3, "\u2212", r=1.35, ec=c_iq["ec"])
    _wire(ax, [(31.3, 36.4), (31.3, 34.8), (36.8, 34.8), (36.8, 32.7)], color=c_iq["ec"], lw=0.75, ls="--")
    _wire(ax, [(38.2, 31.3), (47.0, 31.3), (47.0, 47.6)], color=c_iq["ec"], lw=0.85, ls="--")
    ax.add_patch(mpatches.Circle((47.0, 39.8), 0.72, facecolor="white", edgecolor="none", zorder=5))
    ax.plot([46.3, 47.7], [39.8, 39.8], color="#555555", lw=0.8, ls="-.", zorder=6); _dot(ax, 47.0, 47.6, color=c_iq["ec"], r=0.45, z=7)
    ax.text(42.5, 29.6, r"$r_q^{(h)} [K_s{\times}9{\times}3]$", ha="center", va="center", fontsize=7.5, color=c_iq["ec"])

    # 3. Expanded x2 Cauchy-Stokes Volume-Preserving Block
    _rbox(ax, 48.2, 25.7, 37.4, 29.8, fc="#FAFBFD", ec=c_iq["ec"], lw=0.85, ls="--", rad=0.4, z=1)
    ax.text(66.9, 55.5, r"$\times 2$ Cauchy-Stokes Block  ($\det(\partial z_h/\partial r_h) = 1$)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=c_iq["ec"], bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor="none"), zorder=6)
    ops = [
        (49.1, 8.0, "Cayley\nVorticity\n" + r"$Q_0 Q_{\mathrm{dyn}}$", "white", "rot", "Rotate"),
        (58.4, 8.0, "Traceless\nStrain\n" + r"$\mathrm{diag}(e^\eta)$", "white", "strain", r"$\sum\eta_j{=}0$"),
        (67.7, 8.3, "", "white", "shear", "Kick-Drift"),
        (77.2, 7.8, "Inverse\nPullback\n" + r"$Q_0^\top$", "#EDF5FB", "pull", "Aligned"),
    ]
    for idx, (ox, ow, txt, ofc, gmode, glbl) in enumerate(ops):
        _rbox(ax, ox, 44.2, ow, 6.8, fc=ofc, ec=c_iq["ec"], lw=0.9, rad=0.22, z=3)
        if txt:
            ax.text(ox + ow / 2.0, 47.6, txt, ha="center", va="center", fontsize=7.5, fontweight="bold" if idx == 3 else "normal", color=c_iq["ec"] if idx == 3 else "#1A1A1A")
        else:
            ax.text(ox + ow / 2.0, 52.5, "Symplectic Euler", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
            ax.plot([ox + 0.6, ox + ow - 0.6], [49.1, 49.1], color="#333333", lw=0.8, zorder=4)
            ax.plot([ox + 0.6, ox + ow - 0.6], [45.9, 45.9], color="#333333", lw=0.8, zorder=4)
            ax.text(ox + 0.8, 50.0, "$q$", fontsize=7.5, color="#1A1A1A", va="center"); ax.text(ox + 0.8, 45.0, "$p$", fontsize=7.5, color="#1A1A1A", va="center")
            _arr(ax, (ox + 3.2, 49.1), (ox + 3.2, 46.0), color=c_iq["ec"], lw=0.8, z=5)
            _arr(ax, (ox + 5.1, 45.9), (ox + 5.1, 49.0), color=c_iq["ec"], lw=0.8, z=5)
            ax.text(ox + 2.8, 47.5, r"$\nabla V$", ha="right", va="center", fontsize=7.5, color=c_iq["ec"])
            ax.text(ox + 5.5, 47.5, r"$\nabla T$", ha="left", va="center", fontsize=7.5, color=c_iq["ec"])
        if idx < 3:
            _wire(ax, [(ox + ow, 47.6), (ops[idx + 1][0], 47.6)], color=c_iq["ec"], lw=0.9)
        _phase_glyph(ax, ox + ow / 2.0, 35.6, gmode, c_iq["ec"], "#D6E8F6")
        ax.text(ox + ow / 2.0, 31.6, glbl, ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(66.9, 28.9, r"Residual Liouville: $|\log|\det(\partial z_h/\partial r_h)|| \leq 3.6{\times}10^{-6}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_iq["ec"])
    ax.text(66.9, 26.9, r"($h{=}1$: $\det(\partial z_1/\partial \tilde{x}_t){=}1$; boxcar factor $(1{-}1/W_c)^{K_s}$)", ha="center", va="center", fontsize=7.5, color="#334E68")

    # 4. Output Terminal
    _wire(ax, [(85.0, 47.6), (88.0, 47.6)], color="#222222", lw=0.95); _dot(ax, 86.7, 47.6)
    ax.text(86.8, 49.8, r"$z_h$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    _rbox(ax, 88.0, 44.6, 6.0, 6.0, fc="white", ec="#222222", lw=0.85, rad=0.2, z=3)
    ax.text(91.0, 47.6, r"$\max_{h,m}$" + "\n" + r"$|z_k|/\rho_k$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    _wire(ax, [(94.0, 47.6), (95.1, 47.6)])
    _rbox(ax, 95.1, 45.6, 4.4, 4.0, fc="#F0F9F6", ec=c_ir["ec"], lw=0.9, rad=0.45, z=4)
    ax.text(97.3, 47.6, "max", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ir["ec"], zorder=6)
    _wire(ax, [(97.3, 45.6), (97.3, 42.9)], color="#222222", lw=0.9)
    _rbox(ax, 88.2, 37.9, 11.3, 5.0, fc="white", ec="#222222", lw=0.9, rad=0.22, z=3)
    ax.text(93.85, 40.4, "Alarm &\nLocalization", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
    _wire(ax, [(86.7, 47.6), (86.7, 31.8), (88.2, 31.8)], color="#444444", lw=0.85)
    _rbox(ax, 88.2, 28.6, 11.3, 6.4, fc="#F7F8FA", ec="#444444", lw=0.85, rad=0.22, z=3)
    ax.text(93.85, 31.8, "Train Obj.\n" + r"$\mathcal{L}{=}\frac{1}{2}\mathbb{E}\|z\|^2$", ha="center", va="center", fontsize=7.5, color="#1A1A1A")

    # PANEL (b): Compressible Collapse + REAL Normalized 8x8 HAI 22.04 Jacobians
    ax.text(0.4, 23.6, "(b) Volume Collapse vs. Real HAI 22.04 Top-8 Attacked Jacobian Attribution (3-Seed Matched guard=ALL)", fontsize=8.2, fontweight="bold", color="#1A1A1A", va="center")
    for px in (0.6, 34.1, 67.6):
        _rbox(ax, px, 0.7, 31.8, 21.4, fc="white", ec="#CCCCCC", lw=0.7, rad=0.3, z=1)

    ax.text(16.5, 20.5, r"(b1) Compressible Enc. ($\det J \ll 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_ce["ec"])
    cx1, cy1, cx2, cy2 = 7.4, 11.6, 25.0, 11.6
    for cx, cy in ((cx1, cy1), (cx2, cy2)):
        ax.plot([cx - 5.1, cx + 5.1], [cy, cy], color="#CCCCCC", lw=0.6, zorder=2); ax.plot([cx, cx], [cy - 4.9, cy + 4.9], color="#CCCCCC", lw=0.6, zorder=2)
    ax.add_patch(mpatches.Circle((cx1, cy1), 3.2, facecolor="#EFEFEF", edgecolor="#555555", lw=0.85, zorder=3))
    _arr(ax, (cx1, cy1), (cx1, cy1 + 5.5), color=c_ce["fc"], lw=1.3, z=5)
    ax.text(cx1 + 0.9, cy1 + 5.1, r"$\delta e_{k^*}$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=c_ce["ec"])
    _arr(ax, (12.8, cy1), (18.4, cy1), color="#444444", lw=1.0, z=5); ax.text(15.6, cy1 + 1.5, r"$f_\theta$", ha="center", va="center", fontsize=7.6, color="#222222")
    th, ang = np.linspace(0.0, 2.0 * np.pi, 64), np.deg2rad(22.0); u0, v0 = 4.6 * np.cos(th), 0.42 * np.sin(th)
    ax.add_patch(mpatches.Polygon(np.column_stack([cx2 + np.cos(ang) * u0 - np.sin(ang) * v0, cy2 + np.sin(ang) * u0 + np.cos(ang) * v0]), closed=True, facecolor=c_ce["tint"], edgecolor=c_ce["fc"], lw=0.95, zorder=4))
    _arr(ax, (cx2, cy2), (cx2 + 0.65, cy2 + 1.05), color=c_ce["ec"], lw=1.2, z=6)
    ax.text(cx2 + 0.2, cy2 + 3.9, "1D collapse\n(fault crushed)", ha="center", va="center", fontsize=7.5, color=c_ce["ec"])
    ax.text(16.5, 2.7, rf"$\log|\det J|{{=}}{enc_ld:.1f}$  |  $K{{=}}86$ Recall: {enc_rec:.0f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_ce["ec"])

    ax.text(50.0, 20.5, r"(b2) Cauchy-Stokes ($\det J = 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_iq["ec"])
    _jac_matrix(ax, 36.4, 5.1, 12.6, j_cs, (0.0, 0.447, 0.698))
    ax.text(42.7, 3.1, r"HAI Top-8 Sensors ($r$)", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(35.3, 11.4, r"$z$", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(57.8, 14.3, r"Real HAI $8{\times}8$" + "\n" + rf"$60{{\times}}60\; L_{{\mathrm{{off}}}}{{=}}{l_cs:.3f}$" + "\n" + f"({d_cs:.1f}% diag.)", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    ax.plot([51.4, 64.2], [9.4, 9.4], color="#D0D7DE", lw=0.7, zorder=2)
    ax.text(57.8, 5.3, f"HAI Top-3: {t3_cs:.1f}%\n+32s Top-3: {t3_cs32:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_iq["ec"])

    ax.text(83.5, 20.5, r"(b3) NICE Half-Split ($\det J = 1$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=c_nc["ec"])
    _jac_matrix(ax, 69.9, 5.1, 12.6, j_nc, (0.835, 0.369, 0.0))
    ax.text(76.2, 3.1, r"HAI Top-8 Sensors ($r$)", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(68.8, 11.4, r"$z$", ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(91.3, 14.3, r"Real HAI $8{\times}8$" + "\n" + rf"$60{{\times}}60\; L_{{\mathrm{{off}}}}{{=}}{l_nc:.3f}$" + "\n" + rf"({l_nc/l_cs:.0f}$\times$ higher leak)", ha="center", va="center", fontsize=7.5, color="#1A1A1A")
    ax.plot([84.9, 97.7], [9.4, 9.4], color="#E5D5C8", lw=0.7, zorder=2)
    ax.text(91.3, 5.1, f"HAI Top-3: {t3_nc:.1f}%\n({t3_nc - t3_cs:+.1f} pp)\n+32s Top-3: {t3_nc32:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=c_nc["ec"])

    return export_figure(fig, "fig1_incomp_architecture", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 2: Synthetic K={9,38,86} Volume Collapse, 4s/8s Recall & Guard Probe
# ============================================================================
def build_fig2_volume_collapse(scratch_dir: Path | None = None) -> dict[str, Any]:
    ms = load_json("tnnls_r1_math_sensitivity_audit.json")["deliverable_2_directional_sensitivity_and_sweep"]
    mh_probe, fl_probe = load_json("incomp_quantile_mh_audit_probe.json"), load_json("incompressible_flow_audit_probe.json")
    ks, x_k = [9, 38, 86], np.arange(3, dtype=float)
    fig = plt.figure(figsize=(IEEE_W, 2.98))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.00, 1.24, 1.00], wspace=0.31)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # Panel (a): Jacobian Log-Determinant across widths K={9,38,86}
    a_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedEnc_Trained", "UnconstrainedEnc_Untrained")
    ld_series = {a: [float(ms["jacobian_spectra"][f"K={k}"][a]["at_t100"]["logabsdet_J"]) for k in ks] for a in a_arms}
    ax_a.axhline(0.0, color="#444444", lw=0.8, ls=":", zorder=1)
    for arm, vals in ld_series.items():
        st = ARM_STYLE[arm]
        ax_a.plot(x_k, vals, color=st["fc"], marker=st["marker"], ls=st["ls"], lw=1.6, ms=5.0, markeredgecolor=st["ec"], markeredgewidth=0.7, zorder=3)
    ax_a.annotate(r"$|\log|\det J|| \leq 3.6{\times}10^{-6}$" + "\n(exact Liouville)", xy=(1.55, -2.0), xytext=(0.76, -78.0),
                  fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"], arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["IncompQuantile_MH"]["ec"], lw=0.85))
    ax_a.annotate(rf"Tr.: ${ld_series['UnconstrainedEnc_Trained'][-1]:.1f}$" + "\n" + rf"Untr.: ${ld_series['UnconstrainedEnc_Untrained'][-1]:.1f}$",
                  xy=(1.96, ld_series["UnconstrainedEnc_Trained"][-1]), xytext=(-0.18, -242.0),
                  fontsize=7.5, fontweight="bold", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], lw=0.85))
    ax_a.set_xticks(x_k); ax_a.set_xticklabels([f"K={k}" for k in ks]); ax_a.set_xlim(-0.25, 2.30); ax_a.set_ylim(-285.0, 26.0)
    ax_a.set_ylabel(r"$\log|\det J|$"); ax_a.set_xlabel("Channel Width $K$"); ax_a.set_title("(a) Jacobian Log-Determinant")
    style_ax(ax_a, grid_axis="y", minor=True)

    # Panel (b): 4-sigma & 8-sigma Single-Sensor Recall Separation at K=86
    b_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv",
              "UnconstrainedConv_ResOnly", "UnconstrainedMomentConv", "UnconstrainedEnc_Untrained", "UnconstrainedEnc_Trained")
    mh86, enc86 = ms["amplitude_sweep_matched_mh_protocol"]["K=86"], ms["amplitude_sweep_exact_table2_enc_protocol"]["K=86"]
    kap_tr, kap_un = float(ms["jacobian_spectra"]["K=86"]["UnconstrainedEnc_Trained"]["at_t100"]["kappa"]), float(ms["jacobian_spectra"]["K=86"]["UnconstrainedEnc_Untrained"]["at_t100"]["kappa"])
    x_b, bw_b = np.arange(2, dtype=float), 0.095
    offs_b = (np.arange(len(b_arms)) - (len(b_arms) - 1) / 2.0) * bw_b
    for i, arm in enumerate(b_arms):
        st = ARM_STYLE[arm]
        v4 = float(mh86["4.0sigma"][arm]["point_recall"])
        v8 = float(enc86["8.0sigma"][arm]["point_recall"]) if arm in enc86["8.0sigma"] else float(mh86["8.0sigma"][arm]["point_recall"])
        ax_b.bar(x_b + offs_b[i], [v4, v8], width=bw_b * 0.88, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, zorder=3)
    ax_b.text(0.0 + offs_b[1], 0.915, "Flows\n85\u201388%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_b.annotate("Tr.: 3%", xy=(0.0 + offs_b[-1], 0.045), xytext=(0.30, 0.44), ha="center", fontsize=7.5, fontweight="bold",
                  color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], lw=0.8))
    ax_b.text(1.0 + offs_b[2], 1.035, "Flows: 100%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax_b.annotate(rf"Tr.: 10%" + "\n" + rf"$\kappa{{=}}{kap_tr/1e6:.2f}$M" + "\n" + rf"({kap_tr/kap_un:.0f}$\times$)",
                  xy=(1.0 + offs_b[-1], 0.115), xytext=(1.60, 0.40), ha="center", fontsize=7.5, fontweight="bold",
                  color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], arrowprops=dict(arrowstyle="-|>", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"], lw=0.8))
    ax_b.set_xticks(x_b); ax_b.set_xticklabels([r"$4\sigma$ Spike" + "\n($K{=}86$)", r"$8\sigma$ Spike" + "\n($K{=}86$)"])
    ax_b.set_xlim(-0.48, 1.88); ax_b.set_ylim(0.0, 1.24)
    ax_b.set_ylabel("Point Recall (cal0.005)"); ax_b.set_xlabel("Single-Sensor Amplitude"); ax_b.set_title(r"(b) $4\sigma$ & $8\sigma$ Recall Separation")
    style_ax(ax_b, grid_axis="y", minor=True)

    # Panel (c): Deterministic Constant-Channel Guard Probe (0 -> 1)
    c_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly", "UnconstrainedEnc_Trained")
    scens = [("flip_12step", "12-step\nFlip"), ("flip_200step", "200-step\nFlip")]
    x_s, bw_c = np.arange(2, dtype=float), 0.108
    offs_c = (np.arange(len(c_arms)) - (len(c_arms) - 1) / 2.0) * bw_c
    for i, arm in enumerate(c_arms):
        st = ARM_STYLE[arm]
        vals = [float((fl_probe if arm == "UnconstrainedEnc_Trained" else mh_probe)["const_channel_0to1_flip"][sk][arm]["point_recall"]) for sk, _ in scens]
        ax_c.bar(x_s + offs_c[i], vals, width=bw_c * 0.90, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.7, zorder=3)
    for gx in (0.0, 1.0):
        ax_c.text(gx - 0.19, 1.03, "Guard\n1.00", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
        ax_c.text(gx + 0.19, 0.06, "No guard\n" + r"$\leq 0.02$", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["UnconstrainedEnc_Trained"]["ec"])
    ax_c.set_xticks(x_s); ax_c.set_xticklabels([lbl for _, lbl in scens]); ax_c.set_ylim(0.0, 1.24)
    ax_c.set_ylabel("Point Recall (cal0.005)"); ax_c.set_xlabel("Constant-Channel Probe ($K{=}86$)"); ax_c.set_title(r"(c) Deterministic Guard Probe ($0{\to}1$)")
    style_ax(ax_c, grid_axis="y", minor=True)

    leg_arms = ("IncompQuantile_MH", "IncompRaw_MH", "AdditiveNICE_Quantile_MH", "UnconstrainedEnc_Trained",
                "UnconstrainedQuantileConv", "UnconstrainedMomentConv", "UnconstrainedConv_ResOnly", "UnconstrainedEnc_Untrained")
    fig.legend(handles=_arm_handles(leg_arms), loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=4, frameon=False, handlelength=1.4, columnspacing=0.95, handletextpad=0.4)
    fig.subplots_adjust(top=0.785, bottom=0.195, left=0.078, right=0.992)
    return export_figure(fig, "fig2_volume_collapse_audit", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 3: 3-Seed Guard=ALL HAI 22.04 Detection, External Baselines & Localization
# ============================================================================
def _hai_det_stats(csv_name: str, arms: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(REPORTS / csv_name)
    df = df[(df["guard_mode"] == "ALL") & (df["rule"] == "cal0.005") & (df["arm"].isin(arms))]
    p51 = df[df["stream"] == "HAI_22_04:pooled_51"].groupby("arm")[["vus_pr", "f1"]].agg(["mean", "std"]).fillna(0.0)
    f3 = df[df["stream"].isin(["HAI_22_04:test2", "HAI_22_04:test3", "HAI_22_04:test4"])].groupby(["arm", "seed"])[["vus_pr", "f1"]].mean().reset_index()
    return p51, f3.groupby("arm")[["vus_pr", "f1"]].agg(["mean", "std"]).fillna(0.0)


def _hai_loc_stats(csv_name: str) -> pd.DataFrame:
    df = pd.read_csv(REPORTS / csv_name)
    agg = df[df["guard_mode"] == "ALL"].groupby(["arm", "seed"])[["w_full_top3", "w_plus32_alarm_top3"]].mean().reset_index()
    return agg.groupby("arm")[["w_full_top3", "w_plus32_alarm_top3"]].agg(["mean", "std"]).fillna(0.0)


def build_fig3_hai234(scratch_dir: Path | None = None) -> dict[str, Any]:
    p_int, f3_int = _hai_det_stats("tnnls_r1_hai234_guard_parity_results.csv", ARM_ORDER)
    p_ext, f3_ext = _hai_det_stats("tnnls_r1_external_baselines_hai234.csv", EXT_DET_ORDER)
    p_all, f3_all = pd.concat([p_int, p_ext]), pd.concat([f3_int, f3_ext])
    loc_int, loc_ext = _hai_loc_stats("tnnls_r1_hai234_guard_parity_loc.csv"), _hai_loc_stats("tnnls_r1_external_baselines_hai234_loc.csv")
    hai_sum, geo_sum = load_json("tnnls_r1_hai234_guard_parity_summary.json"), load_json("tnnls_r1_hai234_geometry_ablation.json")

    fig = plt.figure(figsize=(IEEE_W, 3.64))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.05], wspace=0.40)
    ax_det, ax_loc = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # Panel (a): HAI 22.04 Detection (Pooled VUS-PR, 3-File VUS-PR, 3-File F1)
    det_arms = ARM_ORDER + EXT_DET_ORDER
    groups = [("Pooled\nVUS-PR", p_all, "vus_pr"), ("3-File\nVUS-PR", f3_all, "vus_pr"), ("3-File\nF1", f3_all, "f1")]
    x_g, bw = np.arange(len(groups), dtype=float), 0.084
    raw_offs = np.arange(len(det_arms), dtype=float) * bw; raw_offs[len(ARM_ORDER):] += 0.036
    offs = raw_offs - raw_offs.mean()

    for i, arm in enumerate(det_arms):
        st = ARM_STYLE[arm]
        means = [float(tbl.loc[arm, (m, "mean")]) for _, tbl, m in groups]
        stds = [float(tbl.loc[arm, (m, "std")]) for _, tbl, m in groups]
        ax_det.bar(x_g + offs[i], means, width=bw * 0.88, yerr=stds, capsize=1.2, color=st["fc"], edgecolor=st["ec"],
                   hatch=st["hatch"], linewidth=0.6, error_kw=dict(ecolor="#222222", lw=0.65, capthick=0.65), zorder=3)
    for gx, (_, tbl, m) in enumerate(groups):
        v_ir, s_ir = float(tbl.loc["IncompRaw_MH", (m, "mean")]), float(tbl.loc["IncompRaw_MH", (m, "std")])
        ax_det.text(gx + offs[1], v_ir + s_ir + 0.012, f"{v_ir:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompRaw_MH"]["ec"])
        best_ext = max(EXT_DET_ORDER, key=lambda a: float(tbl.loc[a, (m, "mean")]))
        bi = det_arms.index(best_ext)
        v_be, s_be = float(tbl.loc[best_ext, (m, "mean")]), float(tbl.loc[best_ext, (m, "std")])
        x_lbl = gx + offs[bi] + (0.065 if bi == 6 else 0.0)
        ax_det.text(x_lbl, v_be + s_be + 0.012, f"{v_be:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE[best_ext]["ec"])
    ax_det.set_xticks(x_g); ax_det.set_xticklabels([g[0] for g in groups]); ax_det.set_xlim(-0.52, 2.55); ax_det.set_ylim(0.0, 0.645)
    ax_det.set_ylabel("Score (cal0.005, guard=ALL)"); ax_det.set_xlabel("Untouched HAI test2..4 Detection Metric")
    ax_det.set_title("(a) HAI 22.04 Detection vs. Baselines", pad=20)
    ax_det.text(0.5, 1.032, "Left 6: Internal Arms   |   Right 3: External Baselines", transform=ax_det.transAxes, ha="center", va="bottom", fontsize=7.5, color="#444444")
    style_ax(ax_det, grid_axis="y", minor=True)

    # Panel (b): 51-Attack Localization (Full-Window Top-3 & Causal +32s Top-3) + L_off(J)
    jl_seed = hai_sum["jacobian_leakage"]["seed_mean"]
    fn_win = geo_sum["guard_modes"]["ALL"]["localization_51"]["Orthogonally_Framed_NICE"]["windows"]
    fn_loff = float(geo_sum["variant_meta"]["Orthogonally_Framed_NICE"]["jacobian_nominal_64"]["L_off_mean"])
    loc_order = ("IncompQuantile_MH", "Orthogonally_Framed_NICE", "IncompRaw_MH", "UnconstrainedConv_ResOnly",
                 "UnconstrainedMomentConv", "UnconstrainedQuantileConv", "Conditional_RealNVP", "AdditiveNICE_Quantile_MH")
    loc_rows: list[tuple[str, float, float, float, float, float | None]] = []
    for arm in loc_order:
        if arm == "Orthogonally_Framed_NICE":
            loc_rows.append((arm, 100.0 * float(fn_win["w_full"]["top3_hit"]), 0.0, 100.0 * float(fn_win["w_plus32_alarm"]["top3_hit"]), 0.0, fn_loff))
        elif arm in loc_ext.index:
            loc_rows.append((arm, 100.0 * float(loc_ext.loc[arm, ("w_full_top3", "mean")]), 100.0 * float(loc_ext.loc[arm, ("w_full_top3", "std")]),
                             100.0 * float(loc_ext.loc[arm, ("w_plus32_alarm_top3", "mean")]), 100.0 * float(loc_ext.loc[arm, ("w_plus32_alarm_top3", "std")]), None))
        else:
            lo = float(jl_seed[arm]["nominal_64"]["L_off_mean"]) if arm in jl_seed else None
            loc_rows.append((arm, 100.0 * float(loc_int.loc[arm, ("w_full_top3", "mean")]), 100.0 * float(loc_int.loc[arm, ("w_full_top3", "std")]),
                             100.0 * float(loc_int.loc[arm, ("w_plus32_alarm_top3", "mean")]), 100.0 * float(loc_int.loc[arm, ("w_plus32_alarm_top3", "std")]), lo))

    y_pos, bh = np.arange(len(loc_rows), dtype=float)[::-1], 0.34
    for yi, (arm, mf, sf, mc, sc, loff) in zip(y_pos, loc_rows):
        st = ARM_STYLE[arm]
        ax_loc.barh(yi + bh / 2.0, mf, height=bh * 0.92, xerr=sf if sf > 0 else None, capsize=1.3, color=st["fc"], edgecolor=st["ec"], linewidth=0.65, error_kw=dict(ecolor="#222222", lw=0.65, capthick=0.65), zorder=3)
        ax_loc.barh(yi - bh / 2.0, mc, height=bh * 0.92, xerr=sc if sc > 0 else None, capsize=1.3, color=st["tint"], edgecolor=st["ec"], hatch="///", linewidth=0.65, error_kw=dict(ecolor="#222222", lw=0.65, capthick=0.65), zorder=3)
        if loff is not None:
            ax_loc.text(68.2, yi, rf"$L_{{\mathrm{{off}}}}{{=}}{loff:.3f}$", ha="left", va="center", fontsize=7.5, fontweight="bold", color=st["ec"])
        else:
            ax_loc.text(68.2, yi, f"{mf:.1f} / {mc:.1f}%", ha="left", va="center", fontsize=7.5, color="#444444")

    ax_loc.axvline(66.5, color="#D8DCE0", lw=0.65, ls=":", zorder=1)
    ax_loc.text(68.2, 7.68, r"$L_{\mathrm{off}}$ / Top-3", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#333333")
    ax_loc.set_yticks(y_pos); ax_loc.set_yticklabels([ARM_STYLE[r[0]]["label"] for r in loc_rows])
    ax_loc.set_xlim(0.0, 90.0); ax_loc.set_ylim(-0.62, 8.02)
    style_ax(ax_loc, grid_axis="x", minor=False)
    ax_loc.set_xticks([0, 20, 40, 60]); ax_loc.set_xticks([10, 30, 50], minor=True)
    ax_loc.grid(True, which="minor", axis="x", ls="-", lw=0.3, alpha=0.12, color="#666666")
    ax_loc.spines["bottom"].set_bounds(0, 65); ax_loc.spines["left"].set_bounds(-0.62, 7.45)
    ax_loc.set_xlabel("Top-3 Accuracy (%)  [\u2020: seed-42 ablation]")
    ax_loc.set_title("(b) 51-Attack Localization & Leakage", pad=20)
    loc_key = [mpatches.Patch(facecolor="#555555", edgecolor="#222222", linewidth=0.7, label="Full-Window Top-3"),
               mpatches.Patch(facecolor="#E2E2E2", edgecolor="#222222", hatch="///", linewidth=0.7, label="Causal +32s Top-3")]
    ax_loc.legend(handles=loc_key, loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2, frameon=False, handlelength=1.25, columnspacing=0.9, handletextpad=0.35)

    fig.legend(handles=_arm_handles(det_arms), loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, frameon=False, columnspacing=0.85, handlelength=1.25, handletextpad=0.35)
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.075, right=0.992)
    return export_figure(fig, "fig3_hai234_detection_localization", scratch_dir=scratch_dir)


# ============================================================================
# FIGURE 4: Matched guard=ALL Main-118 + Holdout-131 Generalization
# ============================================================================
def _by_arm(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["arm"]): r for r in rows}


def _plot_fpr_panel(ax: plt.Axes, overall: dict[str, dict[str, Any]], title: str) -> None:
    x_f, fprs = np.arange(len(ARM_ORDER), dtype=float), [100.0 * float(overall[a]["hold_fpr"]) for a in ARM_ORDER]
    y_top = max(max(fprs) * 1.48, 1.85) if max(fprs) < 2.5 else max(max(fprs) * 1.32, 3.0)
    for i, arm in enumerate(ARM_ORDER):
        st = ARM_STYLE[arm]
        ax.bar(x_f[i], fprs[i], width=0.68, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.75, zorder=3)
        ax.text(x_f[i], fprs[i] + y_top * 0.02, f"{fprs[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=st["ec"])
    ax.axhline(0.5, color="#444444", lw=0.85, ls="--", zorder=2); ax.axvline(2.5, color="#888888", lw=0.8, ls=":", zorder=2)
    ax.text(1.0, y_top * 0.94, r"$\det J{=}1$ flows", ha="center", va="top", fontsize=7.5, fontweight="bold", color=ARM_STYLE["IncompQuantile_MH"]["ec"])
    ax.text(4.0, y_top * 0.94, "Unconstrained", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#444444")
    ax.set_xticks(x_f); ax.set_xticklabels([ARM_STYLE[a]["abbr"] for a in ARM_ORDER]); ax.set_ylim(0.0, y_top)
    ax.set_ylabel("Holdout FPR (%)"); ax.set_title(title)
    style_ax(ax, grid_axis="y", minor=True)


def _plot_grouped_bars(ax: plt.Axes, groups: Sequence[tuple[str, dict[str, dict[str, Any]], str]], ylabel: str, title: str, y_min: float | None = None, pad_hi: float = 0.055) -> None:
    x_g, bw = np.arange(len(groups), dtype=float), (0.132 if len(groups) <= 2 else 0.128)
    offs, vals_all = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * bw, []
    for i, arm in enumerate(ARM_ORDER):
        st, vals = ARM_STYLE[arm], [float(tbl[arm][m]) for _, tbl, m in groups]
        vals_all.extend(vals)
        ax.bar(x_g + offs[i], vals, width=bw * 0.88, color=st["fc"], edgecolor=st["ec"], hatch=st["hatch"], linewidth=0.65, zorder=3)
    for gx, (_, tbl, m) in enumerate(groups):
        bi = int(np.argmax([float(tbl[a][m]) for a in ARM_ORDER]))
        ba, bv = ARM_ORDER[bi], float(tbl[ARM_ORDER[bi]][m])
        ax.text(gx + offs[bi], bv + max(vals_all) * 0.018, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ARM_STYLE[ba]["ec"])
    ax.set_xticks(x_g); ax.set_xticklabels([lbl for lbl, _, _ in groups]); ax.set_xlim(-0.56, len(groups) - 0.44)
    ax.set_ylim(0.0 if y_min is None else y_min, max(vals_all) + pad_hi); ax.set_ylabel(ylabel); ax.set_title(title)
    style_ax(ax, grid_axis="y", minor=True)


def build_fig4_generalization(include_holdout: bool = True, scratch_dir: Path | None = None) -> dict[str, Any]:
    m_all = load_json("tnnls_r1_main118_guard_parity_summary.json")["full_118_cohorts"]["ALL"]["standard_summary"]
    h_all = load_json("tnnls_r1_holdout131_guard_parity_summary.json")["full_131_summaries"]["ALL"] if include_holdout else None
    m_cal = m_all["rules"]["cal0.005"]; m_ov, m_mac = _by_arm(m_cal["overall_stream_mean"]), _by_arm(m_cal["macro9_dataset_mean"])
    n_rows = 2 if h_all is not None else 1
    fig = plt.figure(figsize=(IEEE_W, 4.46 if n_rows == 2 else 2.75))
    gs = gridspec.GridSpec(n_rows, 3, width_ratios=[1.08, 1.04, 1.12], wspace=0.31, hspace=0.52)

    _plot_fpr_panel(fig.add_subplot(gs[0, 0]), m_ov, "(a) Main-118: Holdout FPR")
    _plot_grouped_bars(fig.add_subplot(gs[0, 1]), [("Stream Mean\n(n=118)", m_ov, "vus_pr"), ("Dataset Macro\n(9 datasets)", m_mac, "vus_pr")], "VUS-PR", "(b) Main-118: Macro VUS-PR", 0.22, 0.052)
    strata = [("K<=10", r"$K{\leq}10$"), ("11<=K<=35", r"$11{\leq}K{\leq}35$"), ("K>=36", r"$K{\geq}36$")]
    m_wg = [(f"{lbl}\n(n={int(m_cal['width_strata'][k]['n_streams'])})", _by_arm(m_cal["width_strata"][k]["means"]), "vus_pr") for k, lbl in strata]
    _plot_grouped_bars(fig.add_subplot(gs[0, 2]), m_wg, "VUS-PR", "(c) Main-118: Width Strata", 0.0, 0.068)

    if h_all is not None:
        h_cal = h_all["rules"]["cal0.005"]; h_ov, h_mac = _by_arm(h_cal["overall_stream_mean"]), _by_arm(h_cal["macro3_dataset_mean"])
        _plot_fpr_panel(fig.add_subplot(gs[1, 0]), h_ov, "(d) Holdout-131: Holdout FPR")
        _plot_grouped_bars(fig.add_subplot(gs[1, 1]), [("Stream\nVUS-PR", h_ov, "vus_pr"), ("Macro-3\nVUS-PR", h_mac, "vus_pr"), ("Stream\npA@1", h_ov, "pA@1")], "Score (cal0.005)", "(e) Holdout-131: VUS-PR & pA@1", 0.25, 0.095)
        per_ds = {ds: _by_arm([r for r in h_cal["per_dataset"] if r["dataset"] == ds]) for ds in ("MITDB", "SVDB", "cicids")}
        _plot_grouped_bars(fig.add_subplot(gs[1, 2]), [("MITDB\n(ECG, 47)", per_ds["MITDB"], "vus_pr"), ("SVDB\n(ECG, 78)", per_ds["SVDB"], "vus_pr"), ("CICIDS\n(K=72, 6)", per_ds["cicids"], "vus_pr")], "VUS-PR", "(f) Holdout-131: ECG & CICIDS", 0.25, 0.068)

    fig.legend(handles=_arm_handles(ARM_ORDER), loc="upper center", bbox_to_anchor=(0.5, 1.032 if n_rows == 2 else 1.08), ncol=3, frameon=False, columnspacing=1.4, handlelength=1.4, handletextpad=0.45)
    fig.subplots_adjust(top=0.885 if n_rows == 2 else 0.79, bottom=0.095 if n_rows == 2 else 0.14, left=0.075, right=0.992)
    return {**export_figure(fig, "fig4_main118_holdout131_generalization", scratch_dir=scratch_dir), "has_holdout131": h_all is not None}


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
