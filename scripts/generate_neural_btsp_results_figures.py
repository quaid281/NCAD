#!/usr/bin/env python3
"""Generate publication-grade 100% pure-vector results figures for NeuralBTSP.

Exports tight, zero-side-whitespace IEEE `.svg` and `.pdf` figures into
`paper/BTSP Inspired NN/figures/` following Dr. Andrey Churkin's Principles of
Beautiful Figures (`ieee_vector_style.py`):
  - Fig. 2 (full-width 7.16 in): `scale_frontier.{svg,pdf}`
      Two-panel pAUC@5% vs. Test FPR (%) frontier: (a) Main-118 (n=118)
      and (b) Tuning-Excluded-131 (n=131), matching Table II verbatim.
  - Fig. 3 (full-width 7.16 in): `real_plant_traces.{svg,pdf}`
      (a) Real slow-ramp fault absorbed on GHL plant (heater temp. + score).
      (b) Real 86-sensor SCADA attack detected on HAI 22.04 (Frozen vs. CA).
  - Fig. 4 (full-width 7.16 in): `aba_regime_switching.{svg,pdf}`
      Controlled A->B->C->A->B->Fault stability-plasticity contrast (trajectory +
      matched Ret.-A vs. Ret.-B first-100-step bursts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STYLE_DIR = ROOT / ".agents" / "skills" / "beautiful-research-figures" / "scripts"
if str(STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(STYLE_DIR))

from ieee_vector_style import (  # noqa: E402
    CHURKIN_NEUTRAL_LINE,
    CHURKIN_PURPLE_TEAL_EDGES,
    CHURKIN_PURPLE_TEAL_FILLS,
    SUNSET_LOW_PLATEAU,
    SUNSET_RAMP,
    apply_churkin_style,
    enforce_outside_legends,
    style_subtle_grid,
    vectorize_figure_collections,
)

FIG_DIR = ROOT / "paper" / "BTSP Inspired NN" / "figures"
IEEE_COL_W = 3.50
IEEE_FULL_W = 7.16


def _load_scale_summary() -> dict[str, Any]:
    with open(ROOT / "reports" / "nbtsp_scale_audit_summary.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _apply_ieee_style() -> None:
    """Apply Churkin pure-vector rcParams calibrated for 1:1 IEEE print."""
    apply_churkin_style(font_family="Arial", font_size=8.0, keep_svg_text_editable=True)
    plt.rcParams.update(
        {
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.9,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "axes.labelpad": 2.6,
        }
    )


def _place_tight_top_legend(
    ax: plt.Axes,
    ncol: int,
    y_anchor: float = 1.015,
    x_anchor: float = 0.5,
    columnspacing: float = 0.80,
    handletextpad: float = 0.30,
    handlelength: float = 1.35,
    fontsize: float | None = None,
) -> plt.Legend:
    """Place a strictly external frameless horizontal legend tightly above axes."""
    handles, labels = ax.get_legend_handles_labels()
    kw: dict[str, Any] = {
        "loc": "lower center",
        "bbox_to_anchor": (x_anchor, y_anchor),
        "ncol": ncol,
        "frameon": False,
        "borderaxespad": 0.0,
        "borderpad": 0.08,
        "labelspacing": 0.20,
        "columnspacing": columnspacing,
        "handletextpad": handletextpad,
        "handlelength": handlelength,
    }
    if fontsize is not None:
        kw["fontsize"] = fontsize
    leg = ax.legend(handles, labels, **kw)
    leg._outside_anchor = (x_anchor, y_anchor)  # type: ignore[attr-defined]
    return leg


def _save_tight_fig_bundle(fig: plt.Figure, name: str, preview_dir: Path | None = None) -> None:
    """Save tightly cropped pure-vector SVG & PDF with external-legend enforcement."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vectorize_figure_collections(fig)
    relocated = enforce_outside_legends(fig)
    if relocated > 0:
        raise RuntimeError(f"Unexpected interior legend relocation ({relocated}) in {name}.")
    facecolor = fig.get_facecolor()
    for ext in ("svg", "pdf"):
        fig.savefig(
            FIG_DIR / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.01,
            facecolor=facecolor,
        )
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            preview_dir / f"{name}.png",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.01,
            facecolor=facecolor,
        )


def _extract_scaled_ca_points(suite: str) -> list[tuple[str, float, float]]:
    """Load 3-seed `{42, 123, 456}` stream-mean points for CA, Delta-Rule Control, and NLMS."""
    lbl_map = {
        "CA_NeuralBTSP_V2": "CA-NeuralBTSP",
        "NeuralDeltaFWP": "Delta-Rule Control",
        "OnlineLOO_NLMS": "Online LOO NLMS",
    }
    cols = ["suite", "stream", "seed", "arm", "test_fpr", "exact_pauc_05"]
    csv_s42 = ROOT / "reports" / f"ca_neural_btsp_v2_{suite}_real.csv"
    df1 = pd.read_csv(csv_s42)
    df1 = df1[df1["seed"] == 42].copy() if "seed" in df1.columns else df1.assign(seed=42)
    df1["suite"] = suite
    frames = [df1[cols]]

    r2_csv = ROOT / "reports" / "tnnls_r2_multiseed_scale.csv"
    if r2_csv.exists():
        df_r2 = pd.read_csv(r2_csv)
        sub = df_r2[df_r2["suite"] == suite]
        if not sub.empty and set(cols).issubset(sub.columns):
            frames.append(sub[cols])

    comb = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["suite", "stream", "seed", "arm"]
    )
    per_stream = comb.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True)
    m = per_stream.groupby("arm").mean(numeric_only=True)
    return [
        (lbl_map[k], 100.0 * float(m.loc[k, "test_fpr"]), float(m.loc[k, "exact_pauc_05"]))
        for k in ("CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS")
        if k in m.index
    ]


def build_fig2_scale_frontier(preview_dir: Path | None = None) -> None:
    """Create Fig. 2 (full-width 7.16 in, two panels): Main-118 & TE-131 Test FPR vs pAUC@5%."""
    aud = _load_scale_summary()

    def _extract_rows(suite: str, keep: dict[str, str]) -> list[tuple[str, float, float]]:
        rows = aud[suite]["standalone_overall"] + aud[suite]["baselines_overall"]
        out: list[tuple[str, float, float]] = []
        for r in rows:
            nm = r.get("arm") or r.get("model")
            if nm in keep:
                out.append((keep[nm], 100.0 * float(r["test_fpr"]), float(r["exact_pauc_05"])))
        return out

    a118_keep = {
        "NeuralBTSP_Standalone": "NeuralBTSP",
        "NeuralBTSP_NoPlast_Standalone": "NeuralBTSP (No Plast.)",
        "NCAD": "NCAD",
        "DCdetector": "DCdetector",
        "PCA-LinPred-LN": "PCA-LinPred",
        "AnomalyTransformer": "Anomaly Transf.",
        "TimesNet": "TimesNet",
        "CATCH": "CATCH",
        "TranAD": "TranAD",
    }
    p131_keep = {
        "NeuralBTSP_Standalone": "NeuralBTSP",
        "NeuralBTSP_NoPlast_Standalone": "NeuralBTSP (No Plast.)",
        "NCAD": "NCAD",
        "CATCH": "CATCH",
        "PCA-LinPred-LN": "PCA-LinPred",
    }
    pts_a = _extract_rows("archive118", a118_keep) + _extract_scaled_ca_points("archive118")
    tn_causal_csv = ROOT / "reports" / "tnnls_r5_timesnet_causal_archive118.csv"
    if tn_causal_csv.exists():
        tn_df = pd.read_csv(tn_causal_csv)
        if not tn_df.empty and tn_df["stream"].nunique() == 118:
            tn_s = tn_df.groupby("stream", as_index=False).mean(numeric_only=True)
            pts_a = [
                ("TimesNet", 100.0 * float(tn_s["test_fpr"].mean()), float(tn_s["exact_pauc_05"].mean()))
                if lbl == "TimesNet"
                else (lbl, x, y)
                for lbl, x, y in pts_a
            ]
    t3_m118_csv = ROOT / "reports" / "btsp_t3_nbtsp_sigmoid_main118.csv"
    if t3_m118_csv.exists():
        t3_m118 = pd.read_csv(t3_m118_csv)
        if not t3_m118.empty and t3_m118["stream"].nunique() == 118:
            m118_s = t3_m118.groupby("stream", as_index=False).mean(numeric_only=True)
            pts_a = [
                ("NeuralBTSP", 100.0 * float(m118_s["test_fpr"].mean()), float(m118_s["exact_pauc_05"].mean()))
                if lbl == "NeuralBTSP"
                else (lbl, x, y)
                for lbl, x, y in pts_a
            ]
    pts_p = _extract_rows("prospective131", p131_keep) + _extract_scaled_ca_points("prospective131")
    t3_te131_csv = ROOT / "reports" / "btsp_t3_nbtsp_sigmoid_te131.csv"
    if t3_te131_csv.exists():
        t3_te131 = pd.read_csv(t3_te131_csv)
        if not t3_te131.empty and t3_te131["stream"].nunique() == 131:
            te131_s = t3_te131.groupby("stream", as_index=False).mean(numeric_only=True)
            pts_p = [
                ("NeuralBTSP", 100.0 * float(te131_s["test_fpr"].mean()), float(te131_s["exact_pauc_05"].mean()))
                if lbl == "NeuralBTSP"
                else (lbl, x, y)
                for lbl, x, y in pts_p
            ]

    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_FULL_W, 1.78), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.992, top=0.798, bottom=0.205, wspace=0.068)

    def _style_for(lbl: str) -> tuple[str, str, str, float, int]:
        if lbl == "CA-NeuralBTSP":
            return CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0], "*", 88, 6
        if lbl == "NeuralBTSP":
            return CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0], "o", 40, 5
        if lbl in {"Delta-Rule Control", "Online LOO NLMS"}:
            return SUNSET_RAMP[2], SUNSET_LOW_PLATEAU, "^", 38, 4
        if "No Plast." in lbl:
            return CHURKIN_PURPLE_TEAL_FILLS[2], CHURKIN_PURPLE_TEAL_EDGES[2], "s", 34, 4
        return "#b8b8b8", "#4e4e4e", "o", 28, 3

    def _plot_panel(
        ax: plt.Axes,
        pts: list[tuple[str, float, float]],
        pos_map: dict[str, tuple[float, float, str]],
        chance_y: float,
        chance_x: float,
        chance_ha: str,
        xlim: tuple[float, float],
        xticks: list[float],
        xticklabels: list[str],
        title: str,
    ) -> None:
        style_subtle_grid(ax, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
        ax.axhline(chance_y, color="#666666", ls="--", lw=0.85, zorder=2)
        ax.text(
            chance_x,
            chance_y + 0.016,
            f"Analytical chance ({chance_y:.3f})",
            ha=chance_ha,
            va="bottom",
            fontsize=6.3,
            style="italic",
            color="#4a4a4a",
            zorder=2,
        )
        for lbl, x, y in pts:
            fc, ec, mk, sz, zo = _style_for(lbl)
            ax.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.85, zorder=zo, label="_nolegend_")
            tx, ty, ha = pos_map[lbl]
            disp_lbl = "No Plast." if "No Plast." in lbl else lbl
            fw = "bold" if lbl in {"CA-NeuralBTSP", "NeuralBTSP"} else "normal"
            col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl in {"CA-NeuralBTSP", "NeuralBTSP"} else "#222222"
            ax.annotate(
                disp_lbl,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=6.5,
                fontweight=fw,
                color=col,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55, "shrinkA": 1.2, "shrinkB": 3.0},
                zorder=7,
            )
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(0.24, 1.035)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Test FPR (%, log scale, lower is better)")
        ax.set_title(title, pad=5)

    a_pos = {
        "CA-NeuralBTSP": (6.6, 0.938, "left"),
        "NeuralBTSP": (7.8, 0.850, "left"),
        "Delta-Rule Control": (2.35, 0.975, "left"),
        "Online LOO NLMS": (1.28, 0.715, "left"),
        "NeuralBTSP (No Plast.)": (18.0, 0.648, "center"),
        "NCAD": (5.2, 0.597, "left"),
        "DCdetector": (13.6, 0.495, "left"),
        "PCA-LinPred": (3.85, 0.422, "right"),
        "Anomaly Transf.": (14.2, 0.355, "right"),
        "CATCH": (18.5, 0.275, "right"),
        "TranAD": (32.0, 0.485, "center"),
        "TimesNet": (61.5, 0.390, "right"),
    }
    p_pos = {
        "CA-NeuralBTSP": (0.39, 0.970, "left"),
        "NeuralBTSP": (1.42, 0.975, "left"),
        "Delta-Rule Control": (1.58, 0.892, "left"),
        "Online LOO NLMS": (0.39, 0.708, "left"),
        "NeuralBTSP (No Plast.)": (2.30, 0.805, "left"),
        "NCAD": (1.60, 0.665, "left"),
        "PCA-LinPred": (3.65, 0.513, "left"),
        "CATCH": (10.67, 0.435, "center"),
    }

    _plot_panel(
        ax1,
        pts_a,
        a_pos,
        chance_y=0.772,
        chance_x=58.0,
        chance_ha="right",
        xlim=(1.15, 65.0),
        xticks=[2, 5, 10, 20, 40],
        xticklabels=["2%", "5%", "10%", "20%", "40%"],
        title="(a) Main-118 (n = 118 streams)",
    )
    _plot_panel(
        ax2,
        pts_p,
        p_pos,
        chance_y=0.853,
        chance_x=18.2,
        chance_ha="right",
        xlim=(0.35, 19.5),
        xticks=[0.5, 1, 2, 5, 10],
        xticklabels=["0.5%", "1%", "2%", "5%", "10%"],
        title="(b) Tuning-Excluded-131 (n = 131 streams)",
    )
    ax1.set_ylabel("Event-Ranking pAUC@5%")

    leg_handles = [
        ax1.scatter([], [], s=76, marker="*", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.85),
        ax1.scatter([], [], s=34, marker="o", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.85),
        ax1.scatter([], [], s=34, marker="^", facecolor=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, lw=0.85),
        ax1.scatter([], [], s=30, marker="s", facecolor=CHURKIN_PURPLE_TEAL_FILLS[2], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2], lw=0.85),
        ax1.scatter([], [], s=28, marker="o", facecolor="#b8b8b8", edgecolor="#4e4e4e", lw=0.85),
    ]
    leg_labels = [
        "CA-NeuralBTSP",
        "NeuralBTSP",
        "Adaptive Controls (Delta-Rule / NLMS)",
        "Frozen Ablation (No Plast.)",
        "Static Baselines",
    ]
    leg = fig.legend(
        leg_handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=5,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=0.72,
        handletextpad=0.22,
        fontsize=6.8,
    )
    leg._outside_anchor = (0.52, 0.995)  # type: ignore[attr-defined]

    _save_tight_fig_bundle(fig, "scale_frontier", preview_dir=preview_dir)
    plt.close(fig)


def build_fig3_real_plant_traces(preview_dir: Path | None = None) -> None:
    """Create Fig. 3 (full-width 7.16 in): real GHL slow-ramp absorption + HAI plant attack."""
    data = json.loads((ROOT / "reports" / "btsp_fig3_real_traces.json").read_text(encoding="utf-8"))
    ghl = data["ghl"]
    hai = data["hai"]

    tg = np.asarray(ghl["t_rel"], dtype=float)
    mg = (tg >= -200.0) & (tg <= 940.0)
    tg = tg[mg]
    y_true = np.asarray(ghl["y_true"], dtype=float)[mg]
    y_frz = np.asarray(ghl["y_frozen"], dtype=float)[mg]
    y_adp = np.asarray(ghl["y_adapted"], dtype=float)[mg]
    # Exact blended prediction matching CA-NeuralBTSP's scored residual d_eff
    d_st = y_true - y_frz
    d_pl = y_true - y_adp
    z_mix = np.clip(6.0 * (d_st * d_st - d_pl * d_pl), -40.0, 40.0)
    mix_g = 1.0 / (1.0 + np.exp(-z_mix))
    y_eff = (1.0 - mix_g) * y_frz + mix_g * y_adp
    r_ca_g = np.asarray(ghl["ratio_ca"], dtype=float)[mg]
    r_frz_g = np.asarray(ghl["ratio_frozen"], dtype=float)[mg]
    g_dur = float(ghl["fault_dur"])

    th = np.asarray(hai["t_rel"], dtype=float)
    mh = (th >= -140.0) & (th <= float(hai["attack_dur"]) + 140.0)
    th = th[mh]
    r_frz_h = np.asarray(hai["ratio_frozen"], dtype=float)[mh]
    r_res_h = np.asarray(hai["ratio_resolvent"], dtype=float)[mh]
    r_cau_h = np.asarray(hai["ratio_cauchy"], dtype=float)[mh]
    h_dur = float(hai["attack_dur"])

    _apply_ieee_style()
    fig = plt.figure(figsize=(IEEE_FULL_W, 2.02))
    # Left: two x-aligned strips spanning exact same vertical box [0.160, 0.800] as ax2
    ax1_top = fig.add_axes([0.062, 0.445, 0.422, 0.355])
    ax1_bot = fig.add_axes([0.062, 0.160, 0.422, 0.250], sharex=ax1_top)
    # Right: full-height HAI 22.04 attack score panel
    ax2 = fig.add_axes([0.562, 0.160, 0.432, 0.640])

    lbl_box = {"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.90}

    # --- Panel (a) top: real GHL heater temperature & predictions ---
    style_subtle_grid(ax1_top, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    ax1_top.axvspan(0.0, g_dur, color="#fdebe8", alpha=0.90, zorder=0)
    ax1_top.fill([], [], facecolor="#fdebe8", edgecolor="#d99b91", lw=0.65, label="Actual fault")
    ax1_top.fill_between(tg, y_frz, y_true, where=(tg >= 0.0) & (tg <= g_dur), color=CHURKIN_PURPLE_TEAL_FILLS[0], alpha=0.09, zorder=1)
    ax1_top.plot(tg, y_frz, color="#7e7e7e", ls="--", lw=1.25, zorder=2, label="Frozen pred.")
    ax1_top.plot(tg, y_true, color="#1f1f1f", lw=1.85, zorder=3, label="Actual sensor")
    ax1_top.plot(tg, y_eff, color=CHURKIN_PURPLE_TEAL_EDGES[2], lw=1.20, ls=(0, (4.0, 1.4)), zorder=4, label="CA-NeuralBTSP pred.")

    ax1_top.text(430.0, 1.96, "Slow fault (863 steps)", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#8f2424", bbox=lbl_box, zorder=5)
    ax1_top.annotate(
        "Adapted hugs ramp\n(median err 0.006)",
        xy=(390.0, float(np.interp(390.0, tg, y_eff)) - 0.03),
        xytext=(155.0, 0.74),
        fontsize=6.4,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[2],
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[2], "lw": 0.85, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax1_top.annotate(
        "",
        xy=(680.0, float(np.interp(680.0, tg, y_true))),
        xytext=(680.0, float(np.interp(680.0, tg, y_frz))),
        arrowprops={"arrowstyle": "<->", "color": "#555555", "lw": 0.80, "shrinkA": 1.5, "shrinkB": 1.5},
        zorder=5,
    )
    ax1_top.text(695.0, 1.07, "Frozen\ngap", fontsize=6.2, color="#444444", ha="left", va="center", bbox=lbl_box, zorder=5)

    ax1_top.set_xlim(-200.0, 940.0)
    ax1_top.set_ylim(0.32, 2.04)
    ax1_top.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax1_top.set_ylabel("Temp. (asinh)", fontsize=7.4)
    plt.setp(ax1_top.get_xticklabels(), visible=False)
    _place_tight_top_legend(ax1_top, ncol=2, y_anchor=1.02, columnspacing=0.65, handletextpad=0.25, handlelength=1.15, fontsize=6.7)
    ax1_top.set_title("(a) Real Slow Fault Absorbed (GHL Plant, Heater Temp.)", pad=23)

    # --- Panel (a) bottom: resulting alert score stays flat below 1.0 ---
    style_subtle_grid(ax1_bot, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    ax1_bot.axvspan(0.0, g_dur, color="#fdebe8", alpha=0.90, zorder=0)
    ax1_bot.axhline(1.0, color="#333333", ls=":", lw=0.95, zorder=2)
    ax1_bot.plot(tg, r_frz_g, color="#7e7e7e", ls="--", lw=1.05, zorder=2)
    ax1_bot.plot(tg, r_ca_g, color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.35, zorder=4)

    ax1_bot.text(-185.0, 1.09, r"Cutoff $\tau_{99.5}$", fontsize=6.3, color="#333333", ha="left", va="bottom", zorder=5)
    ax1_bot.text(650.0, 0.61, "Frozen", fontsize=6.1, color="#555555", ha="center", va="bottom", bbox=lbl_box, zorder=5)
    ax1_bot.annotate(
        "CA silent in ramp (max 0.26)",
        xy=(390.0, 0.22),
        xytext=(38.0, 1.54),
        fontsize=6.4,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[0],
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[0], "lw": 0.80, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax1_bot.annotate(
        "Reset\njump",
        xy=(863.0, 1.94),
        xytext=(700.0, 1.74),
        fontsize=6.2,
        color="#444444",
        ha="center",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.75, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax1_bot.set_ylim(0.0, 2.25)
    ax1_bot.set_xticks([-200, 0, 200, 400, 600, 800])
    ax1_bot.set_yticks([0.0, 1.0, 2.0])
    ax1_bot.set_xlabel("Steps From Fault Onset t")
    ax1_bot.set_ylabel(r"$s_t / \tau_{99.5}$", fontsize=7.5)

    # --- Panel (b): real HAI 22.04 86-sensor attack ---
    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    ax2.axvspan(0.0, h_dur, color="#fdebe8", alpha=0.90, zorder=0)
    ax2.fill([], [], facecolor="#fdebe8", edgecolor="#d99b91", lw=0.65, label="Actual attack")
    ax2.axhline(1.0, color="#333333", ls=":", lw=0.95, zorder=2, label=r"Cutoff ($\tau_{99.5}$)")
    ax2.plot(th, r_frz_h, color="#7e7e7e", ls="--", lw=1.15, zorder=2, label="Frozen (No Plast.)")
    ax2.plot(th, r_res_h, color=CHURKIN_PURPLE_TEAL_EDGES[2], lw=1.15, alpha=0.95, zorder=3, label="CA (Covariance)")
    ax2.plot(th, r_cau_h, color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.35, zorder=4, label="CA (Cauchy)")

    ax2.text(32.0, 2.86, "Attack (64 s)", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#8f2424", bbox=lbl_box, zorder=5)
    ax2.annotate(
        "Cauchy lifts peak\n(2.08 to 2.65)",
        xy=(44.0, 2.647),
        xytext=(88.0, 2.28),
        fontsize=6.5,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[0],
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[0], "lw": 0.85, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax2.annotate(
        "Covariance crosses\nat onset (t = 3 s)",
        xy=(3.0, 1.95),
        xytext=(-132.0, 1.85),
        fontsize=6.4,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[2],
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[2], "lw": 0.85, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax2.annotate(
        "Frozen stays silent\n(max 0.81 < 1.0)",
        xy=(44.0, 0.811),
        xytext=(88.0, 1.38),
        fontsize=6.4,
        color="#444444",
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.80, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )

    ax2.set_xlim(-140.0, 204.0)
    ax2.set_ylim(0.0, 2.95)
    ax2.set_xticks([-100, 0, 64, 150])
    ax2.set_xticklabels(["-100", "0", "64", "150"])
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xlabel("Seconds From Attack Onset t")
    ax2.set_ylabel(r"Score $s_t / \tau_{99.5}$")
    _place_tight_top_legend(ax2, ncol=3, y_anchor=1.015, columnspacing=0.45, handletextpad=0.22, handlelength=1.05, fontsize=6.6)
    ax2.set_title("(b) Real Plant Attack Detected (HAI 22.04, 86 Sensors)", pad=23)

    _save_tight_fig_bundle(fig, "real_plant_traces", preview_dir=preview_dir)
    plt.close(fig)


def build_fig5_aba_regime_switching(preview_dir: Path | None = None) -> None:
    """Create Fig. 4 (full-width 7.16 in): A->B->C->A->B->Fault trace + 5-bar Ret.-A proof."""
    mr = json.loads((ROOT / "reports" / "btsp_t3_switching_seeded.json").read_text(encoding="utf-8"))
    comp = json.loads((ROOT / "reports" / "btsp_postfix_switching_companions.json").read_text(encoding="utf-8"))

    abc_agg = pd.DataFrame(mr["abcab_5800"]["aggregate_stats"]).set_index("model")
    comp_abc = pd.DataFrame(comp["abcab_5800"]["aggregate_stats"]).set_index("model")
    for name in ("Hsig_Clip", "CA_SinglePop", "BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP_CompPerCh"):
        abc_agg.loc[name] = comp_abc.loc[name]

    traj_main = mr["abcab_5800"]["trajectories"]
    traj_comp = comp["abcab_5800"]["trajectories"]
    steps_main = np.asarray(traj_main["steps"], dtype=float)
    steps_comp = np.asarray(traj_comp["steps"], dtype=float)

    def _med_curve(src_dict: dict[str, Any], model_key: str) -> np.ndarray:
        s = pd.Series(src_dict["models"][model_key]["median"], dtype=float)
        return s.rolling(3, center=True, min_periods=1).max().to_numpy()

    _apply_ieee_style()
    fig = plt.figure(figsize=(IEEE_FULL_W, 1.82))
    ax1 = fig.add_axes([0.056, 0.180, 0.452, 0.595])
    ax2 = fig.add_axes([0.708, 0.180, 0.286, 0.595])

    style_subtle_grid(ax1, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    for x0, x1, col, al in (
        (800, 1799, "#e8f1f2", 0.70),
        (1800, 2799, "#f2ece4", 0.65),
        (2800, 3799, "#f3ecf9", 0.65),
        (3800, 4799, "#e8f1f2", 0.70),
        (4900, 5149, "#fdebe8", 0.85),
        (5350, 5549, "#fdebe8", 0.85),
    ):
        ax1.axvspan(x0, x1, color=col, alpha=al, zorder=0)

    ax1.fill([], [], facecolor="#fdebe8", edgecolor="#d99b91", lw=0.65, label="Actual fault")
    ax1.axhline(1.0, color="#333333", ls=":", lw=0.95, zorder=2, label=r"Cutoff ($\tau_{99.5}$)")
    ax1.plot(steps_main, _med_curve(traj_main, "NoPlast"), color="#8a8a8a", ls="--", lw=0.90, zorder=2, label="Frozen (No Plast.)")
    ax1.plot(steps_comp, _med_curve(traj_comp, "CA_SinglePop"), color=SUNSET_RAMP[2], lw=1.05, alpha=0.95, zorder=3, label="CA Single-Pop.")
    ax1.plot(steps_main, _med_curve(traj_main, "CA_NeuralBTSP"), color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.30, zorder=5, label="CA-NeuralBTSP")

    lbl_box = {"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.90}
    for xp, txt, col in (
        (400, "Regime\nA", "#333333"),
        (1300, "Regime\nB", "#235c61"),
        (2300, "Regime\nC", "#7a4c18"),
        (3300, "Back to A\n(frozen pred.)", "#4e2e6b"),
        (4300, "Back to B\n(overwr.)", "#235c61"),
        (5320, "Faults", "#8f2424"),
    ):
        ax1.text(xp, 7.62, txt, ha="center", va="top", fontsize=6.4, fontweight="bold", color=col, bbox=lbl_box, zorder=6)

    ax1.annotate(
        "CA quiet;\nSingle-Pop.\nspikes",
        xy=(2785, 4.35),
        xytext=(2300, 4.35),
        fontsize=5.6,
        fontweight="bold",
        color="#4e2e6b",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "#c4b5fd", "lw": 0.55, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": SUNSET_LOW_PLATEAU, "lw": 0.85, "shrinkA": 2.0, "shrinkB": 2.0},
        zorder=7,
    )

    ax1.set_xlim(0, 5799)
    ax1.set_ylim(0.0, 7.95)
    ax1.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax1.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k"])
    ax1.set_yticks([0, 2, 4, 6])
    ax1.set_xlabel("Streaming Step t")
    ax1.set_ylabel(r"Score $s_t / \tau_{99.5}$ (10-seed med.)")
    _place_tight_top_legend(ax1, ncol=3, y_anchor=1.015, columnspacing=0.45, handletextpad=0.22, handlelength=1.05, fontsize=6.6)
    ax1.set_title(r"(a) Multi-Regime Trace ($A\!\to\!B\!\to\!C\!\to\!A\!\to\!B\!\to\!\mathrm{Fault}$)", pad=23)

    # Panel (b): 5-bar causal staircase isolating predictor competition on Return to Mode A
    bar_specs = [
        ("BoundedDeltaFWP", "Bounded Delta-Rule\n(frozen pred., no comp.)", SUNSET_RAMP[2], SUNSET_LOW_PLATEAU),
        ("CA_SinglePop", "CA Single-Pop.\n(no frozen pred.)", "#b0b0b0", "#555555"),
        ("BoundedDeltaFWP_CompGlobal", "B-Delta + Shared\nPredictor Comp.", CHURKIN_PURPLE_TEAL_FILLS[2], CHURKIN_PURPLE_TEAL_EDGES[2]),
        ("BoundedDeltaFWP_CompPerCh", "B-Delta + Per-Sensor\nPredictor Comp.", CHURKIN_PURPLE_TEAL_FILLS[2], CHURKIN_PURPLE_TEAL_EDGES[2]),
        ("CA_NeuralBTSP", "CA-NeuralBTSP\n(full dual-memory)", CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0]),
    ]
    yp = np.arange(len(bar_specs))
    vals = [100.0 * float(abc_agg.loc[m, "return_a_burst100_fpr_mean"]) for m, _, _, _ in bar_specs]

    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    for i, ((_, _, fc, ec), v) in enumerate(zip(bar_specs, vals)):
        ax2.barh(i, v, height=0.60, color=fc, edgecolor=ec, lw=0.85, zorder=3)
        is_ours = i >= 3
        fw = "bold" if is_ours else "normal"
        txt_col = CHURKIN_PURPLE_TEAL_EDGES[0] if i == 4 else (CHURKIN_PURPLE_TEAL_EDGES[2] if i == 3 else "#222222")
        ax2.text(v + 0.30, i, f"{v:.1f}%", va="center", ha="left", fontsize=7.0, fontweight=fw, color=txt_col, zorder=5)

    ax2.annotate(
        "Competition cuts\nburst 10.2% to 0.8%",
        xy=(2.95, 3.0),
        xytext=(5.45, 2.95),
        fontsize=6.5,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[2],
        ha="left",
        va="center",
        bbox=lbl_box,
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[2], "lw": 0.90, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )

    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for _, lbl, _, _ in bar_specs], fontsize=6.5)
    ax2.yaxis.set_minor_locator(plt.NullLocator())
    ax2.set_xlim(0.0, 12.8)
    ax2.set_xticks([0, 3, 6, 9, 12])
    ax2.set_xticklabels(["0%", "3%", "6%", "9%", "12%"])
    ax2.set_ylim(-0.55, len(bar_specs) - 0.45)
    ax2.set_xlabel("False Alarms in First 100 Steps Back in A")
    ax2.text(
        0.34,
        1.055,
        "Lower is better (10-seed mean, same run as (a))",
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.7,
        color="#444444",
    )
    ax2.set_title("(b) False-Alarm Burst When Regime A Returns", x=0.34, pad=23)

    _save_tight_fig_bundle(fig, "aba_regime_switching", preview_dir=preview_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP IEEE results figures (Figs. 2-4).")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory for 220-DPI PNG previews.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("scale_frontier", "real_plant_traces", "aba_regime_switching"),
        default=None,
        help="Optional subset of figures to regenerate.",
    )
    args = parser.parse_args()
    builders = {
        "scale_frontier": build_fig2_scale_frontier,
        "real_plant_traces": build_fig3_real_plant_traces,
        "aba_regime_switching": build_fig5_aba_regime_switching,
    }
    targets = args.only or list(builders.keys())
    for key in targets:
        builders[key](preview_dir=args.preview_dir)
    print("Exported " + ", ".join(targets) + ".")


if __name__ == "__main__":
    main()
