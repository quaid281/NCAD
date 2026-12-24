#!/usr/bin/env python3
"""Generate publication-grade 100% pure-vector results figures for NeuralBTSP.

Exports tight, full-width (7.16 in native IEEE two-column) `.svg` and `.pdf`
figures into `paper/BTSP Inspired NN/figures/` following Dr. Andrey Churkin's
Principles of Beautiful Figures (`ieee_vector_style.py`):
  - Fig. 2: `scale_and_online_tradeoff.{svg,pdf}`
      (a) Large-scale pAUC@5% vs. Test FPR (%) frontier on Archive-118 (n=118)
          and Prospective-131 (n=131).
      (b) Canonical matched online-adaptive & fast-weight controls on Pooled-35
          unseen streams (8 methods) comparing pAUC@5%, Point-wise F1, and max|W|.
  - Fig. 3: `theory_phase_boundary.{svg,pdf}`
      (a) Approximate linearized slow-ramp internal-voltage boundary vs. empirical.
      (b) Residual-decomposition readout trade-off on GHL-14 vs. Active-11.
  - Fig. 4: `aba_regime_switching.{svg,pdf}`
      Controlled A->B->A->Fault and extended A->B->C->A->B->Fault stability-
      plasticity contrast (reference retention vs. plastic overwriting).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _load_scale_summary() -> dict:
    with open(ROOT / "reports" / "nbtsp_scale_audit_summary.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _apply_ieee_style() -> None:
    """Apply Churkin pure-vector rcParams calibrated for 1:1 IEEE 7.16 in print."""
    apply_churkin_style(font_family="Arial", font_size=8.0, keep_svg_text_editable=True)
    plt.rcParams.update(
        {
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.major.pad": 2.2,
            "ytick.major.pad": 2.2,
            "axes.labelpad": 3.0,
        }
    )


def _place_tight_top_legend(
    ax: plt.Axes,
    ncol: int,
    y_anchor: float = 1.015,
    x_anchor: float = 0.5,
    columnspacing: float = 0.85,
    handletextpad: float = 0.35,
    handlelength: float = 1.45,
) -> plt.Legend:
    """Place a strictly external frameless horizontal legend tightly above axes."""
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(x_anchor, y_anchor),
        ncol=ncol,
        frameon=False,
        borderaxespad=0.0,
        borderpad=0.1,
        labelspacing=0.22,
        columnspacing=columnspacing,
        handletextpad=handletextpad,
        handlelength=handlelength,
    )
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
    """Load 3-seed `{42, 123, 456}` stream-mean points for CA, FWP, and NLMS.

    Combines seed-42 (`ca_neural_btsp_v2_{suite}_real.csv`) with seeds
    `{123, 456}` (`tnnls_r2_multiseed_scale.csv`) for exact Table II parity.
    """
    lbl_map = {
        "CA_NeuralBTSP_V2": "CA-NeuralBTSP",
        "NeuralDeltaFWP": "NeuralDelta FWP",
        "OnlineLOO_NLMS": "Online LOO NLMS",
    }
    cols = ["suite", "stream", "seed", "arm", "test_fpr", "exact_pauc_05"]
    csv_s42 = ROOT / "reports" / f"ca_neural_btsp_v2_{suite}_real.csv"
    df1 = pd.read_csv(csv_s42)
    if "seed" in df1.columns:
        df1 = df1[df1["seed"] == 42].copy()
    else:
        df1 = df1.copy()
        df1["seed"] = 42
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


def build_fig2_scale_and_online(preview_dir: Path | None = None) -> None:
    """Create Fig. 2: large-scale frontier + matched online-adaptive trade-offs."""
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
        "Lite_RelTrans": "Lite-RelTrans",
        "NCAD": "NCAD",
        "DCdetector": "DCdetector",
        "PCA-LinPred-LN": "PCA-LinPred-LN",
        "AnomalyTransformer": "Anomaly Transformer",
        "TimesNet": "TimesNet",
        "CATCH": "CATCH",
        "TranAD": "TranAD",
    }
    p131_keep = {
        "NeuralBTSP_Standalone": "NeuralBTSP",
        "NeuralBTSP_NoPlast_Standalone": "NeuralBTSP (No Plast.)",
        "Lite_128Dial_RelTrans": "Lite-128Dial-RelTrans",
        "NCAD": "NCAD",
        "CATCH": "CATCH",
        "PCA-LinPred-LN": "PCA-LinPred-LN",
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
    pts_p = _extract_rows("prospective131", p131_keep) + _extract_scaled_ca_points("prospective131")

    with open(ROOT / "reports" / "tnnls_rev_pooled35_summary.json", "r", encoding="utf-8") as fh:
        p35_sum = json.load(fh)
    onl_m = pd.DataFrame(p35_sum["overall_stream_mean"]).set_index("arm")

    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.16, 2.74),
        gridspec_kw={"width_ratios": [1.22, 1.04]},
    )
    fig.subplots_adjust(left=0.062, right=0.994, top=0.80, bottom=0.13, wspace=0.355)

    # --- Panel (a): Large-scale Test FPR vs pAUC@5% frontier ---
    style_subtle_grid(ax1, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)

    def _color_pair(lbl: str) -> tuple[str, str]:
        if lbl in {"CA-NeuralBTSP", "NeuralBTSP"}:
            return CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0]
        if lbl in {"NeuralDelta FWP", "Online LOO NLMS"}:
            return SUNSET_RAMP[2], SUNSET_LOW_PLATEAU
        if lbl.startswith("Lite-"):
            return CHURKIN_PURPLE_TEAL_FILLS[2], CHURKIN_PURPLE_TEAL_EDGES[2]
        if "No Plast." in lbl:
            return CHURKIN_PURPLE_TEAL_FILLS[1], CHURKIN_PURPLE_TEAL_EDGES[1]
        return "#b8b8b8", "#4e4e4e"

    ax1.scatter([], [], s=24, marker="o", facecolor="#ffffff", edgecolor="#4e4e4e", lw=0.95, label="Archive-118 (n=118)")
    ax1.scatter([], [], s=24, marker="D", facecolor="#ffffff", edgecolor="#4e4e4e", lw=0.95, label="Tuning-Excluded-131 (n=131)")
    ax1.scatter([], [], s=26, marker="o", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.95, label="NeuralBTSP / CA-NeuralBTSP")
    ax1.scatter([], [], s=26, marker="o", facecolor=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, lw=0.95, label="Online LOO NLMS / FWP")

    for lbl, x, y in pts_a:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "o"
        sz = 72 if lbl == "CA-NeuralBTSP" else (38 if lbl == "NeuralBTSP" else 26)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax1.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.85, zorder=zo, label="_nolegend_")

    for lbl, x, y in pts_p:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "D"
        sz = 72 if lbl == "CA-NeuralBTSP" else (36 if lbl == "NeuralBTSP" else 24)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax1.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.85, zorder=zo, label="_nolegend_")

    a_pos = {
        "CA-NeuralBTSP": (9.2, 0.916, "left"),
        "NeuralBTSP": (8.5, 0.822, "left"),
        "NeuralDelta FWP": (2.3, 0.954, "left"),
        "Online LOO NLMS": (1.82, 0.735, "left"),
        "NeuralBTSP (No Plast.)": (41.0, 0.780, "center"),
        "Lite-RelTrans": (11.8, 0.650, "left"),
        "NCAD": (4.8, 0.595, "left"),
        "DCdetector": (13.0, 0.435, "left"),
        "PCA-LinPred-LN": (1.05, 0.430, "left"),
        "Anomaly Transformer": (15.5, 0.352, "right"),
        "TimesNet": (66.0, 0.398, "right"),
        "CATCH": (19.5, 0.275, "right"),
        "TranAD": (32.0, 0.482, "center"),
    }
    for lbl, x, y in pts_a:
        tx, ty, ha = a_pos[lbl]
        disp_lbl = "NeuralBTSP\n(No Plast.)" if lbl == "NeuralBTSP (No Plast.)" else lbl
        fw = "bold" if lbl in {"CA-NeuralBTSP", "NeuralBTSP"} else "normal"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl == "CA-NeuralBTSP" else "#222222"
        ax1.annotate(
            disp_lbl,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=6.6,
            fontweight=fw,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55, "shrinkA": 1.5, "shrinkB": 3.0},
            zorder=6,
        )

    p_pos = {
        "NeuralBTSP": (0.40, 0.946, "left", "NeuralBTSP (TE)"),
        "CA-NeuralBTSP": (0.40, 0.748, "left", "CA-NeuralBTSP (TE)"),
        "Online LOO NLMS": (0.40, 0.628, "left", "Online LOO\nNLMS (TE)"),
        "Lite-128Dial-RelTrans": (8.8, 0.668, "right", "Lite-128Dial (TE)"),
        "NCAD": (1.42, 0.598, "left", "NCAD (TE)"),
        "CATCH": (14.8, 0.556, "left", "CATCH (TE)"),
    }
    for lbl, x, y in pts_p:
        if lbl in p_pos:
            tx, ty, ha, tag = p_pos[lbl]
            fw = "bold" if lbl in {"NeuralBTSP", "CA-NeuralBTSP"} else "normal"
            col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl in {"NeuralBTSP", "CA-NeuralBTSP"} else "#222222"
            ax1.annotate(
                tag,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=6.6,
                fontweight=fw,
                color=col,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55, "shrinkA": 1.5, "shrinkB": 3.0},
                zorder=6,
            )

    ax1.set_xscale("log")
    ax1.set_xlim(0.36, 70.0)
    ax1.set_ylim(0.24, 0.99)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 40])
    ax1.set_xticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%", "40%"])
    ax1.set_xlabel("Test False-Positive Rate (%, log scale, lower is better)")
    ax1.set_ylabel("Event-Ranking pAUC@5%")
    _place_tight_top_legend(ax1, ncol=2, y_anchor=1.015, columnspacing=0.65, handletextpad=0.25)
    ax1.set_title("(a) Large-Scale Frontier: Archive-118 & Tuning-Excluded-131", pad=23)

    # --- Panel (b): Pooled-35 Canonical Matched Online-Adaptive Controls (8 methods) ---
    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    arm_order = [
        ("OnlinePAST_PCA", "Online PAST-PCA"),
        ("OnlineLOO_RLS", "Online LOO RLS"),
        ("BoundedRefNLMS", "BoundedRef NLMS"),
        ("OnlineLOO_NLMS", "Online LOO NLMS"),
        ("NeuralDeltaFWP", "NeuralDelta FWP"),
        ("BoundedDeltaFWP", "BoundedDelta FWP"),
        ("NeuralBTSP", "NeuralBTSP"),
        ("CA_NeuralBTSP", "CA-NeuralBTSP"),
    ]
    y_pos = np.arange(len(arm_order))
    pauc_vals = [float(onl_m.loc[k, "exact_pauc_05"]) for k, _ in arm_order]
    f1_vals = [float(onl_m.loc[k, "f1"]) for k, _ in arm_order]
    maxw_vals = [float(onl_m.loc[k, "max_abs_w"]) for k, _ in arm_order]

    bar_h = 0.31
    y_off = 0.195
    ax2.barh(
        y_pos + y_off,
        pauc_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        lw=0.75,
        label="pAUC@5%",
        zorder=3,
    )
    ax2.barh(
        y_pos - y_off,
        f1_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        lw=0.75,
        label="Point-wise F1",
        zorder=3,
    )

    for idx, (pauc_v, f1_v, mw_v) in enumerate(zip(pauc_vals, f1_vals, maxw_vals)):
        is_ours = idx >= len(arm_order) - 2
        fw_p = "bold" if is_ours else "normal"
        col_p = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#222222"
        ax2.text(
            pauc_v + 0.018,
            idx + y_off,
            f"{pauc_v:.3f}",
            va="center",
            ha="left",
            fontsize=6.3,
            fontweight=fw_p,
            color=col_p,
            zorder=5,
        )
        w_note = f"{f1_v:.3f} (max|W|={mw_v:.1f})"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#333333"
        ax2.text(
            f1_v + 0.018,
            idx - y_off,
            w_note,
            va="center",
            ha="left",
            fontsize=6.0,
            fontweight=fw_p,
            color=col,
            zorder=5,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in arm_order], fontsize=7.5)
    ax2.yaxis.set_minor_locator(plt.NullLocator())
    ax2.set_xlim(0.0, 1.12)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylim(-0.62, len(arm_order) - 0.38)
    ax2.set_xlabel("Score Value (Canonical Pooled-35 Streams)")
    _place_tight_top_legend(ax2, ncol=2, y_anchor=1.03, columnspacing=1.0, handletextpad=0.35)
    ax2.set_title("(b) Matched Online Controls (Ranking & F1)", pad=20)

    _save_tight_fig_bundle(fig, "scale_and_online_tradeoff", preview_dir=preview_dir)
    plt.close(fig)


def build_fig3_theory_and_ghl(preview_dir: Path | None = None) -> None:
    """Create Fig. 3: slow-ramp internal boundary + decomposed readout trade-off."""
    sweep = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_ramp_sweep.csv")
    with open(ROOT / "reports" / "nbtsp_theory_probe_summary.json", "r", encoding="utf-8") as fh:
        th_json = json.load(fh)["theory"]
    curve = pd.DataFrame(th_json["boundary_curve"])

    act_df = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_act11_real.csv")
    ghl_df = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_ghl14_real.csv")
    act_m = act_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True).groupby("arm").mean(numeric_only=True)
    ghl_m = ghl_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True).groupby("arm").mean(numeric_only=True)

    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.16, 1.58),
        gridspec_kw={"width_ratios": [1.14, 1.00]},
    )
    fig.subplots_adjust(left=0.072, right=0.994, top=0.72, bottom=0.215, wspace=0.20)

    # --- Panel (a): Approximate linearized slow-ramp internal-voltage boundary ---
    style_subtle_grid(ax1, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    abs_pts = sweep[sweep["emp_escaped"] == 0]
    esc_pts = sweep[sweep["emp_escaped"] == 1]

    ax1.scatter(
        abs_pts["eta"],
        abs_pts["mu_dot"],
        s=18,
        facecolor=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        lw=0.65,
        alpha=0.92,
        zorder=3,
        label="Absorbed",
    )
    ax1.scatter(
        esc_pts["eta"],
        esc_pts["mu_dot"],
        s=18,
        facecolor=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        lw=0.65,
        alpha=0.92,
        zorder=3,
        label=r"Escape ($|V_d|>\theta_{\mathrm{plat}}$)",
    )
    ax1.plot(
        curve["eta"],
        curve["theo_crit"],
        color=SUNSET_LOW_PLATEAU,
        lw=1.6,
        zorder=4,
        label="Approx. Linearized Bound",
    )
    ax1.plot(
        curve["eta"],
        curve["emp_crit"],
        color=SUNSET_RAMP[2],
        lw=1.45,
        ls="--",
        zorder=4,
        label="Empirical",
    )

    ax1.annotate(
        f"Boundary r = {float(th_json['boundary_r']):.3f}\nRegime agree = {100.0 * float(th_json['sweep_regime_agreement']):.1f}%",
        xy=(0.132, 0.0026),
        fontsize=7.3,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": CHURKIN_NEUTRAL_LINE, "lw": 0.65, "alpha": 0.94},
        zorder=5,
    )
    ax1.set_yscale("log")
    ax1.set_xlim(0.008, 0.262)
    ax1.set_ylim(7e-5, 0.14)
    ax1.set_xlabel(r"Learned Plasticity Rate $\eta$")
    ax1.set_ylabel(r"Ramp Rate $\dot{\mu}$ (log scale)")
    _place_tight_top_legend(ax1, ncol=2, y_anchor=1.015, columnspacing=0.65, handletextpad=0.30)
    ax1.set_title(r"(a) Slow-Ramp Internal Boundary ($\theta_{\mathrm{plat}}$)", pad=23)

    # --- Panel (b): Residual-decomposition readout trade-off ---
    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    readouts = [
        ("Somatic_d_eff", "Effective err.\n" + r"($\mathbf{d}_{\mathrm{eff}}$)"),
        ("PlasticCorr_Norm", "Plastic corr.\n" + r"($\|\Delta \mathbf{y}^{\mathrm{pl}}\|_2$)"),
        ("Fusion_Som_Dy", "Fusion\n(Eff. + Plast.)"),
    ]
    x = np.arange(len(readouts))
    w = 0.25

    ghl_pauc = [float(ghl_m.loc[k, "exact_pauc_05"]) for k, _ in readouts]
    ghl_fpr = [float(ghl_m.loc[k, "test_fpr"]) for k, _ in readouts]
    act_fpr = [float(act_m.loc[k, "test_fpr"]) for k, _ in readouts]

    b1 = ax2.bar(
        x - w,
        ghl_pauc,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        lw=0.75,
        zorder=3,
        label="GHL-14 pAUC@5%",
    )
    b2 = ax2.bar(
        x,
        ghl_fpr,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        lw=0.75,
        zorder=3,
        label="GHL-14 FPR",
    )
    b3 = ax2.bar(
        x + w,
        act_fpr,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[1],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[1],
        lw=0.75,
        zorder=3,
        label="Active-11 FPR",
    )

    for bars in (b1, b2, b3):
        for rect in bars:
            h = float(rect.get_height())
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.013,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#222222",
                zorder=5,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in readouts], fontsize=7.5)
    ax2.xaxis.set_minor_locator(plt.NullLocator())
    ax2.set_ylim(0.0, 0.55)
    ax2.set_yticks([0.0, 0.2, 0.4])
    ax2.set_ylabel("Metric / FPR (0 to 1)")
    _place_tight_top_legend(ax2, ncol=3, y_anchor=1.04, columnspacing=0.55, handletextpad=0.25, handlelength=1.1)
    ax2.set_title("(b) Decomposed Readouts: GHL-14 vs. Active-11", pad=19)

    _save_tight_fig_bundle(fig, "theory_phase_boundary", preview_dir=preview_dir)
    plt.close(fig)


def build_fig4_aba_regime_switching(preview_dir: Path | None = None) -> None:
    """Create Fig. 4: A->B->C->A->B->Fault trajectories + A->B->A & A->B->C->A->B bursts."""
    mr = json.loads((ROOT / "reports" / "tnnls_r2_multiregime.json").read_text(encoding="utf-8"))
    r2_reg = json.loads((ROOT / "reports" / "btsp_r2_hsig_clip_casingle_regime.json").read_text(encoding="utf-8"))
    r3_tr = json.loads((ROOT / "reports" / "btsp_r3_fig4_trajectories.json").read_text(encoding="utf-8"))

    aba_agg = pd.DataFrame(mr["aba_4000"]["aggregate_stats"]).set_index("model")
    abc_agg = pd.DataFrame(mr["abcab_5800"]["aggregate_stats"]).set_index("model")
    for name in ("Hsig_Clip", "CA_SinglePop"):
        aba_agg.loc[name] = pd.DataFrame(r2_reg["aba_4000"]["aggregate_stats"]).set_index("model").loc[name]
        abc_agg.loc[name] = pd.DataFrame(r2_reg["abcab_5800"]["aggregate_stats"]).set_index("model").loc[name]

    traj = mr["abcab_5800"]["trajectories"]
    steps_old = np.asarray(traj["steps"], dtype=float)
    steps_new = np.asarray(r3_tr["steps"], dtype=float)

    def _med_curve(src_dict: dict[str, Any], model_key: str) -> np.ndarray:
        s = pd.Series(src_dict["models"][model_key]["median"], dtype=float)
        return s.rolling(3, center=True, min_periods=1).max().to_numpy()

    _apply_ieee_style()
    fig = plt.figure(figsize=(7.16, 2.28))
    ax1 = fig.add_axes([0.058, 0.145, 0.372, 0.635])
    ax2 = fig.add_axes([0.586, 0.145, 0.192, 0.635])
    ax3 = fig.add_axes([0.796, 0.145, 0.198, 0.635], sharey=ax2)

    # --- Panel (a): Extended A->B->C->A->B->Fault 10-seed median trajectories ---
    style_subtle_grid(ax1, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    ax1.axvspan(800, 1799, color="#e8f1f2", alpha=0.70, zorder=0)
    ax1.axvspan(1800, 2799, color="#f2ece4", alpha=0.65, zorder=0)
    ax1.axvspan(2800, 3799, color="#f3ecf9", alpha=0.65, zorder=0)
    ax1.axvspan(3800, 4799, color="#e8f1f2", alpha=0.70, zorder=0)
    ax1.axvspan(4900, 5149, color="#fdebe8", alpha=0.85, zorder=0)
    ax1.axvspan(5350, 5549, color="#fdebe8", alpha=0.85, zorder=0)

    ax1.axhline(1.0, color="#333333", ls=":", lw=0.95, zorder=2, label=r"Cutoff ($\tau_{99.5}$)")
    ax1.plot(steps_old, _med_curve(traj, "NoPlast"), color="#8a8a8a", ls="--", lw=0.85, zorder=2, label="No Plast.")
    ax1.plot(steps_new, _med_curve(r3_tr, "CA_SinglePop"), color=SUNSET_RAMP[2], lw=1.00, alpha=0.95, zorder=3, label="CA Single-Pop.")
    ax1.plot(steps_new, _med_curve(r3_tr, "Hsig_Clip"), color=CHURKIN_PURPLE_TEAL_EDGES[2], lw=1.05, alpha=0.95, zorder=4, label=r"$\mathrm{H}_{\mathrm{sig}}$-Clip")
    ax1.plot(steps_old, _med_curve(traj, "CA_NeuralBTSP"), color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.25, zorder=5, label="CA-NeuralBTSP")

    lbl_box = {"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.86}
    ax1.text(400, 6.22, "A", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#333333", bbox=lbl_box, zorder=6)
    ax1.text(1300, 6.22, "B", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#235c61", bbox=lbl_box, zorder=6)
    ax1.text(2300, 6.22, "C", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#7a4c18", bbox=lbl_box, zorder=6)
    ax1.text(3300, 6.22, "Ret. A\n(ref.)", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#4e2e6b", bbox=lbl_box, zorder=6)
    ax1.text(4300, 6.22, "Ret. B\n(overwr.)", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#235c61", bbox=lbl_box, zorder=6)
    ax1.text(5320, 6.22, "Faults", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#8f2424", bbox=lbl_box, zorder=6)

    ax1.set_xlim(0, 5799)
    ax1.set_ylim(0.0, 6.55)
    ax1.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax1.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k"])
    ax1.set_yticks([0, 2, 4, 6])
    ax1.set_xlabel("Streaming Step t")
    ax1.set_ylabel(r"Score $s_t / \tau_{99.5}$ (10-seed med.)")
    _place_tight_top_legend(ax1, ncol=3, y_anchor=1.015, columnspacing=0.42, handletextpad=0.22, handlelength=1.05)
    ax1.set_title(r"(a) Extended $A\!\to\!B\!\to\!C\!\to\!A\!\to\!B\!\to\!\mathrm{Fault}$", pad=23)

    bar_models = [
        ("TrueSinglePop", "True Single-Pop."),
        ("BoundedDeltaFWP", "BoundedDelta FWP"),
        ("NoCompetition", "No Competition"),
        ("OnlineLOO_NLMS", "Online LOO NLMS"),
        ("BoundedRefNLMS", "BoundedRef NLMS"),
        ("CA_SinglePop", "CA Single-Pop."),
        ("NeuralBTSP", "NeuralBTSP"),
        ("CA_NeuralBTSP", "CA-NeuralBTSP"),
        ("Hsig_Clip", r"$\mathrm{H}_{\mathrm{sig}}$-Clip"),
    ]
    yp = np.arange(len(bar_models))
    bh = 0.37

    # --- Panel (b): Original A->B->A->Fault forgetting burst & post-fault recovery ---
    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    aba_ret = [100.0 * float(aba_agg.loc[m, "return_a_burst100_fpr_mean"]) for m, _ in bar_models]
    aba_post = [100.0 * float(aba_agg.loc[m, "post_fault_recovery_fpr_mean"]) for m, _ in bar_models]

    ax2.barh(yp + bh / 2.0, aba_ret, height=bh, color=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.68, label="Ret.-A", zorder=3)
    ax2.barh(yp - bh / 2.0, aba_post, height=bh, color=CHURKIN_PURPLE_TEAL_FILLS[2], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2], lw=0.68, label="Post-Fault", zorder=3)
    for i, (ra, pf) in enumerate(zip(aba_ret, aba_post)):
        is_ours = i >= len(bar_models) - 2
        fw = "bold" if is_ours else "normal"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#222222"
        ax2.text(ra + 0.32, i + bh * 0.54, f"{ra:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=col, zorder=5)
        ax2.text(pf + 0.32, i - bh * 0.54, f"{pf:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=col, zorder=5)

    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for _, lbl in bar_models], fontsize=6.9)
    ax2.yaxis.set_minor_locator(plt.NullLocator())
    ax2.set_xlim(0.0, 17.8)
    ax2.set_xticks([0, 5, 10, 15])
    ax2.set_ylim(-0.58, len(bar_models) - 0.42)
    ax2.set_xlabel("FPR (%, lower better)")
    _place_tight_top_legend(ax2, ncol=2, y_anchor=1.03, columnspacing=0.42, handletextpad=0.22, handlelength=0.90)
    ax2.set_title(r"(b) $A\!\to\!B\!\to\!A$ Bursts", pad=19)

    # --- Panel (c): Extended A->B->C->A->B Reference A vs Overwritten B contrast ---
    style_subtle_grid(ax3, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    abc_ret_a = [100.0 * float(abc_agg.loc[m, "return_a_burst100_fpr_mean"]) for m, _ in bar_models]
    abc_ret_b = [100.0 * float(abc_agg.loc[m, "return_b_burst100_fpr_mean"]) for m, _ in bar_models]

    ax3.barh(yp + bh / 2.0, abc_ret_a, height=bh, color=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.68, label="Ret.-A (ref.)", zorder=3)
    ax3.barh(yp - bh / 2.0, abc_ret_b, height=bh, color=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, lw=0.68, label="Ret.-B (overwr.)", zorder=3)
    for i, (ra, rb) in enumerate(zip(abc_ret_a, abc_ret_b)):
        is_ours = i >= len(bar_models) - 2
        fw = "bold" if is_ours else "normal"
        col_a = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#222222"
        col_b = SUNSET_LOW_PLATEAU if is_ours else "#333333"
        ax3.text(ra + 0.55, i + bh * 0.54, f"{ra:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=col_a, zorder=5)
        ax3.text(rb + 0.55, i - bh * 0.54, f"{rb:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=col_b, zorder=5)

    plt.setp(ax3.get_yticklabels(), visible=False)
    ax3.yaxis.set_minor_locator(plt.NullLocator())
    ax3.tick_params(axis="y", which="both", left=False, right=False, length=0)
    ax3.set_xlim(0.0, 35.8)
    ax3.set_xticks([0, 10, 20, 30])
    ax3.set_xlabel("100-Step Burst FPR (%)")
    _place_tight_top_legend(ax3, ncol=2, x_anchor=0.47, y_anchor=1.03, columnspacing=0.25, handletextpad=0.18, handlelength=0.78)
    ax3.set_title(r"(c) $A\!\to\!B\!\to\!C\!\to\!A\!\to\!B$", pad=19)

    _save_tight_fig_bundle(fig, "aba_regime_switching", preview_dir=preview_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP IEEE results figures (Figs. 2-4).")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory for 220-DPI PNG previews.")
    args = parser.parse_args()
    build_fig2_scale_and_online(preview_dir=args.preview_dir)
    build_fig3_theory_and_ghl(preview_dir=args.preview_dir)
    build_fig4_aba_regime_switching(preview_dir=args.preview_dir)
    print("Exported Fig. 2, Fig. 3, and Fig. 4 (.svg, .pdf) successfully.")


if __name__ == "__main__":
    main()
