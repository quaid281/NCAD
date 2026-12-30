#!/usr/bin/env python3
"""Generate publication-grade 100% pure-vector results figures for NeuralBTSP.

Exports tight, zero-side-whitespace IEEE `.svg` and `.pdf` figures into
`paper/BTSP Inspired NN/figures/` following Dr. Andrey Churkin's Principles of
Beautiful Figures (`ieee_vector_style.py`):
  - Fig. 2 (single-column 3.50 in): `scale_frontier.{svg,pdf}`
      Large-scale pAUC@5% vs. Test FPR (%) frontier on Archive-118 (n=118)
      and Tuning-Excluded-131 (n=131).
  - Fig. 3 (single-column 3.50 in): `online_controls_bar.{svg,pdf}`
      Canonical matched online-adaptive controls on Pooled-35
      unseen streams (8 methods) comparing pAUC@5%, Point-wise F1, and max|W|.
  - Fig. 3 (full-width 7.16 in): `theory_phase_boundary.{svg,pdf}`
      (a) Approximate linearized slow-ramp internal-voltage boundary vs. empirical.
      (b) Matched persistent-error trajectories at fixed eta=0.12 (slow vs. steep vs. frozen).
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
    """Create Fig. 2 (single-column 3.50 in): large-scale Test FPR vs pAUC@5%."""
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
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.34))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.818, bottom=0.155)
    style_subtle_grid(ax, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)

    def _color_pair(lbl: str) -> tuple[str, str]:
        if lbl in {"CA-NeuralBTSP", "NeuralBTSP"}:
            return CHURKIN_PURPLE_TEAL_FILLS[0], CHURKIN_PURPLE_TEAL_EDGES[0]
        if lbl in {"Delta-Rule Control", "Online LOO NLMS"}:
            return SUNSET_RAMP[2], SUNSET_LOW_PLATEAU
        if "No Plast." in lbl:
            return CHURKIN_PURPLE_TEAL_FILLS[1], CHURKIN_PURPLE_TEAL_EDGES[1]
        return "#b8b8b8", "#4e4e4e"

    ax.scatter([], [], s=24, marker="o", facecolor="#ffffff", edgecolor="#4e4e4e", lw=0.9, label="Main-118 (n=118)")
    ax.scatter([], [], s=24, marker="D", facecolor="#ffffff", edgecolor="#4e4e4e", lw=0.9, label="Tuning-Excl.-131 (TE)")
    ax.scatter([], [], s=26, marker="o", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.9, label="NeuralBTSP / CA")
    ax.scatter([], [], s=26, marker="o", facecolor=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, lw=0.9, label="NLMS / Delta-Rule")

    for lbl, x, y in pts_a:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "o"
        sz = 72 if lbl == "CA-NeuralBTSP" else (36 if lbl == "NeuralBTSP" else 24)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.85, zorder=zo, label="_nolegend_")

    for lbl, x, y in pts_p:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "D"
        sz = 72 if lbl == "CA-NeuralBTSP" else (34 if lbl == "NeuralBTSP" else 22)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.85, zorder=zo, label="_nolegend_")

    a_pos = {
        "CA-NeuralBTSP": (10.5, 0.896, "left"),
        "NeuralBTSP": (10.5, 0.822, "left"),
        "Delta-Rule Control": (9.2, 0.976, "left"),
        "Online LOO NLMS": (4.0, 0.692, "left"),
        "NeuralBTSP (No Plast.)": (43.0, 0.768, "center"),
        "NCAD": (4.9, 0.596, "left"),
        "DCdetector": (13.2, 0.438, "left"),
        "PCA-LinPred": (1.02, 0.430, "left"),
        "Anomaly Transf.": (14.5, 0.352, "right"),
        "TimesNet": (66.0, 0.398, "right"),
        "CATCH": (19.5, 0.275, "right"),
        "TranAD": (32.0, 0.484, "center"),
    }
    for lbl, x, y in pts_a:
        tx, ty, ha = a_pos[lbl]
        disp_lbl = "No Plast." if lbl == "NeuralBTSP (No Plast.)" else lbl
        fw = "bold" if lbl in {"CA-NeuralBTSP", "NeuralBTSP"} else "normal"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl == "CA-NeuralBTSP" else "#222222"
        ax.annotate(
            disp_lbl,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=6.2,
            fontweight=fw,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5, "shrinkA": 1.2, "shrinkB": 2.8},
            zorder=6,
        )

    p_pos = {
        "CA-NeuralBTSP": (0.26, 0.992, "left", "CA-NeuralBTSP (TE)"),
        "NeuralBTSP": (1.62, 0.992, "left", "NeuralBTSP (TE)"),
        "Delta-Rule Control": (0.96, 0.742, "left", "Delta-Rule (TE)"),
        "Online LOO NLMS": (0.26, 0.618, "left", "LOO NLMS (TE)"),
        "NCAD": (1.58, 0.556, "left", "NCAD (TE)"),
        "CATCH": (14.2, 0.556, "left", "CATCH (TE)"),
    }
    for lbl, x, y in pts_p:
        if lbl in p_pos:
            tx, ty, ha, tag = p_pos[lbl]
            fw = "bold" if lbl in {"NeuralBTSP", "CA-NeuralBTSP"} else "normal"
            col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl in {"NeuralBTSP", "CA-NeuralBTSP"} else "#222222"
            ax.annotate(
                tag,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=6.2,
                fontweight=fw,
                color=col,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5, "shrinkA": 1.2, "shrinkB": 2.8},
                zorder=6,
            )

    ax.set_xscale("log")
    ax.set_xlim(0.25, 75.0)
    ax.set_ylim(0.24, 1.045)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 40])
    ax.set_xticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%", "40%"])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Test FPR (%, log scale, lower is better)")
    ax.set_ylabel("Event-Ranking pAUC@5%")
    _place_tight_top_legend(ax, ncol=2, y_anchor=1.015, columnspacing=0.60, handletextpad=0.22, fontsize=6.9)

    _save_tight_fig_bundle(fig, "scale_frontier", preview_dir=preview_dir)
    plt.close(fig)


def build_fig3_online_controls(preview_dir: Path | None = None) -> None:
    """Create Fig. 3 (single-column 3.50 in): Pooled-35 matched online controls."""
    with open(ROOT / "reports" / "tnnls_rev_pooled35_summary.json", "r", encoding="utf-8") as fh:
        p35_sum = json.load(fh)
    onl_m = pd.DataFrame(p35_sum["overall_stream_mean"]).set_index("arm")
    for t3_path in (
        ROOT / "reports" / "btsp_t3_nbtsp_sigmoid_pooled35.csv",
        ROOT / "reports" / "btsp_t3_delta_matched_pooled35.csv",
    ):
        if t3_path.exists():
            t3_df = pd.read_csv(t3_path)
            t3_s = t3_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True)
            t3_m = t3_s.groupby("arm").mean(numeric_only=True)
            for arm_k in t3_m.index:
                if arm_k in onl_m.index:
                    for col in ("exact_pauc_05", "f1", "max_abs_w"):
                        onl_m.loc[arm_k, col] = float(t3_m.loc[arm_k, col])

    _apply_ieee_style()
    fig, ax = plt.subplots(figsize=(IEEE_COL_W, 2.02))
    fig.subplots_adjust(left=0.415, right=0.988, top=0.835, bottom=0.175)
    style_subtle_grid(ax, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)

    arm_order = [
        ("OnlinePAST_PCA", "Online PAST-PCA"),
        ("OnlineLOO_RLS", "Online LOO RLS"),
        ("BoundedRefNLMS", "BoundedRef NLMS"),
        ("OnlineLOO_NLMS", "Online LOO NLMS"),
        ("NeuralDeltaFWP", "Delta-Rule Control"),
        ("BoundedDeltaFWP", "Bounded Delta-Rule Control"),
        ("NeuralBTSP", "NeuralBTSP"),
        ("CA_NeuralBTSP", "CA-NeuralBTSP"),
    ]
    y_pos = np.arange(len(arm_order))
    pauc_vals = [float(onl_m.loc[k, "exact_pauc_05"]) for k, _ in arm_order]
    f1_vals = [float(onl_m.loc[k, "f1"]) for k, _ in arm_order]
    maxw_vals = [float(onl_m.loc[k, "max_abs_w"]) for k, _ in arm_order]

    bar_h = 0.34
    y_off = 0.19
    ax.barh(
        y_pos + y_off,
        pauc_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        lw=0.75,
        label="pAUC@5%",
        zorder=3,
    )
    ax.barh(
        y_pos - y_off,
        f1_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        lw=0.75,
        label="Point-wise F1",
        zorder=3,
    )

    x_pauc, x_f1, x_mw = 1.24, 1.52, 1.84
    hdr_y = len(arm_order) - 0.36
    ax.text(x_pauc, hdr_y, "pAUC", va="bottom", ha="right", fontsize=6.4, color=CHURKIN_PURPLE_TEAL_EDGES[2], clip_on=False)
    ax.text(x_f1, hdr_y, "F1", va="bottom", ha="right", fontsize=6.4, color=CHURKIN_PURPLE_TEAL_EDGES[0], clip_on=False)
    ax.text(x_mw, hdr_y, r"$\max|\mathbf{W}|$", va="bottom", ha="right", fontsize=6.4, color="#222222", clip_on=False)

    for idx, (pauc_v, f1_v, mw_v) in enumerate(zip(pauc_vals, f1_vals, maxw_vals)):
        is_ours = idx >= len(arm_order) - 2
        fw = "bold" if is_ours else "normal"
        ax.text(x_pauc, idx, f"{pauc_v:.3f}", va="center", ha="right", fontsize=6.4, fontweight=fw, color=CHURKIN_PURPLE_TEAL_EDGES[2], zorder=5)
        ax.text(x_f1, idx, f"{f1_v:.3f}", va="center", ha="right", fontsize=6.4, fontweight=fw, color=CHURKIN_PURPLE_TEAL_EDGES[0], zorder=5)
        ax.text(x_mw, idx, f"{mw_v:.2f}", va="center", ha="right", fontsize=6.4, fontweight=fw, color="#222222", zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in arm_order], fontsize=6.7)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0.0, 1.89)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75"])
    ax.set_ylim(-0.56, len(arm_order) - 0.44)
    ax.set_xlabel("Score on Pooled-35 Streams")
    _place_tight_top_legend(ax, ncol=2, x_anchor=0.38, y_anchor=1.10, columnspacing=0.85, handletextpad=0.28, fontsize=7.1)

    _save_tight_fig_bundle(fig, "online_controls_bar", preview_dir=preview_dir)
    plt.close(fig)


def _rollout_4ch_ramp_trace(mu_dot: float, eta: float) -> np.ndarray:
    """Run exact 4-channel slow-ramp probe rollout from Eq. (7) and return V_d RMS trace."""
    k_ch, d_ca3, horizon, w_max = 4, 8, 160, 2.5
    lam_d, lam_p, theta, rho, lam_e = 0.90, 0.92, 0.40, 0.002, 0.80
    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    w_pl = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros(k_ch, dtype=np.float64)
    q = np.zeros(k_ch, dtype=np.float64)
    b_btsp = np.zeros(k_ch, dtype=np.float64)
    phi = np.zeros(d_ca3, dtype=np.float64)
    phi[0] = 0.5
    vd_rms = np.empty(horizon, dtype=np.float64)
    for t in range(horizon):
        y_t = float(mu_dot) * float(t)
        d_st = np.full(k_ch, y_t, dtype=np.float64)
        dy_pl = w_pl @ phi + b_btsp
        d_pl = d_st - dy_pl
        n_st = float(np.sum(d_st * d_st))
        n_pl = float(np.sum(d_pl * d_pl))
        z_mix = max(-40.0, min(40.0, 6.0 * (n_st - n_pl)))
        mix_g = 1.0 / (1.0 + np.exp(-z_mix))
        d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl
        vd = lam_d * vd + (1.0 - lam_d) * d_eff
        rms_t = float(np.sqrt(np.mean(vd * vd) + 1e-6))
        vd_rms[t] = rms_t
        e = lam_e * e + (1.0 - lam_e) * phi[None, :]
        if eta > 0.0 and t > 4:
            z_plat = max(-40.0, min(40.0, 4.0 * (rms_t - theta)))
            g_plat = 1.0 / (1.0 + np.exp(-z_plat))
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)
            e_sq = 1.0 + np.sum(e * e, axis=1)
            inv_e = eta / e_sq
            drv_w = (q * inv_e)[:, None] * e
            ap_w = np.where(drv_w > 0.0, drv_w / (1.0 + np.maximum(drv_w, 0.0)), 0.0)
            am_w = np.where(drv_w < 0.0, (-drv_w) / (1.0 + np.maximum(-drv_w, 0.0)), 0.0)
            w_dec = (1.0 - rho) * w_pl
            w_pl = w_dec + (w_max - w_dec) * ap_w - (w_max + w_dec) * am_w
            drv_b = q * inv_e
            ap_b = np.where(drv_b > 0.0, drv_b / (1.0 + np.maximum(drv_b, 0.0)), 0.0)
            am_b = np.where(drv_b < 0.0, (-drv_b) / (1.0 + np.maximum(-drv_b, 0.0)), 0.0)
            b_dec = (1.0 - rho) * b_btsp
            b_btsp = b_dec + (w_max - b_dec) * ap_b - (w_max + b_dec) * am_b
    return vd_rms


def build_fig4_theory_and_ghl(preview_dir: Path | None = None) -> None:
    """Create Fig. 3 (full-width 7.16 in): slow-ramp boundary + linked time traces."""
    sweep = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_ramp_sweep.csv")
    with open(ROOT / "reports" / "nbtsp_theory_probe_summary.json", "r", encoding="utf-8") as fh:
        th_json = json.load(fh)["theory"]
    curve = pd.DataFrame(th_json["boundary_curve"])

    eta_demo = 0.12
    mu_slow, mu_steep = 0.008, 0.035
    theta_plat = 0.40
    steps = np.arange(160, dtype=float)
    tr_slow = _rollout_4ch_ramp_trace(mu_slow, eta=eta_demo)
    tr_steep = _rollout_4ch_ramp_trace(mu_steep, eta=eta_demo)
    tr_frozen = _rollout_4ch_ramp_trace(mu_slow, eta=0.0)

    _apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(IEEE_FULL_W, 1.44),
        gridspec_kw={"width_ratios": [1.06, 1.00]},
    )
    fig.subplots_adjust(left=0.072, right=0.994, top=0.715, bottom=0.235, wspace=0.19)

    # Panel (a): shaded slow-ramp phase boundary with two linked stars
    style_subtle_grid(ax1, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    abs_pts = sweep[sweep["emp_escaped"] == 0]
    esc_pts = sweep[sweep["emp_escaped"] == 1]

    ax1.fill_between(curve["eta"], 7e-5, curve["emp_crit"], color=CHURKIN_PURPLE_TEAL_FILLS[2], alpha=0.10, zorder=1)
    ax1.fill_between(curve["eta"], curve["emp_crit"], 0.14, color=CHURKIN_PURPLE_TEAL_FILLS[0], alpha=0.09, zorder=1)

    ax1.scatter(abs_pts["eta"], abs_pts["mu_dot"], s=16, facecolor=CHURKIN_PURPLE_TEAL_FILLS[2], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2], lw=0.60, alpha=0.90, zorder=3, label="Absorbed (silent)")
    ax1.scatter(esc_pts["eta"], esc_pts["mu_dot"], s=16, facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.60, alpha=0.90, zorder=3, label="Crosses gate")
    ax1.plot(curve["eta"], curve["theo_crit"], color=SUNSET_LOW_PLATEAU, lw=1.6, zorder=4, label="Eq. (7) bound")
    ax1.plot(curve["eta"], curve["emp_crit"], color=SUNSET_RAMP[2], lw=1.45, ls="--", zorder=4, label="Empirical boundary")

    # Highlight two linked trace points (Slow vs. Steep at eta=0.12)
    ax1.scatter([eta_demo], [mu_slow], s=88, marker="*", facecolor=CHURKIN_PURPLE_TEAL_FILLS[2], edgecolor="#111111", lw=0.85, zorder=6, label="_nolegend_")
    ax1.scatter([eta_demo], [mu_steep], s=88, marker="*", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor="#111111", lw=0.85, zorder=6, label="_nolegend_")
    star_box = {"boxstyle": "round,pad=0.12", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.88}
    ax1.annotate("Slow", xy=(eta_demo, mu_slow), xytext=(eta_demo + 0.012, mu_slow * 0.52), fontsize=6.7, fontweight="bold", color=CHURKIN_PURPLE_TEAL_EDGES[2], ha="left", va="center", bbox=star_box, zorder=6)
    ax1.annotate("Steep", xy=(eta_demo, mu_steep), xytext=(eta_demo + 0.012, mu_steep * 1.95), fontsize=6.7, fontweight="bold", color=CHURKIN_PURPLE_TEAL_EDGES[0], ha="left", va="center", bbox=star_box, zorder=6)

    ax1.annotate(
        f"r = {float(th_json['boundary_r']):.3f}\nAgree = {100.0 * float(th_json['sweep_regime_agreement']):.1f}%",
        xy=(0.168, 0.00020),
        fontsize=6.9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffff", "edgecolor": CHURKIN_NEUTRAL_LINE, "lw": 0.65, "alpha": 0.94},
        zorder=5,
    )
    ax1.set_yscale("log")
    ax1.set_xlim(0.008, 0.262)
    ax1.set_ylim(7e-5, 0.16)
    ax1.set_xlabel(r"Learned Plasticity Rate $\eta$")
    ax1.set_ylabel(r"Ramp Rate $\dot{\mu}$ (log scale)")
    _place_tight_top_legend(ax1, ncol=2, y_anchor=1.015, columnspacing=0.60, handletextpad=0.24, handlelength=1.15, fontsize=6.8)
    ax1.set_title(r"(a) Slow-Ramp Boundary ($\theta_{\mathrm{plat}} = 0.40$)", pad=23)

    # Panel (b): live persistent-error trajectories for the two stars + frozen control
    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    ax2.axhspan(theta_plat, 1.25, color=CHURKIN_PURPLE_TEAL_FILLS[0], alpha=0.07, zorder=0)
    ax2.axhline(theta_plat, color="#333333", ls=":", lw=1.1, zorder=2, label=r"Gate $\theta_{\mathrm{plat}}$")
    ax2.plot(steps, tr_frozen, color="#666666", ls="--", lw=1.30, zorder=3, label=r"Slow, frozen ($\eta=0$)")
    ax2.plot(steps, tr_steep, color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.65, zorder=4, label=r"Steep ($\dot{\mu}=0.035$)")
    ax2.plot(steps, tr_slow, color=CHURKIN_PURPLE_TEAL_EDGES[2], lw=1.65, zorder=5, label=r"Slow ($\dot{\mu}=0.008$)")

    ax2.annotate(
        "Adaptation traps slow\nramp below gate",
        xy=(124, float(tr_slow[124]) + 0.015),
        xytext=(72, 0.285),
        fontsize=6.6,
        fontweight="bold",
        color=CHURKIN_PURPLE_TEAL_EDGES[2],
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": CHURKIN_PURPLE_TEAL_EDGES[2], "lw": 0.85, "shrinkA": 1, "shrinkB": 2},
        zorder=6,
    )
    ax2.text(4, 0.49, r"Gate opens ($\theta_{\mathrm{plat}}$)", fontsize=6.5, color="#333333", ha="left", va="bottom", zorder=5)

    ax2.set_xlim(0, 159)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_xticks([0, 40, 80, 120, 160])
    ax2.set_yticks([0.0, 0.4, 0.8, 1.1])
    ax2.set_xlabel("Streaming Step t")
    ax2.set_ylabel(r"Error RMS $\|\mathbf{V}_d\|_2/\sqrt{K}$", fontsize=7.5)
    _place_tight_top_legend(ax2, ncol=2, y_anchor=1.015, columnspacing=0.55, handletextpad=0.24, handlelength=1.15, fontsize=6.8)
    ax2.set_title(r"(b) Linked Error Traces at $\eta = 0.12$ ($\star$ in (a))", pad=23)

    _save_tight_fig_bundle(fig, "theory_phase_boundary", preview_dir=preview_dir)
    plt.close(fig)


def build_fig5_aba_regime_switching(preview_dir: Path | None = None) -> None:
    """Create Fig. 4 (full-width 7.16 in): matched 2-panel A->B->C->A->B->Fault contrast."""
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
    fig = plt.figure(figsize=(IEEE_FULL_W, 1.80))
    ax1 = fig.add_axes([0.056, 0.175, 0.454, 0.605])
    ax2 = fig.add_axes([0.662, 0.175, 0.332, 0.605])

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

    ax1.axhline(1.0, color="#333333", ls=":", lw=0.95, zorder=2, label=r"Cutoff ($\tau_{99.5}$)")
    ax1.plot(steps_main, _med_curve(traj_main, "NoPlast"), color="#8a8a8a", ls="--", lw=0.90, zorder=2, label="No Plast.")
    ax1.plot(steps_comp, _med_curve(traj_comp, "CA_SinglePop"), color=SUNSET_RAMP[2], lw=1.05, alpha=0.95, zorder=3, label="CA Single-Pop.")
    ax1.plot(steps_comp, _med_curve(traj_comp, "Hsig_Clip"), color=CHURKIN_PURPLE_TEAL_EDGES[2], lw=1.10, alpha=0.95, zorder=4, label=r"$\mathrm{H}_{\mathrm{sig}}$-Clip")
    ax1.plot(steps_main, _med_curve(traj_main, "CA_NeuralBTSP"), color=CHURKIN_PURPLE_TEAL_EDGES[0], lw=1.30, zorder=5, label="CA-NeuralBTSP")

    lbl_box = {"boxstyle": "round,pad=0.14", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.88}
    for xp, txt, col in (
        (400, "A", "#333333"),
        (1300, "B", "#235c61"),
        (2300, "C", "#7a4c18"),
        (3300, "Ret. A\n(ref.)", "#4e2e6b"),
        (4300, "Ret. B\n(overwr.)", "#235c61"),
        (5320, "Faults", "#8f2424"),
    ):
        ax1.text(xp, 7.62, txt, ha="center", va="top", fontsize=6.7, fontweight="bold", color=col, bbox=lbl_box, zorder=6)

    ax1.set_xlim(0, 5799)
    ax1.set_ylim(0.0, 7.95)
    ax1.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax1.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k"])
    ax1.set_yticks([0, 2, 4, 6])
    ax1.set_xlabel("Streaming Step t")
    ax1.set_ylabel(r"Score $s_t / \tau_{99.5}$ (10-seed med.)")
    _place_tight_top_legend(ax1, ncol=3, y_anchor=1.015, columnspacing=0.45, handletextpad=0.24, handlelength=1.05, fontsize=6.8)
    ax1.set_title(r"(a) Multi-Regime Trajectory ($A\!\to\!B\!\to\!C\!\to\!A\!\to\!B\!\to\!\mathrm{Fault}$)", pad=23)

    bar_models = [
        ("TrueSinglePop", "True Single-Pop."),
        ("BoundedDeltaFWP", "Bounded Delta-Rule"),
        ("BoundedDeltaFWP_CompGlobal", "B-Delta + Global Comp."),
        ("BoundedDeltaFWP_CompPerCh", "B-Delta + Ch. Comp."),
        ("NoCompetition", "No Competition"),
        ("OnlineLOO_NLMS", "Online LOO NLMS"),
        ("BoundedRefNLMS", "BoundedRef NLMS"),
        ("CA_SinglePop", "CA Single-Pop."),
        ("NeuralBTSP", "NeuralBTSP"),
        ("CA_NeuralBTSP", "CA-NeuralBTSP"),
        ("Hsig_Clip", r"$\mathrm{H}_{\mathrm{sig}}$-Clip"),
    ]
    yp = np.arange(len(bar_models))
    bh = 0.38

    style_subtle_grid(ax2, major_lw=0.55, minor_lw=0.22, lock_square_aspect=False)
    abc_ret_a = [100.0 * float(abc_agg.loc[m, "return_a_burst100_fpr_mean"]) for m, _ in bar_models]
    abc_ret_b = [100.0 * float(abc_agg.loc[m, "return_b_burst100_fpr_mean"]) for m, _ in bar_models]

    ax2.barh(yp + bh / 2.0, abc_ret_a, height=bh, color=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], lw=0.72, label="Ret.-A (frozen ref.)", zorder=3)
    ax2.barh(yp - bh / 2.0, abc_ret_b, height=bh, color=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, lw=0.72, label="Ret.-B (overwritten)", zorder=3)
    for i, (ra, rb) in enumerate(zip(abc_ret_a, abc_ret_b)):
        is_ours = i >= len(bar_models) - 2
        fw = "bold" if is_ours else "normal"
        ax2.text(44.2, i, f"{ra:.1f}%", va="center", ha="right", fontsize=6.7, fontweight=fw, color=CHURKIN_PURPLE_TEAL_EDGES[0], zorder=5)
        ax2.text(55.6, i, f"{rb:.1f}%", va="center", ha="right", fontsize=6.7, fontweight=fw, color=SUNSET_RAMP[2] if not is_ours else SUNSET_LOW_PLATEAU, zorder=5)

    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for _, lbl in bar_models], fontsize=6.9)
    ax2.yaxis.set_minor_locator(plt.NullLocator())
    ax2.set_xlim(0.0, 56.8)
    ax2.set_xticks([0, 10, 20, 30])
    ax2.set_ylim(-0.56, len(bar_models) - 0.44)
    ax2.set_xlabel("First-100-Step Return Burst FPR (%, lower better)")
    _place_tight_top_legend(ax2, ncol=2, x_anchor=0.48, y_anchor=1.03, columnspacing=0.40, handletextpad=0.22, handlelength=0.90, fontsize=6.8)
    ax2.set_title(r"(b) Return Bursts (Same $A\!\to\!B\!\to\!C\!\to\!A\!\to\!B$ Run)", pad=20)

    _save_tight_fig_bundle(fig, "aba_regime_switching", preview_dir=preview_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NeuralBTSP IEEE results figures (Figs. 2-5).")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory for 220-DPI PNG previews.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("scale_frontier", "online_controls_bar", "theory_phase_boundary", "aba_regime_switching"),
        default=None,
        help="Optional subset of figures to regenerate.",
    )
    args = parser.parse_args()
    builders = {
        "scale_frontier": build_fig2_scale_frontier,
        "online_controls_bar": build_fig3_online_controls,
        "theory_phase_boundary": build_fig4_theory_and_ghl,
        "aba_regime_switching": build_fig5_aba_regime_switching,
    }
    targets = args.only or list(builders.keys())
    for key in targets:
        builders[key](preview_dir=args.preview_dir)
    print("Exported " + ", ".join(targets) + ".")


if __name__ == "__main__":
    main()
