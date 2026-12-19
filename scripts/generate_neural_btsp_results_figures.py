#!/usr/bin/env python3
"""Generate publication-grade 100% pure-vector results figures for NeuralBTSP.

Exports `.svg` and `.pdf` figures into `paper/BTSP Inspired NN/figures/` and
high-DPI `.png` previews into the conversation scratch directory for visual
inspection, strictly following Dr. Andrey Churkin's Principles of Beautiful
Figures (`ieee_vector_style.py`):
  - Fig. 2: `scale_and_online_tradeoff.{svg,pdf}`
      (a) Large-scale pAUC@5% vs. Test FPR (%) frontier on Archive-118 (n=118)
          and Prospective-131 (n=131).
      (b) Canonical matched online-adaptive & fast-weight controls on Pooled-35
          unseen streams (8 methods) comparing pAUC@5%, Point-wise F1, and max|W|.
  - Fig. 3: `theory_phase_boundary.{svg,pdf}`
      (a) Approximate linearized slow-ramp internal-voltage boundary vs. empirical.
      (b) Residual-decomposition readout trade-off on GHL-14 vs. Active-11.
  - Fig. 4: `aba_regime_switching.{svg,pdf}`
      (a) Controlled K=8 nonlinear A->B->A->Fault normalized score traces (10-seed median).
      (b) Return-to-A 100-step forgetting burst and post-fault recovery FPR (%).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
    place_top_horizontal_legend,
    save_true_vector_figure,
    style_subtle_grid,
)

FIG_DIR = ROOT / "paper" / "BTSP Inspired NN" / "figures"
SCRATCH_DIR = Path(
    r"C:\Users\andre\.gemini\antigravity\brain\088c30b8-9b0e-4bed-92b0-7de63fe58d66\scratch"
)


def _load_scale_summary() -> dict:
    with open(ROOT / "reports" / "nbtsp_scale_audit_summary.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_fig_bundle(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    save_true_vector_figure(
        fig,
        FIG_DIR / name,
        formats=("svg", "pdf"),
        ensure_pure_vector=True,
        ensure_outside_legend=True,
    )
    save_true_vector_figure(
        fig,
        SCRATCH_DIR / name,
        formats=("png",),
        png_dpi=200,
        ensure_pure_vector=True,
        ensure_outside_legend=True,
    )


def build_fig2_scale_and_online() -> None:
    """Create Fig. 2: large-scale frontier + matched online-adaptive trade-offs."""
    aud = _load_scale_summary()

    # Load exact Archive-118 and Prospective-131 frontier points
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
    pts_a = _extract_rows("archive118", a118_keep)
    pts_p = _extract_rows("prospective131", p131_keep)

    # Append scaled CA-NeuralBTSP, NeuralDelta FWP, and Online LOO NLMS points (seed 42)
    def _extract_scaled_ca(csv_path: Path) -> list[tuple[str, float, float]]:
        df = pd.read_csv(csv_path)
        if "seed" in df.columns:
            df = df[df["seed"] == 42]
        m = df.groupby("arm").mean(numeric_only=True)
        lbl_map = {
            "CA_NeuralBTSP_V2": "CA-NeuralBTSP",
            "NeuralDeltaFWP": "NeuralDelta FWP",
            "OnlineLOO_NLMS": "Online LOO NLMS",
        }
        return [
            (lbl_map[k], 100.0 * float(m.loc[k, "test_fpr"]), float(m.loc[k, "exact_pauc_05"]))
            for k in lbl_map
            if k in m.index
        ]

    pts_a.extend(_extract_scaled_ca(ROOT / "reports" / "ca_neural_btsp_v2_archive118_real.csv"))
    pts_p.extend(_extract_scaled_ca(ROOT / "reports" / "ca_neural_btsp_v2_prospective131_real.csv"))

    # Load canonical Pooled-35 online-adaptive controls (bit-for-bit parity with Table III)
    with open(ROOT / "reports" / "tnnls_rev_pooled35_summary.json", "r", encoding="utf-8") as fh:
        p35_sum = json.load(fh)
    onl_m = pd.DataFrame(p35_sum["overall_stream_mean"]).set_index("arm")

    apply_churkin_style(font_family="Arial", font_size=15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.15), gridspec_kw={"width_ratios": [1.10, 1.04]})
    fig.subplots_adjust(left=0.066, right=0.985, top=0.715, bottom=0.145, wspace=0.42)

    # --- Panel (a): Large-scale Test FPR vs pAUC@5% frontier ---
    style_subtle_grid(ax1, lock_square_aspect=False)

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

    # Separate legend proxies for suite marker and method family color
    ax1.scatter([], [], s=105, marker="o", facecolor="#ffffff", edgecolor="#4e4e4e", linewidth=1.6, label="Archive-118 (n=118)")
    ax1.scatter([], [], s=110, marker="D", facecolor="#ffffff", edgecolor="#4e4e4e", linewidth=1.6, label="Prospective-131 (n=131)")
    ax1.scatter([], [], s=115, marker="o", facecolor=CHURKIN_PURPLE_TEAL_FILLS[0], edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0], linewidth=1.6, label="NeuralBTSP / CA-NeuralBTSP")
    ax1.scatter([], [], s=110, marker="o", facecolor=SUNSET_RAMP[2], edgecolor=SUNSET_LOW_PLATEAU, linewidth=1.6, label="Online LOO NLMS / FWP")

    for lbl, x, y in pts_a:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "o"
        sz = 235 if lbl == "CA-NeuralBTSP" else (145 if lbl == "NeuralBTSP" else 95)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax1.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=zo, label="_nolegend_")

    for lbl, x, y in pts_p:
        fc, ec = _color_pair(lbl)
        mk = "*" if lbl == "CA-NeuralBTSP" else "D"
        sz = 235 if lbl == "CA-NeuralBTSP" else (145 if lbl == "NeuralBTSP" else 90)
        zo = 5 if lbl == "CA-NeuralBTSP" else (4 if lbl == "NeuralBTSP" else 3)
        ax1.scatter([x], [y], s=sz, marker=mk, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=zo, label="_nolegend_")

    # Clean non-overlapping data-coordinate callouts (zero collisions, inside axes)
    a_pos = {
        "CA-NeuralBTSP": (6.8, 0.915, "left"),
        "NeuralBTSP": (6.8, 0.842, "left"),
        "NeuralDelta FWP": (2.35, 0.942, "left"),
        "Online LOO NLMS": (1.85, 0.758, "left"),
        "NeuralBTSP (No Plast.)": (62.0, 0.785, "right"),
        "Lite-RelTrans": (10.5, 0.655, "left"),
        "NCAD": (4.5, 0.590, "left"),
        "DCdetector": (11.5, 0.418, "left"),
        "PCA-LinPred-LN": (1.15, 0.445, "left"),
        "Anomaly Transformer": (14.5, 0.352, "right"),
        "TimesNet": (62.0, 0.405, "right"),
        "CATCH": (20.0, 0.258, "right"),
        "TranAD": (56.0, 0.485, "right"),
    }
    for lbl, x, y in pts_a:
        tx, ty, ha = a_pos[lbl]
        fw = "bold" if lbl in {"CA-NeuralBTSP", "NeuralBTSP"} else "normal"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if lbl == "CA-NeuralBTSP" else "#222222"
        ax1.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=11.6,
            fontweight=fw,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.85, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    p_pos = {
        "NeuralBTSP": (0.40, 0.942, "left", "NeuralBTSP (P)"),
        "CA-NeuralBTSP": (0.40, 0.754, "left", "CA-NeuralBTSP (P)"),
        "Online LOO NLMS": (0.40, 0.692, "left", "Online LOO NLMS (P)"),
        "Lite-128Dial-RelTrans": (7.8, 0.655, "right", "Lite-128Dial (P)"),
        "NCAD": (1.42, 0.602, "left", "NCAD (P)"),
        "CATCH": (14.5, 0.558, "left", "CATCH (P)"),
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
                fontsize=11.6,
                fontweight=fw,
                color=col,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.85, "shrinkA": 2, "shrinkB": 4},
                zorder=6,
            )

    ax1.set_xscale("log")
    ax1.set_xlim(0.38, 68.0)
    ax1.set_ylim(0.22, 0.98)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 40])
    ax1.set_xticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%", "40%"])
    ax1.set_xlabel("Test False-Positive Rate (%, log scale, lower is better)")
    ax1.set_ylabel("Event-Ranking pAUC@5%")
    ax1.set_title("(a) Large-Scale Frontier: Archive-118 & Prospective-131", pad=56)
    place_top_horizontal_legend(ax1, ncol=2, bbox_to_anchor=(0.54, 1.24))

    # --- Panel (b): Pooled-35 Canonical Matched Online-Adaptive Controls (8 methods) ---
    style_subtle_grid(ax2, lock_square_aspect=False)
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

    bar_h = 0.36
    ax2.barh(
        y_pos + bar_h / 2.0,
        pauc_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        linewidth=1.15,
        label="pAUC@5%",
        zorder=3,
    )
    ax2.barh(
        y_pos - bar_h / 2.0,
        f1_vals,
        height=bar_h,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        linewidth=1.15,
        label="Point-wise F1",
        zorder=3,
    )

    for idx, (pauc_v, f1_v, mw_v) in enumerate(zip(pauc_vals, f1_vals, maxw_vals)):
        is_ours = idx >= len(arm_order) - 2
        fw_p = "bold" if is_ours else "normal"
        col_p = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#222222"
        ax2.text(pauc_v + 0.015, idx + bar_h / 2.0, f"{pauc_v:.3f}", va="center", ha="left", fontsize=12.6, fontweight=fw_p, color=col_p, zorder=5)
        w_note = f"{f1_v:.3f} (max|W|={mw_v:.1f})"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#333333"
        ax2.text(f1_v + 0.015, idx - bar_h / 2.0, w_note, va="center", ha="left", fontsize=12.2, fontweight=fw_p, color=col, zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in arm_order], fontsize=13.2)
    ax2.set_xlim(0.0, 1.18)
    ax2.set_ylim(-0.6, len(arm_order) - 0.4)
    ax2.set_xlabel("Score Value (Canonical Pooled-35 Streams)")
    ax2.set_title("(b) Matched Online Controls (Ranking & F1)", pad=56)
    place_top_horizontal_legend(ax2, ncol=2, bbox_to_anchor=(0.5, 1.24))

    _save_fig_bundle(fig, "scale_and_online_tradeoff")
    plt.close(fig)


def build_fig3_theory_and_ghl() -> None:
    """Create Fig. 3: Proposition 3 slow-ramp phase boundary + energy readout trade-off."""
    sweep = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_ramp_sweep.csv")
    with open(ROOT / "reports" / "nbtsp_theory_probe_summary.json", "r", encoding="utf-8") as fh:
        th_json = json.load(fh)["theory"]
    curve = pd.DataFrame(th_json["boundary_curve"])

    act_df = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_act11_real.csv")
    ghl_df = pd.read_csv(ROOT / "reports" / "nbtsp_theory_probe_ghl14_real.csv")
    act_m = act_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True).groupby("arm").mean(numeric_only=True)
    ghl_m = ghl_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True).groupby("arm").mean(numeric_only=True)

    apply_churkin_style(font_family="Arial", font_size=15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.55), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.705, bottom=0.165, wspace=0.25)

    # --- Panel (a): Approximate linearized slow-ramp internal-voltage boundary ---
    style_subtle_grid(ax1, lock_square_aspect=False)
    abs_pts = sweep[sweep["emp_escaped"] == 0]
    esc_pts = sweep[sweep["emp_escaped"] == 1]

    ax1.scatter(
        abs_pts["eta"],
        abs_pts["mu_dot"],
        s=68,
        facecolor=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        linewidth=1.1,
        alpha=0.92,
        zorder=3,
        label="Absorbed",
    )
    ax1.scatter(
        esc_pts["eta"],
        esc_pts["mu_dot"],
        s=68,
        facecolor=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        linewidth=1.1,
        alpha=0.92,
        zorder=3,
        label="Escape (|Vd| > theta)",
    )
    ax1.plot(
        curve["eta"],
        curve["theo_crit"],
        color=SUNSET_LOW_PLATEAU,
        linewidth=2.6,
        zorder=4,
        label="Approx. Linearized Bound",
    )
    ax1.plot(
        curve["eta"],
        curve["emp_crit"],
        color=SUNSET_RAMP[2],
        linewidth=2.3,
        linestyle="--",
        zorder=4,
        label="Empirical",
    )

    ax1.annotate(
        "Boundary r = 0.971\nRegime agree = 95.3%",
        xy=(0.14, 0.0045),
        fontsize=14.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ffffff", "edgecolor": CHURKIN_NEUTRAL_LINE, "alpha": 0.92},
        zorder=5,
    )
    ax1.set_yscale("log")
    ax1.set_xlim(0.008, 0.262)
    ax1.set_ylim(7e-5, 0.14)
    ax1.set_xlabel(r"Learned Plasticity Rate $\eta$")
    ax1.set_ylabel(r"Ramp Rate $\dot{\mu}$ (log scale)")
    ax1.set_title(r"(a) Slow-Ramp Internal Boundary ($\theta_{\mathrm{plat}}$)", pad=52)
    place_top_horizontal_legend(ax1, ncol=2, bbox_to_anchor=(0.5, 1.28))

    # --- Panel (b): Residual-decomposition readout trade-off ---
    style_subtle_grid(ax2, lock_square_aspect=False)
    readouts = [
        ("Somatic_d_eff", "Somatic\n" + r"($\mathbf{d}_{\mathrm{eff}}$)"),
        ("PlasticCorr_Norm", "PlasticCorr\n" + r"($\|\Delta \mathbf{y}_{\mathrm{pl}}\|_2$)"),
        ("Fusion_Som_Dy", "Fusion\n(Som + Dy)"),
    ]
    x = np.arange(len(readouts))
    w = 0.24

    ghl_pauc = [float(ghl_m.loc[k, "exact_pauc_05"]) for k, _ in readouts]
    ghl_fpr = [float(ghl_m.loc[k, "test_fpr"]) for k, _ in readouts]
    act_fpr = [float(act_m.loc[k, "test_fpr"]) for k, _ in readouts]

    b1 = ax2.bar(
        x - w,
        ghl_pauc,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        linewidth=1.2,
        zorder=3,
        label="GHL-14 pAUC@5%",
    )
    b2 = ax2.bar(
        x,
        ghl_fpr,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        linewidth=1.2,
        zorder=3,
        label="GHL-14 FPR",
    )
    b3 = ax2.bar(
        x + w,
        act_fpr,
        width=w,
        color=CHURKIN_PURPLE_TEAL_FILLS[1],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[1],
        linewidth=1.2,
        zorder=3,
        label="Active-11 FPR",
    )

    for bars in (b1, b2, b3):
        for rect in bars:
            h = float(rect.get_height())
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.014,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=13.5,
                color="#222222",
                zorder=5,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in readouts])
    ax2.set_ylim(0.0, 0.56)
    ax2.set_ylabel("Metric / False-Positive Rate (0 to 1)")
    ax2.set_title("(b) Decomposed Readouts: GHL-14 vs. Active-11", pad=52)
    place_top_horizontal_legend(ax2, ncol=2, bbox_to_anchor=(0.5, 1.28))

    _save_fig_bundle(fig, "theory_phase_boundary")
    plt.close(fig)


def build_fig4_aba_regime_switching() -> None:
    """Create Fig. 4: Controlled A->B->A->Fault trajectories and forgetting-burst FPR."""
    traj = pd.read_csv(ROOT / "reports" / "tnnls_rev_aba_trajectories.csv")
    with open(ROOT / "reports" / "tnnls_rev_mechanism_probes.json", "r", encoding="utf-8") as fh:
        probes = json.load(fh)
    agg = pd.DataFrame(probes["part2_aba_stability_plasticity"]["aggregate_stats"]).set_index("model")

    apply_churkin_style(font_family="Arial", font_size=14.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.25), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.985, top=0.680, bottom=0.175, wspace=0.40)

    # --- Panel (a): 10-seed median normalized anomaly score trajectories ---
    style_subtle_grid(ax1, lock_square_aspect=False)
    t = traj["step"].to_numpy()
    # Mild 5-step rolling max strictly for crisp visual peak envelope
    def _smooth(col: str) -> np.ndarray:
        return traj[col].rolling(5, center=True, min_periods=1).max().to_numpy()

    ax1.axvspan(800, 1999, color="#e8f1f2", alpha=0.65, zorder=0)
    ax1.axvspan(2000, 2999, color="#f4eff8", alpha=0.55, zorder=0)
    ax1.axvspan(3100, 3349, color="#fdebe8", alpha=0.80, zorder=0)
    ax1.axvspan(3550, 3749, color="#fdebe8", alpha=0.80, zorder=0)

    ax1.axhline(1.0, color="#333333", linestyle=":", linewidth=1.6, zorder=2, label=r"Cutoff ($\tau_{99.5}$)")
    ax1.plot(t, _smooth("NoPlast_median"), color="#8a8a8a", linestyle="--", linewidth=1.6, zorder=2, label="No Plast.")
    ax1.plot(t, _smooth("BoundedDeltaFWP_median"), color=SUNSET_RAMP[2], linewidth=1.7, alpha=0.90, zorder=3, label="BoundedDelta FWP")
    ax1.plot(t, _smooth("TrueSinglePop_median"), color=CHURKIN_PURPLE_TEAL_EDGES[2], linewidth=1.8, alpha=0.95, zorder=4, label="True Single-Pop.")
    ax1.plot(t, _smooth("CA_NeuralBTSP_median"), color=CHURKIN_PURPLE_TEAL_EDGES[0], linewidth=2.2, zorder=5, label="CA-NeuralBTSP")

    lbl_box = {"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.85}
    ax1.text(400, 8.95, "Regime A", ha="center", va="top", fontsize=12.0, color="#333333", bbox=lbl_box, zorder=6)
    ax1.text(1400, 8.95, "Regime B\n(benign shift)", ha="center", va="top", fontsize=11.8, color="#235c61", bbox=lbl_box, zorder=6)
    ax1.text(2500, 8.95, "Return A\n(retention)", ha="center", va="top", fontsize=11.8, color="#4e2e6b", bbox=lbl_box, zorder=6)
    ax1.text(3450, 8.95, "Faults +\nRecovery", ha="center", va="top", fontsize=11.4, color="#8f2424", bbox=lbl_box, zorder=6)

    ax1.set_xlim(0, 3999)
    ax1.set_ylim(0.0, 9.35)
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.set_xlabel("Streaming Step t")
    ax1.set_ylabel(r"Score $s_t / \tau_{99.5}$ (10-seed med.)")
    ax1.set_title(r"(a) Controlled $A \rightarrow B \rightarrow A \rightarrow$ Fault Trajectories", pad=54)
    place_top_horizontal_legend(ax1, ncol=3, bbox_to_anchor=(0.53, 1.33))

    # --- Panel (b): Return-to-A 100-step burst FPR & Post-fault recovery FPR ---
    style_subtle_grid(ax2, lock_square_aspect=False)
    bar_models = [
        ("TrueSinglePop", "True Single-Pop."),
        ("BoundedDeltaFWP", "BoundedDelta FWP"),
        ("NoCompetition", "No Competition"),
        ("OnlineLOO_NLMS", "Online LOO NLMS"),
        ("BoundedRefNLMS", "BoundedRef NLMS"),
        ("NeuralBTSP", "NeuralBTSP"),
        ("CA_NeuralBTSP", "CA-NeuralBTSP"),
    ]
    yp = np.arange(len(bar_models))
    ret_burst = [100.0 * float(agg.loc[m, "return_a_burst100_fpr_mean"]) for m, _ in bar_models]
    post_fpr = [100.0 * float(agg.loc[m, "post_fault_recovery_fpr_mean"]) for m, _ in bar_models]
    bh = 0.36

    ax2.barh(
        yp + bh / 2.0,
        ret_burst,
        height=bh,
        color=CHURKIN_PURPLE_TEAL_FILLS[0],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[0],
        linewidth=1.15,
        label="Return-A Burst (100 steps)",
        zorder=3,
    )
    ax2.barh(
        yp - bh / 2.0,
        post_fpr,
        height=bh,
        color=CHURKIN_PURPLE_TEAL_FILLS[2],
        edgecolor=CHURKIN_PURPLE_TEAL_EDGES[2],
        linewidth=1.15,
        label="Post-Fault Recovery FPR",
        zorder=3,
    )
    for i, (rb, pf) in enumerate(zip(ret_burst, post_fpr)):
        is_ours = i >= len(bar_models) - 2
        fw = "bold" if is_ours else "normal"
        col = CHURKIN_PURPLE_TEAL_EDGES[0] if is_ours else "#222222"
        ax2.text(rb + 0.3, i + bh * 0.60, f"{rb:.1f}%", va="center", ha="left", fontsize=10.8, fontweight=fw, color=col, zorder=5)
        ax2.text(pf + 0.3, i - bh * 0.60, f"{pf:.1f}%", va="center", ha="left", fontsize=10.8, fontweight=fw, color=col, zorder=5)

    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for _, lbl in bar_models], fontsize=12.5)
    ax2.set_xlim(0.0, 18.2)
    ax2.set_ylim(-0.6, len(bar_models) - 0.4)
    ax2.set_xlabel("False-Positive Rate (%, lower is better)")
    ax2.set_title("(b) Forgetting Burst & Post-Fault Hangover", pad=54)
    place_top_horizontal_legend(ax2, ncol=1, bbox_to_anchor=(0.5, 1.33))

    _save_fig_bundle(fig, "aba_regime_switching")
    plt.close(fig)


def main() -> None:
    build_fig2_scale_and_online()
    build_fig3_theory_and_ghl()
    build_fig4_aba_regime_switching()
    print("Exported Fig. 2, Fig. 3, and Fig. 4 (.svg, .pdf, scratch .png) successfully.")


if __name__ == "__main__":
    main()
