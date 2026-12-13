#!/usr/bin/env python3
"""Unified R7 statistical audit (disjoint RelTrans, CATCH & DCdetector, sensitivity, LODO crossovers, prospective n=131) and Fig. 3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.scale import FuncScale
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SKILL_SCRIPTS = ROOT / ".agents" / "skills" / "beautiful-research-figures" / "scripts"
for p in (ROOT, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ieee_vector_style import (  # noqa: E402
    enforce_outside_legends,
    style_subtle_grid,
    vectorize_figure_collections,
)
from scripts.tnnls_revision.common_eval import atomic_write_json  # noqa: E402
from scripts.tnnls_revision.r6_audit.analyze_and_plot_r6 import (  # noqa: E402
    CURVE_COLS,
    PRIMARY_CONTRASTS,
    _load_shards,
    _per_dataset_and_exclusions,
    _stream_frame,
    _summarize_frame,
)
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID  # noqa: E402
from scripts.tnnls_revision.run_path_a_dev19_and_unified_audit import (  # noqa: E402
    _bh_adjust,
    _nested_lodo_3seed,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _paired_summary  # noqa: E402

SECONDARY_CONTRASTS_R7 = [
    ("S1_cal_p995_vs_SPOT_MH1DNoBank", "MH1D_Env_NoBank", "cal0.005", "MH1D_Env_NoBank", "SPOT"),
    ("S2_raw_softmax_vs_raw_l2", "Lite_Raw_Softmax", "cal0.005", "Lite_Raw_L2", "cal0.005"),
    ("S3_droptop2_vs_raw_l2", "Lite_Raw_DropTop2_L2", "cal0.005", "Lite_Raw_L2", "cal0.005"),
    ("S4_std_vs_raw_l2", "Lite_Raw_Std_L2", "cal0.005", "Lite_Raw_L2", "cal0.005"),
    ("S5_env_vs_flat_softmax_lite", "Lite_ZCA_SoftmaxEnv", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
    ("S6_mh1d_bank_vs_nobank", "MH1D_Env_Bank", "cal0.005", "MH1D_Env_NoBank", "cal0.005"),
    ("S7_mh1d_nobank_vs_raw_l2", "MH1D_Env_NoBank", "cal0.005", "MH1D_Raw_L2", "cal0.005"),
    ("S8_lite_softmax_vs_mh1d_nobank", "Lite_ZCA_Softmax", "cal0.005", "MH1D_Env_NoBank", "cal0.005"),
    ("S9_quorum_dep_vs_softmax_p995", "Lite_ZCA_Quorum", "deployed", "Lite_ZCA_Softmax", "cal0.005"),
    ("S10_quorum_p995_vs_mh1d_nobank_p995", "Lite_ZCA_Quorum", "cal0.005", "MH1D_Env_NoBank", "cal0.005"),
    ("S11_quorum_p995_vs_fisher_p995", "Lite_ZCA_Quorum", "cal0.005", "Lite_ZCA_Fisher", "cal0.005"),
    ("S12_reltrans_vs_quorum_same_ckpt", "Lite_128Dial_RelTrans", "cal0.005", "Lite_ZCA_Quorum", "cal0.005"),
    ("S13_ssm_vs_softmax_same_ckpt", "Lite_128Dial_SSM", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
    ("S14_ssm_peer_vs_softmax_same_ckpt", "Lite_128Dial_SSM_Peer", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
    ("S15_cal_p995_vs_SPOT_RelTrans", "Lite_128Dial_RelTrans", "cal0.005", "Lite_128Dial_RelTrans", "SPOT"),
    ("S16_reltrans_vs_ncad_p995", "Lite_128Dial_RelTrans", "cal0.005", "NCAD", "cal0.005"),
    ("S17_reltrans_vs_catch_p995", "Lite_128Dial_RelTrans", "cal0.005", "CATCH", "cal0.005"),
    ("S18_reltrans_vs_dcdetector_p995", "Lite_128Dial_RelTrans", "cal0.005", "DCdetector", "cal0.005"),
]


def _j_cost_crossovers(models_out: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact J(w) = (1 - ER) + w * tFPR crossovers across all evaluated archive rules."""
    candidates: list[tuple[str, str, float, float]] = []
    for mod, rules in models_out.items():
        for rule in ("SPOT", "deployed", "cal0.005"):
            if rule in rules:
                er = float(rules[rule]["event_recall"])
                fpr = float(rules[rule]["test_fpr"])
                candidates.append((mod, rule, er, fpr))

    rel = models_out["Lite_128Dial_RelTrans"]["cal0.005"]
    er0, fpr0 = float(rel["event_recall"]), float(rel["test_fpr"])
    crossovers: dict[str, Any] = {}
    for mod, rule, er, fpr in candidates:
        if mod == "Lite_128Dial_RelTrans" and rule == "cal0.005":
            continue
        key = f"{mod}|{rule}"
        if fpr < fpr0 and er < er0:
            w_star = (er0 - er) / (fpr0 - fpr)
            crossovers[key] = {"er": er, "test_fpr": fpr, "beats_reltrans_above_w": float(w_star)}
        elif fpr <= fpr0 and er >= er0:
            crossovers[key] = {"er": er, "test_fpr": fpr, "beats_reltrans_above_w": 0.0}

    winners_by_w: dict[str, Any] = {}
    for w in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0):
        scored = sorted(
            ((1.0 - er) + w * fpr, mod, rule, er, fpr) for mod, rule, er, fpr in candidates
        )
        best_j, best_m, best_r, best_er, best_fpr = scored[0]
        winners_by_w[f"w={w}"] = {
            "best_model": best_m, "best_rule": best_r, "j_best": float(best_j),
            "j_reltrans": float((1.0 - er0) + w * fpr0),
            "best_er": float(best_er), "best_tfpr": float(best_fpr),
        }
    return {"reltrans_er": er0, "reltrans_tfpr": fpr0, "crossovers": crossovers, "winners_by_w": winners_by_w}


def _summarize_sensitivity(sens_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize panel component ablations, hyperparameter grid, and paired diffs vs Disjoint_Default."""
    p_metrics = ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr")
    base = _stream_frame(sens_df, "RelTrans_Disjoint_Default", "cal0.005")
    arms_out: dict[str, Any] = {}
    arm_names = sorted(sens_df["model"].unique())
    for arm in arm_names:
        g = _stream_frame(sens_df, arm, "cal0.005")
        arms_out[arm] = _summarize_frame(g)
        if arm != "RelTrans_Disjoint_Default":
            arms_out[arm]["paired_vs_default"] = _paired_summary(g, base, p_metrics)
    # BH adjustment across sensitivity arms for pAUC@5% and test_fpr
    others = [a for a in arm_names if a != "RelTrans_Disjoint_Default"]
    for col in ("pauc_er_05", "event_recall", "test_fpr"):
        adj = _bh_adjust([arms_out[a]["paired_vs_default"][col]["p_wilcoxon"] for a in others])
        for a, pa in zip(others, adj):
            arms_out[a]["paired_vs_default"][col]["p_wilcoxon_bh"] = pa
    return arms_out


def _summarize_prospective(prosp_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize prospective n=131 cohort overall and per dataset with BH-adjusted contrasts."""
    p_metrics = ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr", "mean_delay")
    overall: dict[str, Any] = {}
    for mod in sorted(prosp_df["model"].unique()):
        overall[mod] = {}
        for rule in ("SPOT", "deployed", "cal0.005"):
            g = _stream_frame(prosp_df, mod, rule)
            if len(g):
                overall[mod][rule] = _summarize_frame(g)

    per_ds: dict[str, Any] = {}
    for ds, sub_ds in prosp_df.groupby("dataset"):
        per_ds[str(ds)] = {"n_streams": int(sub_ds[["dataset", "channel"]].drop_duplicates().shape[0])}
        for mod in sorted(sub_ds["model"].unique()):
            per_ds[str(ds)][mod] = {}
            for rule in ("SPOT", "deployed", "cal0.005"):
                g = _stream_frame(sub_ds, mod, rule)
                if len(g):
                    per_ds[str(ds)][mod][rule] = _summarize_frame(g)

    contrasts: dict[str, Any] = {}
    pairs = [
        ("P1_reltrans_vs_softmax", "Lite_128Dial_RelTrans", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
        ("P2_reltrans_vs_quorum", "Lite_128Dial_RelTrans", "cal0.005", "Lite_ZCA_Quorum", "cal0.005"),
        ("P3_ssm_vs_softmax", "Lite_128Dial_SSM", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
    ]
    for lbl, ma, ra, mb, rb in pairs:
        contrasts[lbl] = _paired_summary(_stream_frame(prosp_df, ma, ra), _stream_frame(prosp_df, mb, rb), p_metrics)
    for col in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr"):
        adj = _bh_adjust([contrasts[lbl][col]["p_wilcoxon"] for lbl, *_ in pairs])
        for (lbl, *_), pa in zip(pairs, adj):
            contrasts[lbl][col]["p_wilcoxon_bh"] = pa

    per_ds_contrasts: dict[str, Any] = {}
    for ds, sub_ds in prosp_df.groupby("dataset"):
        per_ds_contrasts[str(ds)] = _paired_summary(
            _stream_frame(sub_ds, "Lite_128Dial_RelTrans", "cal0.005"),
            _stream_frame(sub_ds, "Lite_ZCA_Softmax", "cal0.005"),
            p_metrics,
        )
    for col in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "test_fpr"):
        ds_list = sorted(per_ds_contrasts.keys())
        adj = _bh_adjust([per_ds_contrasts[d][col]["p_wilcoxon"] for d in ds_list])
        for d, pa in zip(ds_list, adj):
            per_ds_contrasts[d][col]["p_wilcoxon_bh"] = pa

    return {
        "n_streams": int(prosp_df[["dataset", "channel"]].drop_duplicates().shape[0]),
        "overall": overall,
        "per_dataset": per_ds,
        "contrasts": contrasts,
        "per_dataset_reltrans_vs_softmax": per_ds_contrasts,
    }


def _plot_fig3_r7(summary: dict[str, Any], out_stem: Path) -> None:
    """Generate true-vector IEEE two-column Fig. 3 (118-stream low-FPR ER-vs-FPR curves + CATCH/DCdetector)."""
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333", "axes.linewidth": 0.75,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
        "axes.labelsize": 8.5, "axes.titlesize": 8.6, "legend.fontsize": 7.2,
        "figure.dpi": 300,
    })

    xs = np.array([0.0, *(100.0 * f for f in FPR_GRID)], dtype=np.float64)
    fwd = lambda x: np.sqrt(np.maximum(x, 0.0))
    inv = lambda x: np.maximum(x, 0.0) ** 2

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.25), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.180, top=0.655, wspace=0.065)

    def _draw_panel(ax: plt.Axes, specs: list[tuple[str, str, str, str, str]], xmax: float, xticks: list[float], title: str, title_y: float) -> None:
        style_subtle_grid(ax, major_lw=0.65, major_alpha=0.25, minor_lw=0.3, minor_alpha=0.14, lock_square_aspect=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xscale(FuncScale(ax, (fwd, inv)))
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(0.0, 0.94)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{int(t)}" if t >= 1 else "0" for t in xticks])
        ax.axvspan(0.0, 5.0, color="#eef5f5", alpha=0.70, zorder=0)
        ax.axvline(1.0, color="#999999", lw=0.7, ls=":", zorder=1)
        ax.axvline(5.0, color="#bbbbbb", lw=0.6, ls=":", zorder=1)

        handles: list[Line2D] = []
        for mod, lbl, col, ls, r_auto in specs:
            d_p995 = summary["models"][mod]["cal0.005"]
            d_spot = summary["models"][mod].get(r_auto)
            ys = np.array([0.0, *(d_p995[c] for c in CURVE_COLS)], dtype=np.float64)
            lw = 2.0 if mod == "Lite_128Dial_RelTrans" else 1.45
            ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=3)
            handles.append(Line2D([0], [0], color=col, lw=lw, ls=ls, label=f"{lbl} ({d_p995['pauc_er_05']:.2f})"))

            x_p, y_p = 100.0 * d_p995["test_fpr"], d_p995["event_recall"]
            if d_spot is not None:
                x_s, y_s = 100.0 * d_spot["test_fpr"], d_spot["event_recall"]
                ax.plot([x_s, x_p], [y_s, y_p], color=col, lw=0.85, ls="-", alpha=0.55, zorder=4)
                ax.scatter([x_s], [y_s], s=26, facecolors="white", edgecolors=col, linewidths=1.1, marker="o", zorder=5)
            ax.scatter([x_p], [y_p], s=28, facecolors=col, edgecolors="#222222", linewidths=0.5, marker="D", zorder=6)

        ax.set_title(title, y=title_y, fontweight="bold")
        ax.set_xlabel("Test False-Positive Rate (%)  [sqrt scale]", labelpad=2.5)
        ax.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.015),
            ncol=2, frameon=False, handlelength=1.45, columnspacing=0.75,
            handletextpad=0.35, labelspacing=0.18,
        )

    specs_a = [
        ("Lite_128Dial_RelTrans", "Relational-transition panel", "#0d7377", "-", "SPOT"),
        ("Lite_ZCA_Softmax", "Scalar softmax", "#1d4e89", "--", "SPOT"),
        ("Lite_ZCA_Quorum", "Binary voting", "#a31d3d", "-.", "deployed"),
        ("Lite_Raw_L2", "Raw L2", "#4e4e4e", ":", "SPOT"),
    ]
    specs_b = [
        ("Lite_128Dial_RelTrans", "Relational-transition panel", "#0d7377", "-", "SPOT"),
        ("Lite_ZCA_Softmax", "Scalar softmax", "#1d4e89", "--", "SPOT"),
        ("NCAD", "NCAD", "#6a408d", "-", "SPOT"),
        ("DCdetector", "DCdetector", "#2b8a3e", "-.", "SPOT"),
        ("AnomalyTransformer", "Anomaly Transf.", "#8c6d31", "--", "SPOT"),
        ("TimesNet", "TimesNet", "#e13661", ":", "SPOT"),
        ("CATCH", "CATCH", "#d97706", "-", "SPOT"),
        ("TranAD", "TranAD", "#4e4e4e", "-.", "SPOT"),
        ("PCA-LinPred-LN", "PCA Linear (LN)", "#8a8a8a", ":", "SPOT"),
    ]

    _draw_panel(ax_a, specs_a, xmax=22.0, xticks=[0, 1, 2, 5, 10, 15, 20], title="(a) Core L-JEPA Scoring Rules (pAUC@5%)", title_y=1.50)
    _draw_panel(ax_b, specs_b, xmax=38.0, xticks=[0, 1, 2, 5, 10, 20, 35], title="(b) JEPA vs. External Baselines (pAUC@5%)", title_y=1.50)
    ax_a.set_ylabel("Causal Event Recall (ER)")

    halo = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88)
    ax_a.text(1.55, 0.035, "0-5% FPR\n(pAUC@5%)", ha="center", va="bottom", fontsize=7.4, color="#3b6e70", zorder=7)
    ax_a.annotate(
        "Signal:\nhigher curve", xy=(1.8, 0.705), xytext=(0.08, 0.80),
        fontsize=7.4, fontweight="bold", color="#0d7377", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#0d7377", lw=0.95, shrinkA=0, shrinkB=2),
    )
    d_rel = summary["models"]["Lite_128Dial_RelTrans"]["cal0.005"]
    ys_rel = np.array([0.0, *(d_rel[c] for c in CURVE_COLS)], dtype=np.float64)
    x_p_rel, y_p_rel = 100.0 * d_rel["test_fpr"], d_rel["event_recall"]
    x_curve_rel = float(np.interp(y_p_rel, ys_rel, xs))
    ax_a.annotate(
        "", xy=(x_p_rel - 0.35, y_p_rel), xytext=(x_curve_rel + 0.08, y_p_rel),
        arrowprops=dict(arrowstyle="<->", color="#444444", lw=0.95, ls="--"), zorder=7,
    )
    ax_a.text(
        5.2, y_p_rel + 0.055, "Drift gap", ha="center", va="center", fontsize=7.3, fontweight="bold",
        color="#333333", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=8,
    )
    ax_a.annotate(
        "Threshold:\nSPOT -> p99.5", xy=(6.6, 0.51), xytext=(8.8, 0.22),
        fontsize=7.4, fontweight="bold", color="#333333", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95, shrinkA=0, shrinkB=2),
    )

    ax_b.text(1.55, 0.035, "0-5% FPR", ha="center", va="bottom", fontsize=7.4, color="#3b6e70", zorder=7)
    ax_b.annotate(
        "JEPA: >2x low-FPR area", xy=(10.1, 0.90), xytext=(15.0, 0.865),
        fontsize=7.4, fontweight="bold", color="#0d7377", va="center", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#0d7377", lw=0.95, shrinkA=0, shrinkB=2),
    )
    ax_b.annotate(
        "Reconstructors:\n19-33% test FPR", xy=(23.5, 0.58), xytext=(18.0, 0.21),
        fontsize=7.4, fontweight="bold", color="#666666", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.95, shrinkA=0, shrinkB=2),
    )

    m_handles = [
        Line2D([0], [0], color="#444444", lw=1.5, label="Threshold-free FPR curve (0.1%-10%)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#333333", markersize=5.2, label="SPOT or deployed binary voting"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#333333", markeredgecolor="#222222", markersize=4.8, label="Empirical p99.5"),
    ]
    fig.legend(handles=m_handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, frameon=False, fontsize=7.5, handletextpad=0.45, columnspacing=1.2)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    vectorize_figure_collections(fig)
    enforce_outside_legends(fig)
    for ext in ("svg", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), format=ext, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-prospective", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    rep = ROOT / "reports"
    fac = _load_shards(rep, "r7_factorial_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    ext_r6 = _load_shards(rep, "r6_external_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    ext_r7 = _load_shards(rep, "r7_recent_ext_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    prm = _load_shards(rep, "r7_blockperm_shard*.csv", ["dataset", "channel", "seed", "model"])
    sens = _load_shards(rep, "r7_panel_sens_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    all_df = pd.concat([fac, ext_r6, ext_r7], ignore_index=True)

    models_out: dict[str, dict[str, Any]] = {}
    for mod in sorted(all_df["model"].unique()):
        models_out[mod] = {}
        for rule in ("SPOT", "deployed", "cal0.005", "posthoc_f01", "posthoc_f05"):
            g = _stream_frame(all_df, mod, rule)
            if len(g):
                models_out[mod][rule] = _summarize_frame(g)

    p_metrics = ("event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr", "mean_delay", "pauc_er_05", "pauc_er_01")
    primary: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in PRIMARY_CONTRASTS:
        primary[lbl] = _paired_summary(_stream_frame(all_df, ma, ra), _stream_frame(all_df, mb, rb), p_metrics)

    # Archival 4-test / 16-test BH (Contrasts 1-4) AND full 5-test / 20-test BH (Contrasts 1-5)
    c14 = PRIMARY_CONTRASTS[:4]
    for col in ("event_recall", "er_excess_perm", "f1", "test_fpr", "pauc_er_05", "pauc_er_01"):
        adj4 = _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, *_ in c14])
        for (lbl, *_), pa in zip(c14, adj4):
            primary[lbl][col]["p_wilcoxon_bh4"] = pa
        adj5 = _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, *_ in PRIMARY_CONTRASTS])
        for (lbl, *_), pa in zip(PRIMARY_CONTRASTS, adj5):
            primary[lbl][col]["p_wilcoxon_bh5"] = pa

    jk16 = [(lbl, col) for lbl, *_ in c14 for col in ("event_recall", "er_excess_perm", "f1", "test_fpr")]
    for (lbl, col), pa in zip(jk16, _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, col in jk16])):
        primary[lbl][col]["p_wilcoxon_bh16"] = pa

    jk20 = [(lbl, col) for lbl, *_ in PRIMARY_CONTRASTS for col in ("event_recall", "er_excess_perm", "f1", "test_fpr")]
    for (lbl, col), pa in zip(jk20, _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, col in jk20])):
        primary[lbl][col]["p_wilcoxon_bh20"] = pa

    secondary: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in SECONDARY_CONTRASTS_R7:
        secondary[lbl] = _paired_summary(_stream_frame(all_df, ma, ra), _stream_frame(all_df, mb, rb), p_metrics)
    for col in ("pauc_er_05", "pauc_er_01", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr"):
        adj_s = _bh_adjust([secondary[lbl][col]["p_wilcoxon"] for lbl, *_ in SECONDARY_CONTRASTS_R7])
        for (lbl, *_), pa in zip(SECONDARY_CONTRASTS_R7, adj_s):
            secondary[lbl][col]["p_wilcoxon_bh_sec"] = pa

    p_st = prm.groupby(["model", "dataset", "channel"], as_index=False)[["chron_hfpr", "perm_hfpr", "tau_int"]].mean()
    block_perm: dict[str, Any] = {}
    for mod, g in p_st.groupby("model"):
        c_m, p_m = float(g["chron_hfpr"].mean()), float(g["perm_hfpr"].mean())
        block_perm[str(mod)] = {
            "n_streams": int(len(g)),
            "chron_hfpr": c_m, "chron_hfpr_med": float(g["chron_hfpr"].median()),
            "perm_hfpr": p_m, "perm_hfpr_med": float(g["perm_hfpr"].median()),
            "drop_pct": float(100.0 * (1.0 - p_m / max(c_m, 1e-12))),
            "tau_int_med": float(g["tau_int"].median()),
        }

    lite_dep = _stream_frame(fac, "Lite_ZCA_Quorum", "deployed").set_index(["dataset", "channel"])
    lite_p995 = _stream_frame(fac, "Lite_ZCA_Quorum", "cal0.005").set_index(["dataset", "channel"])
    sc_l_spot = _stream_frame(fac, "Lite_ZCA_Softmax", "SPOT").set_index(["dataset", "channel"]).loc[lite_dep.index]
    sc_l_p995 = _stream_frame(fac, "Lite_ZCA_Softmax", "cal0.005").set_index(["dataset", "channel"]).loc[lite_dep.index]
    rel_spot = _stream_frame(fac, "Lite_128Dial_RelTrans", "SPOT").set_index(["dataset", "channel"]).loc[lite_dep.index]
    rel_p995 = _stream_frame(fac, "Lite_128Dial_RelTrans", "cal0.005").set_index(["dataset", "channel"]).loc[lite_dep.index]
    mh_nb_spot = _stream_frame(fac, "MH1D_Env_NoBank", "SPOT").set_index(["dataset", "channel"]).loc[lite_dep.index]
    mh_nb_p995 = _stream_frame(fac, "MH1D_Env_NoBank", "cal0.005").set_index(["dataset", "channel"]).loc[lite_dep.index]

    m1 = lite_dep["n_cal"] >= 500
    m2 = m1 & (lite_dep["hold_fpr"] <= 0.05)
    m3 = m2 & (lite_dep["ks_norm"] <= 0.50)

    def _hyb(mask: pd.Series, fb: pd.DataFrame) -> dict[str, float]:
        return {
            c: float(np.nanmean(np.where(mask, lite_dep[c], fb[c])))
            for c in ("event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "fa_ep_1k_test")
        }

    screening = {
        "stage1_ncal500": _summarize_frame(lite_dep.loc[m1].reset_index()),
        "stage2_hfpr05": _summarize_frame(lite_dep.loc[m2].reset_index()),
        "stage3_ks50": _summarize_frame(lite_dep.loc[m3].reset_index()),
        "hybrid_Lite_plus_LiteSoftmax_SPOT": _hyb(m3, sc_l_spot),
        "hybrid_Lite_plus_LiteSoftmax_p995": _hyb(m3, sc_l_p995),
    }

    weights = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)
    lodo = {
        "fb_LiteSoftmax_SPOT": _nested_lodo_3seed(lite_dep, sc_l_spot, weights),
        "fb_LiteSoftmax_p995": _nested_lodo_3seed(lite_dep, sc_l_p995, weights),
        "fb_MH1DNoBank_SPOT": _nested_lodo_3seed(lite_dep, mh_nb_spot, weights),
        "fb_MH1DNoBank_p995": _nested_lodo_3seed(lite_dep, mh_nb_p995, weights),
        "fb_RelTrans_SPOT": _nested_lodo_3seed(lite_dep, rel_spot, weights),
        "fb_RelTrans_p995": _nested_lodo_3seed(lite_dep, rel_p995, weights),
    }

    per_ds_rel_soft, excl_rel_soft = _per_dataset_and_exclusions(
        rel_p995.reset_index(), sc_l_p995.reset_index(), lite_dep.reset_index(), lodo["fb_RelTrans_p995"]["per_ds_w3"],
    )
    prosp_summary: dict[str, Any] = {}
    if not args.skip_prospective:
        prosp_df = _load_shards(rep, "r7_prospective_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
        prosp_summary = _summarize_prospective(prosp_df)

    summary = {
        "n_streams_fac": int(fac[["dataset", "channel"]].drop_duplicates().shape[0]),
        "n_streams_ext_r6": int(ext_r6[["dataset", "channel"]].drop_duplicates().shape[0]),
        "n_streams_ext_r7": int(ext_r7[["dataset", "channel"]].drop_duplicates().shape[0]),
        "models": models_out,
        "primary_contrasts": primary,
        "secondary_contrasts": secondary,
        "block_perm": block_perm,
        "screening": screening,
        "lodo": lodo,
        "lodo_crossovers": _j_cost_crossovers(models_out),
        "per_dataset_reltrans_vs_softmax": per_ds_rel_soft,
        "exclusions_reltrans_vs_softmax": excl_rel_soft,
        "panel_sensitivity": _summarize_sensitivity(sens),
        "prospective": prosp_summary,
    }
    out_json = rep / "r7_unified_summary.json"
    atomic_write_json(summary, out_json)
    print(f"[R7-AUDIT] Wrote {out_json}", flush=True)

    if not args.no_plot:
        fig_stem = ROOT / "paper" / "NCAD_CS" / "figures" / "operating_and_horizon_tradeoffs"
        _plot_fig3_r7(summary, fig_stem)
        print(f"[R7-AUDIT] Saved vector Fig. 3 to {fig_stem}.pdf and .svg", flush=True)


if __name__ == "__main__":
    main()
