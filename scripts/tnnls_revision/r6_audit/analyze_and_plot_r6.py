#!/usr/bin/env python3
"""Unified R6 statistical audit (full factorial, external p99.5, curves, BH-4/16, LODO) and Fig. 3."""

from __future__ import annotations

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
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID  # noqa: E402
from scripts.tnnls_revision.run_path_a_dev19_and_unified_audit import (  # noqa: E402
    _bh_adjust,
    _nested_lodo_3seed,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import _paired_summary  # noqa: E402

CURVE_COLS = [f"er_f{int(round(f * 10000)):04d}" for f in FPR_GRID]
ZERO_TUNE_DS = {"SMD", "Exathlon", "PSM", "creditcard"}
TUNED_UNSEEN_DS = {"SMAP", "MSL", "Daphnet", "OPPORTUNITY"}

# Five primary clean contrasts (single-checkpoint Lite + calibration move + 128-dial RelTrans)
PRIMARY_CONTRASTS = [
    ("C1_cal_p995_vs_SPOT_LiteSoftmax", "Lite_ZCA_Softmax", "cal0.005", "Lite_ZCA_Softmax", "SPOT"),
    ("C2_quorum_vs_softmax_same_ckpt", "Lite_ZCA_Quorum", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
    ("C3_softmax_vs_mahal_same_ckpt", "Lite_ZCA_Softmax", "cal0.005", "Lite_ZCA_Mahal_L2", "cal0.005"),
    ("C4_zca_vs_raw_same_ckpt", "Lite_ZCA_Mahal_L2", "cal0.005", "Lite_Raw_L2", "cal0.005"),
    ("C5_reltrans_vs_softmax_same_ckpt", "Lite_128Dial_RelTrans", "cal0.005", "Lite_ZCA_Softmax", "cal0.005"),
]

SECONDARY_CONTRASTS = [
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
]


def _load_shards(rep: Path, pattern: str, dedup: list[str]) -> pd.DataFrame:
    paths = sorted(rep.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shard CSVs matching {pattern} in {rep}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df.drop_duplicates(subset=dedup, keep="last").reset_index(drop=True)


def _stream_frame(df: pd.DataFrame, model: str, rule: str) -> pd.DataFrame:
    sub = df[(df["model"] == model) & (df["rule"] == rule)]
    if sub.empty:
        return sub
    g = sub.groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)
    # Propagate curve + PR-AUC columns onto cal0.005 from SPOT/deployed if NaN
    if "pr_auc" in g.columns and g["pr_auc"].isna().all():
        ref = df[(df["model"] == model) & (df["rule"].isin(["SPOT", "deployed"]))]
        if not ref.empty:
            rg = ref.groupby(["dataset", "channel"], as_index=False)["pr_auc"].mean()
            g = g.drop(columns=["pr_auc"]).merge(rg, on=["dataset", "channel"], how="left")
    return g


def _summarize_frame(g: pd.DataFrame) -> dict[str, Any]:
    cols = [
        "f1", "event_recall", "er_perm", "er_excess_perm", "pr_auc",
        "hold_fpr", "test_fpr", "fa_ep_1k_test", "mean_delay",
        "pauc_er_05", "pauc_er_01", *CURVE_COLS,
    ]
    out: dict[str, Any] = {"n_streams": int(len(g))}
    for c in cols:
        if c in g.columns:
            arr = g[c].to_numpy(dtype=np.float64)
            out[c] = float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")
    out["hold_fpr_med"] = float(np.nanmedian(g["hold_fpr"]))
    out["test_fpr_med"] = float(np.nanmedian(g["test_fpr"]))
    out["fa_ep_1k_test_med"] = float(np.nanmedian(g["fa_ep_1k_test"]))
    return out


def _per_dataset_and_exclusions(
    st_lite: pd.DataFrame, st_sc: pd.DataFrame, st_dep: pd.DataFrame, lodo_w3: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mg = st_lite.merge(st_sc, on=["dataset", "channel"], suffixes=("_l", "_s")).merge(
        st_dep[["dataset", "channel", "hold_fpr", "ks_norm", "k_channels"]], on=["dataset", "channel"],
    )
    per_ds: dict[str, Any] = {}
    for ds, g in mg.groupby("dataset"):
        per_ds[str(ds)] = {
            "n": int(len(g)),
            "k": int(round(float(g["k_channels"].iloc[0]))),
            "lite_er": float(np.nanmean(g["event_recall_l"])),
            "sc_er": float(np.nanmean(g["event_recall_s"])),
            "lite_exc": float(np.nanmean(g["er_excess_perm_l"])),
            "sc_exc": float(np.nanmean(g["er_excess_perm_s"])),
            "lite_f1": float(np.nanmean(g["f1_l"])),
            "sc_f1": float(np.nanmean(g["f1_s"])),
            "lite_tfpr": float(np.nanmean(g["test_fpr_l"])),
            "sc_tfpr": float(np.nanmean(g["test_fpr_s"])),
            "lite_pauc05": float(np.nanmean(g["pauc_er_05_l"])),
            "sc_pauc05": float(np.nanmean(g["pauc_er_05_s"])),
            "dep_hfpr_mean": float(np.nanmean(g["hold_fpr"])),
            "dep_hfpr_p95": float(np.nanpercentile(g["hold_fpr"], 95)),
            "dep_hfpr_le5_pct": float(100.0 * np.mean(g["hold_fpr"] <= 0.05)),
            "dep_ks_mean": float(np.nanmean(g["ks_norm"])),
            "lodo_w3": lodo_w3.get(str(ds), {}),
        }

    subsets = [
        ("zero_tune_4", mg["dataset"].isin(ZERO_TUNE_DS)),
        ("gecco_1", mg["dataset"] == "GECCO"),
        ("tuned_unseen_4", mg["dataset"].isin(TUNED_UNSEEN_DS)),
        *[(f"excl_{ds}", mg["dataset"] != ds) for ds in ("SMAP", "SMD", "MSL", "OPPORTUNITY", "Daphnet", "Exathlon")],
    ]
    excl: dict[str, Any] = {}
    for name, mask in subsets:
        sub_l = st_lite.merge(mg.loc[mask, ["dataset", "channel"]], on=["dataset", "channel"])
        sub_s = st_sc.merge(mg.loc[mask, ["dataset", "channel"]], on=["dataset", "channel"])
        p = _paired_summary(sub_l, sub_s, ("event_recall", "er_excess_perm", "f1", "test_fpr", "pauc_er_05"))
        excl[name] = {
            "n": int(mask.sum()),
            **{k: {"diff": p[k]["diff"], "p_wilcoxon": p[k]["p_wilcoxon"]} for k in ("event_recall", "er_excess_perm", "f1", "test_fpr", "pauc_er_05")},
        }
    return per_ds, excl


def _plot_fig3_archive_curves(summary: dict[str, Any], out_stem: Path) -> None:
    """Generate true-vector IEEE two-column Fig. 3 (118-stream low-FPR ER-vs-FPR curves)."""
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333", "axes.linewidth": 0.75,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
        "axes.labelsize": 8.5, "axes.titlesize": 8.6, "legend.fontsize": 7.5,
        "figure.dpi": 300,
    })

    xs = np.array([0.0, *(100.0 * f for f in FPR_GRID)], dtype=np.float64)
    fwd = lambda x: np.sqrt(np.maximum(x, 0.0))
    inv = lambda x: np.maximum(x, 0.0) ** 2

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.15), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.185, top=0.675, wspace=0.065)

    def _draw_panel(ax: plt.Axes, specs: list[tuple[str, str, str, str, str]], xmax: float, xticks: list[float], title: str) -> None:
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
            lw = 2.0 if mod == "Lite_128Dial_RelTrans" else 1.55
            ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=3)
            handles.append(Line2D([0], [0], color=col, lw=lw, ls=ls, label=f"{lbl} ({d_p995['pauc_er_05']:.2f})"))

            x_p, y_p = 100.0 * d_p995["test_fpr"], d_p995["event_recall"]
            if d_spot is not None:
                x_s, y_s = 100.0 * d_spot["test_fpr"], d_spot["event_recall"]
                ax.plot([x_s, x_p], [y_s, y_p], color=col, lw=0.9, ls="-", alpha=0.55, zorder=4)
                ax.scatter([x_s], [y_s], s=28, facecolors="white", edgecolors=col, linewidths=1.15, marker="o", zorder=5)
            ax.scatter([x_p], [y_p], s=30, facecolors=col, edgecolors="#222222", linewidths=0.5, marker="D", zorder=6)

        ax.set_title(title, y=1.44, fontweight="bold")
        ax.set_xlabel("Test False-Positive Rate (%)  [sqrt scale]", labelpad=2.5)
        ax.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.015),
            ncol=2, frameon=False, handlelength=1.55, columnspacing=0.85,
            handletextpad=0.4, labelspacing=0.20,
        )

    specs_a = [
        ("Lite_128Dial_RelTrans", "128-Dial Rel.-Trans.", "#0d7377", "-", "SPOT"),
        ("Lite_ZCA_Softmax", "ZCA Softmax", "#1d4e89", "--", "SPOT"),
        ("Lite_ZCA_Quorum", "Binary Quorum", "#a31d3d", "-.", "deployed"),
        ("Lite_Raw_L2", "Raw L2", "#4e4e4e", ":", "SPOT"),
    ]
    specs_b = [
        ("Lite_128Dial_RelTrans", "128-Dial Rel.-Trans.", "#0d7377", "-", "SPOT"),
        ("Lite_ZCA_Softmax", "ZCA Softmax", "#1d4e89", "--", "SPOT"),
        ("Lite_ZCA_Quorum", "Binary Quorum", "#a31d3d", "-.", "deployed"),
        ("NCAD", "NCAD", "#6a408d", "-", "SPOT"),
        ("AnomalyTransformer", "Anomaly Transf.", "#8c6d31", "--", "SPOT"),
        ("TimesNet", "TimesNet", "#e13661", ":", "SPOT"),
        ("TranAD", "TranAD", "#4e4e4e", "-.", "SPOT"),
        ("PCA-LinPred-LN", "PCA Linear (LN)", "#8a8a8a", ":", "SPOT"),
    ]

    _draw_panel(ax_a, specs_a, xmax=22.0, xticks=[0, 1, 2, 5, 10, 15, 20], title="(a) Core Lite Scoring Rules (pAUC@5%)")
    _draw_panel(ax_b, specs_b, xmax=38.0, xticks=[0, 1, 2, 5, 10, 20, 35], title="(b) JEPA vs. External Baselines (pAUC@5%)")
    ax_a.set_ylabel("Causal Event Recall (ER)")

    # Crisp on-plot callouts tied to "Signal, Threshold, or Drift?"
    halo = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88)
    ax_a.text(1.55, 0.035, "0\u20135% FPR\n(pAUC@5%)", ha="center", va="bottom", fontsize=7.5, color="#3b6e70", zorder=7)
    ax_a.annotate(
        "Signal:\nhigher curve", xy=(1.8, 0.705), xytext=(0.08, 0.80),
        fontsize=7.5, fontweight="bold", color="#0d7377", bbox=halo, zorder=8,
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
        5.5, y_p_rel, "Drift gap", ha="center", va="center", fontsize=7.5, fontweight="bold",
        color="#333333", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92), zorder=8,
    )
    ax_a.annotate(
        "Threshold:\nSPOT \u2192 p99.5", xy=(6.6, 0.51), xytext=(8.6, 0.23),
        fontsize=7.5, fontweight="bold", color="#333333", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95, shrinkA=0, shrinkB=2),
    )

    ax_b.text(1.55, 0.035, "0\u20135% FPR", ha="center", va="bottom", fontsize=7.5, color="#3b6e70", zorder=7)
    ax_b.annotate(
        "JEPA: 2\u00d7 low-FPR area", xy=(10.1, 0.90), xytext=(15.5, 0.865),
        fontsize=7.5, fontweight="bold", color="#0d7377", va="center", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#0d7377", lw=0.95, shrinkA=0, shrinkB=2),
    )
    ax_b.annotate(
        "Reconstructors:\n19\u201333% test FPR", xy=(23.5, 0.58), xytext=(18.5, 0.22),
        fontsize=7.5, fontweight="bold", color="#666666", bbox=halo, zorder=8,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.95, shrinkA=0, shrinkB=2),
    )

    # Shared marker key below x-axis (strictly external to both panels)
    m_handles = [
        Line2D([0], [0], color="#444444", lw=1.5, label="Threshold-free FPR curve (0.1%\u201310%)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#333333", markersize=5.4, label="Autonomous SPOT / Deployed"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#333333", markeredgecolor="#222222", markersize=5.0, label="Autonomous p99.5"),
    ]
    fig.legend(handles=m_handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, frameon=False, fontsize=7.6, handletextpad=0.45, columnspacing=1.2)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    vectorize_figure_collections(fig)
    enforce_outside_legends(fig)
    for ext in ("svg", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), format=ext, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    rep = ROOT / "reports"
    fac = _load_shards(rep, "r6_factorial_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    ext = _load_shards(rep, "r6_external_shard*.csv", ["dataset", "channel", "seed", "model", "rule"])
    prm = _load_shards(rep, "r6_blockperm_shard*.csv", ["dataset", "channel", "seed", "model"])
    all_df = pd.concat([fac, ext], ignore_index=True)

    # 1. Model x Rule summary across all 118 archive streams
    models_out: dict[str, dict[str, Any]] = {}
    for mod in sorted(all_df["model"].unique()):
        models_out[mod] = {}
        for rule in ("SPOT", "deployed", "cal0.005", "posthoc_f01", "posthoc_f05"):
            g = _stream_frame(all_df, mod, rule)
            if len(g):
                models_out[mod][rule] = _summarize_frame(g)

    # 2. Primary contrasts (4-test per-metric BH AND 16-test joint family BH) + secondary contrasts
    p_metrics = ("event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr", "mean_delay", "pauc_er_05", "pauc_er_01")
    primary: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in PRIMARY_CONTRASTS:
        primary[lbl] = _paired_summary(_stream_frame(all_df, ma, ra), _stream_frame(all_df, mb, rb), p_metrics)

    # 5-test per-metric BH and 20-test joint family-wide BH across primary contrasts
    for col in ("event_recall", "er_excess_perm", "f1", "test_fpr", "pauc_er_05", "pauc_er_01"):
        adj5 = _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, *_ in PRIMARY_CONTRASTS])
        for (lbl, *_), p_adj in zip(PRIMARY_CONTRASTS, adj5):
            primary[lbl][col]["p_wilcoxon_bh5"] = p_adj

    joint_keys = [(lbl, col) for lbl, *_ in PRIMARY_CONTRASTS for col in ("event_recall", "er_excess_perm", "f1", "test_fpr")]
    adj20 = _bh_adjust([primary[lbl][col]["p_wilcoxon"] for lbl, col in joint_keys])
    for (lbl, col), p_adj in zip(joint_keys, adj20):
        primary[lbl][col]["p_wilcoxon_bh20"] = p_adj

    secondary: dict[str, Any] = {}
    for lbl, ma, ra, mb, rb in SECONDARY_CONTRASTS:
        secondary[lbl] = _paired_summary(_stream_frame(all_df, ma, ra), _stream_frame(all_df, mb, rb), p_metrics)

    # 3. Unified Block-Permutation Held-Out FPR summary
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

    # 4. Screening, complete hybrids, and 3-seed nested LODO (using clean R6 unified arms)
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
        "screened_LiteQuorum_p995": _summarize_frame(lite_p995.loc[m3].reset_index()),
        "screened_LiteSoftmax_p995": _summarize_frame(sc_l_p995.loc[m3].reset_index()),
        "screened_LiteSoftmax_SPOT": _summarize_frame(sc_l_spot.loc[m3].reset_index()),
        "screened_MH1DNoBank_p995": _summarize_frame(mh_nb_p995.loc[m3].reset_index()),
        "screened_LiteFisher_p995": _summarize_frame(_stream_frame(fac, "Lite_ZCA_Fisher", "cal0.005").set_index(["dataset", "channel"]).loc[lite_dep.index].loc[m3].reset_index()),
        "hybrid_Lite_plus_LiteSoftmax_SPOT": _hyb(m3, sc_l_spot),
        "hybrid_Lite_plus_LiteSoftmax_p995": _hyb(m3, sc_l_p995),
        "hybrid_Lite_plus_MH1DNoBank_SPOT": _hyb(m3, mh_nb_spot),
        "hybrid_Lite_plus_MH1DNoBank_p995": _hyb(m3, mh_nb_p995),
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

    per_ds_same, excl_same = _per_dataset_and_exclusions(
        lite_p995.reset_index(), sc_l_p995.reset_index(), lite_dep.reset_index(), lodo["fb_LiteSoftmax_p995"]["per_ds_w3"],
    )
    per_ds_rel_soft, excl_rel_soft = _per_dataset_and_exclusions(
        rel_p995.reset_index(), sc_l_p995.reset_index(), lite_dep.reset_index(), lodo["fb_RelTrans_p995"]["per_ds_w3"],
    )
    per_ds_mh, excl_mh = _per_dataset_and_exclusions(
        lite_p995.reset_index(), mh_nb_p995.reset_index(), lite_dep.reset_index(), lodo["fb_MH1DNoBank_p995"]["per_ds_w3"],
    )

    summary = {
        "n_streams_fac": int(fac[["dataset", "channel"]].drop_duplicates().shape[0]),
        "n_streams_ext": int(ext[["dataset", "channel"]].drop_duplicates().shape[0]),
        "models": models_out,
        "primary_contrasts": primary,
        "secondary_contrasts": secondary,
        "block_perm": block_perm,
        "screening": screening,
        "lodo": lodo,
        "per_dataset_same_ckpt": per_ds_same,
        "exclusions_same_ckpt": excl_same,
        "per_dataset_reltrans_vs_softmax": per_ds_rel_soft,
        "exclusions_reltrans_vs_softmax": excl_rel_soft,
        "per_dataset_vs_mh1d": per_ds_mh,
        "exclusions_vs_mh1d": excl_mh,
    }
    out_json = rep / "r6_unified_summary.json"
    atomic_write_json(summary, out_json)
    print(f"[R6-AUDIT] Wrote {out_json}", flush=True)

    fig_stem = ROOT / "paper" / "NCAD_CS" / "figures" / "operating_and_horizon_tradeoffs"
    _plot_fig3_archive_curves(summary, fig_stem)
    print(f"[R6-AUDIT] Saved vector Fig. 3 to {fig_stem}.pdf and .svg", flush=True)


if __name__ == "__main__":
    main()
