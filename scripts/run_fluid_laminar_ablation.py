#!/usr/bin/env python3
"""Controlled Multi-Seed Ablation of Fluid-Dynamics Laminar-JEPA Mechanisms (19 Dev Streams x 3 Seeds).

Evaluates 15 cleanly named arms from 2 trained models (`LJEPA_Base` and `FluidFlow_JEPA`)
under the strictly disjoint 5-block chronological protocol (`X_fit -> X_sel -> X_q -> X_cal -> X_hold`)
with matched empirical `p99.5` calibration on `X_cal` and strictly causal `trailing` mapping:

  From `LJEPA_Base` (10 arms):
    - Baselines: `Base_RelTrans`, `Base_ZCA_Softmax`
    - Idea 2 (Cross-Scale Cascade): `Cascade_PureRatio`, `Cascade_FluxEnergy`, `Cascade_RelTrans`
    - Idea 3 (Reynolds SPD Manifold): `SPD_LogEuc_Static`, `SPD_LogEuc_Clamped`,
      `SPD_Shear_Clamped`, `SPD_BuresWass_Static`, `SPD_RelTrans_Hybrid`

  From `FluidFlow_JEPA` (5 arms):
    - Idea 1 (Dissipative Flow + Local Re): `Flow_RelTrans`, `Flow_ZCA_Softmax`,
      `Flow_LocalRe`, `Flow_LocalRe_Clamped`
    - Synergy check: `Flow_SPD_Clamped`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_btsp_arch_ablation import _apply_probe, _extract_z_ctx
from scripts.run_laminar_paired_benchmarks import (
    C,
    S,
    W,
    _fast_val_checkpoint_train,
    _standardize_arrays,
    load_stream,
)
from scripts.tnnls_revision.common_eval import (
    _rate_threshold,
    atomic_write_csv,
    atomic_write_json,
    compute_rankme,
    load_streams_19,
    longest_nominal_run,
)
from scripts.tnnls_revision.r6_audit.common_r6 import saliency_rms_np
from scripts.tnnls_revision.r8_revision.run_controlled_drift_and_absorption import (
    DRIFT_MODES,
    _apply_drift,
    _inject_fault,
    _recovery_steps,
)
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _fast_event_stats,
    _fast_segs,
    _split_nominal_5block_post,
)
from src.config import CSMConfig
from src.data.data_loader import DataLoader
from src.models.fluid_laminar_jepa import FluidFlowLaminarJEPAModel, build_fluid_laminar_model
from src.models.laminar_jepa import LaminarJEPAModel
from src.scoring.evt_calibrator import compute_excess_kurtosis
from src.scoring.fluid_monitors import (
    CrossScaleCascadeMonitor,
    LocalReynoldsMonitor,
    ReynoldsSPDMonitor,
    compute_dyadic_shell_energies,
)
from src.scoring.laminar_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import RelationalTransitionDialPanel

PROBES = ("SingleSensor_L64_A3", "ShortBurst_L8_A2.5", "SlowRamp_L400_A2.5")

BASE_ARMS = (
    "Base_RelTrans",
    "Base_ZCA_Softmax",
    "Cascade_PureRatio",
    "Cascade_FluxEnergy",
    "Cascade_RelTrans",
    "SPD_LogEuc_Static",
    "SPD_LogEuc_Clamped",
    "SPD_Shear_Clamped",
    "SPD_BuresWass_Static",
    "SPD_RelTrans_Hybrid",
)
FLOW_ARMS = (
    "Flow_RelTrans",
    "Flow_ZCA_Softmax",
    "Flow_LocalRe",
    "Flow_LocalRe_Clamped",
    "Flow_SPD_Clamped",
)
ALL_ARMS = BASE_ARMS + FLOW_ARMS


def _extract_model_post(
    model: LaminarJEPAModel, windows: np.ndarray, is_flow: bool
) -> tuple[np.ndarray, np.ndarray, Optional[dict[str, np.ndarray]]]:
    if is_flow:
        assert isinstance(model, FluidFlowLaminarJEPAModel)
        diag = model.extract_flow_diagnostics(windows, context_len=C, batch_size=1024)
        return diag["raw"], diag["white"], {"visc_energy": diag["visc_energy"], "ftle": diag["ftle"]}
    raw, white = model.extract_raw_and_whitened_residuals(windows, context_len=C, batch_size=1024)
    return raw, white, None


def _slice_diag(diag: Optional[dict[str, np.ndarray]], sl: slice) -> Optional[dict[str, np.ndarray]]:
    if diag is None:
        return None
    return {k: v[sl] for k, v in diag.items()}


def _score_base_arms(
    ew: np.ndarray,
    shell: np.ndarray,
    ctx: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute window-level scores for all 10 `LJEPA_Base` arms in a single pass."""
    rel_s = ctx["rel"].score_windows(ew).astype(np.float32)
    zca_s = saliency_rms_np(ew.reshape(len(ew), -1)).astype(np.float32)
    spd_mon: ReynoldsSPDMonitor = ctx["spd"]
    spd_all = spd_mon.score_all_spd_variants(ew)
    z_rel = (rel_s.astype(np.float64) - spd_mon.rel_med_) / spd_mon.rel_iqr_
    z_spd = (spd_all["log_euc_clamped"].astype(np.float64) - spd_mon.spd_med_) / spd_mon.spd_iqr_
    return {
        "Base_RelTrans": rel_s,
        "Base_ZCA_Softmax": zca_s,
        "Cascade_PureRatio": ctx["cas_pure"].score_windows(ew, shell),
        "Cascade_FluxEnergy": ctx["cas_flux"].score_windows(ew, shell),
        "Cascade_RelTrans": ctx["cas_rel"].score_windows(ew, shell),
        "SPD_LogEuc_Static": spd_all["log_euc_static"],
        "SPD_LogEuc_Clamped": spd_all["log_euc_clamped"],
        "SPD_Shear_Clamped": spd_all["log_euc_shear"],
        "SPD_BuresWass_Static": spd_all["bures_wass"],
        "SPD_RelTrans_Hybrid": (0.5 * z_rel + 0.5 * z_spd).astype(np.float32),
    }


def _score_flow_arms(
    ew: np.ndarray,
    diag: dict[str, np.ndarray],
    ctx: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute window-level scores for all 5 `FluidFlow_JEPA` arms in a single pass."""
    return {
        "Flow_RelTrans": ctx["rel"].score_windows(ew).astype(np.float32),
        "Flow_ZCA_Softmax": saliency_rms_np(ew.reshape(len(ew), -1)).astype(np.float32),
        "Flow_LocalRe": ctx["re_raw"].score_windows(ew, diag),
        "Flow_LocalRe_Clamped": ctx["re_clamp"].score_windows(ew, diag),
        "Flow_SPD_Clamped": ctx["spd"].score_windows(ew),
    }


def _calibrate_arm_scores(
    cal_scores: dict[str, np.ndarray],
    hold_scores: dict[str, np.ndarray],
    len_va: int,
) -> dict[str, tuple[float, float]]:
    """Calibrate matched `p99.5` thresholds on `X_cal` and measure `hold_fpr` on `X_hold`."""
    out: dict[str, tuple[float, float]] = {}
    for arm, s_cal_w in cal_scores.items():
        va_scores = np.concatenate([s_cal_w, hold_scores[arm]], axis=0)
        vp, vm = aggregate_vector_stream(va_scores[:, None], len_va, C, S, "trailing")
        v_s = vp[vm, 0]
        half = len(v_s) // 2
        cal_s = v_s[:half]
        hold_s = v_s[half + S :]
        th = _rate_threshold(cal_s, 0.005)
        hold_fpr = float(np.mean(hold_s > th)) if len(hold_s) else float("nan")
        out[arm] = (th, hold_fpr)
    return out


def _to_stream_preds(
    win_scores: dict[str, np.ndarray],
    len_stream: int,
    cal_info: dict[str, tuple[float, float]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm, ws in win_scores.items():
        tp, tm = aggregate_vector_stream(ws[:, None], len_stream, C, S, "trailing")
        t_s = tp[tm, 0]
        th, _ = cal_info[arm]
        out[arm] = (t_s, (t_s > th).astype(np.int8))
    return out


def _fit_base_monitors(
    sel_ew: np.ndarray,
    q_ew: np.ndarray,
    sel_sh: np.ndarray,
    q_sh: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    rel = RelationalTransitionDialPanel().fit(sel_ew, q_ew)
    return {
        "rel": rel,
        "cas_pure": CrossScaleCascadeMonitor(mode="pure_ratio").fit(sel_ew, q_ew, sel_sh, q_sh),
        "cas_flux": CrossScaleCascadeMonitor(mode="flux_energy").fit(sel_ew, q_ew, sel_sh, q_sh),
        "cas_rel": CrossScaleCascadeMonitor(mode="cascade_reltrans").fit(sel_ew, q_ew, sel_sh, q_sh),
        "spd": ReynoldsSPDMonitor(mode="spd_reltrans", device=device).fit(sel_ew, q_ew, rel_panel=rel),
    }


def _fit_flow_monitors(
    sel_ew: np.ndarray,
    q_ew: np.ndarray,
    sel_diag: dict[str, np.ndarray],
    q_diag: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "rel": RelationalTransitionDialPanel().fit(sel_ew, q_ew),
        "re_raw": LocalReynoldsMonitor(causal_clamp=False).fit(sel_ew, q_ew, sel_diag, q_diag),
        "re_clamp": LocalReynoldsMonitor(causal_clamp=True).fit(sel_ew, q_ew, sel_diag, q_diag),
        "spd": ReynoldsSPDMonitor(mode="log_euc_clamped", device=device).fit(sel_ew, q_ew),
    }


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_wilcoxon_vs_ref(
    df: pd.DataFrame,
    ref_arm: str,
    group_cols: list[str],
    metrics: list[str],
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    s_avg = df.groupby(group_cols + ["arm", "stream"], as_index=False).mean(numeric_only=True)
    rows: list[dict[str, Any]] = []
    grp_iter = [("", s_avg)] if not group_cols else list(s_avg.groupby(group_cols))
    for grp_key, g in grp_iter:
        base = g[g["arm"] == ref_arm].set_index("stream")
        if base.empty:
            continue
        grp_meta = (
            {c: v for c, v in zip(group_cols, grp_key if isinstance(grp_key, tuple) else (grp_key,))}
            if group_cols
            else {}
        )
        arms_here = [a for a in ALL_ARMS if a in set(g["arm"]) and a != ref_arm]
        for arm in arms_here:
            cand = g[g["arm"] == arm].set_index("stream")
            common = base.index.intersection(cand.index)
            if len(common) < 2:
                continue
            for col in metrics:
                a = cand.loc[common, col].to_numpy(dtype=np.float64)
                b = base.loc[common, col].to_numpy(dtype=np.float64)
                valid = np.isfinite(a) & np.isfinite(b)
                a, b = a[valid], b[valid]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                ci_lo, ci_hi = _bootstrap_ci(diff)
                rows.append(
                    {
                        **grp_meta,
                        "ref_arm": ref_arm,
                        "arm": arm,
                        "metric": col,
                        "n_streams": int(len(a)),
                        "arm_mean": float(np.mean(a)),
                        "ref_mean": float(np.mean(b)),
                        "diff_mean": float(np.mean(diff)),
                        "ci_low": ci_lo,
                        "ci_high": ci_hi,
                        "p_wilcoxon": pval,
                    }
                )
    return rows


def _build_summary(
    real_df: pd.DataFrame,
    repr_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    probe_df: pd.DataFrame,
) -> dict[str, Any]:
    real_means = []
    if not real_df.empty:
        s_r = real_df.groupby(["arm", "stream"], as_index=False).mean(numeric_only=True)
        real_means = (
            s_r.groupby("arm", as_index=False)
            .agg(
                exact_pauc_05=("exact_pauc_05", "mean"),
                exact_pauc_01=("exact_pauc_01", "mean"),
                event_recall=("event_recall", "mean"),
                f1=("f1", "mean"),
                test_fpr=("test_fpr", "mean"),
                test_fpr_med=("test_fpr", "median"),
                hold_fpr=("hold_fpr", "mean"),
                hold_fpr_med=("hold_fpr", "median"),
                mean_delay=("mean_delay", "mean"),
            )
            .to_dict("records")
        )

    repr_means = []
    if not repr_df.empty:
        s_rp = repr_df.groupby(["model", "stream"], as_index=False).mean(numeric_only=True)
        repr_means = s_rp.groupby("model", as_index=False).mean(numeric_only=True).to_dict("records")

    drift_means = []
    if not drift_df.empty:
        s_d = drift_df.groupby(["mode", "arm", "stream"], as_index=False).mean(numeric_only=True)
        drift_means = (
            s_d.groupby(["mode", "arm"], as_index=False)
            .agg(
                post_fpr=("post_fpr", "mean"),
                post_fpr_med=("post_fpr", "median"),
                steady_fpr=("steady_fpr", "mean"),
                recovery_steps=("recovery_steps", "mean"),
                fault_er=("fault_er", "mean"),
                fault_delay=("fault_delay", "mean"),
            )
            .to_dict("records")
        )

    probe_means = []
    if not probe_df.empty:
        s_p = probe_df.groupby(["probe", "arm", "stream"], as_index=False).mean(numeric_only=True)
        probe_means = s_p.groupby(["probe", "arm"], as_index=False).mean(numeric_only=True).to_dict("records")

    return {
        "real_means": real_means,
        "repr_means": repr_means,
        "drift_means": drift_means,
        "probe_means": probe_means,
        "wilcoxon_real_vs_reltrans": _paired_wilcoxon_vs_ref(
            real_df, "Base_RelTrans", [], ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
        ),
        "wilcoxon_real_vs_zca": _paired_wilcoxon_vs_ref(
            real_df, "Base_ZCA_Softmax", [], ["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr"]
        ),
        "wilcoxon_drift_vs_reltrans": _paired_wilcoxon_vs_ref(
            drift_df, "Base_RelTrans", ["mode"], ["post_fpr", "steady_fpr", "recovery_steps", "fault_er"]
        ),
        "wilcoxon_drift_vs_zca": _paired_wilcoxon_vs_ref(
            drift_df, "Base_ZCA_Softmax", ["mode"], ["post_fpr", "steady_fpr", "recovery_steps", "fault_er"]
        ),
        "wilcoxon_probes_vs_reltrans": _paired_wilcoxon_vs_ref(
            probe_df, "Base_RelTrans", ["probe"], ["fault_er", "full_recall", "exact_pauc_05", "fault_delay"]
        ),
    }


def _record_real_rows(
    real_rows: list[dict[str, Any]],
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    cal_info: dict[str, tuple[float, float]],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
    meta: dict[str, Any],
) -> None:
    for arm, (t_s, pred) in preds.items():
        if len(t_s) != len(y_tl):
            raise RuntimeError(f"Timeline length mismatch on {meta['stream']}: {len(t_s)} vs {len(y_tl)}")
        pauc = exact_pauc_er(t_s, y_tl, segs_real, max_fprs=(0.05, 0.01))
        tp_cnt = int(np.sum((pred > 0) & pos_real))
        fp_cnt = int(np.sum((pred > 0) & nom_real))
        fn_cnt = int(np.sum((pred == 0) & pos_real))
        f1 = float(2 * tp_cnt / (2 * tp_cnt + fp_cnt + fn_cnt)) if (2 * tp_cnt + fp_cnt + fn_cnt) > 0 else 0.0
        er, dl = _fast_event_stats(segs_real, pred)
        _, hold_fpr = cal_info[arm]
        real_rows.append(
            {
                **meta,
                "arm": arm,
                "exact_pauc_05": float(pauc["exact_pauc_05"]),
                "exact_pauc_01": float(pauc["exact_pauc_01"]),
                "event_recall": float(er),
                "f1": f1,
                "test_fpr": float(np.mean(pred[nom_real])) if np.any(nom_real) else float("nan"),
                "hold_fpr": float(hold_fpr),
                "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
            }
        )


def _prepare_stream_segments(
    train: np.ndarray,
    test: np.ndarray,
    y: np.ndarray,
    sp: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Compute stream-level standardized segments and dyadic shell energies shared across seeds."""
    n_tot = len(train)
    n_fit = n_tot - int(n_tot * 0.35) - max(416, int(n_tot * 0.22))
    s0, n_run = longest_nominal_run(y)
    raw_seg = test[s0 : s0 + min(n_run, 4200)] if n_run >= 2200 else train[-min(len(train), 3600) :]
    _, seg_all = _standardize_arrays(train[:n_fit], raw_seg)
    post_sh = compute_dyadic_shell_energies(sp["post_w"][:, C:], device=device)
    te_sh = compute_dyadic_shell_energies(sp["te_w"][:, C:], device=device)
    return {"seg_all": seg_all, "post_sh": post_sh, "te_sh": te_sh}


def _run_model_arm_suite(
    model_name: str,
    is_flow: bool,
    ds: str,
    ch: str,
    k_ch: int,
    sd: int,
    idx: int,
    sp: dict[str, Any],
    stream_cache: dict[str, Any],
    device: torch.device,
    need_real: bool,
    need_repr: bool,
    need_drift: bool,
    need_probes: bool,
    real_rows: list[dict[str, Any]],
    repr_rows: list[dict[str, Any]],
    drift_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
    y_tl: np.ndarray,
    segs_real: list[tuple[int, int]],
    pos_real: np.ndarray,
    nom_real: np.ndarray,
) -> None:
    s_key = f"{ds}:{ch}"
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_slice = slice(max(0, sel_end - 2048), sel_end)
    q_slice = slice(sp["q_start"], sp["q_end"])
    va_slice = slice(sp["offset_va"], None)

    torch.manual_seed(sd)
    np.random.seed(sd)
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)
    model = build_fluid_laminar_model(k_ch, model_name, device=device)
    _fast_val_checkpoint_train(model, tr_w, val_mon_w, cfg, device, epochs=12, patience=4)
    model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)

    post_raw, post_white, post_diag = _extract_model_post(model, sp["post_w"], is_flow)
    sel_raw, sel_white = post_raw[sel_slice], post_white[sel_slice]
    q_raw, q_white = post_raw[q_slice], post_white[q_slice]
    va_raw, va_white = post_raw[va_slice], post_white[va_slice]

    va_ew, _ = stabilize_whitened_subblocks(va_white, va_white[:2], va_raw, va_raw[:2], n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, va_white[:2], q_raw, va_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, va_white[:2], sel_raw, va_raw[:2], n_cal_w, q_white, q_raw)

    if is_flow:
        assert post_diag is not None
        sel_diag = _slice_diag(post_diag, sel_slice)
        q_diag = _slice_diag(post_diag, q_slice)
        va_diag = _slice_diag(post_diag, va_slice)
        assert sel_diag is not None and q_diag is not None and va_diag is not None
        ctx = _fit_flow_monitors(sel_ew, q_ew, sel_diag, q_diag, device)
        cal_s = _score_flow_arms(va_ew[:n_cal_w], _slice_diag(va_diag, slice(None, n_cal_w)) or {}, ctx)
        hld_s = _score_flow_arms(va_ew[n_cal_w:], _slice_diag(va_diag, slice(n_cal_w, None)) or {}, ctx)
        ref_arm_k = "Flow_ZCA_Softmax"
    else:
        sel_sh = stream_cache["post_sh"][sel_slice]
        q_sh = stream_cache["post_sh"][q_slice]
        va_sh = stream_cache["post_sh"][va_slice]
        ctx = _fit_base_monitors(sel_ew, q_ew, sel_sh, q_sh, device)
        cal_s = _score_base_arms(va_ew[:n_cal_w], va_sh[:n_cal_w], ctx)
        hld_s = _score_base_arms(va_ew[n_cal_w:], va_sh[n_cal_w:], ctx)
        ref_arm_k = "Base_ZCA_Softmax"

    cal_info = _calibrate_arm_scores(cal_s, hld_s, len_va)
    vp, vm = aggregate_vector_stream(
        np.concatenate([cal_s[ref_arm_k], hld_s[ref_arm_k]])[:, None], len_va, C, S, "trailing"
    )
    cal_kurt = float(compute_excess_kurtosis(vp[vm, 0][: len(vp[vm, 0]) // 2]))

    if need_repr:
        z_ctx_va = _extract_z_ctx(model, va_w, batch_size=1024)
        val_mse = float(np.mean(va_raw ** 2))
        spec = model.predictor.spectral_diagnostics() if is_flow else {"visc_min": float("nan"), "visc_max": float("nan"), "contraction_max": float("nan")}
        repr_rows.append(
            {
                "stream": s_key,
                "dataset": ds,
                "k_channels": k_ch,
                "seed": sd,
                "model": model_name,
                "n_params": int(sum(p.numel() for p in model.parameters())),
                "rankme_ctx": float(compute_rankme(z_ctx_va)),
                "cal_kurtosis": cal_kurt,
                "val_mse": val_mse,
                "val_rms": float(np.sqrt(val_mse)),
                "visc_min": float(spec["visc_min"]),
                "visc_max": float(spec["visc_max"]),
                "contraction_max": float(spec["contraction_max"]),
            }
        )

    meta = {"stream": s_key, "dataset": ds, "k_channels": k_ch, "seed": sd}

    if need_real:
        te_raw, te_white, te_diag = _extract_model_post(model, te_w, is_flow)
        _, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
        if is_flow:
            assert te_diag is not None
            te_ws = _score_flow_arms(te_ew, te_diag, ctx)
        else:
            te_ws = _score_base_arms(te_ew, stream_cache["te_sh"], ctx)
        preds = _to_stream_preds(te_ws, len_test, cal_info)
        _record_real_rows(real_rows, preds, cal_info, y_tl, segs_real, pos_real, nom_real, meta)

    seg_all = stream_cache["seg_all"]
    if need_drift and len(seg_all) >= 2000:
        t_shift = W + 128
        t_fault_drift = min(t_shift + 800, len(seg_all) - 256)
        valid_base = np.arange(W - 1, len(seg_all))
        post_m = valid_base >= t_shift
        steady_m = valid_base >= (t_shift + W)

        for m_idx, mode in enumerate(DRIFT_MODES):
            rng_d = np.random.default_rng([sd, idx, m_idx])
            seg_d = _apply_drift(seg_all, mode, t_shift, rng_d)
            rng_f = np.random.default_rng([sd, idx, m_idx, 999])
            seg_df, f0, f1 = _inject_fault(seg_d, t_fault_drift, dur=128, amp=2.5, rng=rng_f)

            for tag, seg_cur in (("clean", seg_d), ("fault", seg_df)):
                seg_w = DataLoader.create_windows(seg_cur, W, step=1, copy=False)
                sr, sw, s_diag = _extract_model_post(model, seg_w, is_flow)
                _, se_ew = stabilize_whitened_subblocks(va_white, sw, va_raw, sr, n_cal_w, q_white, q_raw)
                if is_flow:
                    assert s_diag is not None
                    ws_seg = _score_flow_arms(se_ew, s_diag, ctx)
                else:
                    sh_seg = compute_dyadic_shell_energies(seg_w[:, C:], device=device)
                    ws_seg = _score_base_arms(se_ew, sh_seg, ctx)
                if tag == "clean":
                    res_clean = _to_stream_preds(ws_seg, len(seg_cur), cal_info)
                else:
                    res_fault = _to_stream_preds(ws_seg, len(seg_cur), cal_info)

            f_mask = (valid_base >= f0) & (valid_base < f1)
            f_rel_s, f_rel_e = int(np.flatnonzero(f_mask)[0]), int(np.flatnonzero(f_mask)[-1]) + 1
            for arm, (_, pred_d) in res_clean.items():
                _, pred_df = res_fault[arm]
                er_f, dl_f = _fast_event_stats([(f_rel_s, f_rel_e)], pred_df)
                drift_rows.append(
                    {
                        **meta,
                        "mode": mode,
                        "arm": arm,
                        "post_fpr": float(pred_d[post_m].mean()),
                        "steady_fpr": float(pred_d[steady_m].mean()),
                        "recovery_steps": _recovery_steps(pred_d[post_m]),
                        "fault_er": float(er_f),
                        "fault_delay": float(dl_f) if np.isfinite(dl_f) else float("nan"),
                    }
                )

    if need_probes and len(seg_all) >= 1200:
        t_probe = W + 128
        for p_idx, probe in enumerate(PROBES):
            rng_p = np.random.default_rng([sd, idx, p_idx, 555])
            seg_p, f0, f1 = _apply_probe(seg_all, probe, t_probe, rng_p)
            if f1 <= f0:
                continue
            seg_w = DataLoader.create_windows(seg_p, W, step=1, copy=False)
            sr, sw, s_diag = _extract_model_post(model, seg_w, is_flow)
            _, se_ew = stabilize_whitened_subblocks(va_white, sw, va_raw, sr, n_cal_w, q_white, q_raw)
            if is_flow:
                assert s_diag is not None
                ws_p = _score_flow_arms(se_ew, s_diag, ctx)
            else:
                sh_p = compute_dyadic_shell_energies(seg_w[:, C:], device=device)
                ws_p = _score_base_arms(se_ew, sh_p, ctx)
            preds_p = _to_stream_preds(ws_p, len(seg_p), cal_info)

            y_p = np.zeros(len(seg_p), dtype=np.int64)
            y_p[f0:f1] = 1
            y_p_tl = y_p[W - 1 :]
            segs_p = _fast_segs(y_p_tl)
            pos_p = y_p_tl > 0.5
            for arm, (t_s, pred_p) in preds_p.items():
                er_p, dl_p = _fast_event_stats(segs_p, pred_p)
                pauc_p = exact_pauc_er(t_s, y_p_tl, segs_p, max_fprs=(0.05,))
                probe_rows.append(
                    {
                        **meta,
                        "probe": probe,
                        "arm": arm,
                        "fault_er": float(er_p),
                        "fault_delay": float(dl_p) if np.isfinite(dl_p) else float("nan"),
                        "full_recall": float(np.mean(pred_p[pos_p])) if np.any(pos_p) else float("nan"),
                        "exact_pauc_05": float(pauc_p["exact_pauc_05"]),
                    }
                )

    del model


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Fluid-Dynamics Laminar-JEPA ablation on 19 dev streams.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--max-streams", type=int, default=None)
    parser.add_argument("--out-prefix", type=str, default="reports/fluid_laminar_ablation")
    args = parser.parse_args()

    out_prefix = ROOT / args.out_prefix
    out_real = Path(f"{out_prefix}_real.csv")
    out_repr = Path(f"{out_prefix}_repr.csv")
    out_drift = Path(f"{out_prefix}_drift.csv")
    out_probes = Path(f"{out_prefix}_probes.csv")
    out_json = Path(f"{out_prefix}_summary.json")

    real_rows: list[dict[str, Any]] = pd.read_csv(out_real).to_dict("records") if out_real.exists() else []
    repr_rows: list[dict[str, Any]] = pd.read_csv(out_repr).to_dict("records") if out_repr.exists() else []
    drift_rows: list[dict[str, Any]] = pd.read_csv(out_drift).to_dict("records") if out_drift.exists() else []
    probe_rows: list[dict[str, Any]] = pd.read_csv(out_probes).to_dict("records") if out_probes.exists() else []

    done_real = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in real_rows}
    done_repr = {(str(r["stream"]), int(r["seed"]), str(r["model"])) for r in repr_rows}
    done_drift = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in drift_rows}
    done_probes = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in probe_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = load_streams_19()
    if args.max_streams is not None:
        streams = streams[: args.max_streams]
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        need_stream = any(
            (s_key, sd, arm) not in done_real
            or (s_key, sd, arm) not in done_drift
            or (s_key, sd, arm) not in done_probes
            for sd in args.seeds
            for arm in ALL_ARMS
        ) or any((s_key, sd, m) not in done_repr for sd in args.seeds for m in ("LJEPA_Base", "FluidFlow_JEPA"))
        if not need_stream:
            continue

        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch = int(train.shape[1])
        stream_cache = _prepare_stream_segments(train, test, y, sp, device)
        has_drift = len(stream_cache["seg_all"]) >= 2000
        has_probes = len(stream_cache["seg_all"]) >= 1200

        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs_real = _fast_segs(y_tl)
        pos_real = y_tl > 0.5
        nom_real = ~pos_real

        for sd in args.seeds:
            for model_name, is_flow, arms_group in (
                ("LJEPA_Base", False, BASE_ARMS),
                ("FluidFlow_JEPA", True, FLOW_ARMS),
            ):
                n_real = any((s_key, sd, a) not in done_real for a in arms_group)
                n_repr = (s_key, sd, model_name) not in done_repr
                n_drift = has_drift and any((s_key, sd, a) not in done_drift for a in arms_group)
                n_probes = has_probes and any((s_key, sd, a) not in done_probes for a in arms_group)
                if not (n_real or n_repr or n_drift or n_probes):
                    continue
                _run_model_arm_suite(
                    model_name,
                    is_flow,
                    ds,
                    ch,
                    k_ch,
                    sd,
                    idx,
                    sp,
                    stream_cache,
                    device,
                    n_real,
                    n_repr,
                    n_drift,
                    n_probes,
                    real_rows,
                    repr_rows,
                    drift_rows,
                    probe_rows,
                    y_tl,
                    segs_real,
                    pos_real,
                    nom_real,
                )
                for a in arms_group:
                    if n_real:
                        done_real.add((s_key, sd, a))
                    if n_drift:
                        done_drift.add((s_key, sd, a))
                    if n_probes:
                        done_probes.add((s_key, sd, a))
                if n_repr:
                    done_repr.add((s_key, sd, model_name))

        atomic_write_csv(pd.DataFrame(real_rows), out_real)
        atomic_write_csv(pd.DataFrame(repr_rows), out_repr)
        atomic_write_csv(pd.DataFrame(drift_rows), out_drift)
        atomic_write_csv(pd.DataFrame(probe_rows), out_probes)
        print(f"[FLUID-ABL {idx:2d}/{len(streams)}] {s_key} ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary = _build_summary(
        pd.DataFrame(real_rows),
        pd.DataFrame(repr_rows),
        pd.DataFrame(drift_rows),
        pd.DataFrame(probe_rows),
    )
    atomic_write_json(summary, out_json)
    print(f"[FLUID-ABL] Saved summary to {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
