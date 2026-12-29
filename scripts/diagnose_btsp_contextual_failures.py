#!/usr/bin/env python3
"""Per-Stream Scorecard & Root-Cause Failure Diagnosis for SMAP/MSL Contextual Anomalies.

Evaluates all 15 pure contextual SMAP/MSL streams plus 2 mixed streams (SMAP:G-7, SMAP:T-1):
  1. Multi-seed ({42, 123, 456}) scorecard with exact parity against
     reports/btsp_smap_msl_point_vs_contextual.json and raw archive118 CSVs, plus
     win/tie/loss counts and paired Wilcoxon tests across the 15 pure contextual streams.
  2. Raw mTSBench telemetry inspection (continuous feature_1 + binary commands feature_2..K)
     across train, X_fit, X_sel+X_q, healthy test, and every individual anomaly window.
  3. Exact seed-42 forward replay of CA_NeuralBTSP_V2 and NeuralBTSP_Standalone
     (NoPlast, F=1.0, Raw L2, and ch0 vs. command-channel whitened decompositions)
     with machine-precision parity checks and structured (A)-(E) mechanism attribution.

Outputs:
  - reports/btsp_contextual_per_stream.csv
  - reports/btsp_contextual_failure_diagnosis.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

REP = ROOT / "reports"
STRAT_JSON = REP / "btsp_smap_msl_point_vs_contextual.json"
OUT_CSV = REP / "btsp_contextual_per_stream.csv"
OUT_JSON = REP / "btsp_contextual_failure_diagnosis.json"

SEEDS_3 = (42, 123, 456)
N_BOOT, BOOT_SEED = 5000, 42
PRIMARY_MODELS = (
    "CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone",
    "NeuralDeltaFWP", "OnlineLOO_NLMS", "NCAD", "PCA-LinPred-LN", "TimesNet", "CATCH",
    "Obs_Ch0_AbsZ", "Obs_MaxAbsZ", "Null_IID",
)
EXTRA_MODELS = ("Obs_L2Z", "DCdetector", "AnomalyTransformer", "TranAD", "Ref_CircularShift_NLMS")
ALL_BENCHMARK_MODELS = (
    "CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone",
    "NeuralDeltaFWP", "OnlineLOO_NLMS", "NCAD", "DCdetector", "PCA-LinPred-LN",
    "AnomalyTransformer", "TimesNet", "CATCH", "TranAD", "Obs_Ch0_AbsZ", "Obs_MaxAbsZ", "Obs_L2Z",
)
DIAG_COLS = ("w_skill_r2", "learned_eta", "max_abs_w", "mean_plat_gate")


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else f


def _lag1_ac(x: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) < 1e-12:
        return 0.0
    c = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return c if math.isfinite(c) else 0.0


def _dom_fft_period(x: np.ndarray) -> float | None:
    n = len(x)
    if n < 8 or float(np.std(x)) < 1e-12:
        return None
    spec = np.abs(np.fft.rfft(x.astype(np.float64) - float(np.mean(x))))
    spec[0] = 0.0
    k = int(np.argmax(spec))
    return None if k <= 0 or spec[k] <= 1e-12 else float(n / k)


def _linear_slope(x: np.ndarray) -> float:
    n = len(x)
    if n < 3 or float(np.std(x)) < 1e-12:
        return 0.0
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    d = float(np.dot(t, t))
    return float(np.dot(t, x.astype(np.float64) - float(np.mean(x))) / d) if d > 0 else 0.0


def _boot_ci_paired(diff: np.ndarray, fn: Any) -> list[float | None]:
    if len(diff) < 2:
        return [None, None]
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(diff), size=(N_BOOT, len(diff)))
    lo, hi = np.percentile(fn(diff[idx], axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def _paired_wtl_wilcoxon(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    diff = av - bv
    n = int(len(diff))
    wins, losses = int(np.sum(diff > tol)), int(np.sum(diff < -tol))
    ties = n - wins - losses
    if n < 2:
        return {"n": n, "wins": wins, "ties": ties, "losses": losses, "p_wilcoxon": None}
    p_val = 1.0 if np.all(np.abs(diff) <= tol) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": n, "wins": wins, "ties": ties, "losses": losses,
        "cand_mean": float(np.mean(av)), "base_mean": float(np.mean(bv)),
        "diff_mean": float(np.mean(diff)), "diff_mean_ci95": _boot_ci_paired(diff, np.mean),
        "diff_median": float(np.median(diff)), "diff_median_ci95": _boot_ci_paired(diff, np.median),
        "p_wilcoxon": p_val,
    }


def load_contextual_scorecard() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Load exact 3-seed scorecard + internal BTSP diagnostics and assert parity with stratified JSON."""
    payload = json.loads(STRAT_JSON.read_text(encoding="utf-8"))
    meta_all = pd.DataFrame(payload["per_stream_metadata"])
    met_all = pd.DataFrame(payload["per_stream_metrics"])

    cx_meta = meta_all[meta_all["post_warmup_class"].isin(["contextual", "mixed"])].sort_values(
        ["post_warmup_class", "stream"]
    ).copy()
    cx_streams = cx_meta["stream"].tolist()
    if int((cx_meta["post_warmup_class"] == "contextual").sum()) != 15 or len(cx_meta) != 17:
        raise RuntimeError(f"Expected 15 contextual + 2 mixed streams, found {len(cx_meta)}.")

    ca42 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_real.csv")
    r2 = pd.read_csv(REP / "tnnls_r2_multiseed_scale.csv")
    r2a = r2[(r2["suite"] == "archive118") & (r2["arm"].isin(["CA_NeuralBTSP_V2", "NeuralDeltaFWP", "OnlineLOO_NLMS"]))]
    ca_df = pd.concat([ca42, r2a], ignore_index=True).assign(model=lambda d: d["arm"])
    nb_df = pd.read_csv(REP / "nbtsp_scale_archive118_real.csv").assign(model=lambda d: d["arm"])
    ca_gf1 = pd.read_csv(REP / "ca_neural_btsp_v2_archive118_gf1_real.csv")

    raw_btsp = pd.concat([ca_df, nb_df], ignore_index=True)
    raw_btsp = raw_btsp[(raw_btsp["stream"].isin(cx_streams)) & (raw_btsp["seed"].isin(SEEDS_3))]
    diag_avg = (
        raw_btsp.groupby(["model", "stream"], as_index=False)[[*DIAG_COLS, "exact_pauc_05"]]
        .mean(numeric_only=True)
        .rename(columns={"exact_pauc_05": "raw_pauc_05_check"})
    )

    cx_met = met_all[met_all["stream"].isin(cx_streams)].merge(diag_avg, on=["model", "stream"], how="left")
    chk = cx_met[cx_met["raw_pauc_05_check"].notna()]
    max_diff = float(np.max(np.abs(chk["exact_pauc_05"] - chk["raw_pauc_05_check"])))
    if max_diff > 1e-12:
        raise RuntimeError(f"Parity mismatch between raw CSVs and stratified JSON: {max_diff:.3e}")
    cx_met = cx_met.drop(columns=["raw_pauc_05_check"])

    extra_rows: list[dict[str, Any]] = []
    for r in cx_meta.to_dict(orient="records"):
        base = {k: r[k] for k in ("dataset", "stream", "post_warmup_class", "nasa_classes", "median_event_len",
                                  "ana_rand_05", "ana_rand_01", "ana_rand_e64", "nlms_circ_05", "nlms_circ_01", "nlms_circ_e64")}
        extra_rows.append({
            **base, "model": "Null_IID",
            "exact_pauc_05": float(r["ana_rand_05"]), "exact_pauc_01": float(r["ana_rand_01"]),
            "early64_pauc_05": float(r["ana_rand_e64"]), "excess_pauc_05": 0.0, "excess_pauc_01": 0.0, "excess_early64_05": 0.0,
        })
        extra_rows.append({
            **base, "model": "Ref_CircularShift_NLMS",
            "exact_pauc_05": float(r["nlms_circ_05"]), "exact_pauc_01": float(r["nlms_circ_01"]),
            "early64_pauc_05": float(r["nlms_circ_e64"]),
            "excess_pauc_05": float(r["nlms_circ_05"] - r["ana_rand_05"]),
            "excess_pauc_01": float(r["nlms_circ_01"] - r["ana_rand_01"]),
            "excess_early64_05": float(r["nlms_circ_e64"] - r["ana_rand_e64"]),
        })

    score_df = pd.concat([cx_met, pd.DataFrame(extra_rows)], ignore_index=True).merge(
        cx_meta[["stream", "k_channels", "n_events_post_warmup", "total_anom_pts", "test_len_aligned", "max_abs_z_anom", "in_train_range_frac"]],
        on="stream", how="left",
    )

    s42_saved = {
        st: {
            "CA_F0": float(ca42[(ca42["stream"] == st) & (ca42["arm"] == "CA_NeuralBTSP_V2")]["exact_pauc_05"].iloc[0]),
            "CA_F1": float(ca_gf1[(ca_gf1["stream"] == st) & (ca_gf1["seed"] == 42) & (ca_gf1["arm"] == "CA_NeuralBTSP_V2")]["exact_pauc_05"].iloc[0]),
            "NB_F0": float(nb_df[(nb_df["stream"] == st) & (nb_df["seed"] == 42) & (nb_df["arm"] == "NeuralBTSP_Standalone")]["exact_pauc_05"].iloc[0]),
            "NB_NoPl_F0": float(nb_df[(nb_df["stream"] == st) & (nb_df["seed"] == 42) & (nb_df["arm"] == "NeuralBTSP_NoPlast_Standalone")]["exact_pauc_05"].iloc[0]),
        }
        for st in cx_streams
    }
    return cx_meta, score_df, s42_saved


def compute_contextual_contrasts(score_df: pd.DataFrame) -> dict[str, Any]:
    """Compute win/tie/loss and paired Wilcoxon tests across the 15 pure contextual streams."""
    pure = score_df[score_df["post_warmup_class"] == "contextual"]
    opponents = (*ALL_BENCHMARK_MODELS, "Null_IID", "Ref_CircularShift_NLMS")
    out: dict[str, Any] = {}
    for cand in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone"):
        cdf = pure[pure["model"] == cand].set_index("stream").sort_index()
        out[cand] = {}
        for base in opponents:
            if base == cand:
                continue
            bdf = pure[pure["model"] == base].set_index("stream").reindex(cdf.index)
            out[cand][base] = {
                "pauc_05": _paired_wtl_wilcoxon(cdf["exact_pauc_05"].to_numpy(float), bdf["exact_pauc_05"].to_numpy(float)),
                "pauc_01": _paired_wtl_wilcoxon(cdf["exact_pauc_01"].to_numpy(float), bdf["exact_pauc_01"].to_numpy(float)),
            }
    return out


def inspect_raw_telemetry(ds: str, ch: str) -> dict[str, Any]:
    """Inspect continuous channel 0 and binary command channels 1..K-1 across splits and anomaly segments."""
    train, test, y = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    n_tot = len(train)
    n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))

    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    test_tl = test[W - 1 :] if len(test) > W - 1 else test
    segs = _fast_segs(y_tl)
    nom_m, an_m = y_tl <= 0.5, y_tl > 0.5

    x_fit = train[:n_fit]
    z_te = sp["te_w"][:, -1, :].astype(np.float64, copy=False)
    sel_end = int(sp["n_sel_w"])
    z_selq = np.concatenate(
        [sp["post_w"][max(0, sel_end - 2048) : sel_end, -1, :], sp["post_w"][sp["q_start"] : sp["q_end"], -1, :]], axis=0
    ).astype(np.float64)

    tr0, fit0, nom0, an0 = train[:, 0], x_fit[:, 0], test_tl[nom_m, 0], test_tl[an_m, 0]
    tr_lo, tr_hi = float(np.min(tr0)), float(np.max(tr0))
    nom_step_p99 = float(np.percentile(np.abs(np.diff(nom0)), 99)) if len(nom0) > 2 else 0.0

    def _ch0_stats(arr: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(len(arr)), "mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "min": float(np.min(arr)), "max": float(np.max(arr)),
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            "lag1_ac": _lag1_ac(arr), "dom_fft_period": _dom_fft_period(arr),
        }

    tr_cmd, fit_cmd, nom_cmd, an_cmd, selq_cmd = train[:, 1:], x_fit[:, 1:], test_tl[nom_m, 1:], test_tl[an_m, 1:], z_selq[:, 1:]
    const_tr, const_fit, const_selq = np.std(tr_cmd, axis=0) <= 1e-8, np.std(fit_cmd, axis=0) <= 1e-8, np.std(selq_cmd, axis=0) <= 1e-8
    const_tr_nom = [int(i + 1) for i in np.flatnonzero(const_tr & np.any(nom_cmd != tr_cmd[0:1, :], axis=0))]
    const_tr_an = [int(i + 1) for i in np.flatnonzero(const_tr & np.any(an_cmd != tr_cmd[0:1, :], axis=0))]
    const_fit_nom = [int(i + 1) for i in np.flatnonzero(const_fit & np.any(nom_cmd != fit_cmd[0:1, :], axis=0))]
    const_fit_an = [int(i + 1) for i in np.flatnonzero(const_fit & np.any(an_cmd != fit_cmd[0:1, :], axis=0))]
    const_selq_nom = [int(i + 1) for i in np.flatnonzero(const_selq & np.any(np.abs(z_te[nom_m, 1:] - selq_cmd[0:1, :]) > 1e-6, axis=0))]
    const_selq_an = [int(i + 1) for i in np.flatnonzero(const_selq & np.any(np.abs(z_te[an_m, 1:] - selq_cmd[0:1, :]) > 1e-6, axis=0))]

    seg_infos: list[dict[str, Any]] = []
    for si, (a, b) in enumerate(segs):
        s0, scmd, sz = test_tl[a:b, 0], test_tl[a:b, 1:], np.abs(z_te[a:b])
        pk_t, pk_ch = divmod(int(np.argmax(sz)), z_te.shape[1])
        jump = float(abs(test_tl[a, 0] - test_tl[a - 1, 0])) if a > 0 else 0.0
        std_r = float(np.std(s0) / (float(np.std(nom0)) + 1e-8))
        seg_infos.append({
            "seg_idx": si, "start": int(a), "end": int(b), "length": int(b - a), "ch0": _ch0_stats(s0),
            "ch0_in_train_range_frac": float(np.mean((s0 >= tr_lo) & (s0 <= tr_hi))),
            "ch0_max_abs_z": float(np.max(np.abs(z_te[a:b, 0]))), "ch0_std_ratio_vs_nom": std_r,
            "ch0_flatline_or_lowvar": bool(std_r < 0.25 or float(np.std(s0)) < 0.05),
            "ch0_slope_per_step": _linear_slope(s0), "ch0_onset_jump": jump,
            "ch0_onset_jump_ratio_p99": float(jump / (nom_step_p99 + 1e-8)),
            "cmd_n_active": int(np.sum(np.any(scmd != 0, axis=0))),
            "cmd_active_step_frac": float(np.mean(np.any(scmd != 0, axis=1))),
            "obs_max_abs_z_val": float(sz[pk_t, pk_ch]), "obs_max_abs_z_channel": int(pk_ch),
        })

    return {
        "k_channels": int(train.shape[1]), "n_train": int(len(train)), "n_fit": int(n_fit),
        "n_test_aligned": int(len(y_tl)), "n_nom_test": int(np.sum(nom_m)), "n_anom_test": int(np.sum(an_m)),
        "n_events": int(len(segs)),
        "ch0_train": _ch0_stats(tr0), "ch0_xfit": _ch0_stats(fit0), "ch0_nom_test": _ch0_stats(nom0), "ch0_anom_all": _ch0_stats(an0),
        "ch0_in_train_range_frac": float(np.mean((an0 >= tr_lo) & (an0 <= tr_hi))),
        "ch0_max_abs_z_anom": float(np.max(np.abs(z_te[an_m, 0]))), "ch0_max_abs_z_nom": float(np.max(np.abs(z_te[nom_m, 0]))),
        "ch0_std_ratio_anom_vs_nom": float(np.std(an0) / (float(np.std(nom0)) + 1e-8)),
        "ch0_flatline_or_lowvar": bool(any(s["ch0_flatline_or_lowvar"] for s in seg_infos)),
        "ch0_ac1_shift_anom_minus_nom": float(_lag1_ac(an0) - _lag1_ac(nom0)),
        "cmd_n_active_train": int(np.sum(np.std(tr_cmd, axis=0) > 1e-8)),
        "cmd_n_active_xfit": int(np.sum(np.std(fit_cmd, axis=0) > 1e-8)),
        "cmd_n_active_selq": int(np.sum(~const_selq)),
        "cmd_n_active_nom_test": int(np.sum(np.std(nom_cmd, axis=0) > 1e-8)),
        "cmd_n_active_anom": int(np.sum(np.any(an_cmd != 0, axis=0))),
        "cmd_active_step_frac_train": float(np.mean(np.any(tr_cmd != 0, axis=1))),
        "cmd_active_step_frac_nom_test": float(np.mean(np.any(nom_cmd != 0, axis=1))),
        "cmd_active_step_frac_anom": float(np.mean(np.any(an_cmd != 0, axis=1))),
        "const_train_act_nom_count": len(const_tr_nom), "const_train_act_nom_channels": const_tr_nom,
        "const_train_act_anom_count": len(const_tr_an), "const_train_act_anom_channels": const_tr_an,
        "const_xfit_act_nom_count": len(const_fit_nom), "const_xfit_act_anom_count": len(const_fit_an),
        "const_selq_act_nom_count": len(const_selq_nom), "const_selq_act_anom_count": len(const_selq_an),
        "const_selq_act_anom_channels": const_selq_an, "segments": seg_infos,
    }


def _wh_norm(d: np.ndarray, wh: dict[str, Any]) -> np.ndarray:
    return np.linalg.norm((d - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)


def _ch_decomp(d: np.ndarray, wh: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zf = (d - wh["mu_d"][None, :]) @ wh["w_d"]
    z0 = (d[:, 0:1] - wh["mu_d"][0:1]) * wh["w_d"][0:1, :]
    zc = (d[:, 1:] - wh["mu_d"][None, 1:]) @ wh["w_d"][1:, :]
    return np.linalg.norm(zf, axis=1).astype(np.float64), np.linalg.norm(z0, axis=1).astype(np.float64), np.linalg.norm(zc, axis=1).astype(np.float64)


def _eval_pauc(
    cal: np.ndarray, hold: np.ndarray, te: np.ndarray, len_va: int, len_test: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], div_by_tau: bool = False,
) -> tuple[dict[str, float], np.ndarray]:
    cp, hp, tp = _to_trailing_points(cal, hold, te, len_va, len_test)
    if div_by_tau:
        tau = max(float(_rate_threshold(cp, 0.005)), 1e-6)
        cp, hp, tp = cp / tau, hp / tau, tp / tau
    th = float(_rate_threshold(cp, 0.005))
    nom = y_tl <= 0.5
    pauc = exact_pauc_er(tp, y_tl, segs, max_fprs=(0.05, 0.01))
    return (
        {"pauc_05": float(pauc["exact_pauc_05"]), "pauc_01": float(pauc["exact_pauc_01"]),
         "test_fpr": float(np.mean(tp[nom] > th)) if np.any(nom) else float("nan")},
        tp.astype(np.float64, copy=False),
    )


def run_seed42_replay(ds: str, ch: str, saved_s42: dict[str, float], device: torch.device) -> dict[str, Any]:
    """Exact seed-42 replay of CA_NeuralBTSP_V2 and NeuralBTSP_Standalone with residual decomposition."""
    train, test, y = load_stream(ds, ch)
    sp = _split_nominal_5block_post(train, test)
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = int(sp["len_va"]), int(sp["len_test"])
    n_cal_w, sel_end = len(va_w) // 2, int(sp["n_sel_w"])
    sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
    cal_w, hold_w = va_w[:n_cal_w], va_w[n_cal_w:]

    k_ch = int(train.shape[1])
    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    test_tl = test[W - 1 :] if len(test) > W - 1 else test
    segs = _fast_segs(y_tl)
    nom_m, an_m = y_tl <= 0.5, y_tl > 0.5
    cmd_act_tl = np.any(test_tl[:, 1:] != 0, axis=1)
    blks = {k: b[:, -1, :].astype(np.float32, copy=False) for k, b in (("sel", sel_w), ("q", q_w), ("cal", cal_w), ("hold", hold_w), ("te", te_w))}

    def _ev(c: np.ndarray, h: np.ndarray, t: np.ndarray, div_tau: bool = False) -> tuple[dict[str, float], np.ndarray]:
        return _eval_pauc(c, h, t, len_va, len_test, y_tl, segs, div_by_tau=div_tau)

    # 1. CA_NeuralBTSP_V2 (exact seed-42 init + two-phase fit parity)
    torch.manual_seed(42)
    np.random.seed(42)
    m_src = TwoPopNeuralBTSPModel(input_dim=k_ch, gain_floor=0.0).to(device)
    m_src.fit_two_phase(tr_w, sel_w, q_w, device, p1_epochs=30, p2_epochs=1, seed=42)
    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch, gain_floor=0.0).to(device)
    tel_v2 = m_v2.fit_two_phase(tr_w, sel_w, q_w, device, seed=42, phase1_source=m_src)

    enc = {k: m_v2.backbone._encode_ca3_batched(x) for k, x in blks.items()}
    r_pl = {k: m_v2._rollout_np(*enc[k], enable_plasticity=True) for k in blks}
    r_np = {k: m_v2._rollout_np(*enc[k], enable_plasticity=False) for k in ("cal", "hold", "te")}
    wh_f0, wh_np = m_v2._whiten_pl, m_v2._whiten_nopl
    assert wh_f0 is not None and wh_np is not None
    wh_f1 = _build_whitener_from_residuals([r_pl["sel"][0], r_pl["q"][0]], gain_floor=1.0)
    d_st = {k: enc[k][0] - enc[k][1] for k in ("cal", "hold", "te")}

    ca_f0_m, te_f0 = _ev(_wh_norm(r_pl["cal"][0], wh_f0), _wh_norm(r_pl["hold"][0], wh_f0), _wh_norm(r_pl["te"][0], wh_f0))
    ca_np_m, te_np = _ev(_wh_norm(r_np["cal"][0], wh_np), _wh_norm(r_np["hold"][0], wh_np), _wh_norm(r_np["te"][0], wh_np))
    ca_f1_m, te_f1 = _ev(_wh_norm(r_pl["cal"][0], wh_f1), _wh_norm(r_pl["hold"][0], wh_f1), _wh_norm(r_pl["te"][0], wh_f1))
    ca_raw_eff_m, _ = _ev(*[np.linalg.norm(r_pl[k][0], axis=1) for k in ("cal", "hold", "te")])
    ca_raw_st_m, _ = _ev(*[np.linalg.norm(d_st[k], axis=1) for k in ("cal", "hold", "te")])
    ca_raw_pl_m, _ = _ev(*[np.linalg.norm(r_pl[k][2], axis=1) for k in ("cal", "hold", "te")])

    dec = {k: _ch_decomp(r_pl[k][0], wh_f0) for k in ("cal", "hold", "te")}
    sc_tot, te_ch0_wh, te_cmd_wh = dec["te"]
    ca_ch0_wh_m, _ = _ev(dec["cal"][1], dec["hold"][1], te_ch0_wh)
    ca_cmd_wh_m, _ = _ev(dec["cal"][2], dec["hold"][2], te_cmd_wh)
    ca_ch0_eff_m, _ = _ev(*[np.abs(r_pl[k][0][:, 0]) for k in ("cal", "hold", "te")])
    ca_ch0_st_m, _ = _ev(*[np.abs(d_st[k][:, 0]) for k in ("cal", "hold", "te")])
    ca_ch0_pl_m, _ = _ev(*[np.abs(r_pl[k][2][:, 0]) for k in ("cal", "hold", "te")])

    d_st_sq = np.concatenate([enc["sel"][0] - enc["sel"][1], enc["q"][0] - enc["q"][1]], axis=0)
    y_sq = np.concatenate([enc["sel"][0], enc["q"][0]], axis=0)
    r2_st_all = 1.0 - float(np.mean(d_st_sq**2)) / (float(np.var(y_sq, axis=0).mean()) + 1e-8)
    r2_st_ch0 = 1.0 - float(np.mean(d_st_sq[:, 0] ** 2)) / (float(np.var(y_sq[:, 0])) + 1e-8)
    r2_st_cmd = 1.0 - float(np.mean(d_st_sq[:, 1:] ** 2)) / (float(np.var(y_sq[:, 1:], axis=0).mean()) + 1e-8)

    e_tot, e_ch0, e_cmd = sc_tot**2 + 1e-12, te_ch0_wh**2, te_cmd_wh**2
    top5_nom = nom_m & (sc_tot >= float(np.quantile(sc_tot[nom_m], 0.95)))
    top1_nom = nom_m & (sc_tot >= float(np.quantile(sc_tot[nom_m], 0.99)))

    def _slice_e(mask: np.ndarray) -> dict[str, float]:
        if not np.any(mask):
            return {"n": 0, "ch0_share": 0.0, "cmd_share": 0.0, "cmd_active_frac": 0.0}
        return {"n": int(np.sum(mask)), "ch0_share": float(np.mean(e_ch0[mask] / e_tot[mask])),
                "cmd_share": float(np.mean(e_cmd[mask] / e_tot[mask])), "cmd_active_frac": float(np.mean(cmd_act_tl[mask]))}

    d_eff_te, d_st_te = r_pl["te"][0], d_st["te"]
    seg_traces: list[dict[str, Any]] = []
    for si, (a, b) in enumerate(segs):
        on = min(16, b - a)
        sf0, snp, sf1 = te_f0[a:b], te_np[a:b], te_f1[a:b]
        c0s, c0e = np.abs(d_st_te[a:b, 0]), np.abs(d_eff_te[a:b, 0])
        pk = int(np.argmax(sf0))
        seg_traces.append({
            "seg_idx": si, "start": int(a), "end": int(b), "length": int(b - a), "peak_offset": pk,
            "peak_ch0_energy_share": float(e_ch0[a + pk] / e_tot[a + pk]),
            "peak_cmd_energy_share": float(e_cmd[a + pk] / e_tot[a + pk]),
            "ca_f0_max": float(sf0.max()), "ca_f0_onset16_max": float(sf0[:on].max()),
            "ca_f0_mid_median": float(np.median(sf0[on:])) if b - a > on else float(np.median(sf0)),
            "ca_f0_fpr_at_peak": float(np.mean(te_f0[nom_m] >= sf0.max())),
            "ca_nopl_fpr_at_peak": float(np.mean(te_np[nom_m] >= snp.max())),
            "ca_f1_fpr_at_peak": float(np.mean(te_f1[nom_m] >= sf1.max())),
            "ch0_st_max": float(c0s.max()), "ch0_st_fpr_at_peak": float(np.mean(np.abs(d_st_te[nom_m, 0]) >= c0s.max())),
            "ch0_eff_max": float(c0e.max()), "ch0_eff_onset16_max": float(c0e[:on].max()),
            "ch0_eff_mid_median": float(np.median(c0e[on:])) if b - a > on else float(np.median(c0e)),
            "ch0_eff_fpr_at_peak": float(np.mean(np.abs(d_eff_te[nom_m, 0]) >= c0e.max())),
        })

    # 2. NeuralBTSP_Standalone (exact seed-42 init + two-phase fit parity)
    torch.manual_seed(42)
    np.random.seed(42)
    m_nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(device)
    tel_nb = m_nb.fit_two_phase(tr_w, sel_w, q_w, device, seed=42)
    nb_enc = {k: m_nb._encode_ca3_batched(x) for k, x in blks.items()}
    nb_pl = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=True) for k in blks}
    nb_np = {k: m_nb._rollout_np(*nb_enc[k], enable_plasticity=False) for k in ("cal", "hold", "te")}
    assert m_nb._whiten_pl is not None and m_nb._whiten_nopl is not None
    nb_f1 = _build_whitener_from_residuals([nb_pl["sel"][0], nb_pl["q"][0]], gain_floor=1.0)

    nb_f0_m, _ = _ev(*[_wh_norm(nb_pl[k][0], m_nb._whiten_pl) for k in ("cal", "hold", "te")], div_tau=True)
    nb_np_m, _ = _ev(*[_wh_norm(nb_np[k][0], m_nb._whiten_nopl) for k in ("cal", "hold", "te")], div_tau=True)
    nb_f1_m, _ = _ev(*[_wh_norm(nb_pl[k][0], nb_f1) for k in ("cal", "hold", "te")], div_tau=True)
    nb_raw_m, _ = _ev(*[np.linalg.norm(nb_pl[k][0], axis=1) for k in ("cal", "hold", "te")], div_tau=True)
    nb_ch0_m, _ = _ev(*[_ch_decomp(nb_pl[k][0], m_nb._whiten_pl)[1] for k in ("cal", "hold", "te")], div_tau=True)

    err_ca_f0 = abs(ca_f0_m["pauc_05"] - saved_s42["CA_F0"])
    err_ca_f1 = abs(ca_f1_m["pauc_05"] - saved_s42["CA_F1"])
    err_nb_f0 = abs(nb_f0_m["pauc_05"] - saved_s42["NB_F0"])
    err_nb_np = abs(nb_np_m["pauc_05"] - saved_s42["NB_NoPl_F0"])
    if max(err_ca_f0, err_nb_f0, err_nb_np) > 1e-5:
        raise RuntimeError(f"Parity failed on {ds}:{ch}: CA_F0={err_ca_f0:.2e}, NB_F0={err_nb_f0:.2e}, NB_NoPl={err_nb_np:.2e}")

    del m_src, m_v2, m_nb
    nq50, nq95, nq99, nmax = [float(v) for v in np.quantile(te_f0[nom_m], [0.50, 0.95, 0.99, 1.0])]
    aq50, aq90, amax = [float(v) for v in np.quantile(te_f0[an_m], [0.50, 0.90, 1.0])]
    return {
        "parity": {
            "saved_CA_F0": saved_s42["CA_F0"], "replay_CA_F0": ca_f0_m["pauc_05"], "abs_err_CA_F0": err_ca_f0,
            "saved_CA_F1": saved_s42["CA_F1"], "replay_CA_F1": ca_f1_m["pauc_05"], "abs_err_CA_F1": err_ca_f1,
            "saved_NB_F0": saved_s42["NB_F0"], "replay_NB_F0": nb_f0_m["pauc_05"], "abs_err_NB_F0": err_nb_f0,
            "saved_NB_NoPl_F0": saved_s42["NB_NoPl_F0"], "replay_NB_NoPl_F0": nb_np_m["pauc_05"], "abs_err_NB_NoPl_F0": err_nb_np,
        },
        "ca_v2": {
            "F0_plastic": ca_f0_m, "F0_noplast": ca_np_m, "F1_plastic": ca_f1_m,
            "raw_l2_d_eff": ca_raw_eff_m, "raw_l2_d_st": ca_raw_st_m, "raw_l2_d_pl": ca_raw_pl_m,
            "ch0_only_wh": ca_ch0_wh_m, "cmd_only_wh": ca_cmd_wh_m,
            "ch0_abs_d_eff": ca_ch0_eff_m, "ch0_abs_d_st": ca_ch0_st_m, "ch0_abs_d_pl": ca_ch0_pl_m,
            "w_skill_r2": float(tel_v2["w_skill_r2"]), "learned_eta": float(tel_v2["learned_eta"]),
            "max_abs_w_te": float(r_pl["te"][3]), "mean_plat_gate_te": float(r_pl["te"][4]),
            "r2_st_all": float(r2_st_all), "r2_st_ch0": float(r2_st_ch0), "r2_st_cmd": float(r2_st_cmd),
            "score_quantiles": {"nom_q50": nq50, "nom_q95": nq95, "nom_q99": nq99, "nom_max": nmax,
                                "anom_q50": aq50, "anom_q90": aq90, "anom_max": amax, "anom_max_to_nom_q95": float(amax / (nq95 + 1e-8))},
            "energy_decomp": {"top5_nom": _slice_e(top5_nom), "top1_nom": _slice_e(top1_nom), "all_nom": _slice_e(nom_m), "all_anom": _slice_e(an_m)},
            "segments": seg_traces,
        },
        "nb_standalone": {
            "F0_plastic": nb_f0_m, "F0_noplast": nb_np_m, "F1_plastic": nb_f1_m,
            "raw_l2_d_eff": nb_raw_m, "ch0_only_wh": nb_ch0_m,
            "w_skill_r2": float(tel_nb["w_skill_r2"]), "learned_eta": float(tel_nb["learned_eta"]),
            "max_abs_w_te": float(nb_pl["te"][3]), "mean_plat_gate_te": float(nb_pl["te"][4]),
        },
    }


def classify_stream_mechanisms(
    stream: str, cls: str, wide_row: dict[str, Any], telem: dict[str, Any], replay: dict[str, Any]
) -> dict[str, Any]:
    """Assign transparent quantitative (A)-(E) mechanism tags from replay + raw telemetry."""
    ca = replay["ca_v2"]
    ca_f0, ca_np, ca_f1 = ca["F0_plastic"]["pauc_05"], ca["F0_noplast"]["pauc_05"], ca["F1_plastic"]["pauc_05"]
    ca_raw, ch0_wh, cmd_wh = ca["raw_l2_d_eff"]["pauc_05"], ca["ch0_only_wh"]["pauc_05"], ca["cmd_only_wh"]["pauc_05"]
    ch0_st, ch0_ef = ca["ch0_abs_d_st"]["pauc_05"], ca["ch0_abs_d_eff"]["pauc_05"]
    null05, ca_3s, nb_3s = float(wide_row["Null_IID_p05"]), float(wide_row["CA_NeuralBTSP_V2_p05"]), float(wide_row["NeuralBTSP_Standalone_p05"])

    m_scores = {m: float(wide_row[f"{m}_p05"]) for m in ALL_BENCHMARK_MODELS if f"{m}_p05" in wide_row}
    best_model = max(m_scores, key=lambda k: m_scores[k])
    best_score = m_scores[best_model]
    above_null = [m for m, v in m_scores.items() if v > null05 + 1e-6]

    d_f1, d_raw = ca_f1 - ca_f0, ca_raw - ca_f0
    d_pl_full, d_pl_ch0 = ca_f0 - ca_np, ch0_ef - ch0_st
    d_ch0_rescue = ch0_wh - ca_f0
    top5_cmd_sh = ca["energy_decomp"]["top5_nom"]["cmd_share"]
    top5_cmd_act = ca["energy_decomp"]["top5_nom"]["cmd_active_frac"]

    mech_A = bool((ca["r2_st_ch0"] < 0.25 or telem["ch0_flatline_or_lowvar"]) and ch0_st < 0.60 and cmd_wh < 0.60)
    mech_B = bool((d_f1 >= 0.04 or d_raw >= 0.04) and telem["const_selq_act_anom_count"] > 0)
    mech_C = bool(d_pl_full <= -0.05)
    mech_D = bool(d_ch0_rescue >= 0.15 and top5_cmd_sh >= 0.50)
    mech_E = bool(best_score < null05 and len(above_null) == 0)

    active = [name for flag, name in (
        (mech_D, "D:healthy_command_channel_crowding"), (mech_B, "B:F0_resolvent_filter_muting"),
        (mech_C, "C:plasticity_absorption"), (mech_A, "A:purely_temporal_or_uncoupled_ch0"),
        (mech_E, "E:benchmark_wide_subtle_in_range_below_null"),
    ) if flag]

    if ca_3s >= 0.85 and nb_3s >= 0.85:
        tier = "winning_high_score" if ca_3s >= null05 else "high_score_below_high_null"
        primary = "none_winning"
    else:
        tier = "severe_failure_lt_0.70" if min(ca_3s, nb_3s) < 0.70 else "borderline_0.70_to_0.85"
        if mech_D and (not mech_B or d_ch0_rescue >= d_f1):
            primary = "D:healthy_command_channel_crowding"
        elif mech_B:
            primary = "B:F0_resolvent_filter_muting"
        elif mech_C:
            primary = "C:plasticity_absorption"
        elif mech_A:
            primary = "A:purely_temporal_or_uncoupled_ch0"
        else:
            primary = "mixed_or_residual"

    return {
        "stream": stream, "post_warmup_class": cls, "performance_tier": tier,
        "primary_mechanism": primary, "active_mechanisms": active,
        "flags": {"A_temporal_uncoupled": mech_A, "B_F0_muting": mech_B, "C_plast_absorption": mech_C,
                  "D_cmd_crowding": mech_D, "E_all_models_below_null": mech_E},
        "key_deltas_seed42": {
            "ca_f0_p05": ca_f0, "ca_nopl_p05": ca_np, "ca_f1_p05": ca_f1, "ca_raw_l2_p05": ca_raw,
            "ch0_only_wh_p05": ch0_wh, "cmd_only_wh_p05": cmd_wh, "ch0_abs_d_st_p05": ch0_st, "ch0_abs_d_eff_p05": ch0_ef,
            "delta_F1_minus_F0": float(d_f1), "delta_RawL2_minus_F0": float(d_raw),
            "delta_Plast_minus_NoPlast_full": float(d_pl_full), "delta_Plast_minus_NoPlast_ch0": float(d_pl_ch0),
            "delta_ch0_wh_minus_full": float(d_ch0_rescue),
            "top5_nom_cmd_energy_share": float(top5_cmd_sh), "top5_nom_cmd_active_frac": float(top5_cmd_act),
        },
        "benchmark_context_3seed": {
            "ca_v2_p05": ca_3s, "nb_standalone_p05": nb_3s, "null_iid_p05": null05,
            "best_benchmark_model": best_model, "best_benchmark_p05": float(best_score),
            "n_models_beating_null": len(above_null), "models_beating_null": above_null,
        },
    }


def _group_profile(streams: list[str], diag: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sub = [diag[s] for s in streams]
    _m = lambda xs: float(np.mean(xs)) if xs else float("nan")
    return {
        "n_streams": len(sub), "streams": streams,
        "ca_v2_3seed_p05_mean": _m([d["attribution"]["benchmark_context_3seed"]["ca_v2_p05"] for d in sub]),
        "nb_3seed_p05_mean": _m([d["attribution"]["benchmark_context_3seed"]["nb_standalone_p05"] for d in sub]),
        "null_iid_p05_mean": _m([d["attribution"]["benchmark_context_3seed"]["null_iid_p05"] for d in sub]),
        "ca_s42_full_p05_mean": _m([d["replay"]["ca_v2"]["F0_plastic"]["pauc_05"] for d in sub]),
        "ca_s42_f1_p05_mean": _m([d["replay"]["ca_v2"]["F1_plastic"]["pauc_05"] for d in sub]),
        "ca_s42_ch0_wh_p05_mean": _m([d["replay"]["ca_v2"]["ch0_only_wh"]["pauc_05"] for d in sub]),
        "ca_s42_cmd_wh_p05_mean": _m([d["replay"]["ca_v2"]["cmd_only_wh"]["pauc_05"] for d in sub]),
        "top5_nom_cmd_energy_share_mean": _m([d["replay"]["ca_v2"]["energy_decomp"]["top5_nom"]["cmd_share"] for d in sub]),
        "top5_nom_cmd_active_frac_mean": _m([d["replay"]["ca_v2"]["energy_decomp"]["top5_nom"]["cmd_active_frac"] for d in sub]),
        "anom_cmd_active_frac_mean": _m([d["telemetry"]["cmd_active_step_frac_anom"] for d in sub]),
        "nom_cmd_active_frac_mean": _m([d["telemetry"]["cmd_active_step_frac_nom_test"] for d in sub]),
        "const_train_act_anom_mean": _m([d["telemetry"]["const_train_act_anom_count"] for d in sub]),
        "const_train_act_nom_mean": _m([d["telemetry"]["const_train_act_nom_count"] for d in sub]),
        "const_selq_act_anom_mean": _m([d["telemetry"]["const_selq_act_anom_count"] for d in sub]),
        "anom_max_to_nom_q95_mean": _m([d["replay"]["ca_v2"]["score_quantiles"]["anom_max_to_nom_q95"] for d in sub]),
        "ch0_in_train_range_frac_mean": _m([d["telemetry"]["ch0_in_train_range_frac"] for d in sub]),
        "ch0_max_abs_z_anom_mean": _m([d["telemetry"]["ch0_max_abs_z_anom"] for d in sub]),
    }


def main() -> None:
    t0 = time.perf_counter()
    cx_meta, score_df, s42_saved = load_contextual_scorecard()
    contrasts = compute_contextual_contrasts(score_df)

    wide_rows: dict[str, dict[str, Any]] = {}
    for r in cx_meta.to_dict(orient="records"):
        st = str(r["stream"])
        row: dict[str, Any] = {
            "stream": st, "dataset": str(r["dataset"]), "post_warmup_class": str(r["post_warmup_class"]),
            "nasa_classes": str(r["nasa_classes"]), "k_channels": int(r["k_channels"]),
            "n_events_post_warmup": int(r["n_events_post_warmup"]), "median_event_len": float(r["median_event_len"]),
        }
        for mr in score_df[score_df["stream"] == st].to_dict(orient="records"):
            m = str(mr["model"])
            row[f"{m}_p05"], row[f"{m}_p01"] = _sf(mr["exact_pauc_05"]), _sf(mr["exact_pauc_01"])
            if m in ("CA_NeuralBTSP_V2", "NeuralBTSP_Standalone", "NeuralBTSP_NoPlast_Standalone", "NeuralDeltaFWP", "OnlineLOO_NLMS"):
                row[f"{m}_er"], row[f"{m}_tfpr"] = _sf(mr["event_recall"]), _sf(mr["test_fpr"])
                row[f"{m}_r2"], row[f"{m}_eta"], row[f"{m}_maxw"] = _sf(mr.get("w_skill_r2")), _sf(mr.get("learned_eta")), _sf(mr.get("max_abs_w"))
        wide_rows[st] = row

    csv_cols = [
        "post_warmup_class", "dataset", "stream", "k_channels", "n_events_post_warmup", "median_event_len",
        "model", "exact_pauc_05", "exact_pauc_01", "excess_pauc_05", "excess_pauc_01",
        "event_recall", "test_fpr", "hold_fpr", "f1", *DIAG_COLS, "ana_rand_05", "ana_rand_01",
    ]
    m_ord = {m: i for i, m in enumerate((*PRIMARY_MODELS, *EXTRA_MODELS))}
    csv_df = score_df[csv_cols].assign(_m=lambda d: d["model"].map(lambda x: m_ord.get(x, 99))).sort_values(
        ["post_warmup_class", "stream", "_m"]
    ).drop(columns=["_m"])
    atomic_write_csv(csv_df, OUT_CSV)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diag_by_stream: dict[str, dict[str, Any]] = {}
    max_err = 0.0
    for idx, r in enumerate(cx_meta.to_dict(orient="records"), start=1):
        ds, ch, st, cls = str(r["dataset"]), str(r["chan_id"]), str(r["stream"]), str(r["post_warmup_class"])
        ts = time.perf_counter()
        telem = inspect_raw_telemetry(ds, ch)
        replay = run_seed42_replay(ds, ch, s42_saved[st], device)
        attr = classify_stream_mechanisms(st, cls, wide_rows[st], telem, replay)
        max_err = max(max_err, replay["parity"]["abs_err_CA_F0"], replay["parity"]["abs_err_NB_F0"], replay["parity"]["abs_err_NB_NoPl_F0"])
        diag_by_stream[st] = {"telemetry": telem, "replay": replay, "attribution": attr}
        kd = attr["key_deltas_seed42"]
        print(
            f"[{idx:2d}/17] {st:10s} ({cls:10s}) | 3s CA={wide_rows[st]['CA_NeuralBTSP_V2_p05']:.3f} "
            f"NB={wide_rows[st]['NeuralBTSP_Standalone_p05']:.3f} Null={wide_rows[st]['Null_IID_p05']:.3f} | "
            f"s42 F0={kd['ca_f0_p05']:.3f} NoPl={kd['ca_nopl_p05']:.3f} F1={kd['ca_f1_p05']:.3f} "
            f"ch0_wh={kd['ch0_only_wh_p05']:.3f} cmd_wh={kd['cmd_only_wh_p05']:.3f} | "
            f"top5_cmd={kd['top5_nom_cmd_energy_share']:.2f} | {attr['primary_mechanism']} ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )

    pure_streams = cx_meta[cx_meta["post_warmup_class"] == "contextual"]["stream"].tolist()
    severe_fail4 = ["MSL:F-7", "SMAP:G-1", "SMAP:E-13", "SMAP:A-3"]
    sub85_fail = [s for s in pure_streams if min(wide_rows[s]["CA_NeuralBTSP_V2_p05"], wide_rows[s]["NeuralBTSP_Standalone_p05"]) < 0.85]
    winning_all = [s for s in pure_streams if s not in sub85_fail]
    top4_winners = sorted(
        winning_all,
        key=lambda s: (min(wide_rows[s]["CA_NeuralBTSP_V2_p05"], wide_rows[s]["NeuralBTSP_Standalone_p05"]),
                       wide_rows[s]["CA_NeuralBTSP_V2_p05"] - wide_rows[s]["Null_IID_p05"]),
        reverse=True,
    )[:4]

    payload_out = {
        "metadata": {
            "n_pure_contextual": 15, "n_mixed": 2, "seeds": list(SEEDS_3), "replay_seed": 42,
            "device": str(device), "max_seed42_replay_parity_err": float(max_err), "elapsed_sec": float(time.perf_counter() - t0),
        },
        "per_stream_wide_scorecard": list(wide_rows.values()),
        "contextual_15_paired_contrasts": contrasts,
        "winning_vs_failing_comparison": {
            "severe_failures_4": _group_profile(severe_fail4, diag_by_stream),
            "all_sub85_contextual": _group_profile(sub85_fail, diag_by_stream),
            "top4_winning_contextual": _group_profile(top4_winners, diag_by_stream),
            "all_ge85_winning_contextual": _group_profile(winning_all, diag_by_stream),
        },
        "per_stream_diagnosis": diag_by_stream,
    }
    atomic_write_json(payload_out, OUT_JSON)
    print(f"\n[DONE] Saved {OUT_CSV.relative_to(ROOT)} ({len(csv_df)} rows) and {OUT_JSON.relative_to(ROOT)} (max err={max_err:.2e}, {time.perf_counter()-t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
