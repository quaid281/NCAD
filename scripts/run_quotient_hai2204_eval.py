#!/usr/bin/env python3
"""Pre-Registered Blind External Evaluation of Galilean Quotient Normal-Memory on HAI 22.04.

Reads ``reports/quotient_hai2204_frozen_config.json`` (written before any Quotient run on HAI)
and evaluates frozen Quotient-ZCA, Quotient-DSM, centering/geometry/precision controls, and
64-step comparators on the untouched 86-channel HAI 22.04 ICS plant (6 official nominal train
files, 4 independent attack runs totaling 58 attacks, G = 1).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.data.data_loader import DataLoader
from src.models.invariant_attractor import DEFAULT_WIN_LEN, QuotientScoreAttractor

from scripts._quotient_rev3_helpers import (
    DEFAULT_U,
    REPORTS,
    encode_pre_sphere_std,
    fit_scale_norm_resolvent,
    fit_shared_vicreg_encoder,
    lift_dict,
)
from scripts._quotient_vus_calib import compute_delay_summary, compute_vus_metrics
from scripts.run_btsp_hai2204_eval import DEFAULT_DATA_DIR, load_hai_csv
from scripts.run_fluid_v2_dev19_bakeoff import FairZeroParamControls
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.run_option_a_verification import ConvMLPAE, _extract_pair, _fit_neural
from scripts.run_quotient_reviewer_ablations import _sanitize_json
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import FPR_GRID, _TRAPZ
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs

FROZEN_CFG_PATH = REPORTS / "quotient_hai2204_frozen_config.json"
OUT_CSV = REPORTS / "quotient_hai2204_eval.csv"
OUT_JSON = REPORTS / "quotient_hai2204_eval_summary.json"
SCORE_BATCH: int = 4096


def build_hai_quotient_split(data_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """File-level strictly causal 5-block split for HAI 22.04 matching our exact 64-step protocol."""
    sp = cfg["split_protocol"]
    w_len = int(sp["win_len"])
    align_from = int(sp["align_tail_from"])
    max_tr = int(sp["max_tr_windows"])
    max_sel = int(sp["max_sel_windows"])
    zero_tol = float(sp["standardizer_zero_tol"])
    sd_floor = float(sp["standardizer_sd_floor"])

    tr_arrays: list[np.ndarray] = []
    feat_cols: list[str] | None = None
    for fname in sp["X_tr_files"]:
        x, y, cols = load_hai_csv(data_dir / fname)
        if np.any(y > 0) or not np.isfinite(x).all():
            raise ValueError(f"Invalid HAI training file: {fname}")
        feat_cols = cols if feat_cols is None else feat_cols
        if cols != feat_cols:
            raise ValueError(f"Schema mismatch in {fname}")
        tr_arrays.append(x)

    x_cat = np.concatenate(tr_arrays, axis=0)
    mu = x_cat.mean(axis=0, dtype=np.float64)
    sd_raw = x_cat.std(axis=0, dtype=np.float64)
    n_const = int(np.sum(sd_raw < zero_tol))
    sd = np.where(sd_raw < zero_tol, 1.0, np.maximum(sd_raw, sd_floor))
    del x_cat

    def _std(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(((arr.astype(np.float64) - mu) / sd), dtype=np.float32)

    # Sample up to max_tr strided 64-step windows across train1..3 proportionally
    all_tr_w = [DataLoader.create_windows(_std(a), w_len, step=max(1, len(a) // (max_tr * 2)), copy=True) for a in tr_arrays]
    tr_cat = np.concatenate(all_tr_w, axis=0)
    if len(tr_cat) > max_tr:
        tr_cat = tr_cat[np.linspace(0, len(tr_cat) - 1, max_tr, dtype=int)]
    tr64 = np.ascontiguousarray(tr_cat, dtype=np.float32)
    del tr_arrays, all_tr_w, tr_cat

    def _load_tail_windows(fname: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, cols = load_hai_csv(data_dir / fname)
        if cols != feat_cols or not np.isfinite(x).all():
            raise ValueError(f"Invalid HAI file: {fname}")
        xs = _std(x)
        # Trailing windows aligned from timestamp (align_from - 1) so timestamps match 320-step BTSP split
        start_idx = max(0, align_from - w_len)
        xw = DataLoader.create_windows(xs[start_idx:], w_len, step=1, copy=False)
        yt = y[align_from - 1 :]
        pos = (y > 0).astype(np.int64)
        cs = np.concatenate(([0], np.cumsum(pos)))
        win_pos = cs[align_from:] - cs[: len(y) - align_from + 1]
        clean_mask = win_pos == 0
        assert len(xw) == len(yt) == len(clean_mask), f"{fname}: len mismatch"
        return xw, yt, clean_mask

    x_sel, y_sel, _ = _load_tail_windows(sp["X_sel_file"])
    if np.any(y_sel > 0):
        raise ValueError("X_sel file unexpectedly contains attacks.")
    sel_idx = np.linspace(0, len(x_sel) - 1, min(max_sel, len(x_sel)), dtype=int)
    sel64 = np.ascontiguousarray(x_sel[sel_idx], dtype=np.float32)
    del x_sel, y_sel

    cal64, y_cal, _ = _load_tail_windows(sp["X_cal_file"])
    hold64, y_hold, _ = _load_tail_windows(sp["X_hold_file"])
    if np.any(y_cal > 0) or np.any(y_hold > 0):
        raise ValueError("X_cal or X_hold unexpectedly contains attacks.")

    tests: list[dict[str, Any]] = []
    for fname in sp["X_test_files"]:
        tw, ty, cm = _load_tail_windows(fname)
        tests.append({"file": fname, "windows": tw, "y": ty, "clean_mask": cm, "segs": _fast_segs(ty)})

    return {
        "k_channels": len(feat_cols or []),
        "n_const_channels": n_const,
        "tr64": tr64,
        "sel64": sel64,
        "cal64": cal64,
        "hold64": hold64,
        "tests": tests,
    }


def _pauc_er_grid_11(te_s: np.ndarray, y_te: np.ndarray, segs: list[tuple[int, int]]) -> tuple[float, float]:
    """Exact 11-budget pA@5 and 6-budget pA@1 matching common_r6.eval_curve_and_rules."""
    if not segs or not np.any(y_te == 0):
        return float("nan"), float("nan")
    nom = te_s[y_te == 0]
    seg_peaks = np.array([float(np.max(te_s[a:b])) for a, b in segs], dtype=np.float64)
    ys = [0.0]
    for f in FPR_GRID:
        th_f = float(np.quantile(nom, 1.0 - f, method="higher"))
        ys.append(float(np.mean(seg_peaks > th_f)))
    nom_xs = np.array([0.0, *FPR_GRID], dtype=np.float64)
    nom_ys = np.array(ys, dtype=np.float64)
    idx_05 = int(np.searchsorted(nom_xs, 0.05)) + 1
    idx_01 = int(np.searchsorted(nom_xs, 0.01)) + 1
    return float(_TRAPZ(nom_ys[:idx_05], nom_xs[:idx_05]) / 0.05), float(_TRAPZ(nom_ys[:idx_01], nom_xs[:idx_01]) / 0.01)


def _score_metric_row(
    arm: str,
    seed: int,
    file_tag: str,
    cal_s: np.ndarray,
    hold_s: np.ndarray,
    te_s: np.ndarray,
    y_te: np.ndarray,
    clean_mask: np.ndarray,
    segs: list[tuple[int, int]],
    fit_sec: float,
    score_sec: float,
    *,
    compute_vus: bool = False,
) -> list[dict[str, Any]]:
    """Compute cal0.005 and SPOT metrics (11-budget pA@5, exact pAUC@5%, VUS, and clean-context FPR)."""
    pa5, pa1 = _pauc_er_grid_11(te_s, y_te, segs)
    ex = exact_pauc_er(te_s, y_te, segs)
    ex5, ex1 = float(ex["exact_pauc_05"]), float(ex["exact_pauc_01"])
    vus = compute_vus_metrics(y_te, te_s, window_size=DEFAULT_WIN_LEN) if compute_vus else {"vus_pr": float("nan"), "vus_roc": float("nan")}

    tau_cal = float(_rate_threshold(cal_s, 0.005))
    tau_spot = float(thresholds(cal_s)[0]["SPOT"])
    pos_mask = y_te > 0
    nom_mask = ~pos_mask
    out: list[dict[str, Any]] = []
    for rule, tau in (("cal0.005", tau_cal), ("SPOT", tau_spot)):
        pred = (te_s > tau).astype(np.int8)
        hold_fpr = float(np.mean(hold_s > tau))
        test_fpr = float(np.mean(pred[nom_mask] > 0)) if np.any(nom_mask) else float("nan")
        clean_fpr = float(np.mean(pred[clean_mask] > 0)) if np.any(clean_mask) else float("nan")
        tp = float(np.sum((pred > 0) & pos_mask))
        fp = float(np.sum((pred > 0) & nom_mask))
        fn = float(np.sum((pred == 0) & pos_mask))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
        dly = compute_delay_summary(segs, pred)
        out.append({
            "arm": arm, "seed": int(seed), "file": file_tag, "rule": rule,
            "tau": tau, "pA@5": float(pa5), "pA@1": float(pa1),
            "exact_pauc_05": ex5, "exact_pauc_01": ex1,
            "vus_pr": float(vus["vus_pr"]), "vus_roc": float(vus["vus_roc"]),
            "event_recall": float(dly["event_recall"]), "f1": float(f1),
            "hold_fpr": hold_fpr, "test_fpr": test_fpr, "clean_context_fpr": clean_fpr,
            "n_events": float(dly["n_events"]), "n_detected": float(dly["n_detected"]),
            "miss_rate": float(dly["miss_rate"]),
            "cond_delay": float(dly["cond_delay_mean"]),
            "censored_delay": float(dly["censored_delay_mean"]),
            "det_le64": float(dly["det_le64"]),
            "max_score_test": float(np.max(te_s)),
            "fit_sec": float(fit_sec), "score_sec": float(score_sec),
        })
    return out


def _score_mem_in_chunks(model: QuotientScoreAttractor, mem: Any, windows: np.ndarray, device: torch.device, geom: str, center: bool) -> np.ndarray:
    """Memory-safe batched encoding and scoring over ~260k HAI windows."""
    n = len(windows)
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, SCORE_BATCH * 4):
        sl = windows[i : i + SCORE_BATCH * 4]
        u_s = encode_pre_sphere_std(model, sl, device, batch_size=SCORE_BATCH, center=center)
        lat = lift_dict(u_s)[geom]
        out[i : i + len(sl)] = mem.score_latents(lat)
    return out


def _score_dsm_in_chunks(model: QuotientScoreAttractor, windows: np.ndarray, device: torch.device) -> np.ndarray:
    n = len(windows)
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, SCORE_BATCH * 4):
        sl = windows[i : i + SCORE_BATCH * 4]
        out[i : i + len(sl)] = model.score_windows(sl, batch_size=SCORE_BATCH)
    return out


def _score_ae_in_chunks(ae: torch.nn.Module, windows: np.ndarray, device: torch.device) -> np.ndarray:
    n = len(windows)
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, SCORE_BATCH * 4):
        sl = windows[i : i + min(SCORE_BATCH * 4, n - i)]
        obs_a, _ = _extract_pair(ae, "ae", sl, device, batch_size=SCORE_BATCH)
        out[i : i + len(sl)] = obs_a["shock"]
    return out


def _record_arm_across_files(
    arm: str, seed: int, cal_s: np.ndarray, hold_s: np.ndarray,
    te_scores: list[np.ndarray], tests: list[dict[str, Any]],
    fit_sec: float, score_sec: float, rows: list[dict[str, Any]],
) -> None:
    for ts, tinfo in zip(te_scores, tests):
        rows.extend(_score_metric_row(arm, seed, tinfo["file"], cal_s, hold_s, ts, tinfo["y"], tinfo["clean_mask"], tinfo["segs"], fit_sec, score_sec, compute_vus=True))
    # Pooled 58-attack concatenation across test1..4
    te_all = np.concatenate(te_scores, axis=0)
    y_all = np.concatenate([t["y"] for t in tests], axis=0)
    cm_all = np.concatenate([t["clean_mask"] for t in tests], axis=0)
    segs_all = _fast_segs(y_all)
    rows.extend(_score_metric_row(arm, seed, "POOLED_58", cal_s, hold_s, te_all, y_all, cm_all, segs_all, fit_sec, score_sec, compute_vus=True))


def run_hai_eval(data_dir: Path, cfg_path: Path, out_csv: Path, out_json: Path, device: torch.device) -> dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fd = cfg["frozen_defaults"]
    seeds = tuple(int(s) for s in fd["seeds"])
    split = build_hai_quotient_split(data_dir, cfg)
    k_ch = int(split["k_channels"])
    tr64, sel64, cal64, hold64, tests = split["tr64"], split["sel64"], split["cal64"], split["hold64"], split["tests"]
    print(f"[HAI 22.04] K={k_ch} (const={split['n_const_channels']}), tr={len(tr64)}, cal={len(cal64)}, hold={len(hold64)}, tests={[len(t['y']) for t in tests]}", flush=True)

    rows: list[dict[str, Any]] = []
    for sd in seeds:
        print(f"\n--- HAI 22.04 Seed {sd} ---", flush=True)
        # 1) Shared 6-epoch centered encoder -> Quotient_ZCA, Ridge_Fixed, Ridge_4u, Ridge_Tuned, NoSphere_ScaleNorm
        m6, fit6 = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=int(fd["vicreg_epochs"]), center=True)
        u_tr6 = encode_pre_sphere_std(m6, tr64, device, batch_size=SCORE_BATCH, center=True)
        lats6 = lift_dict(u_tr6)
        shared_specs = [
            ("Quotient_ZCA", "QuotSphere", "fixed", float(fd["resolvent_u"])),
            ("Ridge_Fixed", "QuotSphere", "ridge:fixed", float(fd["resolvent_u"])),
            ("Ridge_4u", "QuotSphere", "ridge:fixed", float(fd["ridge_4u"])),
            ("Ridge_Tuned", "QuotSphere", "ridge:scale_norm", float(fd["ridge_tuned_alpha"])),
            ("NoSphere_ScaleNorm", "NoSphere", "scale_norm", float(fd["nosphere_scalenorm_alpha"])),
        ]
        # Encode cal/hold/tests ONCE for the 6-epoch centered encoder
        t_enc = time.perf_counter()
        u_cal6 = encode_pre_sphere_std(m6, cal64, device, batch_size=SCORE_BATCH, center=True)
        u_hold6 = encode_pre_sphere_std(m6, hold64, device, batch_size=SCORE_BATCH, center=True)
        u_tests6 = [encode_pre_sphere_std(m6, t["windows"], device, batch_size=SCORE_BATCH, center=True) for t in tests]
        enc_dt = float(time.perf_counter() - t_enc)
        for arm, geom, pmode, uval in shared_specs:
            t_s = time.perf_counter()
            mem, _ = fit_scale_norm_resolvent(lats6[geom], mode=pmode, u_or_alpha=uval)
            cal_s = mem.score_latents(lift_dict(u_cal6)[geom])
            hold_s = mem.score_latents(lift_dict(u_hold6)[geom])
            te_s = [mem.score_latents(lift_dict(ut)[geom]) for ut in u_tests6]
            dt = enc_dt + float(time.perf_counter() - t_s)
            _record_arm_across_files(arm, sd, cal_s, hold_s, te_s, tests, fit6, dt, rows)
            print(f"  [sd={sd}] {arm:28s} done ({dt:.1f}s)", flush=True)
        del m6, u_tr6, lats6, u_cal6, u_hold6, u_tests6
        gc.collect()

        # 2) Quotient_ZCA_Rand (0-ep) & Quotient_ZCA_Ep3_Exploratory (3-ep)
        for arm, ep in (("Quotient_ZCA_Rand", 0), ("Quotient_ZCA_Ep3_Exploratory", 3)):
            me, fite = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=ep, center=True)
            t_s = time.perf_counter()
            z_tr = lift_dict(encode_pre_sphere_std(me, tr64, device, batch_size=SCORE_BATCH, center=True))["QuotSphere"]
            mem, _ = fit_scale_norm_resolvent(z_tr, mode="fixed", u_or_alpha=float(fd["resolvent_u"]))
            cal_s = _score_mem_in_chunks(me, mem, cal64, device, "QuotSphere", True)
            hold_s = _score_mem_in_chunks(me, mem, hold64, device, "QuotSphere", True)
            te_s = [_score_mem_in_chunks(me, mem, t["windows"], device, "QuotSphere", True) for t in tests]
            dt = float(time.perf_counter() - t_s)
            _record_arm_across_files(arm, sd, cal_s, hold_s, te_s, tests, fite, dt, rows)
            print(f"  [sd={sd}] {arm:28s} done ({dt:.1f}s)", flush=True)
            del me, z_tr, mem
            gc.collect()

        # 3) Uncentered_Trained (6-ep, center=False)
        mu_m, fitu = fit_shared_vicreg_encoder(tr64, k_ch, sd, device, win_len=DEFAULT_WIN_LEN, vicreg_epochs=int(fd["vicreg_epochs"]), center=False)
        t_s = time.perf_counter()
        z_tr_u = lift_dict(encode_pre_sphere_std(mu_m, tr64, device, batch_size=SCORE_BATCH, center=False))["QuotSphere"]
        mem_u, _ = fit_scale_norm_resolvent(z_tr_u, mode="fixed", u_or_alpha=float(fd["resolvent_u"]))
        cal_s = _score_mem_in_chunks(mu_m, mem_u, cal64, device, "QuotSphere", False)
        hold_s = _score_mem_in_chunks(mu_m, mem_u, hold64, device, "QuotSphere", False)
        te_s = [_score_mem_in_chunks(mu_m, mem_u, t["windows"], device, "QuotSphere", False) for t in tests]
        dt = float(time.perf_counter() - t_s)
        _record_arm_across_files("Uncentered_Trained", sd, cal_s, hold_s, te_s, tests, fitu, dt, rows)
        print(f"  [sd={sd}] {'Uncentered_Trained':28s} done ({dt:.1f}s)", flush=True)
        del mu_m, z_tr_u, mem_u
        gc.collect()

        # 4) Quotient_DSM (6-ep encoder + DSM MLP early-stopped on train4)
        torch.manual_seed(sd); np.random.seed(sd)
        t_f = time.perf_counter()
        dsm = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN, center=True).to(device)
        dsm.fit_nominal(tr64, val_windows=sel64, seed=sd, vicreg_epochs=int(fd["vicreg_epochs"]), dsm_epochs=int(fd["dsm_epochs"]))
        fit_dsm = float(time.perf_counter() - t_f)
        t_s = time.perf_counter()
        cal_s = _score_dsm_in_chunks(dsm, cal64, device)
        hold_s = _score_dsm_in_chunks(dsm, hold64, device)
        te_s = [_score_dsm_in_chunks(dsm, t["windows"], device) for t in tests]
        dt = float(time.perf_counter() - t_s)
        _record_arm_across_files("Quotient_DSM", sd, cal_s, hold_s, te_s, tests, fit_dsm, dt, rows)
        print(f"  [sd={sd}] {'Quotient_DSM':28s} done ({fit_dsm:.1f}s fit, {dt:.1f}s score)", flush=True)
        del dsm
        gc.collect()

        # 5) Centered_MultiLag (0-param) & Centered_AE (64-step neural)
        t_f = time.perf_counter()
        zpc = FairZeroParamControls(device=device, batch_size=SCORE_BATCH).fit(tr64)
        fit_ml = float(time.perf_counter() - t_f)
        t_s = time.perf_counter()
        cal_s = zpc.score_windows(cal64)["RidgeWhitened_MultiLagDiff_ZeroPred"]
        hold_s = zpc.score_windows(hold64)["RidgeWhitened_MultiLagDiff_ZeroPred"]
        te_s = [zpc.score_windows(t["windows"])["RidgeWhitened_MultiLagDiff_ZeroPred"] for t in tests]
        dt = float(time.perf_counter() - t_s)
        _record_arm_across_files("Centered_MultiLag", sd, cal_s, hold_s, te_s, tests, fit_ml, dt, rows)
        print(f"  [sd={sd}] {'Centered_MultiLag':28s} done ({dt:.1f}s)", flush=True)

        torch.manual_seed(sd); np.random.seed(sd)
        t_f = time.perf_counter()
        ae, _ = _fit_neural(
            ConvMLPAE(k_ch, s_len=DEFAULT_WIN_LEN, center_dc=True),
            tr64, sel64, np.zeros(k_ch, dtype=np.float32), np.ones(k_ch, dtype=np.float32), sd, device,
        )
        fit_ae = float(time.perf_counter() - t_f)
        t_s = time.perf_counter()
        cal_s = _score_ae_in_chunks(ae, cal64, device)
        hold_s = _score_ae_in_chunks(ae, hold64, device)
        te_s = [_score_ae_in_chunks(ae, t["windows"], device) for t in tests]
        dt = float(time.perf_counter() - t_s)
        _record_arm_across_files("Centered_AE", sd, cal_s, hold_s, te_s, tests, fit_ae, dt, rows)
        print(f"  [sd={sd}] {'Centered_AE':28s} done ({fit_ae:.1f}s fit, {dt:.1f}s score)", flush=True)
        del zpc, ae
        gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)

    df = pd.DataFrame(rows)
    mcols = ["pA@5", "pA@1", "exact_pauc_05", "exact_pauc_01", "vus_pr", "vus_roc", "event_recall", "f1", "hold_fpr", "test_fpr", "clean_context_fpr", "miss_rate", "cond_delay", "censored_delay", "det_le64", "max_score_test", "fit_sec", "score_sec"]
    summary: dict[str, Any] = {
        "frozen_config": cfg,
        "k_channels": k_ch,
        "n_const_channels": int(split["n_const_channels"]),
        "n_rows": int(len(df)),
        "rules": {},
    }
    for rule in ("cal0.005", "SPOT"):
        sub = df[df["rule"] == rule]
        pooled = sub[sub["file"] == "POOLED_58"].groupby("arm", as_index=False)[mcols].mean().to_dict("records")
        per_file_mean = sub[sub["file"] != "POOLED_58"].groupby(["arm", "file"], as_index=False)[mcols].mean().groupby("arm", as_index=False)[mcols].mean().to_dict("records")
        summary["rules"][rule] = {"pooled_58": pooled, "four_file_mean": per_file_mean}

    atomic_write_json(_sanitize_json(summary), out_json)
    print(f"\n[HAI 22.04] Complete -> {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--config", type=Path, default=FROZEN_CFG_PATH)
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_hai_eval(args.data_dir, args.config, args.out_csv, args.out_json, device)


if __name__ == "__main__":
    main()
