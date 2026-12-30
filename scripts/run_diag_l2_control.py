#!/usr/bin/env python3
"""Middle Ablation Control: Resolvent_L2 vs DiagWeighted_L2 vs CoordDamp_CauchyNLL.

Isolates diagonal variance-damped weighting (w_k = var_k / (var_k + delta_c)^2)
from logarithmic heavy-tail compression (log(1 + w_k u_{t,k}^2)) on identical
causal residuals with independent tau_99.5 calibration on X_cal across
Pooled-35 (n=35 + CA directional probe + Wilcoxon/Holm) and HAI 22.04 (K=86, 3 seeds).
"""
from __future__ import annotations

import argparse, gc, json, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models  # noqa: F401
from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel
from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals
from src.models.neural_btsp_ablations import fit_phase1_backbone
from src.models.online_adaptive_baselines import (
    NeuralDeltaFWP, OnlineLOO_NLMS, OnlineLOO_RLS, _delta_fwp_rollout_numba, _to_asinh,
)
from scripts.run_btsp_hai2204_eval import (
    DEFAULT_DATA_DIR as HAI_DATA_DIR, FROZEN_CFG_PATH as HAI_CFG_PATH,
    _evaluate_arm_on_tests, build_hai_5block_split,
)
from scripts.run_btsp_spectral_fault_probe import FAULT_AMPS, classify_variance_band, fit_residual_spectrum
from scripts.run_btsp_t3_reruns import _split_p35_streams
from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import early_and_stratified_er, exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post

OUT_P35_CSV, OUT_P35_JSON = ROOT / "reports/diag_l2_control_p35.csv", ROOT / "reports/diag_l2_control_p35.json"
OUT_HAI_CSV, OUT_HAI_JSON = ROOT / "reports/diag_l2_control_hai.csv", ROOT / "reports/diag_l2_control_hai.json"
SEEDS: tuple[int, ...] = (42, 123, 456)
HEADS: tuple[str, ...] = ("Resolvent_L2", "DiagWeighted_L2", "CoordDamp_CauchyNLL")
NEURAL_TRIPLET: tuple[str, ...] = ("Delta-Rule Control", "NeuralBTSP", "CA-NeuralBTSP")
P35_PREDICTORS: tuple[str, ...] = ("Online LOO NLMS", *NEURAL_TRIPLET)
MET6: tuple[str, ...] = ("pauc5", "pauc1", "early64", "event_rec", "point_f1", "test_fpr")
MET3_PRIM, MET3_ALT = ("pauc5", "early64", "test_fpr"), ("pauc5", "pauc1", "test_fpr")


def _fit_three_heads(res_sel: np.ndarray, res_q: np.ndarray) -> dict[str, Any]:
    wh = _build_whitener_from_residuals([res_sel, res_q], gain_floor=0.0)
    parts = [r[min(16, len(r) // 4) :] for r in (res_sel, res_q) if len(r) > 0]
    mu_d = wh["mu_d"].astype(np.float64)
    c = np.concatenate(parts, axis=0).astype(np.float64) - mu_d[None, :]
    var_ch = np.mean(c * c, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    delta_ch = float(max(0.02, 0.05 * (float(np.median(pos_v)) if len(pos_v) else 0.0)))
    return {"mu_d": mu_d, "w_d": wh["w_d"].astype(np.float64), "w_coord": var_ch / ((var_ch + delta_ch) ** 2)}


def _apply_head(res: np.ndarray, st: dict[str, Any], head: str) -> np.ndarray:
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    c = res.astype(np.float64) - st["mu_d"][None, :]
    if head == "Resolvent_L2":
        return np.linalg.norm(c @ st["w_d"], axis=1).astype(np.float32)
    if head == "DiagWeighted_L2":
        return np.sqrt(np.sum((c * c) * st["w_coord"][None, :], axis=1)).astype(np.float32)
    if head == "CoordDamp_CauchyNLL":
        return np.sum(np.log1p((c * c) * st["w_coord"][None, :]), axis=1).astype(np.float32)
    raise ValueError(f"Unknown head: {head}")


def _stream_classical(
    cls: type, k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], test_keys: set[str],
) -> tuple[dict[str, dict[str, np.ndarray]], float, float]:
    mdl = cls(input_dim=k_ch)
    mdl.fit(tr_w, sel_w, q_w)
    enc = lambda bw: _to_asinh(bw[:, -1, :].astype(np.float32, copy=False), mdl.x_mu_, mdl.x_sd_)
    r_sel, _ = mdl._run_residuals(enc(sel_w), mdl.selected_hp_)
    r_q, _ = mdl._run_residuals(enc(q_w), mdl.selected_hp_)
    st = _fit_three_heads(r_sel, r_q)
    del r_sel, r_q
    sc: dict[str, dict[str, np.ndarray]] = {h: {} for h in HEADS}
    mw_all, mw_test = 0.0, 0.0
    for bk, bw in eval_blks.items():
        if len(bw) == 0:
            for h in HEADS: sc[h][bk] = np.zeros(0, dtype=np.float32)
            continue
        res, mw = mdl._run_residuals(enc(bw), mdl.selected_hp_)
        mw_all = max(mw_all, float(mw))
        if bk in test_keys: mw_test = max(mw_test, float(mw))
        for h in HEADS: sc[h][bk] = _apply_head(res, st, h)
        del res; gc.collect()
    return sc, mw_all, mw_test


def _stream_neural_triplet(
    k_ch: int, tr_w: np.ndarray, sel_w: np.ndarray, q_w: np.ndarray,
    eval_blks: dict[str, np.ndarray], test_keys: set[str],
    sd: int, p1_dev: torch.device, p2_dev: torch.device, need_probe: bool = False,
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, float], dict[str, float], float, dict[str, Any] | None]:
    torch.manual_seed(sd); np.random.seed(sd)
    p1_tmp = TwoPopNeuralBTSPModel(input_dim=k_ch)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(p1_tmp, tr_w, sel_w, p1_dev, p1_epochs=30, seed=sd)
    p1_master = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
    p1_master.load_state_dict({k: v.to(p1_dev) for k, v in p1_state.items()})
    p1_master.x_mu_, p1_master.x_sd_ = x_mu.copy(), x_sd.copy()
    p1_master.telemetry_ = {"p1_val_mse": float(p1_val_mse)}
    for p in p1_master.parameters(): p.requires_grad_(False)
    p1_master.eval()
    del p1_tmp

    ca = CellAutonomousNeuralBTSPModel(input_dim=k_ch)
    ca.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    nb = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p2_dev)
    nb.load_state_dict({k: v.to(p2_dev) for k, v in p1_state.items()})
    nb.x_mu_, nb.x_sd_ = x_mu.copy(), x_sd.copy()
    nb.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=0, p2_epochs=45, seed=sd, run_phase1=False)
    dlt = NeuralDeltaFWP(input_dim=k_ch)
    dlt.fit_two_phase(tr_w, sel_w, q_w, p2_dev, p1_epochs=30, p2_epochs=45, seed=sd, phase1_source=p1_master)
    eta_v, rho_v = dlt._eta_rho_float()
    del dlt

    with torch.inference_mode():
        enc_sel = p1_master._encode_ca3_batched(sel_w[:, -1, :].astype(np.float32, copy=False))
        enc_q = p1_master._encode_ca3_batched(q_w[:, -1, :].astype(np.float32, copy=False))
    ca_sel, ca_q = ca._rollout_np(*enc_sel, True)[0], ca._rollout_np(*enc_q, True)[0]
    sts = {
        "CA-NeuralBTSP": _fit_three_heads(ca_sel, ca_q),
        "NeuralBTSP": _fit_three_heads(nb._rollout_np(*enc_sel, True)[0], nb._rollout_np(*enc_q, True)[0]),
        "Delta-Rule Control": _fit_three_heads(_delta_fwp_rollout_numba(*enc_sel, eta_v, rho_v)[0], _delta_fwp_rollout_numba(*enc_q, eta_v, rho_v)[0]),
    }
    del enc_sel, enc_q
    if not need_probe: del ca_sel, ca_q
    gc.collect()

    sc_buf: dict[str, dict[str, dict[str, np.ndarray]]] = {p: {h: {} for h in HEADS} for p in NEURAL_TRIPLET}
    mw_all, mw_test, ca_hold = {p: 0.0 for p in NEURAL_TRIPLET}, {p: 0.0 for p in NEURAL_TRIPLET}, None
    for bk, bw in eval_blks.items():
        if len(bw) == 0:
            for p in NEURAL_TRIPLET:
                for h in HEADS: sc_buf[p][h][bk] = np.zeros(0, dtype=np.float32)
            continue
        with torch.inference_mode():
            ye, yb, ph = p1_master._encode_ca3_batched(bw[:, -1, :].astype(np.float32, copy=False))
        for p in NEURAL_TRIPLET:
            if p == "CA-NeuralBTSP":
                r_out = ca._rollout_np(ye, yb, ph, True); res, mw = r_out[0], float(r_out[3])
                if need_probe and bk == "hold": ca_hold = res.copy()
            elif p == "NeuralBTSP":
                r_out = nb._rollout_np(ye, yb, ph, True); res, mw = r_out[0], float(r_out[3])
            else:
                res, mw = _delta_fwp_rollout_numba(ye, yb, ph, eta_v, rho_v); mw = float(mw)
            mw_all[p] = max(mw_all[p], mw)
            if bk in test_keys: mw_test[p] = max(mw_test[p], mw)
            for h in HEADS: sc_buf[p][h][bk] = _apply_head(res, sts[p], h)
            del res
        del ye, yb, ph; gc.collect()

    probe = {"sel": ca_sel, "q": ca_q, "hold": ca_hold, "st": sts["CA-NeuralBTSP"]} if need_probe else None
    del ca, nb, p1_master, sts; gc.collect()
    return sc_buf, mw_all, mw_test, float(p1_val_mse), probe


def _eval_p35_scores(
    cal_r: np.ndarray, hold_r: np.ndarray, te_r: np.ndarray, len_va: int, len_test: int,
    y_tl: np.ndarray, segs: list[tuple[int, int]], pos: np.ndarray, nom: np.ndarray,
) -> tuple[dict[str, float], float]:
    cal_s, hold_s, te_s = _to_trailing_points(cal_r, hold_r, te_r, len_va, len_test)
    th = float(_rate_threshold(cal_s, 0.005))
    pred = (te_s > th).astype(np.int8)
    pauc = exact_pauc_er(te_s, y_tl, segs, max_fprs=(0.05, 0.01))
    strat = early_and_stratified_er(te_s, y_tl, segs, th_op=th, early_windows=(64,))
    er, dl = _fast_event_stats(segs, pred)
    tp, fp, fn = int(np.sum((pred > 0) & pos)), int(np.sum((pred > 0) & nom)), int(np.sum((pred == 0) & pos))
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "pauc5": float(pauc["exact_pauc_05"]), "pauc1": float(pauc["exact_pauc_01"]),
        "early64": float(strat["early64_pauc_05"]), "event_rec": float(er), "point_f1": f1,
        "mean_delay": float(dl) if np.isfinite(dl) else float("nan"),
        "test_fpr": float(np.mean(pred[nom])) if np.any(nom) else float("nan"),
        "hold_fpr": float(np.mean(hold_s > th)) if len(hold_s) else float("nan"),
    }, th


def _directional_probe_ca(s_key: str, sd: int, probe: dict[str, Any], th_by_head: dict[str, float]) -> list[dict[str, Any]]:
    mu, ev, evec, delta_eig = fit_residual_spectrum([probe["sel"], probe["q"]])
    bands = classify_variance_band(ev, delta_eig)
    d_hold_c = probe["hold"].astype(np.float64) - mu[None, :]
    d_probe = d_hold_c[np.linspace(0, len(d_hold_c) - 1, 512, dtype=int)] if len(d_hold_c) > 512 else d_hold_c
    q_dirs, w_d, w_c = evec.T, probe["st"]["w_d"], probe["st"]["w_coord"]
    sqrt_w = np.sqrt(w_c)
    bz_l2, qz_l2 = d_probe @ w_d, q_dirs @ w_d
    bn_l2, qn_l2, dot_l2 = np.sum(bz_l2 * bz_l2, axis=1, keepdims=True), np.sum(qz_l2 * qz_l2, axis=1)[None, :], bz_l2 @ qz_l2.T
    bz_dg, qz_dg = d_probe * sqrt_w[None, :], q_dirs * sqrt_w[None, :]
    bn_dg, qn_dg, dot_dg = np.sum(bz_dg * bz_dg, axis=1, keepdims=True), np.sum(qz_dg * qz_dg, axis=1)[None, :], bz_dg @ qz_dg.T

    out: list[dict[str, Any]] = []
    for amp in FAULT_AMPS:
        a2 = amp * amp
        det_l2 = 0.5 * (np.mean((bn_l2 + 2.0 * amp * dot_l2 + a2 * qn_l2) > th_by_head["Resolvent_L2"] ** 2, axis=0)
                        + np.mean((bn_l2 - 2.0 * amp * dot_l2 + a2 * qn_l2) > th_by_head["Resolvent_L2"] ** 2, axis=0))
        det_dg = 0.5 * (np.mean((bn_dg + 2.0 * amp * dot_dg + a2 * qn_dg) > th_by_head["DiagWeighted_L2"] ** 2, axis=0)
                        + np.mean((bn_dg - 2.0 * amp * dot_dg + a2 * qn_dg) > th_by_head["DiagWeighted_L2"] ** 2, axis=0))
        dp, dm = d_probe[:, None, :] + amp * q_dirs[None, :, :], d_probe[:, None, :] - amp * q_dirs[None, :, :]
        th_cn = th_by_head["CoordDamp_CauchyNLL"]
        det_cn = 0.5 * (np.mean(np.sum(np.log1p((dp * dp) * w_c[None, None, :]), axis=2) > th_cn, axis=0)
                        + np.mean(np.sum(np.log1p((dm * dm) * w_c[None, None, :]), axis=2) > th_cn, axis=0))
        del dp, dm
        for head, det in (("Resolvent_L2", det_l2), ("DiagWeighted_L2", det_dg), ("CoordDamp_CauchyNLL", det_cn)):
            for bname in ("zero_const", "low_damped", "mid_var", "high_var"):
                b_idx = [i for i, b in enumerate(bands) if b == bname]
                if b_idx:
                    out.append({"stream": s_key, "seed": sd, "head": head, "fault_amp": float(amp), "band": bname, "det_rate": float(np.mean(det[b_idx]))})
    return out


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    wins, losses = int(np.sum(diff > 1e-12)), int(np.sum(diff < -1e-12))
    p = 1.0 if (len(diff) == 0 or np.all(np.abs(diff) < 1e-12)) else float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    return {"d": float(np.mean(diff)) if len(diff) else float("nan"), "p_raw": p, "wtl": f"{wins}/{len(diff)-wins-losses}/{losses}"}


def _holm(pvals: list[float]) -> list[float]:
    m, order, adj, run = len(pvals), np.argsort(pvals), np.empty(len(pvals), dtype=np.float64), 0.0
    for rk, ix in enumerate(order):
        run = max(run, min(1.0, float(pvals[ix]) * (m - rk)))
        adj[ix] = run
    return [float(x) for x in adj]


def run_p35(shard_idx: int = 0, num_shards: int = 1) -> None:
    t0 = time.perf_counter()
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    all_streams = _split_p35_streams()
    streams = [s for i, s in enumerate(all_streams) if i % num_shards == shard_idx] if num_shards > 1 else all_streams
    out_csv = OUT_P35_CSV if num_shards <= 1 else OUT_P35_CSV.with_name(f"{OUT_P35_CSV.stem}_shard{shard_idx}.csv")
    dir_csv = OUT_P35_CSV.with_name(f"{OUT_P35_CSV.stem}_dir_shard{shard_idx}.csv")
    rows, dir_rows = [], []

    for idx, (sub, ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
        len_va, len_test, n_cal_w, sel_end = sp["len_va"], sp["len_test"], len(va_w) // 2, int(sp["n_sel_w"])
        sel_w, q_w = post_w[max(0, sel_end - 2048) : sel_end], post_w[sp["q_start"] : sp["q_end"]]
        eval_blks, k_ch = {"cal": va_w[:n_cal_w], "hold": va_w[n_cal_w:], "te": te_w}, int(train.shape[1])
        y_tl = y[W - 1 :] if len(y) > W - 1 else y
        segs, pos, nom = _fast_segs(y_tl), y_tl > 0.5, ~(y_tl > 0.5)

        nlms_sc, nlms_mw, _ = _stream_classical(OnlineLOO_NLMS, k_ch, tr_w, sel_w, q_w, eval_blks, {"te"})
        nlms_met = {h: _eval_p35_scores(nlms_sc[h]["cal"], nlms_sc[h]["hold"], nlms_sc[h]["te"], len_va, len_test, y_tl, segs, pos, nom)[0] for h in HEADS}
        del nlms_sc

        for sd in SEEDS:
            for h in HEADS:
                rows.append({"subcohort": sub, "dataset": ds, "stream": s_key, "k_channels": k_ch, "seed": sd, "predictor": "Online LOO NLMS", "head": h, "max_w": nlms_mw, "p1_val_mse": float("nan"), **nlms_met[h]})
            sc_buf, mw_all, _, p1_mse, probe = _stream_neural_triplet(k_ch, tr_w, sel_w, q_w, eval_blks, {"te"}, sd, p1_dev, p2_dev, need_probe=True)
            ca_th: dict[str, float] = {}
            for p in NEURAL_TRIPLET:
                for h in HEADS:
                    m, th = _eval_p35_scores(sc_buf[p][h]["cal"], sc_buf[p][h]["hold"], sc_buf[p][h]["te"], len_va, len_test, y_tl, segs, pos, nom)
                    if p == "CA-NeuralBTSP": ca_th[h] = th
                    rows.append({"subcohort": sub, "dataset": ds, "stream": s_key, "k_channels": k_ch, "seed": sd, "predictor": p, "head": h, "max_w": mw_all[p], "p1_val_mse": p1_mse, **m})
            if probe is not None and probe["hold"] is not None and len(probe["hold"]) > 0:
                dir_rows.extend(_directional_probe_ca(s_key, sd, probe, ca_th))
            del sc_buf, probe; gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        atomic_write_csv(pd.DataFrame(dir_rows), dir_csv)
        print(f"[P35 sh{shard_idx} {idx:02d}/{len(streams):02d}] {s_key:26s} K={k_ch:3d} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if num_shards <= 1:
        merge_p35()


def merge_p35() -> None:
    shards = sorted(OUT_P35_CSV.parent.glob(f"{OUT_P35_CSV.stem}_shard*.csv"))
    d_shards = sorted(OUT_P35_CSV.parent.glob(f"{OUT_P35_CSV.stem}_dir_shard*.csv"))
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True) if shards else pd.read_csv(OUT_P35_CSV)
    df = df.drop_duplicates(subset=["stream", "seed", "predictor", "head"], keep="last")
    d_df = pd.concat([pd.read_csv(p) for p in d_shards], ignore_index=True).drop_duplicates(subset=["stream", "seed", "head", "fault_amp", "band"], keep="last")
    atomic_write_csv(df, OUT_P35_CSV)
    for p in (*shards, *d_shards): p.unlink(missing_ok=True)

    ps = df.groupby(["subcohort", "dataset", "stream", "predictor", "head"], as_index=False)[[*MET6, "hold_fpr", "mean_delay", "max_w"]].mean()
    tbl = []
    for p in P35_PREDICTORS:
        for h in HEADS:
            g = ps[(ps["predictor"] == p) & (ps["head"] == h)]
            mac = g.groupby("dataset")[["pauc5", "pauc1", "early64", "test_fpr"]].mean().mean()
            tbl.append({
                "predictor": p, "head": h, "pauc5": float(g["pauc5"].mean()), "mac5": float(mac["pauc5"]),
                "pauc1": float(g["pauc1"].mean()), "mac1": float(mac["pauc1"]), "early64": float(g["early64"].mean()),
                "event_rec": float(g["event_rec"].mean()), "point_f1": float(g["point_f1"].mean()),
                "test_fpr": float(g["test_fpr"].mean()), "p95_fpr": float(np.nanpercentile(g["test_fpr"], 95.0)),
                "hold_fpr": float(g["hold_fpr"].mean()), "mean_delay": float(g["mean_delay"].mean()), "max_w": float(g["max_w"].mean()),
            })

    _vec = lambda p, h, col: ps[(ps["predictor"] == p) & (ps["head"] == h)].sort_values("stream")[col].to_numpy(dtype=np.float64)
    comparisons = []
    for ha, hb in (("CoordDamp_CauchyNLL", "Resolvent_L2"), ("CoordDamp_CauchyNLL", "DiagWeighted_L2"), ("DiagWeighted_L2", "Resolvent_L2")):
        for p in P35_PREDICTORS:
            rec: dict[str, Any] = {"comparison": f"{ha}_vs_{hb}", "predictor": p}
            raw_p = {}
            for col in MET6:
                w = _paired_wilcoxon(_vec(p, ha, col), _vec(p, hb, col))
                rec[f"d_{col}"], rec[f"p_raw_{col}"], rec[f"wtl_{col}"] = w["d"], w["p_raw"], w["wtl"]
                raw_p[col] = w["p_raw"]
            for pfx, fam in (("p_holm3", MET3_PRIM), ("p_holm3_alt", MET3_ALT), ("p_holm6", MET6)):
                for col, pa in zip(fam, _holm([raw_p[c] for c in fam])): rec[f"{pfx}_{col}"] = pa
            comparisons.append(rec)

    d_agg = d_df.groupby(["head", "fault_amp", "band", "stream"], as_index=False)["det_rate"].mean().groupby(["head", "fault_amp", "band"], as_index=False)["det_rate"].mean()
    dir_summary = {h: {f"{r['band']}_A{r['fault_amp']:g}": round(float(r["det_rate"] * 100.0), 2) for r in d_agg[d_agg["head"] == h].to_dict("records")} for h in HEADS}
    summary = {
        "suite": "Pooled-35", "n_streams": int(ps["stream"].nunique()), "seeds": list(SEEDS),
        "holm3_primary_metrics": list(MET3_PRIM), "holm3_alt_metrics": list(MET3_ALT), "holm6_metrics": list(MET6),
        "table": tbl, "head_comparisons": comparisons, "ca_directional_pct": dir_summary,
    }
    atomic_write_json(summary, OUT_P35_JSON)
    print(f"\n=== POOLED-35 (n={ps['stream'].nunique()}, 3 seeds) ===")
    print(pd.DataFrame(tbl).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== CA-NeuralBTSP Directional Probe (% detected) ===")
    print(json.dumps(dir_summary, indent=2))


def run_hai() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(HAI_CFG_PATH.read_text(encoding="utf-8"))
    split = build_hai_5block_split(HAI_DATA_DIR, cfg)
    p1_dev, p2_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    k_ch, tr_w, sel_w, q_w = int(split["k_channels"]), split["tr_w"], split["sel_w"], split["q_w"]
    test_keys = {td["name"] for td in split["tests"]}
    eval_blks = {"cal": split["cal_w"], "hold": split["hold_w"], **{td["name"]: td["te_w"] for td in split["tests"]}}
    all_rows: list[dict[str, Any]] = []

    def _append_hai(pname: str, sd: int, sc_h: dict[str, dict[str, np.ndarray]], mw_a: float, mw_t: float, mse: float) -> None:
        for h in HEADS:
            te_scs = {td["name"]: sc_h[h][td["name"]] for td in split["tests"]}
            for r in _evaluate_arm_on_tests(f"{pname}__{h}", sd, sc_h[h]["cal"], sc_h[h]["hold"], te_scs, split, {"max_abs_w": mw_a, "p1_val_mse": mse}, gain_floor=0.0):
                r["predictor"], r["head"], r["max_abs_w_test"] = pname, h, mw_t
                all_rows.append(r)

    for pname, cls in (("Online LOO NLMS", OnlineLOO_NLMS), ("Online LOO RLS", OnlineLOO_RLS)):
        tp = time.perf_counter()
        sc_h, mw_all, mw_test = _stream_classical(cls, k_ch, tr_w, sel_w, q_w, eval_blks, test_keys)
        for sd in SEEDS: _append_hai(pname, sd, sc_h, mw_all, mw_test, float("nan"))
        del sc_h; gc.collect()
        atomic_write_csv(pd.DataFrame(all_rows), OUT_HAI_CSV)
        print(f"[HAI] {pname} done ({time.perf_counter()-tp:.1f}s)", flush=True)

    for sd in SEEDS:
        ts = time.perf_counter()
        sc_buf, mw_all, mw_test, p1_mse, _ = _stream_neural_triplet(k_ch, tr_w, sel_w, q_w, eval_blks, test_keys, sd, p1_dev, p2_dev, need_probe=False)
        for p in NEURAL_TRIPLET: _append_hai(p, sd, sc_buf[p], mw_all[p], mw_test[p], p1_mse)
        del sc_buf; gc.collect()
        atomic_write_csv(pd.DataFrame(all_rows), OUT_HAI_CSV)
        print(f"[HAI] seed={sd} done ({time.perf_counter()-ts:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    atomic_write_csv(df, OUT_HAI_CSV)
    p58 = df[df["scope"] == "pooled_58"]
    mcols = ["exact_pauc_05", "exact_pauc_01", "early64_pauc_05", "event_recall", "n_detected", "f1", "test_fpr", "hold_fpr", "mean_delay", "max_abs_w", "max_abs_w_test"]
    agg = p58.groupby(["predictor", "head"], as_index=False)[mcols].mean()
    atomic_write_json({"suite": "HAI_22.04", "seeds": list(SEEDS), "elapsed_s": float(time.perf_counter() - t0), "pooled_58": agg.to_dict(orient="records")}, OUT_HAI_JSON)
    print("\n=== HAI 22.04 (pooled_58, 3 seeds) ===")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description="DiagWeighted_L2 middle ablation on Pooled-35 and HAI 22.04.")
    ap.add_argument("task", choices=("p35", "merge-p35", "hai", "all"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.task == "p35": run_p35(args.shard_idx, args.num_shards)
    elif args.task == "merge-p35": merge_p35()
    elif args.task == "hai": run_hai()
    elif args.task == "all": run_p35(); run_hai()


if __name__ == "__main__":
    main()
