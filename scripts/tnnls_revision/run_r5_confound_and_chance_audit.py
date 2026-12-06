#!/usr/bin/env python3
"""TNNLS Phase 1 Revision Audit (Concerns #1, #2, #3 across 118 untouched archive streams).

Runs 3 seeds {42, 123, 456} under the disjoint 5-block trailing protocol:
  Audit A (Concern #1 - Calibration Confound):
    Matched p99.5 / p99.0 / post-hoc 1% & 5% FPR comparisons across Lite quorum,
    whitened Mahalanobis L2, unwhitened Lite Raw L2, MaxZ, Fisher, MH1D Softmax, and
    MH1D Plain L2 (plus 3-stage screened subset and hybrid fallbacks).
  Audit B (Concern #2 - Chance-Corrected ER & Delay):
    Exact burst-preserving circular-shift permutation null (ER_perm, Delay_perm) and
    analytical Bernoulli/Poisson nulls per stream and per dataset.
  Audit C (Concern #3 - Hijacker Mechanism):
    Top-2 coordinate variance/tail share and SPOT/p99.5 threshold inflation ratio
    before vs. after ZCA whitening across 32 and 96 coordinates.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.circuit_breaker_19stream.common import DEVELOPMENT_STREAMS
from scripts.reviewer_analyses.run_matched_budget_archive import _rate_threshold, _series, lite_bank_scores
from scripts.run_laminar_paired_benchmarks import (
    C, S, W, _build_schedule, _fast_val_checkpoint_train, _score_1d_windows, load_stream,
)
from scripts.run_multiseed_heldout_benchmark import thresholds
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _boot_ci, _eval_dials, _eval_series, _extract_raw_3h, _fast_segs,
    _split_nominal_5block_post, _wilcoxon_p,
)
from src.config import CSMConfig
from src.engine.trainer import build_encoder, build_ts_jepa_model
from src.models.jepa.alien_jepas import SpeculativeJEPAModel
from src.models.laminar_lite import LaminarJEPALiteModel
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks

SEEDS_3 = (42, 123, 456)


def _circular_shift_null(
    segs: list[tuple[int, int]], pred: np.ndarray, n_perm: int = 200, rng_seed: int = 42,
) -> tuple[float, float]:
    """Burst-preserving circular-shift null for Event Recall and expected Delay."""
    n = len(pred)
    if not segs or n < 4:
        return float("nan"), float("nan")
    alarm_idx = np.flatnonzero(pred > 0.5)
    m = len(alarm_idx)
    if m == 0:
        return 0.0, float("nan")
    if m == n:
        return 1.0, 0.0

    rng = np.random.default_rng(rng_seed)
    shifts = rng.integers(1, n, size=n_perm, dtype=np.int64)
    hits_total = np.zeros(n_perm, dtype=np.float64)
    delay_sums = np.zeros(n_perm, dtype=np.float64)
    delay_cnts = np.zeros(n_perm, dtype=np.float64)

    for gs, ge in segs:
        seg_len = ge - gs
        if seg_len >= n:
            hits_total += 1.0
            continue
        s_p = (gs - shifts) % n
        e_p = (s_p + seg_len) % n
        nowrap = (s_p + seg_len) <= n

        pos = np.searchsorted(alarm_idx, s_p, side="left")
        in_range = pos < m
        safe_idx = np.minimum(pos, m - 1)
        val = alarm_idx[safe_idx]

        hit_nw = nowrap & in_range & (val < (s_p + seg_len))
        hit_w1 = (~nowrap) & in_range
        hit_w2 = (~nowrap) & (~in_range) & (alarm_idx[0] < e_p)
        hit = hit_nw | hit_w1 | hit_w2

        delay = np.where(hit_nw | hit_w1, val - s_p, (n - s_p) + alarm_idx[0]).astype(np.float64)
        hits_total += hit.astype(np.float64)
        delay_sums += np.where(hit, delay, 0.0)
        delay_cnts += hit.astype(np.float64)

    er_perm = float(np.mean(hits_total / len(segs)))
    valid_d = delay_cnts > 0
    delay_perm = float(np.mean(delay_sums[valid_d] / delay_cnts[valid_d])) if np.any(valid_d) else float("nan")
    return er_perm, delay_perm


def _verify_circular_shift_exactness() -> None:
    """Assert vectorized _circular_shift_null matches explicit np.roll to <1e-12."""
    rng = np.random.default_rng(12345)
    for trial in range(5):
        n = 317
        pred = (rng.random(n) < (0.03 + 0.05 * trial)).astype(int)
        y = np.zeros(n, dtype=int)
        for s_i, e_i in [(0, 12), (45, 71), (180, 205), (305, 317)]:
            y[s_i:e_i] = 1
        segs = _fast_segs(y)
        er_fast, dl_fast = _circular_shift_null(segs, pred, n_perm=50, rng_seed=99 + trial)

        shifts = np.random.default_rng(99 + trial).integers(1, n, size=50, dtype=np.int64)
        ers, dls = [], []
        for d in shifts:
            rp = np.roll(pred, int(d))
            h, ds_ = 0, []
            for gs, ge in segs:
                loc = np.flatnonzero(rp[gs:ge] > 0.5)
                if loc.size:
                    h += 1
                    ds_.append(float(loc[0]))
            ers.append(h / len(segs))
            if ds_:
                dls.append(float(np.mean(ds_)))
        er_ref = float(np.mean(ers))
        dl_ref = float(np.mean(dls)) if dls else float("nan")
        assert abs(er_fast - er_ref) < 1e-12, f"ER mismatch: {er_fast} vs {er_ref}"
        if np.isfinite(dl_ref):
            assert abs(dl_fast - dl_ref) < 1e-12, f"Delay mismatch: {dl_fast} vs {dl_ref}"
    print("[SMOKE] Circular-shift exactness assertion PASSED (<1e-12 error across 5 trials).")


def _analytical_random_er(p: float, ep_1k: float, burst_len: float, segs: list[tuple[int, int]]) -> tuple[float, float]:
    """Analytical Bernoulli(p) and burst-Poisson(ep_1k) random ER on exact segments."""
    if not segs:
        return float("nan"), float("nan")
    p_c = float(np.clip(p, 0.0, 1.0))
    lam = max(0.0, float(ep_1k)) / 1000.0
    b = max(1.0, float(burst_len)) if np.isfinite(burst_len) else 1.0
    er_iid = float(np.mean([1.0 - (1.0 - p_c) ** (ge - gs) for gs, ge in segs]))
    er_ep = float(np.mean([1.0 - math.exp(-lam * ((ge - gs) + b - 1.0)) for gs, ge in segs]))
    return er_iid, er_ep


@torch.no_grad()
def _extract_sp_raw_3h(model: SpeculativeJEPAModel, windows: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Extract (N, 3, D) raw multi-horizon prediction errors from SpeculativeJEPAModel."""
    model.eval()
    dev = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(dev)
            _, z_targets, z_drafts = model.forward(b[:, :C], b[:, C:])
            assert z_targets is not None and z_targets.ndim == 3, f"Unexpected shape {None if z_targets is None else z_targets.shape}"
            chunks.append((z_targets - z_drafts).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _eval_rule_with_chance(
    cal: np.ndarray, hold: np.ndarray, test: np.ndarray, y_tl: np.ndarray, th: float,
    segs: list[tuple[int, int]], include_pr: bool, seed: int,
) -> dict[str, float]:
    res = _eval_series(cal, hold, test, y_tl, th, segs=segs, include_pr=include_pr)
    pred_test = (test > th).astype(np.int8)
    er_perm, dl_perm = _circular_shift_null(segs, pred_test, n_perm=200, rng_seed=seed)
    er_iid, er_ep = _analytical_random_er(res["test_fpr"], res["fa_ep_1k_test"], res["fa_burst_test"], segs)
    res["er_perm"] = er_perm
    res["er_excess_perm"] = res["event_recall"] - er_perm if np.isfinite(er_perm) else float("nan")
    res["delay_perm"] = dl_perm
    res["delay_gain_perm"] = dl_perm - res["mean_delay"] if (np.isfinite(dl_perm) and np.isfinite(res["mean_delay"])) else float("nan")
    res["er_rand_iid"] = er_iid
    res["er_rand_ep"] = er_ep
    return res


def _compute_hijacker_diag(res_cal: np.ndarray, meta: dict[str, Any], repr_name: str) -> dict[str, Any]:
    """Quantify coordinate variance concentration and SPOT/p99.5 threshold inflation."""
    e32 = res_cal[:, -1, :].astype(np.float64)
    e96 = res_cal.reshape(len(res_cal), -1).astype(np.float64)
    ms32 = np.mean(e32 ** 2, axis=0)
    ms96 = np.mean(e96 ** 2, axis=0)
    top2_var_32 = float(np.sort(ms32)[-2:].sum() / max(float(ms32.sum()), 1e-12))
    top2_var_96 = float(np.sort(ms96)[-2:].sum() / max(float(ms96.sum()), 1e-12))

    std32 = np.std(e32, axis=0)
    med_std32 = float(np.median(std32))
    max_med_std = float(np.max(std32) / max(med_std32, 1e-12))

    l2_all = np.sqrt(np.mean(e32 ** 2, axis=1))
    tail_mask = l2_all >= np.percentile(l2_all, 98.0)
    tail_ms32 = np.mean(e32[tail_mask] ** 2, axis=0) if np.any(tail_mask) else ms32
    top2_tail_32 = float(np.sort(tail_ms32)[-2:].sum() / max(float(tail_ms32.sum()), 1e-12))

    top2_idx = np.argsort(ms32)[-2:]
    keep = np.ones(e32.shape[1], dtype=bool)
    keep[top2_idx] = False
    l2_drop2 = np.sqrt(np.mean(e32[:, keep] ** 2, axis=1))

    p995_all = float(np.percentile(l2_all, 99.5))
    p995_drop2 = float(np.percentile(l2_drop2, 99.5))
    try:
        spot_all = float(thresholds(l2_all)[0]["SPOT"])
        spot_drop2 = float(thresholds(l2_drop2)[0]["SPOT"])
    except Exception:
        spot_all, spot_drop2 = p995_all, p995_drop2

    return {
        **meta, "repr": repr_name,
        "top2_var_share_32": top2_var_32, "top2_var_share_96": top2_var_96,
        "top2_tail_share_32": top2_tail_32, "max_to_med_std_32": max_med_std,
        "spot_all_32": spot_all, "spot_drop2_32": spot_drop2,
        "spot_inflation_ratio_32": float(spot_all / max(spot_drop2, 1e-12)),
        "p995_all_32": p995_all, "p995_drop2_32": p995_drop2,
        "p995_inflation_ratio_32": float(p995_all / max(p995_drop2, 1e-12)),
    }


def _run_stream_seed(
    ds: str, ch: str, seed: int, sp: dict[str, Any], y: np.ndarray, k_ch: int, t_nom: int,
    device: torch.device, rows: list[dict[str, Any]], hj_rows: list[dict[str, Any]],
) -> None:
    meta = {"dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": seed, "suite": "archive118_5block"}
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    # 1. Multi-Horizon 1D JEPA (Softmax+Bank AND Plain L2 on identical checkpoint/residuals)
    torch.manual_seed(seed); np.random.seed(seed)
    cfg_sp = CSMConfig(model_type="ts_jepa", context_size=C, suspect_size=S, latent_dim=32)
    m_sp = SpeculativeJEPAModel(
        context_encoder=build_encoder(cfg_sp, k_ch, device), latent_dim=32,
        predictor_hidden_dim=64, ema_decay=0.996, dropout=cfg_sp.dropout,
    ).to(device)
    _fast_val_checkpoint_train(m_sp, tr_w, val_mon_w, cfg_sp, device, epochs=12, patience=4)
    m_sp.fit_alien_bank(tr_w, context_len=C, batch_size=512)
    ws_1d_soft = (_score_1d_windows(m_sp, va_w, device, use_bank=True), _score_1d_windows(m_sp, te_w, device, use_bank=True))
    sp_va_raw = _extract_sp_raw_3h(m_sp, va_w, batch_size=1024)
    sp_te_raw = _extract_sp_raw_3h(m_sp, te_w, batch_size=1024)
    ws_1d_l2 = (
        np.sqrt(np.mean(sp_va_raw ** 2, axis=(1, 2))),
        np.sqrt(np.mean(sp_te_raw ** 2, axis=(1, 2))),
    )
    del m_sp

    # 2. Laminar-JEPA-Lite (exact trained backbone & stabilized ZCA-whitened residuals)
    torch.manual_seed(seed); np.random.seed(seed)
    cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
    m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
    assert isinstance(m_l, LaminarJEPALiteModel)
    _fast_val_checkpoint_train(m_l, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
    m_l.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
    post_raw, post_white = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=1024)
    te_raw, te_white = m_l.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=1024)
    del m_l

    q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
    va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)

    # Audit C: Hijacker concentration before vs. after ZCA whitening
    hj_rows.append(_compute_hijacker_diag(va_raw[:n_cal_w], meta, "Lite_Raw"))
    hj_rows.append(_compute_hijacker_diag(va_ew[:n_cal_w], meta, "Lite_White"))
    hj_rows.append(_compute_hijacker_diag(sp_va_raw[:n_cal_w], meta, "MH1D_Raw"))

    # Build trailing series for all 7 models on identical timeline y_tl and segs
    res_lite = _eval_dials(va_ew, te_ew, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
    y_tl = res_lite["y_tl"]
    segs = _fast_segs(y_tl)
    win_norm = np.sqrt(np.mean(va_ew ** 2, axis=(1, 2)))
    ks_norm = float(stats.ks_2samp(win_norm[:n_cal_w], win_norm[n_cal_w + S :]).statistic) if len(win_norm) > n_cal_w + S + 10 else float("nan")
    screen_meta = {
        **meta, "n_cal": float(n_cal_w), "ks_norm": ks_norm, "lite_hold_fpr": float(res_lite["hold_fpr"]),
    }

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "Lite": (res_lite["cal"], res_lite["hold"], res_lite["test"]),
    }
    scalar_pairs = [
        ("MH1D_Softmax", ws_1d_soft),
        ("MH1D_PlainL2", ws_1d_l2),
        ("Lite_Mahal_L2", (np.sqrt(np.mean(va_ew ** 2, axis=(1, 2))), np.sqrt(np.mean(te_ew ** 2, axis=(1, 2))))),
        ("Lite_Raw_L2", (np.sqrt(np.mean(va_raw ** 2, axis=(1, 2))), np.sqrt(np.mean(te_raw ** 2, axis=(1, 2))))),
    ]
    for mname, ws_pair in scalar_pairs:
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        series[mname] = (v_s[:h_s], v_s[h_s + S :], t_s)
    for bname, b_va, b_te in lite_bank_scores(va_ew, te_ew):
        if bname in ("MaxZ", "Fisher"):
            vb, tb, _ = _series((b_va, b_te), len_va, len_test, "trailing")
            hb = len(vb) // 2
            series[f"Lite_{bname}"] = (vb[:hb], vb[hb + S :], tb)

    # Evaluate deployed, matched cal0.005 / cal0.010, and post-hoc 1% / 5% budgets
    has_both = bool(np.any(y_tl == 0) and np.any(y_tl == 1))
    for mname, (c_, h_, t_) in series.items():
        if mname == "Lite":
            rows.append({**screen_meta, "model": mname, "rule": "deployed",
                         **_eval_rule_with_chance(c_, h_, t_, y_tl, float(res_lite["th"]), segs, True, seed)})
        elif mname in ("MH1D_Softmax", "MH1D_PlainL2", "Lite_Mahal_L2", "Lite_Raw_L2"):
            th_spot = float(thresholds(c_)[0]["SPOT"])
            rows.append({**screen_meta, "model": mname, "rule": "deployed",
                         **_eval_rule_with_chance(c_, h_, t_, y_tl, th_spot, segs, True, seed)})

        rows.append({**screen_meta, "model": mname, "rule": "cal0.005",
                     **_eval_rule_with_chance(c_, h_, t_, y_tl, _rate_threshold(c_, 0.005), segs, False, seed)})

        if mname in ("Lite", "Lite_Mahal_L2", "Lite_Raw_L2", "MH1D_Softmax", "MH1D_PlainL2"):
            rows.append({**screen_meta, "model": mname, "rule": "cal0.010",
                         **_eval_rule_with_chance(c_, h_, t_, y_tl, _rate_threshold(c_, 0.010), segs, False, seed)})
            if has_both:
                nom = t_[y_tl == 0]
                for f in (0.01, 0.05):
                    rows.append({**screen_meta, "model": mname, "rule": f"posthoc_f{int(f * 100):02d}",
                                 **_eval_rule_with_chance(c_, h_, t_, y_tl, float(np.quantile(nom, 1.0 - f, method="higher")), segs, False, seed)})


def _exact_signflip_p(diffs: np.ndarray) -> float:
    """Exact two-sided paired permutation sign-flip p-value across clusters."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n), dtype=np.float64).reshape(n, -1)
    null_means = np.abs(d @ signs) / n
    return float(np.mean(null_means >= obs - 1e-12))


def _paired_summary(sa: pd.DataFrame, sb: pd.DataFrame, metrics: tuple[str, ...]) -> dict[str, Any]:
    """Stream-unit paired Wilcoxon, 95% stream/cluster CIs, and dataset sign-flip test."""
    ia = sa.set_index(["dataset", "channel"])
    ib = sb.set_index(["dataset", "channel"]).loc[ia.index]
    ds_arr = ia.index.get_level_values(0).to_numpy()
    out: dict[str, Any] = {}
    for col in metrics:
        diff = (ia[col] - ib[col]).to_numpy(dtype=np.float64)
        mask = np.isfinite(diff)
        if not np.any(mask):
            continue
        df_ds = pd.DataFrame({"ds": ds_arr[mask], "diff": diff[mask]}).groupby("ds")["diff"].mean()
        out[col] = {
            "n_streams": int(mask.sum()),
            "diff": float(np.mean(diff[mask])),
            "stream_ci": _boot_ci(diff[mask]),
            "cluster_ci": _boot_ci(diff[mask], ds_arr[mask]),
            "p_wilcoxon": _wilcoxon_p(diff[mask]),
            "p_signflip": _exact_signflip_p(df_ds.to_numpy()),
            "pos_datasets": int((df_ds > 0).sum()),
            "n_datasets": int(len(df_ds)),
        }
    return out


def _summarize(df_m: pd.DataFrame, df_h: pd.DataFrame) -> dict[str, Any]:
    cols = ["cal_rate", "hold_fpr", "test_fpr", "f1", "precision", "recall", "pr_auc",
            "event_recall", "er_perm", "er_excess_perm", "er_rand_iid", "er_rand_ep",
            "mean_delay", "delay_perm", "delay_gain_perm", "fa_ep_1k_test"]
    sm = lambda mod, rule: df_m[(df_m["model"] == mod) & (df_m["rule"] == rule)].groupby(["dataset", "channel"], as_index=False).mean(numeric_only=True)

    lite_dep = sm("Lite", "deployed")
    screen_keys = lite_dep[(lite_dep["n_cal"] >= 500) & (lite_dep["lite_hold_fpr"] <= 0.05) & (lite_dep["ks_norm"] <= 0.50)][["dataset", "channel"]]

    a1: dict[str, Any] = {"all118": {}, "screened": {}}
    models_all = ("Lite", "Lite_Mahal_L2", "Lite_Raw_L2", "Lite_MaxZ", "Lite_Fisher", "MH1D_Softmax", "MH1D_PlainL2")
    for rule in ("deployed", "cal0.005", "cal0.010", "posthoc_f01", "posthoc_f05"):
        a1["all118"][rule] = {}
        a1["screened"][rule] = {}
        for mod in models_all:
            sub = sm(mod, rule)
            if not len(sub):
                continue
            for tag, frame in [("all118", sub), ("screened", sub.merge(screen_keys, on=["dataset", "channel"]))]:
                a1[tag][rule][mod] = {
                    **{c: float(frame[c].mean()) for c in cols if c in frame.columns},
                    "n_streams": int(len(frame)),
                    "hold_fpr_med": float(frame["hold_fpr"].median()),
                    "test_fpr_med": float(frame["test_fpr"].median()),
                    "fa_ep_1k_test_med": float(frame["fa_ep_1k_test"].median()),
                }

    # Hybrids across 118 streams switching fallback arm
    hybrids: dict[str, Any] = {}
    is_acc = lite_dep.set_index(["dataset", "channel"]).index.isin(set(map(tuple, screen_keys.to_numpy())))
    for fb_name, fb_mod, fb_rule in [
        ("hybrid_fb_MH1D_SPOT", "MH1D_Softmax", "deployed"),
        ("hybrid_fb_MH1D_p995", "MH1D_Softmax", "cal0.005"),
        ("hybrid_fb_LiteMahal_p995", "Lite_Mahal_L2", "cal0.005"),
        ("hybrid_fb_MH1DPlain_p995", "MH1D_PlainL2", "cal0.005"),
    ]:
        fb = sm(fb_mod, fb_rule).set_index(["dataset", "channel"]).loc[lite_dep.set_index(["dataset", "channel"]).index].reset_index()
        hybrids[fb_name] = {
            c: float(np.nanmean(np.where(is_acc, lite_dep[c], fb[c])))
            for c in ("event_recall", "er_perm", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "fa_ep_1k_test")
        }

    # Paired contrasts
    pairs: dict[str, Any] = {}
    p_metrics = ("event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "mean_delay", "delay_gain_perm")
    for label, mod_a, rule_a, mod_b, rule_b, sub_only in [
        ("all118_Lite_dep_vs_MH1D_SPOT", "Lite", "deployed", "MH1D_Softmax", "deployed", False),
        ("all118_Lite_dep_vs_MH1D_p995", "Lite", "deployed", "MH1D_Softmax", "cal0.005", False),
        ("all118_Lite_p995_vs_MH1D_p995", "Lite", "cal0.005", "MH1D_Softmax", "cal0.005", False),
        ("all118_Lite_p995_vs_LiteMahal_p995", "Lite", "cal0.005", "Lite_Mahal_L2", "cal0.005", False),
        ("all118_Lite_p995_vs_LiteRaw_p995", "Lite", "cal0.005", "Lite_Raw_L2", "cal0.005", False),
        ("all118_MH1DPlain_SPOT_vs_MH1DSoftmax_SPOT", "MH1D_PlainL2", "deployed", "MH1D_Softmax", "deployed", False),
        ("all118_MH1DPlain_p995_vs_MH1DSoftmax_p995", "MH1D_PlainL2", "cal0.005", "MH1D_Softmax", "cal0.005", False),
        ("screened_Lite_p995_vs_MH1D_p995", "Lite", "cal0.005", "MH1D_Softmax", "cal0.005", True),
        ("screened_Lite_p995_vs_LiteMahal_p995", "Lite", "cal0.005", "Lite_Mahal_L2", "cal0.005", True),
        ("screened_Lite_dep_vs_LiteMahal_p995", "Lite", "deployed", "Lite_Mahal_L2", "cal0.005", True),
        ("screened_Lite_dep_vs_MH1D_p995", "Lite", "deployed", "MH1D_Softmax", "cal0.005", True),
    ]:
        sa, sb = sm(mod_a, rule_a), sm(mod_b, rule_b)
        if sub_only:
            sa = sa.merge(screen_keys, on=["dataset", "channel"])
            sb = sb.merge(screen_keys, on=["dataset", "channel"])
        pairs[label] = _paired_summary(sa, sb, p_metrics)

    # Audit B: Per-dataset ER, ER_perm, excess ER, and chance-corrected delay
    per_ds: dict[str, Any] = {}
    for tag, mod, rule in [
        ("Lite_deployed", "Lite", "deployed"),
        ("Lite_cal0.005", "Lite", "cal0.005"),
        ("MH1D_SPOT", "MH1D_Softmax", "deployed"),
        ("MH1D_cal0.005", "MH1D_Softmax", "cal0.005"),
        ("LiteMahal_cal0.005", "Lite_Mahal_L2", "cal0.005"),
    ]:
        sub = sm(mod, rule)
        per_ds[tag] = sub.groupby("dataset")[
            ["event_recall", "er_perm", "er_excess_perm", "er_rand_iid", "er_rand_ep", "test_fpr", "mean_delay", "delay_perm", "delay_gain_perm", "fa_ep_1k_test"]
        ].mean().round(4).to_dict(orient="index")

    # Audit C: Hijacker threshold & variance concentration summary
    sh = df_h.groupby(["repr", "dataset", "channel"], as_index=False).mean(numeric_only=True)
    hj_summary: dict[str, Any] = {}
    for rep_name, g in sh.groupby("repr"):
        hj_summary[str(rep_name)] = {
            c: {"mean": float(g[c].mean()), "median": float(g[c].median()), "p90": float(g[c].quantile(0.90))}
            for c in ("top2_var_share_32", "top2_var_share_96", "top2_tail_share_32", "max_to_med_std_32", "spot_inflation_ratio_32", "p995_inflation_ratio_32")
        }

    return {"audit_a_tables": a1, "audit_a_hybrids": hybrids, "paired_contrasts": pairs, "audit_b_per_dataset": per_ds, "audit_c_hijacker": hj_summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-streams", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke-check", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.smoke_check:
        _verify_circular_shift_exactness()

    rep = ROOT / "reports"
    sum_json = rep / "r5_confound_chance_hijacker_summary.json"
    if args.num_shards > 1:
        main_csv = rep / f"r5_audit_118_shard{args.shard_id}.csv"
        hj_csv = rep / f"r5_hijacker_118_shard{args.shard_id}.csv"
    else:
        main_csv = rep / "r5_audit_118_smoke.csv"
        hj_csv = rep / "r5_hijacker_118_smoke.csv"

    if args.analyze_only:
        m_shards = sorted(rep.glob("r5_audit_118_shard*.csv"))
        h_shards = sorted(rep.glob("r5_hijacker_118_shard*.csv"))
        df_m = pd.concat([pd.read_csv(p) for p in m_shards], ignore_index=True)
        df_h = pd.concat([pd.read_csv(p) for p in h_shards], ignore_index=True)
        df_m = df_m.drop_duplicates(subset=["dataset", "channel", "seed", "model", "rule"], keep="last")
        df_h = df_h.drop_duplicates(subset=["dataset", "channel", "seed", "repr"], keep="last")
        n_streams = df_m[["dataset", "channel"]].drop_duplicates().shape[0]
        n_ds = df_m["dataset"].nunique()
        summary = _summarize(df_m, df_h)
        summary["meta"] = {"n_streams": int(n_streams), "n_datasets": int(n_ds), "main_rows": int(len(df_m)), "hj_rows": int(len(df_h))}
        atomic_write_json(summary, sum_json)
        print(f"Saved R5 summary -> {sum_json} (streams={n_streams}, datasets={n_ds}, main_rows={len(df_m)}, hj_rows={len(df_h)})")
        return

    rows: list[dict[str, Any]] = pd.read_csv(main_csv).to_dict("records") if main_csv.exists() else []
    hj_rows: list[dict[str, Any]] = pd.read_csv(hj_csv).to_dict("records") if hj_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"])) for r in rows if r["model"] == "Lite" and r["rule"] == "deployed"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sched = [it for it in _build_schedule("tier2_141_5block") if (it[0].lower(), str(it[1])) not in DEVELOPMENT_STREAMS]
    if args.max_streams > 0:
        sched = sched[: args.max_streams]
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    t0 = time.perf_counter()
    for idx, (ds, ch, _) in enumerate(sched, start=1):
        need = [sd for sd in SEEDS_3 if (ds, str(ch), sd) not in done]
        if not need:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        for sd in need:
            _run_stream_seed(ds, str(ch), sd, sp, y, int(train.shape[1]), int(len(train)), device, rows, hj_rows)
            done.add((ds, str(ch), sd))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        atomic_write_csv(pd.DataFrame(rows), main_csv)
        atomic_write_csv(pd.DataFrame(hj_rows), hj_csv)
        print(f"[S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
