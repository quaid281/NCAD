#!/usr/bin/env python3
"""Real-World Recurring Healthy Operating Regimes (A -> B -> A) Evaluation.

Closes IEEE TNNLS Reviewer 3.3 (High Severity): validates frozen-memory
predictor competition (`CA-NeuralBTSP` vs. the exact Figure 4 matched controls)
on 100% REAL-WORLD nominal telemetry across G = 5 independent physical domains
(zero synthetic signals, zero anomaly contamination, strictly causal fitting):

  - Track 1 (`native_continuous`, Priority 1): n = 12 independent real
    recordings across G = 5 datasets (HAI 22.04, SMD, Daphnet, OPPORTUNITY,
    GECCO) containing uninterrupted native continuous A -> B -> Return-to-A
    healthy operating cycles verified by a model-blind classical Frozen
    LOO-Ridge cross-sensor manifold criterion and raw-signal mean return.
  - Track 2 (`real_block_spliced`, Priority 2): n = 11 independent real
    recordings across G = 5 datasets (all 4 HAI 22.04 plant runs with
    hardware PLC Auto -> Manual turbine mode switches, plus 4 SMD servers,
    1 Daphnet subject, 1 OPPORTUNITY session, 1 GECCO recording) formed from
    strictly sample-disjoint real nominal blocks of the SAME recording with
    instantaneous B -> Return-to-A transitions (always reported separately).

Outputs:
  - `reports/tnnls_r10_real_recurring_regimes.csv`
  - `reports/tnnls_r10_real_recurring_regimes.json`
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import src.models BEFORE scripts.tnnls_revision.* to prevent circular imports.
import src.models  # noqa: F401
from src.models import (
    BoundedDeltaFWP,
    CellAutonomousNeuralBTSPModel,
    OnlineLOO_NLMS,
    TwoPopNeuralBTSPModel,
)
from src.models.btsp_audit_controls import (
    CASinglePopPlasticBTSP,
    _ca_single_pop_btsp_rollout_numba,
)
from src.models.neural_btsp import _build_whitener_from_residuals
from src.models.online_adaptive_baselines import _to_asinh

from scripts.run_btsp_r5_audit_fixes import _bounded_delta_comp_rollout_numba
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json

DATA_ROOT = ROOT / "mTSBench_data"
OUT_CSV = ROOT / "reports" / "tnnls_r10_real_recurring_regimes.csv"
OUT_JSON = ROOT / "reports" / "tnnls_r10_real_recurring_regimes.json"

SEEDS_DEFAULT: tuple[int, ...] = (42, 123, 456)
ISO_GAP = 64

META_COLS = {
    "timestamp", "time", "date", "datetime", "Unnamed: 0",
    "attack", "Attack", "label", "is_anomaly", "anomaly",
    "attack_P1", "attack_P2", "attack_P3",
}

MODEL_ORDER: tuple[str, ...] = (
    "CA_NeuralBTSP",
    "BoundedDeltaFWP_CompPerCh",
    "BoundedDeltaFWP_CompGlobal",
    "BoundedDeltaFWP",
    "CA_SinglePop",
    "OnlineLOO_NLMS",
    "Frozen_Ref_NoPlast",
)

DISPLAY_NAMES: dict[str, str] = {
    "CA_NeuralBTSP": "CA-NeuralBTSP",
    "BoundedDeltaFWP_CompPerCh": "B-Delta + Per-Sensor Comp.",
    "BoundedDeltaFWP_CompGlobal": "B-Delta + Shared Comp.",
    "BoundedDeltaFWP": "Bounded Delta-Rule",
    "CA_SinglePop": "CA Single-Pop.",
    "OnlineLOO_NLMS": "Online LOO NLMS",
    "Frozen_Ref_NoPlast": "Frozen Ref. (No Plast.)",
}


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable real-data episode specification (100% nominal, zero synthetic)."""

    track: str
    episode_id: str
    dataset: str
    rel_path: str
    regime_note: str
    a0: int
    b0: int
    r0: int
    r1: int
    b_blk0: int = -1
    b_blk1: int = -1
    ret_blk0: int = -1
    ret_blk1: int = -1


def build_episode_roster() -> list[EpisodeSpec]:
    """Return the pre-registered Track 1 (native) + Track 2 (real-block spliced) roster."""
    nat_rows = [
        ("HAI_nat_train1", "HAI_22_04", "HAI_22_04/hai-22.04/train1.csv", "Native continuous plant excursion & return (train1)", 48000, 50800, 53000, 54000),
        ("HAI_nat_train2", "HAI_22_04", "HAI_22_04/hai-22.04/train2.csv", "Native continuous plant setpoint shift & return (train2)", 166730, 169330, 170206, 171206),
        ("HAI_nat_train3", "HAI_22_04", "HAI_22_04/hai-22.04/train3.csv", "Native continuous boiler/turbine excursion & return (train3)", 28800, 32000, 32511, 33511),
        ("HAI_nat_train5", "HAI_22_04", "HAI_22_04/hai-22.04/train5.csv", "Native continuous plant operating shift & return (train5)", 106800, 109500, 109980, 110980),
        ("SMD_nat_m1_8", "SMD", "SMD/SMD_machine-1-8_train.csv", "Native server workload surge & baseline return (m1-8)", 500, 2800, 3166, 4166),
        ("SMD_nat_m2_2", "SMD", "SMD/SMD_machine-2-2_train.csv", "Native server periodic workload cycle & return (m2-2)", 2000, 4000, 5137, 6137),
        ("SMD_nat_m2_4", "SMD", "SMD/SMD_machine-2-4_train.csv", "Native server workload regime & return (m2-4)", 16500, 18650, 18988, 19988),
        ("SMD_nat_m2_5", "SMD", "SMD/SMD_machine-2-5_train.csv", "Native server batch load excursion & return (m2-5)", 500, 2800, 3104, 4104),
        ("SMD_nat_m3_10", "SMD", "SMD/SMD_machine-3-10_train.csv", "Native high-intensity server shift & return (m3-10)", 16000, 18000, 18978, 19978),
        ("Daph_nat_S05R02E0", "Daphnet", "Daphnet/Daphnet_S05R02E0_test.csv", "Native gait/posture excursion & return in y==0 span", 22632, 24632, 24884, 25884),
        ("OPP_nat_S1_ADL2", "OPPORTUNITY", "OPPORTUNITY/OPPORTUNITY_S1-ADL2_test.csv", "Native ADL activity transition & return in y==0 span", 13000, 15000, 15607, 16607),
        ("GECCO_nat_train", "GECCO", "GECCO/GECCO_water_quality_train.csv", "Native water-quality operating shift & return (train)", 19000, 21050, 21405, 22405),
    ]
    spl_rows = [
        ("HAI_spl_train2_AM", "HAI_22_04", "HAI_22_04/hai-22.04/train2.csv", "Spliced real blocks (same file): Auto -> PLC Manual -> unused Auto", 20000, 26001, 27065, 28265, 26065, 27065),
        ("HAI_spl_train3_AM", "HAI_22_04", "HAI_22_04/hai-22.04/train3.csv", "Spliced real blocks (same file): Auto -> PLC Manual -> unused Auto", 56000, 61976, 63040, 64240, 62040, 63040),
        ("HAI_spl_train4_AM", "HAI_22_04", "HAI_22_04/hai-22.04/train4.csv", "Spliced real blocks (same file): Auto -> PLC Manual -> unused Auto", 0, 4721, 5785, 6985, 4785, 5785),
        ("HAI_spl_train6_AM", "HAI_22_04", "HAI_22_04/hai-22.04/train6.csv", "Spliced real blocks (same file): Auto -> PLC Manual -> unused Auto", 16000, 22369, 23433, 24633, 22433, 23433),
        ("SMD_spl_m1_8", "SMD", "SMD/SMD_machine-1-8_train.csv", "Spliced real blocks (same server): A -> B -> clean post-B A", 500, 2800, 2800, 3166, 3316, 4166),
        ("SMD_spl_m2_4", "SMD", "SMD/SMD_machine-2-4_train.csv", "Spliced real blocks (same server): A -> B -> clean post-B A", 16500, 18650, 18650, 18988, 19138, 19988),
        ("SMD_spl_m2_5", "SMD", "SMD/SMD_machine-2-5_train.csv", "Spliced real blocks (same server): A -> B -> clean post-B A", 500, 2800, 2800, 3104, 3254, 4104),
        ("SMD_spl_m3_10", "SMD", "SMD/SMD_machine-3-10_train.csv", "Spliced real blocks (same server): A -> B -> clean post-B A", 16000, 18000, 18000, 18978, 19128, 19978),
        ("Daph_spl_S05R02E0", "Daphnet", "Daphnet/Daphnet_S05R02E0_test.csv", "Spliced real blocks (same y==0 span): A -> B -> clean post-B A", 22632, 24632, 24632, 24884, 25034, 25884),
        ("OPP_spl_S1_ADL2", "OPPORTUNITY", "OPPORTUNITY/OPPORTUNITY_S1-ADL2_test.csv", "Spliced real blocks (same y==0 span): A -> B -> clean post-B A", 13000, 15000, 15000, 15607, 15757, 16607),
        ("GECCO_spl_train", "GECCO", "GECCO/GECCO_water_quality_train.csv", "Spliced real blocks (same train): A -> B -> clean post-B A", 19000, 21050, 21050, 21405, 21555, 22405),
    ]
    native = [EpisodeSpec("native_continuous", *r) for r in nat_rows]
    spliced = [
        EpisodeSpec("real_block_spliced", eid, ds, rp, note, a0, b0, 0, 0, bs, be, rs, re)
        for eid, ds, rp, note, a0, b0, bs, be, rs, re in spl_rows
    ]
    return native + spliced


def load_real_csv(rel_path: str) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """Load a real mTSBench CSV strictly dropping timestamps/metadata and separating labels."""
    df = pd.read_csv(DATA_ROOT / rel_path)
    y: np.ndarray | None = None
    for lc in ("is_anomaly", "Attack", "attack", "label", "anomaly"):
        if lc in df.columns:
            y = (df[lc].to_numpy(dtype=np.float64, copy=True) > 0).astype(np.int8)
            break
    feat_cols = [c for c in df.columns if c not in META_COLS]
    num_df = df[feat_cols].select_dtypes(include=[np.number])
    kept = list(num_df.columns)
    x = np.nan_to_num(num_df.to_numpy(dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    del df, num_df
    return x, y, kept


def _verify_zero_anomalies(y: np.ndarray | None, spans: list[tuple[int, int]], ep_id: str) -> None:
    if y is None:
        return
    for s, e in spans:
        n_pos = int(np.sum(y[s:e] > 0))
        if n_pos > 0:
            raise ValueError(f"Episode {ep_id} span [{s}:{e}] contains {n_pos} anomaly labels.")


def _verify_disjoint(spans: list[tuple[int, int]], ep_id: str) -> None:
    ordered = sorted(spans, key=lambda pair: pair[0])
    for (s0, e0), (s1, e1) in zip(ordered[:-1], ordered[1:]):
        if s0 >= e0 or s1 >= e1 or e0 > s1:
            raise ValueError(f"Episode {ep_id} invalid/overlapping spans: [{s0}:{e0}] vs [{s1}:{e1}].")


def _loo_ridge_diagnostics(
    x_tr: np.ndarray, x_cal: np.ndarray, x_b: np.ndarray, x_ret: np.ndarray, alpha: float = 1e-2
) -> dict[str, float]:
    """Model-blind classical LOO-Ridge cross-sensor manifold check (fit on x_tr, tau on x_cal)."""
    tr64 = x_tr.astype(np.float64)
    mu, sd = tr64.mean(axis=0), np.maximum(tr64.std(axis=0), 1e-4)
    y_tr = np.arcsinh((tr64 - mu) / sd)
    n_tr, k_ch = y_tr.shape
    z_tr = np.concatenate([y_tr, np.ones((n_tr, 1), dtype=np.float64)], axis=1)
    pinv = np.linalg.inv((z_tr.T @ z_tr) / float(max(n_tr, 1)) + np.diag(np.r_[np.full(k_ch, alpha), 1e-4]))
    diag_p = np.maximum(np.diag(pinv)[:k_ch], 1e-12)

    def _score(arr: np.ndarray, mu_r: np.ndarray | None = None, w_r: np.ndarray | None = None):
        y_a = np.arcsinh((arr.astype(np.float64) - mu) / sd)
        res = (np.concatenate([y_a, np.ones((len(y_a), 1), dtype=np.float64)], axis=1) @ pinv[:, :k_ch]) / diag_p[None, :]
        if mu_r is None or w_r is None:
            v_r = np.var(res, axis=0)
            med_v = float(np.median(v_r[v_r > 1e-8])) if np.any(v_r > 1e-8) else 1.0
            w_r = np.sqrt(v_r) / (v_r + max(0.02, 0.05 * med_v))
            mu_r = res.mean(axis=0)
        return np.linalg.norm((res - mu_r[None, :]) * w_r[None, :], axis=1), mu_r, w_r

    _, mu_r, w_r = _score(tr64)
    sc_cal, _, _ = _score(x_cal, mu_r, w_r)
    sc_b, _, _ = _score(x_b, mu_r, w_r)
    sc_ret, _, _ = _score(x_ret, mu_r, w_r)
    tau = float(_rate_threshold(sc_cal, 0.005))
    return {
        "ridge_fpr_b": float(np.mean(sc_b > tau)),
        "ridge_fpr_ret100": float(np.mean(sc_ret[:100] > tau)),
        "ridge_fpr_ret_full": float(np.mean(sc_ret > tau)),
    }


def build_episode_blocks(
    spec: EpisodeSpec, x_full: np.ndarray, y_full: np.ndarray | None
) -> dict[str, Any]:
    """Slice one real episode strictly causally with 64-step isolation gaps and zero leakage."""
    gap = ISO_GAP
    xa = x_full[spec.a0 : spec.b0]
    l_avail = len(xa) - 4 * gap
    if l_avail < 1200:
        raise ValueError(f"{spec.episode_id}: Regime A prefix too short ({len(xa)}).")
    n_a0 = min(320, max(200, int(0.12 * l_avail)))
    l_fit = l_avail - n_a0
    n_sel = min(280, max(200, int(0.15 * l_fit)))
    n_q = min(280, max(200, int(0.15 * l_fit)))
    rem = l_fit - n_sel - n_q

    if spec.track == "native_continuous":
        _verify_zero_anomalies(y_full, [(spec.a0, spec.r1)], spec.episode_id)
        n_tr = int(0.68 * rem)
        n_cal = rem - n_tr
        c0 = spec.a0
        s_tr = (c0, c0 + n_tr); c0 += n_tr + gap
        s_sel = (c0, c0 + n_sel); c0 += n_sel + gap
        s_q = (c0, c0 + n_q); c0 += n_q + gap
        s_cal = (c0, c0 + n_cal); c0 += n_cal + gap
        ev_start = c0
        _verify_disjoint([s_tr, s_sel, s_q, s_cal, (ev_start, spec.r1)], spec.episode_id)
        x_ev = x_full[ev_start : spec.r1]
        b_off, r_off = spec.b0 - ev_start, spec.r0 - ev_start
        assert b_off == n_a0 and r_off > b_off and (len(x_ev) - r_off) >= 300
        x_b, x_ret = x_ev[b_off:r_off], x_ev[r_off:]
    elif spec.track == "real_block_spliced":
        spans_raw = [(spec.a0, spec.b0), (spec.b_blk0, spec.b_blk1), (spec.ret_blk0, spec.ret_blk1)]
        _verify_zero_anomalies(y_full, spans_raw, spec.episode_id)
        _verify_disjoint(spans_raw, spec.episode_id)
        n_tr = min(1800, int(0.68 * rem))
        n_cal = min(850, rem - n_tr)
        used = n_tr + n_sel + n_q + n_cal + n_a0 + 4 * gap
        c0 = spec.b0 - used
        s_tr = (c0, c0 + n_tr); c0 += n_tr + gap
        s_sel = (c0, c0 + n_sel); c0 += n_sel + gap
        s_q = (c0, c0 + n_q); c0 += n_q + gap
        s_cal = (c0, c0 + n_cal); c0 += n_cal + gap
        s_a0 = (c0, c0 + n_a0)
        _verify_disjoint(
            [s_tr, s_sel, s_q, s_cal, s_a0, (spec.b_blk0, spec.b_blk1), (spec.ret_blk0, spec.ret_blk1)],
            spec.episode_id,
        )
        x_a0 = x_full[s_a0[0] : s_a0[1]]
        x_b = x_full[spec.b_blk0 : spec.b_blk1]
        x_ret = x_full[spec.ret_blk0 : spec.ret_blk1]
        x_ev = np.concatenate([x_a0, x_b, x_ret], axis=0)
        b_off, r_off = len(x_a0), len(x_a0) + len(x_b)
    else:
        raise ValueError(f"Unknown track: {spec.track}")

    x_tr, x_sel, x_q, x_cal = (
        x_full[s_tr[0] : s_tr[1]], x_full[s_sel[0] : s_sel[1]],
        x_full[s_q[0] : s_q[1]], x_full[s_cal[0] : s_cal[1]],
    )
    tr64, b64, r64, r100_64 = (
        x_tr.astype(np.float64), x_b.astype(np.float64),
        x_ret.astype(np.float64), x_ret[:100].astype(np.float64),
    )
    mu_tr, sd_raw = tr64.mean(axis=0), tr64.std(axis=0)
    sd_tr, act = np.maximum(sd_raw, 1e-4), sd_raw > 1e-3
    zb = np.arcsinh((b64.mean(axis=0) - mu_tr) / sd_tr)
    zr = np.arcsinh((r64.mean(axis=0) - mu_tr) / sd_tr)
    zr100 = np.arcsinh((r100_64.mean(axis=0) - mu_tr) / sd_tr)
    raw_b = float(np.sqrt(np.mean(((b64.mean(axis=0)[act] - mu_tr[act]) / sd_tr[act]) ** 2))) if act.any() else 0.0
    raw_r = float(np.sqrt(np.mean(((r64.mean(axis=0)[act] - mu_tr[act]) / sd_tr[act]) ** 2))) if act.any() else 0.0
    raw_r100 = float(np.sqrt(np.mean(((r100_64.mean(axis=0)[act] - mu_tr[act]) / sd_tr[act]) ** 2))) if act.any() else 0.0

    meta = {
        "track": spec.track, "episode_id": spec.episode_id, "dataset": spec.dataset,
        "source_file": spec.rel_path, "regime_note": spec.regime_note,
        "k_channels": int(x_tr.shape[1]), "k_active_tr": int(np.sum(act)),
        "len_tr": int(len(x_tr)), "len_sel": int(len(x_sel)), "len_q": int(len(x_q)),
        "len_cal": int(len(x_cal)), "len_a0": int(b_off), "len_b": int(r_off - b_off),
        "len_ret": int(len(x_ev) - r_off),
        "shift_raw_b": raw_b, "shift_raw_ret100": raw_r100, "shift_raw_ret": raw_r,
        "shift_asinh_b": float(np.sqrt(np.mean(zb ** 2))),
        "shift_asinh_ret100": float(np.sqrt(np.mean(zr100 ** 2))),
        "shift_asinh_ret": float(np.sqrt(np.mean(zr ** 2))),
        "n_shifted_ch_gt1": int(np.sum(np.abs(zb) > 1.0)),
        **_loo_ridge_diagnostics(x_tr, x_cal, x_b, x_ret),
    }
    return {
        "tr": np.ascontiguousarray(x_tr[:, None, :], dtype=np.float32),
        "sel": np.ascontiguousarray(x_sel[:, None, :], dtype=np.float32),
        "q": np.ascontiguousarray(x_q[:, None, :], dtype=np.float32),
        "cal": np.ascontiguousarray(x_cal[:, None, :], dtype=np.float32),
        "ev": np.ascontiguousarray(x_ev[:, None, :], dtype=np.float32),
        "b_off": int(b_off), "r_off": int(r_off), "meta": meta,
    }


def _whiten_scores(d_eff: np.ndarray, wh: dict[str, np.ndarray]) -> np.ndarray:
    return np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)


def _score_and_residuals_all_models(
    tr: np.ndarray, sel: np.ndarray, q: np.ndarray, cal: np.ndarray, ev: np.ndarray,
    seed: int, device: torch.device, verify_stock_parity: bool = False,
    ev_shock: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit all 6 exact Figure 4 controls + Frozen Ref on one episode/seed and score causally."""
    k_ch = int(tr.shape[2])
    p1_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_sel, x_q = sel[:, -1, :].astype(np.float32, copy=False), q[:, -1, :].astype(np.float32, copy=False)
    x_cal, x_ev = cal[:, -1, :].astype(np.float32, copy=False), ev[:, -1, :].astype(np.float32, copy=False)
    x_sh = ev_shock[:, -1, :].astype(np.float32, copy=False) if ev_shock is not None else None

    torch.manual_seed(seed); np.random.seed(seed)
    m_v1 = TwoPopNeuralBTSPModel(input_dim=k_ch).to(p1_dev)
    m_v1.fit_two_phase(tr, sel, q, p1_dev, p1_epochs=30, p2_epochs=1, seed=seed)

    torch.manual_seed(seed); np.random.seed(seed)
    m_v2 = CellAutonomousNeuralBTSPModel(input_dim=k_ch).to(device)
    tel_ca = m_v2.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=seed, phase1_source=m_v1)
    enc_cal = m_v2.backbone._encode_ca3_batched(x_cal)
    enc_ev = m_v2.backbone._encode_ca3_batched(x_ev)
    enc_sh = m_v2.backbone._encode_ca3_batched(x_sh) if x_sh is not None else None
    d_ca_cal = m_v2._rollout_np(*enc_cal, enable_plasticity=True)[0]
    d_ca_ev, _, _, mw_ca, mg_ca = m_v2._rollout_np(*enc_ev, enable_plasticity=True)
    assert m_v2._whiten_pl is not None and m_v2._whiten_nopl is not None
    sc_ca_cal, sc_ca_ev = _whiten_scores(d_ca_cal, m_v2._whiten_pl), _whiten_scores(d_ca_ev, m_v2._whiten_pl)
    sc_ca_sh = _whiten_scores(m_v2._rollout_np(*enc_sh, enable_plasticity=True)[0], m_v2._whiten_pl) if enc_sh is not None else None

    d_np_cal = m_v2._rollout_np(*enc_cal, enable_plasticity=False)[0]
    d_np_ev = m_v2._rollout_np(*enc_ev, enable_plasticity=False)[0]
    sc_np_cal, sc_np_ev = _whiten_scores(d_np_cal, m_v2._whiten_nopl), _whiten_scores(d_np_ev, m_v2._whiten_nopl)
    sc_np_sh = _whiten_scores(m_v2._rollout_np(*enc_sh, enable_plasticity=False)[0], m_v2._whiten_nopl) if enc_sh is not None else None

    torch.manual_seed(seed); np.random.seed(seed)
    m_sp = CASinglePopPlasticBTSP(input_dim=k_ch).to(device)
    tel_sp = m_sp.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=seed, phase1_source=m_v1)
    lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, wi_sp, bi_sp = m_sp._params_np()
    d_sp_cal = _ca_single_pop_btsp_rollout_numba(
        np.ascontiguousarray(enc_cal[0], np.float64), np.ascontiguousarray(enc_cal[2], np.float64),
        wi_sp, bi_sp, lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, m_sp.w_bound_, True,
    )[0]
    d_sp_ev, _, mw_sp, mg_sp, _ = _ca_single_pop_btsp_rollout_numba(
        np.ascontiguousarray(enc_ev[0], np.float64), np.ascontiguousarray(enc_ev[2], np.float64),
        wi_sp, bi_sp, lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, m_sp.w_bound_, True,
    )
    assert m_sp._whiten is not None
    sc_sp_cal, sc_sp_ev = _whiten_scores(d_sp_cal, m_sp._whiten), _whiten_scores(d_sp_ev, m_sp._whiten)
    sc_sp_sh = None
    if enc_sh is not None:
        d_sp_sh = _ca_single_pop_btsp_rollout_numba(
            np.ascontiguousarray(enc_sh[0], np.float64), np.ascontiguousarray(enc_sh[2], np.float64),
            wi_sp, bi_sp, lam_d, lam_p, lam_e, eta_sp, th_sp, rho_sp, m_sp.w_bound_, True,
        )[0]
        sc_sp_sh = _whiten_scores(d_sp_sh, m_sp._whiten)

    torch.manual_seed(seed); np.random.seed(seed)
    m_bd = BoundedDeltaFWP(input_dim=k_ch).to(device)
    m_bd.fit_two_phase(tr, sel, q, device, p2_epochs=45, seed=seed, phase1_source=m_v1)
    eta_bd, rho_bd = m_bd._eta_rho_float()
    enc_sel, enc_q = m_bd.backbone._encode_ca3_batched(x_sel), m_bd.backbone._encode_ca3_batched(x_q)
    bd_out: dict[str, dict[str, Any]] = {}
    for arm_name, cmode in (("BoundedDeltaFWP", 0), ("BoundedDeltaFWP_CompGlobal", 1), ("BoundedDeltaFWP_CompPerCh", 2)):
        ds_m, _ = _bounded_delta_comp_rollout_numba(*enc_sel, eta_bd, rho_bd, m_bd.w_max, cmode)
        dq_m, _ = _bounded_delta_comp_rollout_numba(*enc_q, eta_bd, rho_bd, m_bd.w_max, cmode)
        wh_m = _build_whitener_from_residuals([ds_m, dq_m], gain_floor=0.0)
        d_c_m, _ = _bounded_delta_comp_rollout_numba(*enc_cal, eta_bd, rho_bd, m_bd.w_max, cmode)
        d_e_m, mw_m = _bounded_delta_comp_rollout_numba(*enc_ev, eta_bd, rho_bd, m_bd.w_max, cmode)
        sc_sh_m = _whiten_scores(_bounded_delta_comp_rollout_numba(*enc_sh, eta_bd, rho_bd, m_bd.w_max, cmode)[0], wh_m) if enc_sh is not None else None
        bd_out[arm_name] = {
            "cal_sc": _whiten_scores(d_c_m, wh_m), "ev_sc": _whiten_scores(d_e_m, wh_m), "shock_sc": sc_sh_m,
            "ev_res": d_e_m, "max_abs_w": float(mw_m), "learned_eta": float(eta_bd), "mean_plat_gate": float("nan"),
        }

    m_nl = OnlineLOO_NLMS(input_dim=k_ch)
    tel_nl = m_nl.fit(tr, sel, q)
    assert m_nl.x_mu_ is not None and m_nl.x_sd_ is not None and m_nl._whiten is not None
    d_nl_cal, _ = m_nl._run_residuals(_to_asinh(x_cal, m_nl.x_mu_, m_nl.x_sd_), m_nl.selected_hp_)
    d_nl_ev, mw_nl = m_nl._run_residuals(_to_asinh(x_ev, m_nl.x_mu_, m_nl.x_sd_), m_nl.selected_hp_)
    sc_nl_cal, sc_nl_ev = _whiten_scores(d_nl_cal, m_nl._whiten), _whiten_scores(d_nl_ev, m_nl._whiten)
    sc_nl_sh = _whiten_scores(m_nl._run_residuals(_to_asinh(x_sh, m_nl.x_mu_, m_nl.x_sd_), m_nl.selected_hp_)[0], m_nl._whiten) if x_sh is not None else None

    if verify_stock_parity:
        checks = {
            "CA_NeuralBTSP": float(np.max(np.abs(sc_ca_ev - m_v2.score_block(ev, True)[0]))),
            "Frozen_Ref_NoPlast": float(np.max(np.abs(sc_np_ev - m_v2.score_block(ev, False)[0]))),
            "CA_SinglePop": float(np.max(np.abs(sc_sp_ev - m_sp.score_block(ev, True)[0]))),
            "BoundedDeltaFWP": float(np.max(np.abs(bd_out["BoundedDeltaFWP"]["ev_sc"] - m_bd.score_block(ev)[0]))),
            "OnlineLOO_NLMS": float(np.max(np.abs(sc_nl_ev - m_nl.score_block(ev)[0]))),
        }
        if max(checks.values()) > 1e-6:
            raise AssertionError(f"Stock score_block parity mismatch: {checks}")

    results = {
        "CA_NeuralBTSP": {"cal_sc": sc_ca_cal, "ev_sc": sc_ca_ev, "shock_sc": sc_ca_sh, "ev_res": d_ca_ev, "max_abs_w": float(mw_ca), "learned_eta": float(tel_ca["learned_eta"]), "mean_plat_gate": float(mg_ca)},
        "Frozen_Ref_NoPlast": {"cal_sc": sc_np_cal, "ev_sc": sc_np_ev, "shock_sc": sc_np_sh, "ev_res": d_np_ev, "max_abs_w": 0.0, "learned_eta": 0.0, "mean_plat_gate": 0.0},
        "CA_SinglePop": {"cal_sc": sc_sp_cal, "ev_sc": sc_sp_ev, "shock_sc": sc_sp_sh, "ev_res": d_sp_ev, "max_abs_w": float(mw_sp), "learned_eta": float(tel_sp["learned_eta"]), "mean_plat_gate": float(mg_sp)},
        **bd_out,
        "OnlineLOO_NLMS": {"cal_sc": sc_nl_cal, "ev_sc": sc_nl_ev, "shock_sc": sc_nl_sh, "ev_res": d_nl_ev, "max_abs_w": float(mw_nl), "learned_eta": float(tel_nl["selected_mu"]), "mean_plat_gate": float("nan")},
    }
    del m_v1, m_v2, m_sp, m_bd, m_nl
    return results


def _settled20(al_seg: np.ndarray) -> float:
    ln = len(al_seg)
    if float(np.mean(al_seg[ln // 2 :])) >= 0.25 or ln < 20:
        return float(ln)
    for k in range(0, ln - 19):
        if not np.any(al_seg[k : k + 20]):
            return float(k)
    return float(ln)


def _eval_episode_arm(
    cal_sc: np.ndarray, ev_sc: np.ndarray, ev_res: np.ndarray, b_off: int, r_off: int, frozen_b_mse: float
) -> dict[str, float]:
    tau = float(_rate_threshold(cal_sc, 0.005))
    al = ev_sc > tau
    nsc = ev_sc.astype(np.float64) / max(tau, 1e-6)
    res2 = ev_res.astype(np.float64) ** 2
    b_mid = b_off + (r_off - b_off) // 2
    b_mse = float(np.mean(res2[b_off:r_off]))
    ret_al = al[r_off:]
    return {
        "tau_995": tau,
        "a0_fpr": float(np.mean(al[:b_off])),
        "regime_b_fpr": float(np.mean(al[b_off:r_off])),
        "regime_b_late_fpr": float(np.mean(al[b_mid:r_off])),
        "regime_b_res_mse": b_mse,
        "regime_b_late_res_mse": float(np.mean(res2[b_mid:r_off])),
        "regime_b_mse_ratio_vs_frozen": float(b_mse / max(frozen_b_mse, 1e-12)),
        "return_a_burst50_fpr": float(np.mean(ret_al[:50])),
        "return_a_burst100_fpr": float(np.mean(ret_al[:100])),
        "return_a_full_fpr": float(np.mean(ret_al)),
        "return_a_peak_norm100": float(np.max(nsc[r_off : r_off + 100])),
        "return_a_res_mse100": float(np.mean(res2[r_off : r_off + 100])),
        "return_a_res_mse_full": float(np.mean(res2[r_off:])),
        "return_a_adapt_settled20": _settled20(ret_al),
    }


def verify_strict_causality(device: torch.device) -> dict[str, Any]:
    """Verify exact 0.0 prefix invariance under a +25.0 future shock on fixed fitted models."""
    spec = next(s for s in build_episode_roster() if s.episode_id == "SMD_nat_m1_8")
    x, y, _ = load_real_csv(spec.rel_path)
    blk = build_episode_blocks(spec, x, y)
    t_cut = int(blk["r_off"] + 30)
    ev_shock = blk["ev"].copy()
    ev_shock[t_cut:, :, :] += 25.0
    res = _score_and_residuals_all_models(
        blk["tr"], blk["sel"], blk["q"], blk["cal"], blk["ev"], 42, device, True, ev_shock=ev_shock
    )
    per_model = {m: float(np.max(np.abs(res[m]["ev_sc"][:t_cut] - res[m]["shock_sc"][:t_cut]))) for m in MODEL_ORDER}
    if max(per_model.values()) != 0.0:
        raise AssertionError(f"Causality violation: {per_model}")
    return {
        "episode_id": spec.episode_id, "t_cut": t_cut, "shock_magnitude": 25.0,
        "stock_score_block_parity_verified": True,
        "max_prefix_diff_all_models": float(max(per_model.values())),
        "per_model_max_prefix_diff": per_model,
    }


def _paired_wilcoxon_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    diff = a - b
    n = int(len(diff))
    if n < 2:
        return {"n": n, "p_wilcoxon": float("nan")}
    pv = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    bd = diff[rng.integers(0, n, size=(n_boot, n))]
    lo, hi = np.percentile(np.mean(bd, axis=1), [2.5, 97.5])
    return {
        "n": n, "cand_mean": float(np.mean(a)), "base_mean": float(np.mean(b)),
        "cand_median": float(np.median(a)), "base_median": float(np.median(b)),
        "diff_mean": float(np.mean(diff)), "diff_mean_ci95": [float(lo), float(hi)],
        "lower_is_better_wins": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "lower_is_better_losses": int(np.sum(diff > 1e-12)),
        "p_wilcoxon": pv,
    }


def _summarize_track(df_track: pd.DataFrame) -> dict[str, Any]:
    ep_df = df_track.groupby(["track", "dataset", "episode_id", "model"], as_index=False).mean(numeric_only=True)
    metrics = (
        "a0_fpr", "regime_b_fpr", "regime_b_late_fpr", "regime_b_res_mse",
        "regime_b_late_res_mse", "regime_b_mse_ratio_vs_frozen",
        "return_a_burst50_fpr", "return_a_burst100_fpr", "return_a_full_fpr",
        "return_a_peak_norm100", "return_a_res_mse100", "return_a_adapt_settled20", "max_abs_w",
    )
    overall = [
        {
            "model": m, "display_name": DISPLAY_NAMES[m],
            "n_episodes": int(len(ep_df[ep_df["model"] == m])),
            "n_datasets": int(ep_df[ep_df["model"] == m]["dataset"].nunique()),
            **{f"{c}_mean": float(ep_df.loc[ep_df["model"] == m, c].mean()) for c in metrics},
            **{f"{c}_median": float(ep_df.loc[ep_df["model"] == m, c].median()) for c in metrics},
            **{f"{c}_std": float(ep_df.loc[ep_df["model"] == m, c].std(ddof=1)) if len(ep_df[ep_df["model"] == m]) > 1 else 0.0 for c in metrics},
        }
        for m in MODEL_ORDER if not ep_df[ep_df["model"] == m].empty
    ]
    per_dataset = {
        str(ds): [
            {
                "model": m, "n_episodes": int(len(g_ds[g_ds["model"] == m])),
                "a0_fpr": float(g_ds.loc[g_ds["model"] == m, "a0_fpr"].mean()),
                "regime_b_fpr": float(g_ds.loc[g_ds["model"] == m, "regime_b_fpr"].mean()),
                "regime_b_res_mse": float(g_ds.loc[g_ds["model"] == m, "regime_b_res_mse"].mean()),
                "return_a_burst100_fpr": float(g_ds.loc[g_ds["model"] == m, "return_a_burst100_fpr"].mean()),
                "return_a_full_fpr": float(g_ds.loc[g_ds["model"] == m, "return_a_full_fpr"].mean()),
                "return_a_peak_norm100": float(g_ds.loc[g_ds["model"] == m, "return_a_peak_norm100"].mean()),
            }
            for m in MODEL_ORDER if not g_ds[g_ds["model"] == m].empty
        ]
        for ds, g_ds in ep_df.groupby("dataset")
    }
    pairs = [
        ("CA_NeuralBTSP", "CA_SinglePop"), ("CA_NeuralBTSP", "BoundedDeltaFWP"),
        ("CA_NeuralBTSP", "BoundedDeltaFWP_CompGlobal"), ("CA_NeuralBTSP", "BoundedDeltaFWP_CompPerCh"),
        ("CA_NeuralBTSP", "OnlineLOO_NLMS"), ("CA_NeuralBTSP", "Frozen_Ref_NoPlast"),
        ("BoundedDeltaFWP_CompPerCh", "BoundedDeltaFWP"), ("BoundedDeltaFWP_CompGlobal", "BoundedDeltaFWP"),
        ("BoundedDeltaFWP_CompPerCh", "BoundedDeltaFWP_CompGlobal"),
    ]
    contrasts = []
    for cand, base in pairs:
        gc_df = ep_df[ep_df["model"] == cand].set_index("episode_id").sort_index()
        gb_df = ep_df[ep_df["model"] == base].set_index("episode_id").sort_index()
        common = gc_df.index.intersection(gb_df.index)
        for col in ("return_a_burst100_fpr", "return_a_full_fpr", "return_a_peak_norm100", "regime_b_fpr", "regime_b_res_mse"):
            contrasts.append({
                "cand": cand, "base": base, "comparison": f"{cand} vs {base}", "metric": col,
                **_paired_wilcoxon_ci(gc_df.loc[common, col].to_numpy(float), gb_df.loc[common, col].to_numpy(float)),
            })
    piv = ep_df.pivot(index="episode_id", columns="model", values="return_a_burst100_fpr")
    ep_table = [
        {
            "episode_id": str(eid),
            "dataset": str(ep_df.loc[ep_df["episode_id"] == eid, "dataset"].iloc[0]),
            **{m: float(piv.loc[eid, m]) for m in MODEL_ORDER if m in piv.columns},
        }
        for eid in sorted(piv.index)
    ]
    return {
        "n_episodes": int(ep_df["episode_id"].nunique()),
        "n_datasets": int(ep_df["dataset"].nunique()),
        "datasets": sorted(ep_df["dataset"].unique().tolist()),
        "overall_models": overall, "per_dataset": per_dataset,
        "paired_contrasts": contrasts, "per_episode_return100_fpr": ep_table,
    }


def run_benchmark(
    seeds: tuple[int, ...] = SEEDS_DEFAULT,
    tracks: tuple[str, ...] = ("native_continuous", "real_block_spliced"),
    resume: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full 3-seed real recurring-regime benchmark with atomic per-episode checkpointing."""
    dev_gpu, dev_cpu = torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.device("cpu")
    t0 = time.perf_counter()

    print(f"[R10-REAL-REGIME] Verifying strict causality & stock parity (p1={dev_gpu}, p2={dev_cpu})...", flush=True)
    causality = verify_strict_causality(dev_cpu)
    print(f"[R10-REAL-REGIME] Causality PASSED: max_prefix_diff={causality['max_prefix_diff_all_models']:.1e}", flush=True)

    roster = [s for s in build_episode_roster() if s.track in tracks]
    rows: list[dict[str, Any]] = pd.read_csv(OUT_CSV).to_dict(orient="records") if (resume and OUT_CSV.exists()) else []
    done = {(str(r["track"]), str(r["episode_id"]), int(r["seed"]), str(r["model"])) for r in rows}

    file_order: list[str] = []
    for sp in roster:
        if sp.rel_path not in file_order:
            file_order.append(sp.rel_path)

    ep_meta_map: dict[str, dict[str, Any]] = {}
    ep_idx = 0
    for rel_path in file_order:
        file_specs = [sp for sp in roster if sp.rel_path == rel_path]
        x_full, y_full, _ = load_real_csv(rel_path)
        for sp in file_specs:
            ep_idx += 1
            blk = build_episode_blocks(sp, x_full, y_full)
            meta = blk["meta"]
            ep_meta_map[f"{sp.track}:{sp.episode_id}"] = meta
            need_seeds = [sd for sd in seeds if any((sp.track, sp.episode_id, int(sd), m) not in done for m in MODEL_ORDER)]
            if not need_seeds:
                print(f"[{ep_idx:2d}/{len(roster)}] SKIP {sp.track}:{sp.episode_id} (cached)", flush=True)
                continue

            ep_dev = dev_gpu if meta["k_channels"] >= 64 else dev_cpu
            for sd in need_seeds:
                res = _score_and_residuals_all_models(
                    blk["tr"], blk["sel"], blk["q"], blk["cal"], blk["ev"], int(sd), ep_dev, False
                )
                frozen_b_mse = float(np.mean(res["Frozen_Ref_NoPlast"]["ev_res"][blk["b_off"] : blk["r_off"]] ** 2))
                for m in MODEL_ORDER:
                    key = (sp.track, sp.episode_id, int(sd), m)
                    if key in done:
                        continue
                    r_m = res[m]
                    rows.append({
                        **meta, "seed": int(sd), "model": m, "display_name": DISPLAY_NAMES[m],
                        "max_abs_w": float(r_m["max_abs_w"]), "learned_eta": float(r_m["learned_eta"]),
                        "mean_plat_gate": float(r_m["mean_plat_gate"]),
                        **_eval_episode_arm(r_m["cal_sc"], r_m["ev_sc"], r_m["ev_res"], blk["b_off"], blk["r_off"], frozen_b_mse),
                    })
                    done.add(key)

            df_now = pd.DataFrame(rows)
            atomic_write_csv(df_now, OUT_CSV)
            sub_e = df_now[(df_now["track"] == sp.track) & (df_now["episode_id"] == sp.episode_id)]
            ca_r = sub_e[sub_e["model"] == "CA_NeuralBTSP"]["return_a_burst100_fpr"].mean()
            sp_r = sub_e[sub_e["model"] == "CA_SinglePop"]["return_a_burst100_fpr"].mean()
            bd_r = sub_e[sub_e["model"] == "BoundedDeltaFWP"]["return_a_burst100_fpr"].mean()
            pc_r = sub_e[sub_e["model"] == "BoundedDeltaFWP_CompPerCh"]["return_a_burst100_fpr"].mean()
            print(
                f"[{ep_idx:2d}/{len(roster)}] {sp.track:18s} {sp.episode_id:18s} K={meta['k_channels']:2d} "
                f"Ret100: CA={100*ca_r:4.1f}% PC={100*pc_r:4.1f}% SP={100*sp_r:4.1f}% BD={100*bd_r:4.1f}% "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        del x_full, y_full
        gc.collect()

    df_all = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["track", "episode_id", "seed", "model"], keep="last")
        .sort_values(["track", "dataset", "episode_id", "seed", "model"])
        .reset_index(drop=True)
    )
    atomic_write_csv(df_all, OUT_CSV)

    summary_tracks = {
        trk: _summarize_track(df_all[df_all["track"] == trk])
        for trk in ("native_continuous", "real_block_spliced")
        if not df_all[df_all["track"] == trk].empty
    }
    payload = {
        "protocol": {
            "description": (
                "Strictly causal real-world recurring healthy operating regimes (A -> B -> Return-to-A). "
                "Zero synthetic signals; zero anomaly labels in any train/cal/eval block; 64-step isolation "
                "gaps between X_tr, X_sel, X_q, X_cal, and streaming eval [A0 | B | Return-to-A]; "
                "frozen p99.5 threshold on X_cal; 100% exact Figure 4 matched controls across 3 seeds."
            ),
            "seeds": list(seeds), "isolation_gap_steps": ISO_GAP,
            "calibration_rule": "quantile(s_cal, 0.995, method='higher'); alert iff s_t > tau_99.5",
            "models": list(MODEL_ORDER), "display_names": DISPLAY_NAMES,
            "native_vs_spliced_separation": (
                "Track 1 (`native_continuous`) contains ONLY uninterrupted native continuous real "
                "recordings with zero splicing; Track 2 (`real_block_spliced`) contains real-block "
                "instantaneous mode-switch sequences from strictly disjoint nominal blocks of the same "
                "recording, always reported separately."
            ),
        },
        "causality_and_parity": causality,
        "episode_manifest": list(ep_meta_map.values()),
        "tracks": summary_tracks,
        "n_csv_rows": int(len(df_all)),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    atomic_write_json(payload, OUT_JSON)
    print(f"[R10-REAL-REGIME DONE] Saved {len(df_all)} rows -> {OUT_CSV} and {OUT_JSON} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return df_all, payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-world recurring healthy regime (A->B->A) benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    parser.add_argument("--tracks", nargs="+", default=["native_continuous", "real_block_spliced"])
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_benchmark(seeds=tuple(args.seeds), tracks=tuple(args.tracks), resume=not args.no_resume)


if __name__ == "__main__":
    main()
