"""Modular helpers for IEEE TNNLS R1 GPU parity, operational localization, Jacobian leakage & geometry ablations.

Strictly read-only with respect to frozen ``src/models/incompressible_flow/{operators,mh_operators,mh_suite}.py``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.models  # noqa: F401
from src.models.incompressible_flow.mh_operators import (
    CausalFluidTrunk,
    MultiHorizonAdditiveNICEFlow,
    MultiHorizonIncompFlow,
    _apply_cayley_multi,
    explicit_euler_residuals_np,
)
from src.models.incompressible_flow.mh_suite import IncompQuantileMHSuite
from src.models.incompressible_flow.operators import (
    CayleyVorticityLayer,
    SymplecticStreamShearLayer,
    TracelessStrainLayer,
    _AdditiveCouplingStep,
)
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, sanitize_carry_forward_f64
from src.models.quantile_fluid.lagrangian_ops import extract_quantile_fluid_f64, extract_rolling_moments_f64

from scripts._quotient_vus_calib import compute_delay_summary
from scripts.tnnls_revision.common_eval import false_alarm_episodes_per_1k

FLOW_ARMS: frozenset[str] = frozenset({"IncompQuantile_MH", "AdditiveNICE_Quantile_MH", "IncompRaw_MH"})
GUARD_MODES: tuple[str, ...] = ("ORIG", "ALL", "NONE")
LOC_WINDOWS: tuple[str, ...] = (
    "w_full", "w_first_alarm", "w_plus8_alarm", "w_plus32_alarm", "w_plus8_onset", "w_plus32_onset",
)
ALARM_TRIGGERED_WINDOWS: frozenset[str] = frozenset({"w_first_alarm", "w_plus8_alarm", "w_plus32_alarm"})
JAC_SCALAR_KEYS: tuple[str, ...] = (
    "L_off_mean", "L_off_median", "diag_share_mean", "diag_share_median",
    "sigma_min_mean", "sigma_min_min", "sigma_max_mean", "sigma_max_max",
    "kappa_mean", "kappa_median", "kappa_max", "max_abs_log_det", "mean_abs_log_det",
)


def extract_suite_components(suite: IncompQuantileMHSuite, x_raw: np.ndarray) -> dict[str, Any]:
    """Run one forward pass of all 6 frozen arms on ``x_raw`` and cache active/constant components."""
    sp = suite.step2.splitter_
    assert sp is not None and sp.fallback_ is not None and suite.step2.rms_ is not None
    xc, uc, bad = sp.transform_centered_f64(x_raw)
    x_clean, _ = sanitize_carry_forward_f64(x_raw, sp.fallback_, valid_cols=sp.valid_cols_)
    s_const = suite._const_step_score_f64(x_clean)
    q, tau = extract_quantile_fluid_f64(xc, win=suite.fluid_win, mass_grid=suite.mass_grid, device=suite.device)
    mom = extract_rolling_moments_f64(xc, win=suite.fluid_win, device=suite.device)
    comp = suite._raw_components(xc, uc, q, tau, mom)

    def _ps(key: str, rms: np.ndarray) -> np.ndarray:
        return (np.abs(comp[key]) / rms[None, :, :]).max(axis=2)

    ps_state = {
        "IncompQuantile_MH": np.maximum(_ps("iq_f", suite.rms_["iq_f"]), _ps("iq_q", suite.rms_["iq_q"])),
        "AdditiveNICE_Quantile_MH": np.maximum(_ps("nq_f", suite.rms_["nq_f"]), _ps("nq_q", suite.rms_["nq_q"])),
        "IncompRaw_MH": _ps("ir_f", suite.rms_["ir_f"]),
        "UnconstrainedQuantileConv": np.maximum(_ps("sq_f", suite.rms_["sq_f"]), _ps("sq_q", suite.rms_["sq_q"])),
        "UnconstrainedMomentConv": np.maximum(_ps("sm_f", suite.rms_["sm_f"]), _ps("sm_m", suite.rms_["sm_m"])),
        "UnconstrainedConv_ResOnly": _ps("r_s2", suite.step2.rms_),
    }
    k_tot = int(x_clean.shape[1])
    has_const = suite.const_mask_ is not None and bool(np.any(suite.const_mask_))
    const_ps = np.zeros((len(xc), k_tot), dtype=np.float64)
    if has_const and suite.const_mask_ is not None:
        c_cols = x_clean[:, suite.const_mask_]
        const_ps[:, suite.const_mask_] = np.abs(c_cols - c_cols[0:1, :]) / suite.const_sd_floor
    return {
        "xc": xc, "uc": uc, "q": q, "tau": tau, "bad": bad, "k_tot": k_tot,
        "state_idx": sp.state_idx_.copy(),
        "const_mask": None if suite.const_mask_ is None else suite.const_mask_.copy(),
        "has_const": has_const, "s_const": s_const, "const_ps": const_ps, "ps_state": ps_state,
    }


def assemble_guard_scores(
    cached: dict[str, Any], guard_mode: str, *, return_per_sensor: bool = False
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Assemble exact scalar (and optional per-sensor) scores for guard_mode in {ORIG, ALL, NONE}."""
    if guard_mode not in GUARD_MODES:
        raise ValueError(f"Unsupported guard_mode: {guard_mode!r}")
    s_const, bad, has_bad = cached["s_const"], cached["bad"], bool(np.any(cached["bad"]))
    t_len, k_tot = len(s_const), int(cached["k_tot"])
    state_idx, const_mask, has_const, const_ps = cached["state_idx"], cached["const_mask"], bool(cached["has_const"]), cached["const_ps"]
    arms: dict[str, np.ndarray] = {}
    per_sensor: dict[str, np.ndarray] = {}

    for arm in IncompQuantileMHSuite.ARM_NAMES:
        ps_s = cached["ps_state"][arm]
        add_c = (guard_mode == "ALL") or (guard_mode == "ORIG" and arm in FLOW_ARMS)
        sc = np.maximum(ps_s.max(axis=1), s_const) if add_c else ps_s.max(axis=1).copy()
        arms[arm] = np.where(bad, ALARM_SENTINEL, sc) if has_bad else sc
        if return_per_sensor:
            full_ps = np.zeros((t_len, k_tot), dtype=np.float64)
            full_ps[:, state_idx] = ps_s
            if add_c and has_const and const_mask is not None:
                full_ps[:, const_mask] = const_ps[:, const_mask]
            per_sensor[arm] = full_ps
    return (arms, per_sensor) if return_per_sensor else arms


def assert_within_fit_orig_parity(suite: IncompQuantileMHSuite, x_raw: np.ndarray, cached: dict[str, Any]) -> float:
    """Assert assembled ORIG scores match frozen ``suite.score_all_arms`` to < 1e-12 on identical weights."""
    ref_arms, ref_ps = suite.score_all_arms(x_raw, return_per_sensor=True)
    new_arms, new_ps = assemble_guard_scores(cached, "ORIG", return_per_sensor=True)
    max_d = 0.0
    for arm in IncompQuantileMHSuite.ARM_NAMES:
        max_d = max(max_d, float(np.max(np.abs(ref_arms[arm] - new_arms[arm]))))
        if arm in ref_ps:
            max_d = max(max_d, float(np.max(np.abs(ref_ps[arm] - new_ps[arm]))))
    if max_d >= 1e-12:
        raise AssertionError(f"Within-fit ORIG parity mismatch vs suite.score_all_arms: {max_d:.3e}")
    return max_d


def _count_contiguous_episodes(mask: np.ndarray) -> tuple[int, float]:
    arr = np.asarray(mask, dtype=np.int8).ravel()
    n_active = int(arr.sum())
    if arr.size == 0 or n_active == 0:
        return 0, 0.0
    padded = np.empty(arr.size + 1, dtype=np.int8)
    padded[0], padded[1:] = 0, arr
    n_ep = int(np.sum((padded[1:] == 1) & (padded[:-1] == 0)))
    return n_ep, float(n_active) / float(max(n_ep, 1))


def compute_operational_metrics(
    te_s: np.ndarray, y_tl: np.ndarray, segs: list[tuple[int, int]], hold_s: np.ndarray, tau: float, *, fs_hz: float = 1.0
) -> dict[str, float]:
    """Compute operational false-alarm episodes/hour (1 Hz on HAI) and detection latency stats."""
    pred = (te_s > tau).astype(np.int8)
    nom = y_tl == 0
    n_nom = int(np.sum(nom))
    nom_hours = float(n_nom) / (3600.0 * float(fs_hz)) if n_nom > 0 else float("nan")
    n_fa_ep, fa_burst_tl = _count_contiguous_episodes((pred > 0) & nom)
    fa_ep_per_hour = float(n_fa_ep) / nom_hours if (nom_hours > 0.0 and np.isfinite(nom_hours)) else float("nan")
    ep_1k, br_nom = false_alarm_episodes_per_1k(pred[nom]) if n_nom > 0 else (float("nan"), float("nan"))

    hold_pred = (hold_s > tau).astype(np.int8)
    hold_hours = float(len(hold_pred)) / (3600.0 * float(fs_hz)) if len(hold_pred) > 0 else float("nan")
    n_h_ep, h_burst = _count_contiguous_episodes(hold_pred > 0)
    hold_fa_per_hour = float(n_h_ep) / hold_hours if (hold_hours > 0.0 and np.isfinite(hold_hours)) else float("nan")
    dly = compute_delay_summary(segs, pred)
    return {
        "n_fa_episodes": float(n_fa_ep), "n_nom_hours": float(nom_hours), "fa_ep_per_hour": float(fa_ep_per_hour),
        "fa_burst_mean_steps": float(fa_burst_tl), "fa_ep_per_1k_nom": float(ep_1k), "fa_burst_nom": float(br_nom),
        "hold_fa_ep_per_hour": float(hold_fa_per_hour), "hold_fa_burst_steps": float(h_burst),
        "n_detected": float(dly["n_detected"]), "n_missed": float(dly["n_missed"]),
        "cond_delay_mean": float(dly["cond_delay_mean"]), "cond_delay_median": float(dly["cond_delay_median"]),
        "censored_delay_mean": float(dly["censored_delay_mean"]),
        "det_le16": float(dly["det_le16"]), "det_le64": float(dly["det_le64"]), "det_le128": float(dly["det_le128"]),
    }


def _rank_vector(vec: np.ndarray, col_idx: dict[str, int], t_cols: list[str], feat_cols: list[str]) -> tuple[int, str]:
    order = np.argsort(-vec)
    rmap = {int(c): r + 1 for r, c in enumerate(order)}
    t_ranks = [rmap[col_idx[t]] for t in t_cols if t in col_idx]
    if len(t_ranks) != len(t_cols):
        raise RuntimeError(f"Unknown target sensor(s) in {t_cols}")
    return int(min(t_ranks)), ",".join(feat_cols[int(i)] for i in order[:3])


def localize_hai_operational(
    test_file: str, arm: str, guard_mode: str, seed: int, per_sensor: np.ndarray, te_s: np.ndarray,
    tau_cal005: float, feat_cols: list[str], segs: list[tuple[int, int]], targets: list[list[Any]], const_names: set[str],
) -> list[dict[str, Any]]:
    """Evaluate retrospective (w_full) and strictly causal operational windows across all attacks in one HAI file."""
    if len(segs) != len(targets):
        raise RuntimeError(f"HAI {test_file}: {len(segs)} segments != {len(targets)} target entries.")
    col_idx, miss_rank = {c: i for i, c in enumerate(feat_cols)}, len(feat_cols) + 1
    out: list[dict[str, Any]] = []
    for (st, en), (atk_id, t_cols) in zip(segs, targets):
        dur = int(en - st)
        hits = np.flatnonzero(te_s[st:en] > tau_cal005)
        det = int(hits.size > 0)
        t_alarm = int(st + int(hits[0])) if det else -1
        lat, cens_lat = (float(hits[0]) if det else float("nan")), float(hits[0] if det else dur)

        r_full, top3_full = _rank_vector(np.max(per_sensor[st : en + 1], axis=0), col_idx, t_cols, feat_cols)
        r_on8, _ = _rank_vector(np.max(per_sensor[st : min(en, st + 8)], axis=0), col_idx, t_cols, feat_cols)
        r_on32, _ = _rank_vector(np.max(per_sensor[st : min(en, st + 32)], axis=0), col_idx, t_cols, feat_cols)
        if det:
            r_fa, top3_fa = _rank_vector(per_sensor[t_alarm], col_idx, t_cols, feat_cols)
            r_p8, _ = _rank_vector(np.max(per_sensor[t_alarm : min(en, t_alarm + 8)], axis=0), col_idx, t_cols, feat_cols)
            r_p32, _ = _rank_vector(np.max(per_sensor[t_alarm : min(en, t_alarm + 32)], axis=0), col_idx, t_cols, feat_cols)
        else:
            r_fa, top3_fa, r_p8, r_p32 = miss_rank, "", miss_rank, miss_rank

        row: dict[str, Any] = {
            "test_file": test_file, "guard_mode": guard_mode, "arm": arm, "seed": int(seed),
            "attack_id": str(atk_id), "targets": ",".join(t_cols),
            "has_const_target": int(any(t in const_names for t in t_cols)), "attack_duration": dur,
            "detected_cal005": det, "t_alarm": t_alarm, "latency_steps": lat, "censored_latency_steps": cens_lat,
            "best_rank_peak": r_full, "top3_pred": top3_full, "top3_pred_first_alarm": top3_fa,
        }
        for wname, (rk, ok) in (
            ("w_full", (r_full, True)), ("w_first_alarm", (r_fa, bool(det))),
            ("w_plus8_alarm", (r_p8, bool(det))), ("w_plus32_alarm", (r_p32, bool(det))),
            ("w_plus8_onset", (r_on8, True)), ("w_plus32_onset", (r_on32, True)),
        ):
            row[f"{wname}_rank"] = int(rk)
            row[f"{wname}_top1"] = float(rk <= 1) if ok else 0.0
            row[f"{wname}_top3"] = float(rk <= 3) if ok else 0.0
            row[f"{wname}_top5"] = float(rk <= 5) if ok else 0.0
            row[f"{wname}_mrr"] = float(1.0 / rk) if ok else 0.0
            row[f"{wname}_mrr_r87"] = float(1.0 / rk)
        out.append(row)
    return out


def summarize_operational_loc(df_loc: pd.DataFrame, group_cols: tuple[str, ...] = ("guard_mode", "arm")) -> dict[str, Any]:
    """Summarize 51-attack localization (unconditional over all 51 + conditional over detected)."""
    if df_loc.empty:
        return {}
    out: dict[str, Any] = {}
    metric_cols = ["detected_cal005", "censored_latency_steps"]
    for w in LOC_WINDOWS:
        metric_cols.extend([f"{w}_top1", f"{w}_top3", f"{w}_top5", f"{w}_mrr", f"{w}_mrr_r87"])
    for g_key, grp in df_loc.groupby(list(group_cols), sort=True):
        key_str = "|".join(str(x) for x in g_key) if isinstance(g_key, tuple) else str(g_key)
        atk_avg = grp.groupby(["test_file", "attack_id"], as_index=False)[metric_cols].mean()
        det_rows = grp[grp["detected_cal005"] > 0]
        rec: dict[str, Any] = {
            "n_attacks": int(len(atk_avg)), "n_seed_attack_rows": int(len(grp)), "n_detected_rows": int(len(det_rows)),
            "det_rate_51": float(atk_avg["detected_cal005"].mean()),
            "latency_cond_mean": float(det_rows["latency_steps"].mean()) if len(det_rows) else float("nan"),
            "latency_cond_median": float(det_rows["latency_steps"].median()) if len(det_rows) else float("nan"),
            "latency_censored_mean": float(atk_avg["censored_latency_steps"].mean()),
            "windows": {},
        }
        for w in LOC_WINDOWS:
            w_rec: dict[str, float] = {
                "top1_hit": float(atk_avg[f"{w}_top1"].mean()), "top3_hit": float(atk_avg[f"{w}_top3"].mean()),
                "top5_hit": float(atk_avg[f"{w}_top5"].mean()), "mrr": float(atk_avg[f"{w}_mrr"].mean()),
                "mrr_r87": float(atk_avg[f"{w}_mrr_r87"].mean()),
            }
            if w in ALARM_TRIGGERED_WINDOWS:
                w_rec["cond_top1_hit"] = float(det_rows[f"{w}_top1"].mean()) if len(det_rows) else float("nan")
                w_rec["cond_top3_hit"] = float(det_rows[f"{w}_top3"].mean()) if len(det_rows) else float("nan")
                w_rec["cond_top5_hit"] = float(det_rows[f"{w}_top5"].mean()) if len(det_rows) else float("nan")
                w_rec["cond_mrr"] = float(det_rows[f"{w}_mrr"].mean()) if len(det_rows) else float("nan")
            rec["windows"][w] = w_rec
        out[key_str] = rec
    return out


@torch.inference_mode()
def extract_flow_h1_inputs(
    model: nn.Module, feat: np.ndarray, xc: np.ndarray, v0: np.ndarray, horizons: tuple[int, ...], device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact ``h=1`` front residual ``rf_h1 [T, K_s]`` and causal context ``h_prev [T, H]``."""
    model.eval()
    t_len, k_s = xc.shape
    gf_all = np.empty((t_len, k_s), dtype=np.float64)
    h_all = np.empty((t_len, int(model.hidden)), dtype=np.float32)
    pad_ctx, chunk = 24, 8192
    for c0 in range(0, t_len, chunk):
        c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
        keep = c0 - p0
        fb = torch.from_numpy(np.ascontiguousarray(feat[p0:c1], dtype=np.float32)).unsqueeze(0).to(device)
        xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(device)
        gf, _, hp = model.forward_trunk(fb, xb)
        gf_all[c0:c1] = gf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
        h_all[c0:c1] = hp.squeeze(0)[keep:].detach().cpu().numpy()
    rf = explicit_euler_residuals_np(xc, v0 + gf_all, horizons)
    return rf[:, :, 0].astype(np.float32), h_all


def compute_jacobian_diagnostics(
    model: nn.Module, r_samples: np.ndarray, h_samples: np.ndarray, device: torch.device
) -> dict[str, Any]:
    """Compute exact K_s x K_s Jacobian J = d(flow(r; h))/dr and attribution leakage L_off(J)."""
    model.eval()
    n_pts, k_s = int(r_samples.shape[0]), int(r_samples.shape[1])
    l_offs, s_mins, s_maxs, kappas, abs_logdets = (np.empty(n_pts, dtype=np.float64) for _ in range(5))
    sum_abs_j = np.zeros((k_s, k_s), dtype=np.float64)
    sum_rn_j = np.zeros((k_s, k_s), dtype=np.float64)
    r_t = torch.from_numpy(np.ascontiguousarray(r_samples, dtype=np.float32)).to(device)
    h_t = torch.from_numpy(np.ascontiguousarray(h_samples, dtype=np.float32)).to(device)
    d_idx = np.arange(k_s)

    for i in range(n_pts):
        hi, ri = h_t[i].detach(), r_t[i].detach()
        j_mat = torch.func.jacrev(
            lambda rv: model.apply_flow_multi(rv.view(1, 1, -1), hi.view(1, -1)).view(-1)
        )(ri).detach().cpu().numpy().astype(np.float64)
        frob_sq = float(np.sum(j_mat * j_mat))
        diag_sq = float(np.sum(j_mat[d_idx, d_idx] ** 2))
        l_offs[i] = max(0.0, frob_sq - diag_sq) / max(frob_sq, 1e-30)
        sv = np.linalg.svd(j_mat, compute_uv=False)
        s_maxs[i], s_mins[i] = float(sv[0]), float(sv[-1])
        kappas[i] = float(sv[0]) / max(float(sv[-1]), 1e-30)
        abs_logdets[i] = float(abs(np.linalg.slogdet(j_mat)[1]))
        abs_j = np.abs(j_mat)
        sum_abs_j += abs_j
        sum_rn_j += abs_j / np.maximum(np.linalg.norm(j_mat, axis=1, keepdims=True), 1e-12)

    diag_shares = 1.0 - l_offs
    return {
        "n_samples": n_pts, "k_s": k_s,
        "L_off_mean": float(np.mean(l_offs)), "L_off_median": float(np.median(l_offs)), "L_off_std": float(np.std(l_offs)),
        "diag_share_mean": float(np.mean(diag_shares)), "diag_share_median": float(np.median(diag_shares)),
        "sigma_min_mean": float(np.mean(s_mins)), "sigma_min_min": float(np.min(s_mins)),
        "sigma_max_mean": float(np.mean(s_maxs)), "sigma_max_max": float(np.max(s_maxs)),
        "kappa_mean": float(np.mean(kappas)), "kappa_median": float(np.median(kappas)), "kappa_max": float(np.max(kappas)),
        "max_abs_log_det": float(np.max(abs_logdets)), "mean_abs_log_det": float(np.mean(abs_logdets)),
        "mean_abs_J": sum_abs_j / float(max(n_pts, 1)), "mean_row_norm_abs_J": sum_rn_j / float(max(n_pts, 1)),
    }


# ---------------------------------------------------------------------------
# Experiment 3 Standalone Geometry Ablation Modules (Zero edits to src/)
# ---------------------------------------------------------------------------


class _StaticCayleyFrame(nn.Module):
    """Exact static SO(K_s) Cayley frame matching ``CayleyVorticityLayer.static_orthogonal``."""

    def __init__(self, k_s: int, s_bound: float = 2.0) -> None:
        super().__init__()
        self.k_s, self.s_bound = int(k_s), float(s_bound)
        if self.k_s >= 2:
            self.s0_triu = nn.Parameter(torch.empty(self.k_s * (self.k_s - 1) // 2))
            nn.init.normal_(self.s0_triu, mean=0.0, std=0.05 / math.sqrt(float(self.k_s)))
            r_idx, c_idx = torch.triu_indices(self.k_s, self.k_s, offset=1)
            self.register_buffer("_triu_r", r_idx)
            self.register_buffer("_triu_c", c_idx)
            self.register_buffer("_eye_k", torch.eye(self.k_s))

    def orthogonal_matrix(self, dtype: torch.dtype) -> torch.Tensor | None:
        if self.k_s < 2:
            return None
        v = self.s_bound * torch.tanh(self.s0_triu / self.s_bound)
        s0 = v.new_zeros((self.k_s, self.k_s))
        s0[self._triu_r, self._triu_c] = v
        s0[self._triu_c, self._triu_r] = -v
        eye, s64 = self._eye_k.to(dtype=torch.float64), s0.to(dtype=torch.float64)
        return torch.linalg.solve(eye - s64, eye + s64).to(dtype=dtype)


class _AblatedCauchyStokesBlock(nn.Module):
    """Configurable Cauchy-Stokes ablation block reusing frozen exact SO(K_s), SL(K_s), and Sp(K_s) layers."""

    def __init__(
        self, k_s: int, hidden: int, *, use_rotation: bool, use_strain: bool, use_shear: bool,
        use_inverse_pullback: bool, rank: int = 8, eta_max: float = 1.5, shear_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.use_inverse_pullback = bool(use_inverse_pullback)
        self.vorticity = CayleyVorticityLayer(k_s, hidden, rank=rank) if use_rotation else None
        self.strain = TracelessStrainLayer(k_s, hidden, eta_max=eta_max) if use_strain else None
        self.shear = SymplecticStreamShearLayer(k_s, hidden, shear_scale=shear_scale) if use_shear else None

    def apply_multi(self, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        u, q0 = (_apply_cayley_multi(self.vorticity, y, h) if self.vorticity is not None else (y, None))
        h_exp = h.unsqueeze(-2)
        if self.strain is not None:
            u = self.strain(u, h_exp)
        if self.shear is not None:
            u = self.shear(u, h_exp)
        return torch.matmul(u, q0) if (self.use_inverse_pullback and q0 is not None) else u


class MultiHorizonAblatedCauchyStokesFlow(nn.Module):
    """Standalone multi-horizon Cauchy-Stokes ablation flow sharing exact ``CausalFluidTrunk``."""

    def __init__(
        self, in_dim: int, k_s: int, m_pts: int, *, hidden: int = 36, n_blocks: int = 2, rank: int = 8,
        eta_max: float = 1.5, shear_scale: float = 0.5, use_rotation: bool = True,
        use_strain: bool = True, use_shear: bool = True, use_inverse_pullback: bool = True,
    ) -> None:
        super().__init__()
        self.k_s, self.m_pts, self.hidden = int(k_s), int(m_pts), int(hidden)
        self.trunk = CausalFluidTrunk(in_dim, k_s, m_pts, hidden=hidden)
        self.blocks = nn.ModuleList([
            _AblatedCauchyStokesBlock(
                self.k_s, self.hidden, use_rotation=use_rotation, use_strain=use_strain,
                use_shear=use_shear, use_inverse_pullback=use_inverse_pullback,
                rank=rank, eta_max=eta_max, shear_scale=shear_scale,
            )
            for _ in range(int(n_blocks))
        ])

    def forward_trunk(self, feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk(feat, x_raw)

    def apply_flow_multi(self, r_multi: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        y = r_multi
        for blk in self.blocks:
            y = blk.apply_multi(y, h_prev)
        return y


class MultiHorizonOrthogonallyFramedNICEFlow(nn.Module):
    """Reviewer #1 requested ablation: ``Q_0^T o NICE_4steps o Q_0`` with exact static Cayley ``Q_0``."""

    def __init__(self, in_dim: int, k_s: int, m_pts: int, *, hidden: int = 36, n_blocks: int = 2) -> None:
        super().__init__()
        self.k_s, self.m_pts, self.hidden = int(k_s), int(m_pts), int(hidden)
        self.trunk = CausalFluidTrunk(in_dim, k_s, m_pts, hidden=hidden)
        self.frame = _StaticCayleyFrame(self.k_s, s_bound=2.0)
        mlp_h = max(self.hidden, int(round(0.65 * self.k_s)))
        self.steps = nn.ModuleList([_AdditiveCouplingStep(self.k_s, self.hidden, mlp_h, flip=(i % 2 == 1)) for i in range(2 * int(n_blocks))] if self.k_s >= 2 else [])

    def forward_trunk(self, feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk(feat, x_raw)

    def apply_flow_multi(self, r_multi: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        if not self.steps:
            return r_multi
        q0 = self.frame.orthogonal_matrix(r_multi.dtype)
        y = torch.matmul(r_multi, q0.T) if q0 is not None else r_multi
        h_exp = h_prev.unsqueeze(-2).expand(*y.shape[:-1], h_prev.shape[-1])
        for st in self.steps:
            y = st(y, h_exp)
        return torch.matmul(y, q0) if q0 is not None else y


class _PermutedAdditiveCouplingStep(nn.Module):
    """Single additive NICE coupling step with a fresh random partition permutation (exact det J == 1)."""

    def __init__(self, k_s: int, hidden: int, mlp_hidden: int, perm_seed: int) -> None:
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(int(perm_seed))
        perm = torch.randperm(int(k_s), generator=gen, dtype=torch.long)
        d_a = int(k_s) // 2
        self.register_buffer("_idx_a", perm[:d_a].contiguous())
        self.register_buffer("_idx_b", perm[d_a:].contiguous())
        self.fc1 = nn.Linear(d_a + int(hidden), int(mlp_hidden))
        self.fc2 = nn.Linear(int(mlp_hidden), int(k_s) - d_a)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        shift = self.fc2(F.gelu(self.fc1(torch.cat([y.index_select(-1, self._idx_a), h], dim=-1))))
        out = y.clone()
        out.index_copy_(-1, self._idx_b, y.index_select(-1, self._idx_b) + shift)
        return out


class MultiHorizonRandomizedPartitionNICEFlow(nn.Module):
    """4 NICE additive coupling steps with a fresh random coordinate partition per step (exact det J == 1)."""

    def __init__(self, in_dim: int, k_s: int, m_pts: int, *, hidden: int = 36, n_blocks: int = 2, perm_seed: int = 42) -> None:
        super().__init__()
        self.k_s, self.m_pts, self.hidden = int(k_s), int(m_pts), int(hidden)
        self.trunk = CausalFluidTrunk(in_dim, k_s, m_pts, hidden=hidden)
        mlp_h = max(self.hidden, int(round(0.65 * self.k_s)))
        self.steps = nn.ModuleList(
            [_PermutedAdditiveCouplingStep(self.k_s, self.hidden, mlp_h, perm_seed + 1009 * (i + 1)) for i in range(2 * int(n_blocks))]
            if self.k_s >= 2 else []
        )

    def forward_trunk(self, feat: torch.Tensor, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.trunk(feat, x_raw)

    def apply_flow_multi(self, r_multi: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        if not self.steps:
            return r_multi
        h_exp = h_prev.unsqueeze(-2).expand(*r_multi.shape[:-1], h_prev.shape[-1])
        y = r_multi
        for st in self.steps:
            y = st(y, h_exp)
        return y


def build_geometry_ablation_variant(
    variant: str, k_s: int, m_pts: int, *, hidden: int = 36, n_blocks: int = 2,
    rank: int = 8, eta_max: float = 1.5, shear_scale: float = 0.5, seed: int = 42,
) -> nn.Module:
    """Instantiate one standalone flow ablation variant on top of the exact 3*K_s quantile trunk."""
    in_dim = 3 * int(k_s)
    if variant == "Full_CauchyStokes":
        return MultiHorizonIncompFlow(in_dim, k_s, m_pts, hidden=hidden, n_blocks=n_blocks, rank=rank, eta_max=eta_max, shear_scale=shear_scale)
    if variant == "Standard_NICE":
        return MultiHorizonAdditiveNICEFlow(in_dim, k_s, m_pts, hidden=hidden, n_blocks=n_blocks)
    if variant == "Orthogonally_Framed_NICE":
        return MultiHorizonOrthogonallyFramedNICEFlow(in_dim, k_s, m_pts, hidden=hidden, n_blocks=n_blocks)
    if variant == "Randomized_Partition_NICE":
        return MultiHorizonRandomizedPartitionNICEFlow(in_dim, k_s, m_pts, hidden=hidden, n_blocks=n_blocks, perm_seed=seed)
    flags = {
        "Rotation_Only": (True, False, False, True),
        "Rotation_Only_NoPullback": (True, False, False, False),
        "Strain_Only": (False, True, False, False),
        "Rotation_Plus_Strain": (True, True, False, True),
        "No_Inverse_Pullback": (True, True, True, False),
    }
    if variant in flags:
        ur, us, ush, upb = flags[variant]
        return MultiHorizonAblatedCauchyStokesFlow(
            in_dim, k_s, m_pts, hidden=hidden, n_blocks=n_blocks, rank=rank, eta_max=eta_max, shear_scale=shear_scale,
            use_rotation=ur, use_strain=us, use_shear=ush, use_inverse_pullback=upb,
        )
    raise ValueError(f"Unknown geometry ablation variant: {variant!r}")


def measure_q0_deviation(model: nn.Module) -> float:
    """Return max ||Q_0 - I||_F across static orthogonal frames in ``model`` (0.0 if none)."""
    dists: list[float] = []
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            vort = getattr(blk, "vorticity", None)
            if vort is not None:
                q0 = vort.static_orthogonal(torch.float64)
                if q0 is not None:
                    dists.append(float(torch.linalg.norm(q0 - torch.eye(q0.shape[0], dtype=torch.float64, device=q0.device), ord="fro").item()))
    frame = getattr(model, "frame", None)
    if frame is not None:
        q0 = frame.orthogonal_matrix(torch.float64)
        if q0 is not None:
            dists.append(float(torch.linalg.norm(q0 - torch.eye(q0.shape[0], dtype=torch.float64, device=q0.device), ord="fro").item()))
    return max(dists) if dists else 0.0
