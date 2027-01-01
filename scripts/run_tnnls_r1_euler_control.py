#!/usr/bin/env python3
"""IEEE TNNLS R1 Experiment B: Strictly Matched Explicit-Euler vs. Trapezoidal Integration Control.

Addresses Reviewer §3.5 without touching frozen ``src/``:
Fits and scores the 3 unconstrained controls (``UnconstrainedQuantileConv``, ``UnconstrainedMomentConv``,
``UnconstrainedConv_ResOnly``) under BOTH:
  - Original Trapezoidal integral balance (``_Trap``)
  - Strictly matched Explicit-Euler left-Riemann integral balance (``_Euler``, identical to the 3
    volume-preserving flows' ``explicit_euler_residuals_torch`` / ``explicit_euler_residuals_np``)
sharing identical ``CausalStateSplitter``, linear Stokes anchor ``(A0, B0, c0)``, chunks, quantile/moment
tensors, seeds, and constant-channel guard parity (``guard=ALL`` and ``guard=NONE``) on HAI 22.04 test2..4
(detection + 51-attack operational localization) and Dev-19 (detection + hFPR/tFPR).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: src.models BEFORE scripts.tnnls_revision
import src.models  # noqa: F401
from src.models.incompressible_flow.mh_operators import explicit_euler_residuals_np, explicit_euler_residuals_torch
from src.models.incompressible_flow.mh_suite import _trapezoidal_l2_np
from src.models.incompressible_flow.suite import _train_early_stop
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64, sanitize_carry_forward_f64
from src.models.quantile_fluid.lagrangian_ops import extract_quantile_fluid_f64, extract_rolling_moments_f64
from src.models.quantile_fluid.nets import UnconstrainedMomentNet, UnconstrainedQuantileNet, trapezoidal_mse_loss
from src.models.resolvent_ftle.backbone import UnconstrainedFlowConvWithJacobian, trapezoidal_residuals_np

from scripts._tnnls_r1_ablation_helpers import localize_hai_operational, summarize_operational_loc
from scripts.run_incomp_quantile_mh_main118 import (
    DEFAULT_CONFIG, DEFAULT_OUT_DIR, SUMMARY_METRICS, build_suite_from_config, dedupe_rows, load_and_verify_config,
)
from scripts.run_laminar_paired_benchmarks import S
from scripts.run_open_fluid_pilot import _load_dev19_spec
from scripts.run_quotient_audit_probes import _sanitize_json
from scripts.run_tnnls_r1_hai_parity_and_ablations import OP_METRICS, _eval_with_ops, _load_hai_bundle, _verify_locked_sources
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json, load_streams_19

CTRL_GUARDS: tuple[str, ...] = ("ALL", "NONE")
CTRL_ARMS: tuple[str, ...] = (
    "UnconstrainedQuantileConv_Trap", "UnconstrainedQuantileConv_Euler",
    "UnconstrainedMomentConv_Trap", "UnconstrainedMomentConv_Euler",
    "UnconstrainedConv_ResOnly_Trap", "UnconstrainedConv_ResOnly_Euler",
)
CTRL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Free-Quantile", "UnconstrainedQuantileConv_Euler", "UnconstrainedQuantileConv_Trap"),
    ("Free-Moment", "UnconstrainedMomentConv_Euler", "UnconstrainedMomentConv_Trap"),
    ("Res-Only", "UnconstrainedConv_ResOnly_Euler", "UnconstrainedConv_ResOnly_Trap"),
)


def explicit_euler_mse_loss(x: torch.Tensor, v: torch.Tensor, horizons: tuple[int, ...]) -> torch.Tensor:
    """Exact left-Riemann multi-horizon MSE (``1/h`` weighted via ``1/sqrt(h)`` residual scaling)."""
    res_list = explicit_euler_residuals_torch(x, v, horizons)
    losses = [torch.mean(r * r) for _, r in res_list]
    return sum(losses) / float(max(len(losses), 1))


def _explicit_euler_l2_np(obs: np.ndarray, vel: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    """Multi-horizon explicit-Euler residual RMS over the trailing parcel/moment axis -> ``[T, K, |H|]``."""
    r = explicit_euler_residuals_np(obs.astype(np.float64, copy=False), vel.astype(np.float64, copy=False), horizons)
    return np.sqrt(np.mean(r * r, axis=2, dtype=np.float64) + 1e-12)


class EulerVsTrapControlSuite:
    """Fits matched Trap & Euler pairs for all 3 unconstrained controls on one shared Step-2 anchor."""

    def __init__(self, cfg: dict[str, Any], seed: int, device: torch.device) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device
        self.base = build_suite_from_config(cfg, seed=self.seed, device=self.device)
        self.nets_: dict[str, torch.nn.Module] = {}
        self.rms_: dict[str, np.ndarray] = {}
        self.fit_info_: dict[str, float] = {}

    @property
    def param_counts(self) -> dict[str, int]:
        return {k: int(sum(p.numel() for p in m.parameters())) for k, m in self.nets_.items()}

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> "EulerVsTrapControlSuite":
        raw_segs = as_segments_f64(X_fit)
        b = self.base
        _, va_xc, va_uc = b.step2.fit(raw_segs)
        sp = b.step2.splitter_
        assert sp is not None and sp.fallback_ is not None and sp.valid_cols_ is not None and b.step2.field_ is not None
        clean_cat = np.concatenate(
            [sanitize_carry_forward_f64(s, sp.fallback_, valid_cols=sp.valid_cols_)[0] for s in raw_segs], axis=0
        )
        b.const_mask_ = sp.valid_cols_ & (np.std(clean_cat, axis=0) <= 1e-8)

        tr_xc, tr_uc = [], []
        chunk_min = max(b.horizons) + 64
        for seg in raw_segs:
            xc, uc, _ = sp.transform_centered_f64(seg)
            n_val_s = max(chunk_min + 16, int(0.15 * len(xc)))
            cut = -n_val_s if (len(xc) - n_val_s >= chunk_min + 32) else len(xc)
            tr_xc.append(xc[:cut]); tr_uc.append(uc[:cut])

        tr_xc_s, tr_uc_s = [x[-65536:] for x in tr_xc], [u[-65536:] for u in tr_uc]
        va_xc_s, va_uc_s = [x[:32768] for x in va_xc], [u[:32768] for u in va_uc]
        tr_qt = [extract_quantile_fluid_f64(x, win=b.fluid_win, mass_grid=b.mass_grid, device=self.device) for x in tr_xc_s]
        va_qt = [extract_quantile_fluid_f64(x, win=b.fluid_win, mass_grid=b.mass_grid, device=self.device) for x in va_xc_s]
        tr_q, tr_tau = [p[0] for p in tr_qt], [p[1] for p in tr_qt]
        va_q, va_tau = [p[0] for p in va_qt], [p[1] for p in va_qt]
        tr_mom = [extract_rolling_moments_f64(x, win=b.fluid_win, device=self.device) for x in tr_xc_s]
        va_mom = [extract_rolling_moments_f64(x, win=b.fluid_win, device=self.device) for x in va_xc_s]

        w0 = b.center_win + b.fluid_win
        tot_cat = np.sum(np.concatenate([t[min(w0, len(t) // 4) :] for t in tr_tau], axis=0), axis=-1)
        mom_cat = np.concatenate([m[min(w0, len(m) // 4) :] for m in tr_mom], axis=0)
        b.tau_floor_ = np.maximum(0.05 * np.median(tot_cat, axis=0), 1e-8)
        b.mu_log_spread_ = np.mean(np.log(tot_cat + b.tau_floor_[None, :]), axis=0)
        b.mu_log_std_ = np.mean(np.log(mom_cat[:, :, 1].astype(np.float64) + b.tau_floor_[None, :]), axis=0)

        tr_v0 = [b.step2._linear_vel(x, u) for x, u in zip(tr_xc_s, tr_uc_s)]
        va_v0 = [b.step2._linear_vel(x, u) for x, u in zip(va_xc_s, va_uc_s)]
        tr_ft = [b._build_fluid_feat(x, q, t) for x, q, t in zip(tr_xc_s, tr_q, tr_tau)]
        va_ft = [b._build_fluid_feat(x, q, t) for x, q, t in zip(va_xc_s, va_q, va_tau)]
        tr_mf = [b._build_moment_feat(x, m) for x, m in zip(tr_xc_s, tr_mom)]
        va_mf = [b._build_moment_feat(x, m) for x, m in zip(va_xc_s, va_mom)]

        ch_tr = b._build_chunks({"x": tr_xc_s, "v0": tr_v0, "ft": tr_ft, "mf": tr_mf, "q": tr_q, "mom": tr_mom}, b.max_train_chunks)
        ch_va = b._build_chunks({"x": va_xc_s, "v0": va_v0, "ft": va_ft, "mf": va_mf, "q": va_q, "mom": va_mom}, max(64, b.max_train_chunks // 4))
        k_s, m_pts, n_tr, n_va = int(tr_xc_s[0].shape[1]), len(b.mass_grid), len(ch_tr["x"]), len(ch_va["x"])

        def _train(net: torch.nn.Module, fn: Callable[[dict[str, torch.Tensor], slice | torch.Tensor], torch.Tensor]) -> tuple[float, float, int]:
            return _train_early_stop(
                net, n_tr, n_va, lambda is_tr, idx: fn(ch_tr if is_tr else ch_va, idx),
                epochs=b.epochs, batch_size=b.batch_size, lr=b.lr, device=self.device,
            )

        def _q_loss(net: UnconstrainedQuantileNet, d: dict[str, torch.Tensor], idx: slice | torch.Tensor, rule_fn: Callable) -> torch.Tensor:
            xb, v0, qb = d["x"][idx].to(self.device), d["v0"][idx].to(self.device), d["q"][idx].to(self.device)
            gf, gq = net(d["ft"][idx].to(self.device), xb)
            return 0.5 * (rule_fn(xb, v0 + gf, b.horizons) + rule_fn(qb, v0.unsqueeze(-1) + gq, b.horizons))

        def _m_loss(net: UnconstrainedMomentNet, d: dict[str, torch.Tensor], idx: slice | torch.Tensor, rule_fn: Callable) -> torch.Tensor:
            xb, v0, mb = d["x"][idx].to(self.device), d["v0"][idx].to(self.device), d["mom"][idx].to(self.device)
            gf, gm = net(d["mf"][idx].to(self.device), xb)
            v_anc = torch.stack([v0, torch.zeros_like(v0), v0, v0], dim=-1)
            return 0.5 * (rule_fn(xb, v0 + gf, b.horizons) + rule_fn(mb, v_anc + gm, b.horizons))

        # 1 & 2: Free-Quantile (Trap & Euler) from identical seed init
        for tag, rfn in (("Trap", trapezoidal_mse_loss), ("Euler", explicit_euler_mse_loss)):
            torch.manual_seed(self.seed); np.random.seed(self.seed)
            net = UnconstrainedQuantileNet(k_s, m_pts, hidden=b.ctrl_hidden).to(self.device)
            vi, vb, ep = _train(net, lambda d, idx, n=net, f=rfn: _q_loss(n, d, idx, f))
            self.nets_[f"UnconstrainedQuantileConv_{tag}"] = net
            self.fit_info_[f"fq_{tag.lower()}_best"], self.fit_info_[f"fq_{tag.lower()}_ep"] = float(vb), float(ep)

        # 3 & 4: Free-Moment (Trap & Euler) from identical seed init
        for tag, rfn in (("Trap", trapezoidal_mse_loss), ("Euler", explicit_euler_mse_loss)):
            torch.manual_seed(self.seed); np.random.seed(self.seed)
            net = UnconstrainedMomentNet(k_s, hidden=b.ctrl_hidden).to(self.device)
            vi, vb, ep = _train(net, lambda d, idx, n=net, f=rfn: _m_loss(n, d, idx, f))
            self.nets_[f"UnconstrainedMomentConv_{tag}"] = net
            self.fit_info_[f"fm_{tag.lower()}_best"], self.fit_info_[f"fm_{tag.lower()}_ep"] = float(vb), float(ep)

        # 5: Res-Only Trap (exact frozen step2.field_) & 6: Res-Only Euler (matched UnconstrainedFlowConvWithJacobian)
        self.nets_["UnconstrainedConv_ResOnly_Trap"] = b.step2.field_
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        res_euler = UnconstrainedFlowConvWithJacobian(k_s, hidden=b.step2.hidden, zero_init=True).to(self.device)
        vi, vb, ep = _train(
            res_euler,
            lambda d, idx: explicit_euler_mse_loss(d["x"][idx].to(self.device), d["v0"][idx].to(self.device) + res_euler(d["x"][idx].to(self.device)), b.horizons),
        )
        self.nets_["UnconstrainedConv_ResOnly_Euler"] = res_euler
        self.fit_info_["res_euler_best"], self.fit_info_["res_euler_ep"] = float(vb), float(ep)

        w_cut = max(b.horizons) + b.center_win
        comps = [self._raw_components(x, u, q, t, m) for x, u, q, t, m in zip(va_xc_s, va_uc_s, va_q, va_tau, va_mom)]
        for k in comps[0]:
            cat = np.concatenate([c[k][min(w_cut, len(c[k]) // 4) :] for c in comps], axis=0)
            self.rms_[k] = np.maximum(np.sqrt(np.mean(cat * cat, axis=0)), 1e-4)
        return self

    @torch.inference_mode()
    def _eval_vel_pair(self, net: torch.nn.Module, feat: np.ndarray, xc: np.ndarray, n_aux: int) -> tuple[np.ndarray, np.ndarray]:
        net.eval()
        t_len, k_s = xc.shape
        vf = np.empty((t_len, k_s), dtype=np.float64)
        va = np.empty((t_len, k_s, n_aux), dtype=np.float32)
        pad_ctx, chunk = 24, 8192
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            keep = c0 - p0
            fb = torch.from_numpy(np.ascontiguousarray(feat[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            gf, ga = net(fb, xb)
            vf[c0:c1] = gf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            va[c0:c1] = ga.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
        return vf, va

    @torch.inference_mode()
    def _eval_res_field(self, net: torch.nn.Module, xc: np.ndarray) -> np.ndarray:
        net.eval()
        t_len, k_s = xc.shape
        out = np.empty((t_len, k_s), dtype=np.float64)
        pad_ctx, chunk = 24, 16384
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            out[c0:c1] = net(xb).squeeze(0)[c0 - p0 :].detach().cpu().numpy().astype(np.float64)
        return out

    def _raw_components(self, xc: np.ndarray, uc: np.ndarray, q: np.ndarray, tau: np.ndarray, mom: np.ndarray) -> dict[str, np.ndarray]:
        b = self.base
        v0 = b.step2._linear_vel(xc, uc)
        v0_32 = v0.astype(np.float32)
        v_anc_32 = np.stack([v0_32, np.zeros_like(v0_32), v0_32, v0_32], axis=-1)
        ft, mf = b._build_fluid_feat(xc, q, tau), b._build_moment_feat(xc, mom)
        q32 = q.astype(np.float32, copy=False)

        fq_tf, fq_tq = self._eval_vel_pair(self.nets_["UnconstrainedQuantileConv_Trap"], ft, xc, len(b.mass_grid))
        fq_ef, fq_eq = self._eval_vel_pair(self.nets_["UnconstrainedQuantileConv_Euler"], ft, xc, len(b.mass_grid))
        fm_tf, fm_tm = self._eval_vel_pair(self.nets_["UnconstrainedMomentConv_Trap"], mf, xc, 4)
        fm_ef, fm_em = self._eval_vel_pair(self.nets_["UnconstrainedMomentConv_Euler"], mf, xc, 4)
        rs_t = self._eval_res_field(self.nets_["UnconstrainedConv_ResOnly_Trap"], xc)
        rs_e = self._eval_res_field(self.nets_["UnconstrainedConv_ResOnly_Euler"], xc)

        return {
            "fq_t_f": trapezoidal_residuals_np(xc, v0 + fq_tf, b.horizons),
            "fq_t_q": _trapezoidal_l2_np(q32, v0_32[:, :, None] + fq_tq, b.horizons),
            "fq_e_f": explicit_euler_residuals_np(xc, v0 + fq_ef, b.horizons),
            "fq_e_q": _explicit_euler_l2_np(q32, v0_32[:, :, None] + fq_eq, b.horizons),
            "fm_t_f": trapezoidal_residuals_np(xc, v0 + fm_tf, b.horizons),
            "fm_t_m": _trapezoidal_l2_np(mom, v_anc_32 + fm_tm, b.horizons),
            "fm_e_f": explicit_euler_residuals_np(xc, v0 + fm_ef, b.horizons),
            "fm_e_m": _explicit_euler_l2_np(mom, v_anc_32 + fm_em, b.horizons),
            "rs_t": trapezoidal_residuals_np(xc, v0 + rs_t, b.horizons),
            "rs_e": explicit_euler_residuals_np(xc, v0 + rs_e, b.horizons),
        }

    def score_cached(self, X: np.ndarray) -> dict[str, Any]:
        b = self.base
        sp = b.step2.splitter_
        assert sp is not None and sp.fallback_ is not None
        xc, uc, bad = sp.transform_centered_f64(X)
        x_clean, _ = sanitize_carry_forward_f64(X, sp.fallback_, valid_cols=sp.valid_cols_)
        s_const = b._const_step_score_f64(x_clean)
        q, tau = extract_quantile_fluid_f64(xc, win=b.fluid_win, mass_grid=b.mass_grid, device=self.device)
        mom = extract_rolling_moments_f64(xc, win=b.fluid_win, device=self.device)
        c = self._raw_components(xc, uc, q, tau, mom)

        def _ps(k: str) -> np.ndarray:
            return (np.abs(c[k]) / self.rms_[k][None, :, :]).max(axis=2)

        ps_state = {
            "UnconstrainedQuantileConv_Trap": np.maximum(_ps("fq_t_f"), _ps("fq_t_q")),
            "UnconstrainedQuantileConv_Euler": np.maximum(_ps("fq_e_f"), _ps("fq_e_q")),
            "UnconstrainedMomentConv_Trap": np.maximum(_ps("fm_t_f"), _ps("fm_t_m")),
            "UnconstrainedMomentConv_Euler": np.maximum(_ps("fm_e_f"), _ps("fm_e_m")),
            "UnconstrainedConv_ResOnly_Trap": _ps("rs_t"),
            "UnconstrainedConv_ResOnly_Euler": _ps("rs_e"),
        }
        k_tot = int(x_clean.shape[1])
        has_const = b.const_mask_ is not None and bool(np.any(b.const_mask_))
        const_ps = np.zeros((len(xc), k_tot), dtype=np.float64)
        if has_const and b.const_mask_ is not None:
            c_cols = x_clean[:, b.const_mask_]
            const_ps[:, b.const_mask_] = np.abs(c_cols - c_cols[0:1, :]) / b.const_sd_floor
        return {
            "bad": bad, "k_tot": k_tot, "state_idx": sp.state_idx_.copy(),
            "const_mask": None if b.const_mask_ is None else b.const_mask_.copy(),
            "has_const": has_const, "s_const": s_const, "const_ps": const_ps, "ps_state": ps_state,
        }


def _assemble_ctrl(cached: dict[str, Any], guard_mode: str, *, return_ps: bool = False) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    add_c = guard_mode == "ALL"
    s_const, bad, has_bad = cached["s_const"], cached["bad"], bool(np.any(cached["bad"]))
    arms, ps_out = {}, {}
    for arm in CTRL_ARMS:
        ps_s = cached["ps_state"][arm]
        sc = np.maximum(ps_s.max(axis=1), s_const) if add_c else ps_s.max(axis=1).copy()
        arms[arm] = np.where(bad, ALARM_SENTINEL, sc) if has_bad else sc
        if return_ps:
            full_ps = np.zeros((len(s_const), int(cached["k_tot"])), dtype=np.float64)
            full_ps[:, cached["state_idx"]] = ps_s
            if add_c and cached["has_const"] and cached["const_mask"] is not None:
                full_ps[:, cached["const_mask"]] = cached["const_ps"][:, cached["const_mask"]]
            ps_out[arm] = full_ps
    return arms, ps_out


def _paired_euler_vs_trap(df_stream: pd.DataFrame, metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    out = []
    rng = np.random.default_rng(42)
    for label, arm_e, arm_t in CTRL_PAIRS:
        pe = df_stream[df_stream["arm"] == arm_e].set_index("stream")
        pt = df_stream[df_stream["arm"] == arm_t].set_index("stream")
        common = sorted(set(pe.index) & set(pt.index))
        rec: dict[str, Any] = {"family": label, "arm_euler": arm_e, "arm_trap": arm_t, "n": len(common), "metrics": {}}
        for m in metrics:
            if m not in pe.columns:
                continue
            d = (pe.loc[common, m] - pt.loc[common, m]).to_numpy(dtype=np.float64)
            d = d[np.isfinite(d)]
            if len(d) == 0:
                continue
            boots = rng.choice(d, size=(4000, len(d)), replace=True).mean(axis=1)
            nz = d[np.abs(d) > 1e-12]
            rec["metrics"][m] = {
                "mean_euler": float(pe.loc[common, m].mean()),
                "mean_trap": float(pt.loc[common, m].mean()),
                "mean_delta_euler_minus_trap": float(np.mean(d)),
                "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                "wins": int(np.sum(d > 1e-9)),
                "losses": int(np.sum(d < -1e-9)),
                "wilcoxon_p": float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan"),
            }
        out.append(rec)
    return out


def run_hai_euler_control(cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.perf_counter()
    print(f"\n=== [EXP B-1] Explicit-Euler vs Trapezoidal Control on HAI 22.04 test2..4 (seeds={seeds}) ===", flush=True)
    bundle = _load_hai_bundle(cfg)
    sl, feat_cols, k_ch, tests, pooled_spec = int(bundle["sl"]), bundle["feat_cols"], int(bundle["k_ch"]), bundle["tests"], bundle["pooled_spec"]
    res_rows, loc_rows = [], []

    for sd in seeds:
        ts = time.perf_counter()
        ctrl = EulerVsTrapControlSuite(cfg, seed=sd, device=device).fit(bundle["fit_segs"])
        dt_fit, p_cnt = float(time.perf_counter() - ts), ctrl.param_counts
        assert ctrl.base.const_mask_ is not None
        const_set = {feat_cols[i] for i in np.flatnonzero(ctrl.base.const_mask_)}
        cal_c, hld_c = ctrl.score_cached(bundle["x_cal"]), ctrl.score_cached(bundle["x_hold"])
        te_c = {td["stem"]: ctrl.score_cached(td["x_raw"]) for td in tests}

        for gm in CTRL_GUARDS:
            cal_m, _ = _assemble_ctrl(cal_c, gm)
            hld_m, _ = _assemble_ctrl(hld_c, gm)
            te_m, te_ps_m = {}, {}
            for td in tests:
                am, pm = _assemble_ctrl(te_c[td["stem"]], gm, return_ps=True)
                te_m[td["stem"]] = {k: v[sl:] for k, v in am.items()}
                te_ps_m[td["stem"]] = {k: v[sl:] for k, v in pm.items()}
            for arm in CTRL_ARMS:
                extra = {"guard_mode": gm, "n_params": int(p_cnt[arm]), "fit_sec": dt_fit, **ctrl.fit_info_}
                for td in tests:
                    spec_f = {"cohort": "HAI-test234", "stream": td["stream"], "dataset": "HAI_22_04", "k_channels": k_ch, "y_tl": td["y_tl"], "segs": td["segs"]}
                    ev = _eval_with_ops(spec_f, sd, arm, cal_m[arm][sl:], hld_m[arm][sl:], te_m[td["stem"]][arm], extra)
                    res_rows.extend(ev)
                    loc_rows.extend(localize_hai_operational(td["stem"], arm, gm, sd, te_ps_m[td["stem"]][arm], te_m[td["stem"]][arm], float(ev[0]["tau"]), feat_cols, td["segs"], td["targets"], const_set))
                pooled_te = np.concatenate([te_m[td["stem"]][arm] for td in tests], axis=0)
                res_rows.extend(_eval_with_ops(pooled_spec, sd, arm, cal_m[arm][sl:], hld_m[arm][sl:], pooled_te, extra))
        print(f"[HAI-EULER] seed={sd} complete ({time.perf_counter()-ts:.1f}s; fit={dt_fit:.1f}s)", flush=True)
        del ctrl, cal_c, hld_c, te_c
        gc.collect()

    df_res = pd.DataFrame(dedupe_rows(res_rows, ("guard_mode", "stream", "seed", "arm", "rule")))
    df_loc = pd.DataFrame(dedupe_rows(loc_rows, ("guard_mode", "test_file", "attack_id", "arm", "seed")))
    atomic_write_csv(df_res, out_dir / "tnnls_r1_euler_control_hai234.csv")
    atomic_write_csv(df_loc, out_dir / "tnnls_r1_euler_control_hai234_loc.csv")

    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS) if c in df_res.columns]
    hai_sum: dict[str, Any] = {"seeds": seeds, "elapsed_sec": float(time.perf_counter() - t0), "guard_modes": {}}
    for gm in CTRL_GUARDS:
        sg, lg = df_res[df_res["guard_mode"] == gm], df_loc[df_loc["guard_mode"] == gm]
        rules_d = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub = sg[sg["rule"] == rule]
            pf = sub[sub["stream"] != "HAI_22_04:pooled_51"].groupby(["stream", "arm"], as_index=False)[present].mean()
            p51 = sub[sub["stream"] == "HAI_22_04:pooled_51"].groupby("arm", as_index=False)[present].mean()
            rules_d[rule] = {
                "pooled_51": p51.sort_values("vus_pr", ascending=False).to_dict("records"),
                "mean_of_3_files": pf.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
            }
        hai_sum["guard_modes"][gm] = {"rules": rules_d, "localization_51": summarize_operational_loc(lg, ("arm",))}
    return df_res, df_loc, hai_sum


def run_dev19_euler_control(cfg: dict[str, Any], seeds: list[int], device: torch.device, out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.perf_counter()
    streams = load_streams_19()
    print(f"\n=== [EXP B-2] Explicit-Euler vs Trapezoidal Control on Dev-19 (n={len(streams)}, seeds={seeds}) ===", flush=True)
    res_rows = []
    for idx, (ds, ch) in enumerate(streams, start=1):
        spec = _load_dev19_spec(ds, ch)
        sl, h_s = int(spec["align_slice"]), int(spec["h_s"])
        for sd in seeds:
            ts = time.perf_counter()
            ctrl = EulerVsTrapControlSuite(cfg, seed=sd, device=device).fit(spec["x_fit_segments"])
            dt_fit, p_cnt = float(time.perf_counter() - ts), ctrl.param_counts
            va_c, te_c = ctrl.score_cached(spec["x_va_raw"]), ctrl.score_cached(spec["x_te_raw"])
            for gm in CTRL_GUARDS:
                va_m, _ = _assemble_ctrl(va_c, gm)
                te_m, _ = _assemble_ctrl(te_c, gm)
                for arm in CTRL_ARMS:
                    extra = {"guard_mode": gm, "n_params": int(p_cnt[arm]), "fit_sec": dt_fit, **ctrl.fit_info_}
                    res_rows.extend(_eval_with_ops(spec, sd, arm, va_m[arm][sl:][:h_s], va_m[arm][sl:][h_s + S :], te_m[arm][sl:], extra))
            del ctrl, va_c, te_c
            gc.collect()
        print(f"[DEV19-EULER {idx:02d}/{len(streams)}] {ds}:{ch} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_res = pd.DataFrame(dedupe_rows(res_rows, ("guard_mode", "stream", "seed", "arm", "rule")))
    atomic_write_csv(df_res, out_dir / "tnnls_r1_euler_control_dev19.csv")

    present = [c for c in (*SUMMARY_METRICS, *OP_METRICS) if c in df_res.columns]
    dev_sum: dict[str, Any] = {"n_streams": len(streams), "seeds": seeds, "elapsed_sec": float(time.perf_counter() - t0), "guard_modes": {}}
    for gm in CTRL_GUARDS:
        sg = df_res[df_res["guard_mode"] == gm]
        df_s = sg.groupby(["stream", "dataset", "k_channels", "arm", "rule"], as_index=False)[present].mean()
        rules_d = {}
        for rule in cfg["protocol"]["threshold_rules"]:
            sub = df_s[df_s["rule"] == rule]
            rules_d[rule] = {
                "overall_stream_mean": sub.groupby("arm", as_index=False)[present].mean().sort_values("vus_pr", ascending=False).to_dict("records"),
                "paired_euler_minus_trap": _paired_euler_vs_trap(sub, ("vus_pr", "vus_roc", "pA@5", "pA@1", "event_recall", "f1", "hold_fpr", "test_fpr")),
            }
        dev_sum["guard_modes"][gm] = {"rules": rules_d}
    return df_res, dev_sum


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="IEEE TNNLS R1 Experiment B: Matched Explicit-Euler vs Trapezoidal Control.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--hai-seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--dev19-seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    cfg = load_and_verify_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    t_all = time.perf_counter()
    _, _, hai_sum = run_hai_euler_control(cfg, list(args.hai_seeds), device, args.out_dir)
    _, dev_sum = run_dev19_euler_control(cfg, list(args.dev19_seeds), device, args.out_dir)
    summary = {
        "experiment": "tnnls_r1_euler_vs_trapezoidal_control",
        "sha256_verified": _verify_locked_sources(cfg),
        "elapsed_sec": float(time.perf_counter() - t_all),
        "hai234": hai_sum,
        "dev19": dev_sum,
    }
    out_json = args.out_dir / "tnnls_r1_euler_control_summary.json"
    atomic_write_json(_sanitize_json(summary), out_json)
    print(f"[EXP B] DONE in {summary['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
