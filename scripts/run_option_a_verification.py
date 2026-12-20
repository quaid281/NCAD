#!/usr/bin/env python3
"""Option-A Pre-Emptive Verification for Centered BrenierFlow & HelmholtzFluid (RTX 5090).

Runs Suite 1 (`archive118`, `holdout131`, 3 seeds), Suite 2 (`dev19` ablations, 3 seeds),
and Suite 3 (Synthetic Probes A & B, K=9, 5 seeds) under the exact 5-block chronological protocol.
"""

from __future__ import annotations

import argparse, gc, glob, math, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` / `src.data` BEFORE `scripts.tnnls_revision`.
from src.data.data_loader import DataLoader
from src.models.fluid_ad import BrenierFlowAD, SpectralNSOperatorAD, TailMatchedUnion, extract_classical_spectral_h1, score_split_blocks
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS, TRAIL_LEN, TRAIN_EPOCHS, TRAIN_PATIENCE,
    _stride_cap, compute_safe_scaler, rms_norm, slice_post_blocks, slice_trailing, train_fluid_model,
)
from src.models.fluid_ad.helmholtz_fluid_net import LAGS_DEFAULT as HELMHOLTZ_LAGS

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import S, W, load_stream
from scripts.run_spectral_ns_centered_baselines import (
    CenteredBrenierFlowAD, CenteredHelmholtzFluidNet, ConvMLPAE, _center_window, _count_params, _stream_rule_table,
)
from scripts.run_spectral_ns_envelope_probes import (
    K_CHANNELS, POST_HORIZON, RAMP_LENS, STEP_AMPS, T_TRAIN_NOM, TAU0_GRID,
    _make_probe_a_streams, _settling_time, generate_nominal_telemetry,
)
from scripts.run_spectral_ns_round2_core import _discover_streams, _slice_post_views
from scripts.tnnls_revision.common_eval import _rate_threshold, _series, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_REAL, SEEDS_PROBE, LAGS_148 = (42, 123, 456), (42, 123, 456, 7, 2024), (1, 4, 8)
SHOCK_ONLY_CFG: dict[str, Any] = {"fusion": "max", "use_clamp": True, "mode": "shock_only"}
ZERO_PARAM_MODELS = ("Centered_CompFlux_ZeroPred", "Centered_MultiLagDiff_ZeroPred", "Centered_MultiLagDiff148_ZeroPred")
CORE_MODELS = (*ZERO_PARAM_MODELS, "Centered_BrenierFlow", "Centered_Brenier_TailOnly", "Centered_HelmholtzFluid", "Centered_AE", "Centered_AE_CompFlux")
DEV19_ABLATIONS = ("Brenier_NoAntithetic", "Brenier_SingleTau", "Brenier_CausalPrefix48Center", "Helmholtz_NoDissipation", "Helmholtz_NoSkewJ", "Helmholtz_PlainMLP")
PROBE_MODELS = (
    "Centered_BrenierFlow", "Centered_Brenier_TailOnly", "Centered_HelmholtzFluid",
    "Centered_CompFlux_ZeroPred", "Centered_MultiLagDiff_ZeroPred", "Centered_MultiLagDiff148_ZeroPred",
    "Centered_AE_CompFlux", "Centered_AE", "Classical_SpectralH1_ShockOnly", "SpectralNS_ShockOnly", "BrenierFlow_ShockOnly",
)
FOCAL_MODELS = ("Centered_BrenierFlow", "Centered_HelmholtzFluid")
COMPARATOR_MODELS = (
    "Centered_CompFlux_ZeroPred", "Centered_MultiLagDiff_ZeroPred", "Centered_MultiLagDiff148_ZeroPred",
    "Centered_ZeroPred", "Centered_AE", "Centered_AE_CompFlux", "Centered_Brenier_TailOnly",
    "SpectralNS_ShockOnly", "FluidFlow_RelTrans", "NCAD", "CATCH", "TimesNet",
    "Classical_SpectralH1_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly",
    "Centered_CATCH", "Centered_TimesNet", "MeanSub_Linear", "PCA-LinPred-LN",
)


def _pack_shock(arr: np.ndarray) -> dict[str, np.ndarray]:
    return {"shock": arr, "state": np.zeros_like(arr)}


def _comparative_flux(e_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact BrenierFlowAD comparative flux returning `(shock_compflux, e_tail)`."""
    s_len = e_step.shape[1]
    tail_n = min(8, max(1, s_len // 4))
    prev_n = max(1, s_len - 2 * tail_n)
    e_tail, e_prev = e_step[:, -tail_n:].mean(dim=1), e_step[:, :prev_n].mean(dim=1)
    return F.softplus(torch.log((e_tail + 1e-4) / (e_prev + 1e-4))) * e_tail, e_tail


def _active_lags(s_len: int, lags: tuple[int, ...]) -> tuple[int, ...]:
    valid = tuple(d for d in lags if d < s_len)
    return valid if valid else (1,)


def _prep_train_data(sp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
    val_src = sp["val_mon_w"] if len(sp["val_mon_w"]) > 0 else sp["tr_w"][-max(1, len(sp["tr_w"]) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)
    return tr_sub, val_sub, mean_tr, std_tr


@torch.inference_mode()
def _fit_multilag_whitener(
    tr_sub: np.ndarray, mean_tr: np.ndarray, std_tr: np.ndarray, lags: tuple[int, ...], device: torch.device, batch_size: int = 512
) -> torch.Tensor:
    """Fit per-lag diagonal RMS scale strictly on nominal `X_fit` (matches `HelmholtzFluidNet`)."""
    k_ch = int(tr_sub.shape[-1])
    mu = torch.as_tensor(mean_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    sd = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    act = _active_lags(int(tr_sub.shape[1]), lags)
    sum_sq = [torch.zeros(k_ch, device=device, dtype=torch.float64) for _ in act]
    cnt = [0] * len(act)
    for i in range(0, len(tr_sub), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size], dtype=np.float32)).to(device)
        x_osc = _center_window((xb - mu) / sd)
        for li, d in enumerate(act):
            rt = ((x_osc[:, d:, :] - x_osc[:, :-d, :]) / float(d))[:, -min(16, x_osc.shape[1] - d) :, :].to(torch.float64)
            sum_sq[li] += torch.sum(rt ** 2, dim=(0, 1))
            cnt[li] += int(rt.shape[0] * rt.shape[1])
    return torch.stack(
        [torch.sqrt(sum_sq[li] / float(max(cnt[li], 1))).clamp(min=0.05).to(torch.float32).view(1, 1, k_ch) for li in range(len(act))],
        dim=0,
    )


@torch.inference_mode()
def _score_zero_param_windows(
    win_v: np.ndarray, mean_tr: np.ndarray, std_tr: np.ndarray, scale_hlm: torch.Tensor, scale_148: torch.Tensor,
    device: torch.device, batch_size: int = 2048,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute all 3 zero-parameter centered controls in one batched GPU pass."""
    if len(win_v) == 0:
        return {m: _pack_shock(np.empty(0, dtype=np.float32)) for m in ZERO_PARAM_MODELS}
    k_ch = int(win_v.shape[-1])
    mu = torch.as_tensor(mean_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    sd = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, k_ch)
    lags_hlm, lags_148 = _active_lags(int(win_v.shape[1]), HELMHOLTZ_LAGS), _active_lags(int(win_v.shape[1]), LAGS_148)
    bufs: dict[str, list[np.ndarray]] = {m: [] for m in ZERO_PARAM_MODELS}
    for i in range(0, len(win_v), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(win_v[i : i + batch_size], dtype=np.float32)).to(device)
        x_osc = _center_window((xb - mu) / sd)
        bufs["Centered_CompFlux_ZeroPred"].append(_comparative_flux(rms_norm(x_osc, dim=-1))[0].cpu().numpy().astype(np.float32))
        for m_name, act_lags, sc_t in (("Centered_MultiLagDiff_ZeroPred", lags_hlm, scale_hlm), ("Centered_MultiLagDiff148_ZeroPred", lags_148, scale_148)):
            parts = [
                rms_norm(((x_osc[:, d:, :] - x_osc[:, :-d, :]) / float(d)) / sc_t[li], dim=-1)[:, -min(4, x_osc.shape[1] - d) :].mean(dim=1)
                for li, d in enumerate(act_lags)
            ]
            bufs[m_name].append(torch.stack(parts, dim=0).mean(dim=0).cpu().numpy().astype(np.float32))
    return {m: _pack_shock(np.concatenate(bufs[m], axis=0)) for m in ZERO_PARAM_MODELS}


class AblatedCenteredBrenierFlowAD(CenteredBrenierFlowAD):
    """Centered BrenierFlowAD supporting antithetic, quadrature-tau, and prefix-48 centering ablations."""

    def __init__(
        self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 48,
        antithetic: bool = True, quad_taus: tuple[float, ...] = (0.20, 0.50), prefix_center: bool = False,
    ) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model)
        self.antithetic, self.quad_taus, self.prefix_center = bool(antithetic), tuple(float(t) for t in quad_taus), bool(prefix_center)

    def _center_norm(self, x_cur: torch.Tensor) -> torch.Tensor:
        x_norm = (x_cur - self.orig_mean) / self.orig_std
        if not self.prefix_center:
            return _center_window(x_norm)
        prev_n = max(1, x_norm.shape[1] - 2 * min(8, max(1, x_norm.shape[1] // 4)))
        return x_norm - x_norm[:, :prev_n, :].mean(dim=1, keepdim=True)

    def _antithetic_quadrature_residuals(self, x_cur: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        x0 = self._center_norm(x_cur)
        bsz, s_len, _ = x0.shape
        eps = self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)
        signs = (1.0, -1.0) if self.antithetic else (1.0,)
        xs_in, taus_in, targets = [], [], []
        for tau_f in self.quad_taus:
            for sgn in signs:
                e_s = sgn * eps
                xs_in.append((1.0 - tau_f) * x0 + tau_f * e_s)
                taus_in.append(torch.full((bsz,), tau_f, device=x0.device, dtype=x0.dtype))
                targets.append(e_s - x0)
        v_all = self.velocity(torch.cat(xs_in, dim=0), torch.cat(taus_in, dim=0))
        v_mse = F.mse_loss(v_all, torch.cat(targets, dim=0))
        chunks = v_all.chunk(len(signs) * len(self.quad_taus), dim=0)
        res_list = [
            0.5 * ((xs_in[2 * qi] - tau_f * chunks[2 * qi]) + (xs_in[2 * qi + 1] - tau_f * chunks[2 * qi + 1])) - x0
            if self.antithetic else (xs_in[qi] - tau_f * chunks[qi]) - x0
            for qi, tau_f in enumerate(self.quad_taus)
        ]
        return res_list, v_mse


class AblatedCenteredHelmholtzFluidNet(CenteredHelmholtzFluidNet):
    """Centered HelmholtzFluidNet ablating D=0 (NoDissipation), J=0 (NoSkewJ), or PlainMLP ODE."""

    def __init__(self, k_ch: int, ablation: str) -> None:
        super().__init__(k_ch=k_ch)
        if ablation not in ("no_dissipation", "no_skew_j", "plain_mlp"):
            raise ValueError(f"Unsupported Helmholtz ablation '{ablation}'.")
        self.ablation = ablation
        if ablation == "no_dissipation":
            del self.d_diag_raw, self.d_factor
        elif ablation == "no_skew_j":
            del self.j_raw
        else:
            for attr in ("mu_z", "q_diag_raw", "q_factor", "w_phi", "b_phi", "a_phi_raw", "d_diag_raw", "d_factor", "j_raw"):
                delattr(self, attr)
            # Capacity-matched 2-layer MLP (1,690 params vs 1,672 Helmholtz potential+operator params)
            self.vel_mlp = nn.Sequential(nn.Linear(self.d_lat, 34), nn.SiLU(), nn.Linear(34, self.d_lat))

    def fluid_velocity(self, z: torch.Tensor) -> torch.Tensor:
        if self.ablation == "no_dissipation":
            return self.grad_phi(z) @ self.circulation_matrix().T
        if self.ablation == "no_skew_j":
            return self.grad_phi(z) @ (-self.damping_matrix()).T
        return self.vel_mlp(z)

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        if self.ablation != "plain_mlp":
            return super().compute_loss(x_cur, rng=rng)
        x_norm = self._center_norm(x_cur)
        z = self.encode(x_norm)
        eps_r = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
        f_res = self._forcing_residuals(z)
        return F.mse_loss(self.decode(z + 0.15 * eps_r), x_norm) + 0.5 * sum(torch.mean(r ** 2) for r in f_res) / float(len(f_res))

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.ablation != "plain_mlp":
            return super().extract_observables(x_cur)
        x_norm = self._center_norm(x_cur)
        z = self.encode(x_norm)
        sh_parts, full_parts = [], []
        for li, r in enumerate(self._forcing_residuals(z)):
            f_step = rms_norm(r / self.force_scale[li], dim=-1)
            sh_parts.append(f_step[:, -min(4, f_step.shape[1]) :].mean(dim=1))
            full_parts.append(f_step.mean(dim=1))
        t32 = min(32, z.shape[1])
        e_rec = rms_norm(self.decode(z[:, -t32:, :]) - x_norm[:, -t32:, :], dim=-1).mean(dim=1)
        return {"shock": torch.stack(sh_parts, dim=0).mean(dim=0), "state": 0.5 * (torch.stack(full_parts, dim=0).mean(dim=0) + e_rec)}


@torch.inference_mode()
def _extract_pair(
    model: nn.Module, kind: str, windows: np.ndarray, device: torch.device, batch_size: int = 2048
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Single batched forward pass returning `(primary_obs, secondary_obs)` for Brenier or AE pairs."""
    if len(windows) == 0:
        empty = _pack_shock(np.empty(0, dtype=np.float32))
        return empty, empty
    model.eval()
    a_buf, b_buf = [], []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size], dtype=np.float32)).to(device)
        if kind == "brenier":
            res_list, _ = model._antithetic_quadrature_residuals(xb)  # type: ignore[operator]
            sh_cf, e_tail = _comparative_flux(torch.stack([rms_norm(r, dim=-1) for r in res_list], dim=0).mean(dim=0))
            a_buf.append(sh_cf.cpu().numpy().astype(np.float32))
            b_buf.append(e_tail.cpu().numpy().astype(np.float32))
        else:
            tgt = model._prep(xb)  # type: ignore[operator]
            sh_cf, e_tail = _comparative_flux(rms_norm(model._forward_ae(tgt) - tgt, dim=-1))  # type: ignore[operator]
            a_buf.append(e_tail.cpu().numpy().astype(np.float32))
            b_buf.append(sh_cf.cpu().numpy().astype(np.float32))
    return _pack_shock(np.concatenate(a_buf, axis=0)), _pack_shock(np.concatenate(b_buf, axis=0))


@torch.inference_mode()
def _extract_single(model: nn.Module, windows: np.ndarray, device: torch.device, batch_size: int = 2048) -> dict[str, np.ndarray]:
    if len(windows) == 0:
        return _pack_shock(np.empty(0, dtype=np.float32))
    model.eval()
    buf = [
        model.extract_observables(torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size], dtype=np.float32)).to(device))["shock"].cpu().numpy().astype(np.float32)  # type: ignore[operator]
        for i in range(0, len(windows), batch_size)
    ]
    return _pack_shock(np.concatenate(buf, axis=0))


def _fit_neural(
    model: nn.Module, tr_sub: np.ndarray, val_sub: np.ndarray, mean_tr: np.ndarray, std_tr: np.ndarray, seed: int, device: torch.device
) -> tuple[nn.Module, int]:
    model = model.to(device)
    model.set_scaler(mean_tr, std_tr)  # type: ignore[operator]
    n_p = _count_params(model)
    train_fluid_model(model, tr_sub, val_sub, seed=int(seed), device=device, epochs=TRAIN_EPOCHS, patience=TRAIN_PATIENCE)
    if isinstance(model, CenteredHelmholtzFluidNet):
        model.fit_forcing_whitener(tr_sub, device=device)
    return model, n_p


def _build_dev_ablation(name: str, k_ch: int, s_len: int) -> nn.Module:
    return {
        "Brenier_NoAntithetic": lambda: AblatedCenteredBrenierFlowAD(k_ch, s_len=s_len, antithetic=False),
        "Brenier_SingleTau": lambda: AblatedCenteredBrenierFlowAD(k_ch, s_len=s_len, quad_taus=(0.35,)),
        "Brenier_CausalPrefix48Center": lambda: AblatedCenteredBrenierFlowAD(k_ch, s_len=s_len, prefix_center=True),
        "Helmholtz_NoDissipation": lambda: AblatedCenteredHelmholtzFluidNet(k_ch, "no_dissipation"),
        "Helmholtz_NoSkewJ": lambda: AblatedCenteredHelmholtzFluidNet(k_ch, "no_skew_j"),
        "Helmholtz_PlainMLP": lambda: AblatedCenteredHelmholtzFluidNet(k_ch, "plain_mlp"),
    }[name]()


def verify_invariance_and_leakage(device: torch.device) -> dict[str, float]:
    """Verify +15 sigma offset invariance (<= 1e-5), bit-exact scorer match, and zero prefix-48 leakage."""
    rng, k_ch = np.random.default_rng(42), 9
    x_tr = rng.standard_normal((64, TRAIL_LEN, k_ch)).astype(np.float32)
    x_ev = rng.standard_normal((16, TRAIL_LEN, k_ch)).astype(np.float32)
    off_het = (15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32)
    off_uni = np.full((1, 1, k_ch), 15.0, dtype=np.float32)
    mu, sd = compute_safe_scaler(x_tr)

    diffs: dict[str, float] = {}
    sc_hlm = _fit_multilag_whitener(x_tr, mu, sd, HELMHOLTZ_LAGS, device)
    sc_148 = _fit_multilag_whitener(x_tr, mu, sd, LAGS_148, device)
    z0 = _score_zero_param_windows(x_ev, mu, sd, sc_hlm, sc_148, device)
    z1 = _score_zero_param_windows(x_ev + off_uni, mu, sd, sc_hlm, sc_148, device)
    z2 = _score_zero_param_windows(x_ev + off_het, mu, sd, sc_hlm, sc_148, device)
    for m in ZERO_PARAM_MODELS:
        diffs[m] = float(max(np.max(np.abs(z0[m]["shock"] - z1[m]["shock"])), np.max(np.abs(z0[m]["shock"] - z2[m]["shock"]))))

    for kind, (na, nb), mod in (("brenier", ("Centered_BrenierFlow", "Centered_Brenier_TailOnly"), CenteredBrenierFlowAD(k_ch, s_len=TRAIL_LEN)), ("ae", ("Centered_AE", "Centered_AE_CompFlux"), ConvMLPAE(k_ch, s_len=TRAIL_LEN, center_dc=True))):
        torch.manual_seed(42)
        mod = mod.to(device).eval()
        mod.set_scaler(mu, sd)  # type: ignore[operator]
        p0a, p0b = _extract_pair(mod, kind, x_ev, device)
        assert float(np.max(np.abs(p0a["shock"] - _extract_single(mod, x_ev, device)["shock"]))) == 0.0
        p1a, p1b = _extract_pair(mod, kind, x_ev + off_het, device)
        diffs[na], diffs[nb] = float(np.max(np.abs(p0a["shock"] - p1a["shock"]))), float(np.max(np.abs(p0b["shock"] - p1b["shock"])))

    for name in ("Centered_HelmholtzFluid", *DEV19_ABLATIONS):
        torch.manual_seed(42)
        mod = (CenteredHelmholtzFluidNet(k_ch) if name == "Centered_HelmholtzFluid" else _build_dev_ablation(name, k_ch, TRAIL_LEN)).to(device).eval()
        mod.set_scaler(mu, sd)  # type: ignore[operator]
        diffs[name] = float(np.max(np.abs(_extract_single(mod, x_ev, device)["shock"] - _extract_single(mod, x_ev + off_het, device)["shock"])))

    m_pref = AblatedCenteredBrenierFlowAD(k_ch, prefix_center=True).to(device).eval()
    m_pref.set_scaler(mu, sd)
    with torch.inference_mode():
        tb = torch.from_numpy(x_ev).to(device)
        tp = tb.clone()
        tp[:, -8:, :] += 10.0
        e0 = torch.stack([rms_norm(r, dim=-1) for r in m_pref._antithetic_quadrature_residuals(tb)[0]], dim=0).mean(dim=0)[:, :48]
        e1 = torch.stack([rms_norm(r, dim=-1) for r in m_pref._antithetic_quadrature_residuals(tp)[0]], dim=0).mean(dim=0)[:, :48]
        diffs["prefix48_tail10_eprev_leak"] = float(torch.max(torch.abs(e0 - e1)).item())
    if diffs["prefix48_tail10_eprev_leak"] != 0.0:
        raise AssertionError(f"Prefix-48 leakage detected: {diffs['prefix48_tail10_eprev_leak']:.3e}")
    for name, d in diffs.items():
        if name != "prefix48_tail10_eprev_leak" and (not math.isfinite(d) or d > 1e-5):
            raise AssertionError(f"+15 sigma shift-invariance violation for {name}: {d:.3e}")
    return diffs


def _record_model(
    name: str, obs: dict[str, dict[str, np.ndarray]], n_cal_w: int, sp: dict[str, Any], ds: str, ch: str,
    k_ch: int, t_nom: int, sd: int, n_params: int, seed_dt: float, y: np.ndarray, cache: dict[str, Any], rows: list[dict[str, Any]],
) -> None:
    sc = TailMatchedUnion(**SHOCK_ONLY_CFG).fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    va_s, te_s = score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)
    if not (np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))):
        raise RuntimeError(f"Non-finite anomaly scores for {name} on {ds}:{ch} seed={sd}.")
    v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"], cache["segs"], cache["has_both"] = y_tl, segs, bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01)) if cache["has_both"] else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
    meta = {
        "dataset": str(ds), "channel": str(ch), "k_channels": int(k_ch), "t_nom": int(t_nom),
        "seed": int(sd), "n_cal": float(len(sp["va_w"]) // 2), "n_params": int(n_params),
        "seed_time_s": float(seed_dt), "exact_pauc_05": float(ep["exact_pauc_05"]), "exact_pauc_01": float(ep["exact_pauc_01"]),
    }
    eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_real_suite(
    suite: str, streams: list[tuple[str, str]], seeds: tuple[int, ...], out_csv: Path, batch_size: int, resume: bool, device: torch.device
) -> pd.DataFrame:
    expected = (*CORE_MODELS, *DEV19_ABLATIONS) if suite == "dev19" else CORE_MODELS
    rows: list[dict[str, Any]] = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if (resume and out_csv.exists()) else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), m) in done for sd in seeds for m in expected):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        tr_sub, val_sub, mean_tr, std_tr = _prep_train_data(sp)
        splits, n_cal_w = _slice_post_views(sp["post_w"], sp["te_w"], sp, TRAIL_LEN)
        s_len, cache = int(tr_sub.shape[1]), {}

        if any((str(ds), str(ch), int(sd), m) not in done for sd in seeds for m in ZERO_PARAM_MODELS):
            ts_z = time.perf_counter()
            sc_hlm = _fit_multilag_whitener(tr_sub, mean_tr, std_tr, HELMHOLTZ_LAGS, device)
            sc_148 = _fit_multilag_whitener(tr_sub, mean_tr, std_tr, LAGS_148, device)
            z_obs: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in ZERO_PARAM_MODELS}
            for sp_k, win_v in splits.items():
                per_m = _score_zero_param_windows(win_v, mean_tr, std_tr, sc_hlm, sc_148, device, batch_size=max(batch_size, 2048))
                for m in ZERO_PARAM_MODELS:
                    z_obs[m][sp_k] = per_m[m]
            dt_z = float(time.perf_counter() - ts_z) / float(len(ZERO_PARAM_MODELS))
            for sd in seeds:
                for m in ZERO_PARAM_MODELS:
                    if (str(ds), str(ch), int(sd), m) not in done:
                        _record_model(m, z_obs[m], n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), 0, dt_z, y, cache, rows)
                        done.add((str(ds), str(ch), int(sd), m))
            del z_obs

        for sd in seeds:
            for (m_a, m_b), kind, ctor in (
                (("Centered_BrenierFlow", "Centered_Brenier_TailOnly"), "brenier", lambda: CenteredBrenierFlowAD(k_ch, s_len=s_len)),
                (("Centered_AE", "Centered_AE_CompFlux"), "ae", lambda: ConvMLPAE(k_ch, s_len=s_len, center_dc=True)),
            ):
                if any((str(ds), str(ch), int(sd), m) not in done for m in (m_a, m_b)):
                    ts = time.perf_counter()
                    torch.manual_seed(int(sd))
                    mod, n_p = _fit_neural(ctor(), tr_sub, val_sub, mean_tr, std_tr, int(sd), device)
                    ob_a, ob_b = {}, {}
                    for sp_k, win_v in splits.items():
                        ob_a[sp_k], ob_b[sp_k] = _extract_pair(mod, kind, win_v, device, batch_size=batch_size)
                    dt = float(time.perf_counter() - ts)
                    for m, ob in ((m_a, ob_a), (m_b, ob_b)):
                        if (str(ds), str(ch), int(sd), m) not in done:
                            _record_model(m, ob, n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), n_p, dt, y, cache, rows)
                            done.add((str(ds), str(ch), int(sd), m))
                    del mod, ob_a, ob_b

            for m in (("Centered_HelmholtzFluid", *DEV19_ABLATIONS) if suite == "dev19" else ("Centered_HelmholtzFluid",)):
                if (str(ds), str(ch), int(sd), m) in done:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                base_mod = CenteredHelmholtzFluidNet(k_ch) if m == "Centered_HelmholtzFluid" else _build_dev_ablation(m, k_ch, s_len)
                mod, n_p = _fit_neural(base_mod, tr_sub, val_sub, mean_tr, std_tr, int(sd), device)
                obs = {sp_k: _extract_single(mod, win_v, device, batch_size=batch_size) for sp_k, win_v in splits.items()}
                _record_model(m, obs, n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), n_p, float(time.perf_counter() - ts), y, cache, rows)
                done.add((str(ds), str(ch), int(sd), m))
                del mod, obs

        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[OPT-A {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)
    return pd.DataFrame(rows)


def _load_suite_with_refs(suite: str, new_csv: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    df_new = pd.read_csv(new_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    new_models, frames, loaded = set(df_new["model"].unique().tolist()), [df_new], []

    ref_specs: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
        "dev19": (("reports/spectralns_round2_dev19.csv", ("Centered_ZeroPred", "Classical_SpectralH1_ShockOnly")), ("reports/fluid_ad_v4_dev19_ablation.csv", ("SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly")), ("reports/fluid_sota_dev19.csv", ("FluidFlow_RelTrans",)), ("reports/candidates_dev19_bakeoff.csv", ("CATCH", "TimesNet")), ("reports/spectralns_factorial_dev19.csv", ("Centered_CATCH", "Centered_TimesNet"))),
        "archive118": (("reports/spectralns_round2_arch118.csv", ("Centered_ZeroPred", "Classical_SpectralH1_ShockOnly", "MeanSub_Linear")), ("reports/fluid_ad_arch118.csv", ("SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly")), ("reports/fluid_sota_arch118_shard*.csv", ("FluidFlow_RelTrans",)), ("reports/r6_external_shard*.csv", ("NCAD", "TimesNet", "PCA-LinPred-LN")), ("reports/r7_recent_ext_shard*.csv", ("CATCH",)), ("reports/spectralns_factorial_arch118.csv", ("Centered_CATCH", "Centered_TimesNet"))),
        "holdout131": (("reports/spectralns_round2_holdout131.csv", ("Centered_ZeroPred", "Classical_SpectralH1_ShockOnly", "MeanSub_Linear")), ("reports/fluid_ad_holdout131.csv", ("SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly")), ("reports/fluid_sota_holdout131_shard*.csv", ("FluidFlow_RelTrans",)), ("reports/r8_prospective_ext_shard*.csv", ("CATCH", "NCAD", "PCA-LinPred-LN"))),
    }
    for pat, keep in ref_specs[suite]:
        keep_eff = tuple(m for m in keep if m not in new_models)
        paths = sorted(glob.glob(str(ROOT / pat))) if "*" in pat else ([str(ROOT / pat)] if (ROOT / pat).exists() else [])
        if keep_eff and paths:
            ref = pd.concat([pd.read_csv(p, dtype={"dataset": str, "channel": str}) for p in paths], ignore_index=True)
            sub = ref[ref["model"].isin(keep_eff)].copy()
            if not sub.empty:
                frames.append(sub)
                loaded.append(pat)

    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    new_streams = set(df_new["stream"].unique().tolist())
    df = df[df["stream"].isin(new_streams)].copy()

    xcheck: dict[str, Any] = {}
    fact_p = ROOT / "reports" / f"spectralns_factorial_{'dev19' if suite == 'dev19' else 'arch118'}.csv"
    if suite in ("dev19", "archive118") and fact_p.exists():
        f_df = pd.read_csv(fact_p, dtype={"dataset": str, "channel": str})
        f_df["stream"] = f_df["dataset"] + ":" + f_df["channel"]
        for m in ("Centered_BrenierFlow", "Centered_HelmholtzFluid", "Centered_AE"):
            a = df_new[(df_new["model"] == m) & (df_new["rule"] == "cal0.005")].groupby("stream")["pauc_er_05"].mean()
            b = f_df[(f_df["model"] == m) & (f_df["rule"] == "cal0.005")].groupby("stream")["pauc_er_05"].mean()
            common = a.index.intersection(b.index)
            if len(common) > 0:
                xcheck[m] = {"n_streams": int(len(common)), "option_a": float(a.loc[common].mean()), "factorial": float(b.loc[common].mean()), "delta": float(a.loc[common].mean() - b.loc[common].mean())}

    return df, {
        "n_streams": int(len(new_streams)), "loaded_sources": loaded,
        "models_n_streams_cal005": df[df["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict(),
        "factorial_crosscheck": xcheck,
    }


def _paired_tests(s_avg: pd.DataFrame, focals: tuple[str, ...], comparators: list[str], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for focal in focals:
        f_df = s_avg[s_avg["model"] == focal].set_index("stream")
        if f_df.empty:
            continue
        for col in metrics:
            if col not in f_df.columns:
                continue
            raw: list[dict[str, Any]] = []
            for comp in comparators:
                if comp == focal:
                    continue
                c_df = s_avg[s_avg["model"] == comp].set_index("stream")
                common = f_df.index.intersection(c_df.index)
                if len(common) < 2 or col not in c_df.columns:
                    continue
                a, b, ds = f_df.loc[common, col].to_numpy(float), c_df.loc[common, col].to_numpy(float), f_df.loc[common, "dataset"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                a, b, ds = a[ok], b[ok], ds[ok]
                if len(a) < 2:
                    continue
                diff = a - b
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
                p_cl, cl_lo, cl_hi = _cluster_stats(diff, ds, n_boot=4000, seed=42)
                raw.append({
                    "focal": focal, "comparator": comp, "metric": col, "n_streams": int(len(a)),
                    "focal_mean": float(np.mean(a)), "comp_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)),
                    "ci95_low": lo, "ci95_high": hi, "cluster_ci_low": cl_lo, "cluster_ci_high": cl_hi,
                    "p_wilcoxon": pval, "p_cluster": p_cl,
                })
            for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
                r["p_bh"] = float(pb)
            rows.extend(raw)
    return rows


def summarize_real_suite(suite: str, out_csv: Path, out_json: Path, seeds: tuple[int, ...], device: torch.device) -> None:
    df, loader_meta = _load_suite_with_refs(suite, out_csv)
    m_cols = [
        "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall",
        "er_excess_perm", "f1", "precision", "recall", "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params", "seed_time_s",
    ]
    c_metrics = ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr")
    payload: dict[str, Any] = {
        "meta": {"suite": suite, "seeds": list(seeds), "n_boot": 4000, "helmholtz_lags": list(HELMHOLTZ_LAGS),
                 "device": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else "cpu"},
        "loader_meta": loader_meta, "rules": {}, "contrasts": {}, "decomposition_contrasts": {}, "per_dataset": {}, "macro_dataset": {},
    }
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df, rule)
        if s_avg.empty:
            continue
        tbl = s_avg.groupby("model", as_index=False)[[c for c in m_cols if c in s_avg.columns]].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        sort_col = "pauc_er_05" if (rule in ("cal0.005", "SPOT") and tbl["pauc_er_05"].notna().any()) else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")
        present_m = set(tbl["model"])
        all_comps = [m for m in (*COMPARATOR_MODELS, *DEV19_ABLATIONS, *FOCAL_MODELS) if m in present_m]
        payload["contrasts"][rule] = _paired_tests(s_avg, FOCAL_MODELS, all_comps, c_metrics)
        payload["decomposition_contrasts"][rule] = (
            _paired_tests(s_avg, ("Centered_AE_CompFlux",), ["Centered_AE", "Centered_CompFlux_ZeroPred", "Centered_ZeroPred"], c_metrics)
            + _paired_tests(s_avg, ("Centered_Brenier_TailOnly",), ["Centered_AE", "Centered_ZeroPred", "Centered_CompFlux_ZeroPred"], c_metrics)
            + _paired_tests(s_avg, ("Centered_CompFlux_ZeroPred",), ["Centered_ZeroPred", "Classical_SpectralH1_ShockOnly"], c_metrics)
        )
        per_ds, macro = _dataset_breakdown(s_avg, sorted(present_m))
        payload["per_dataset"][rule], payload["macro_dataset"][rule] = per_ds.to_dict("records"), macro.to_dict("records")

        if rule in ("cal0.005", "SPOT", "posthoc_f01"):
            show = [c for c in ("model", "n_streams", "n_params", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr") if c in tbl.columns]
            print(f"\n=== {suite.upper()} ({rule}) ===")
            print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
        if rule == "cal0.005" and payload["contrasts"][rule]:
            cdf = pd.DataFrame(payload["contrasts"][rule])
            sub_c = cdf[cdf["metric"].isin(["pauc_er_05", "pauc_er_01", "test_fpr", "er_excess_perm"])][
                ["focal", "comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh", "p_cluster"]
            ]
            print(f"\n=== {suite.upper()} KEY PAIRED CONTRASTS (cal0.005) ===")
            print(sub_c.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    atomic_write_json(payload, out_json)
    print(f"\nSaved summary JSON -> {out_json}", flush=True)


class OptionAProbeBundle:
    """Frozen per-seed detector bundle for Suite 3 Synthetic Probes A & B (K=9)."""

    def __init__(self, seed: int, device: torch.device) -> None:
        self.seed, self.device = int(seed), device
        train_nom = generate_nominal_telemetry(T_TRAIN_NOM, seed=seed * 100 + 1)
        self.sp = _split_nominal_5block_post(train_nom, generate_nominal_telemetry(W + 64, seed=seed * 100 + 2))
        n_fit = (len(train_nom) - int(len(train_nom) * 0.35)) - max(416, int(len(train_nom) * 0.22))
        tr64 = train_nom[:n_fit].astype(np.float64, copy=False)
        self.pre_mu, sd_arr = tr64.mean(0), tr64.std(0)
        self.pre_sc = np.where(sd_arr < 1e-8, 1.0, np.maximum(sd_arr, 0.01))

        tr_sub, val_sub, self.mean_tr, self.std_tr = _prep_train_data(self.sp)
        splits, self.n_cal_w = slice_post_blocks(self.sp["post_w"], self.sp["te_w"], self.sp, TRAIL_LEN)
        self.sc_hlm = _fit_multilag_whitener(tr_sub, self.mean_tr, self.std_tr, HELMHOLTZ_LAGS, device)
        self.sc_148 = _fit_multilag_whitener(tr_sub, self.mean_tr, self.std_tr, LAGS_148, device)
        self.models: dict[str, nn.Module] = {}
        self.n_params: dict[str, int] = {m: 0 for m in PROBE_MODELS}
        for key, (m_a, m_b), ctor in (
            ("cbre", ("Centered_BrenierFlow", "Centered_Brenier_TailOnly"), lambda: CenteredBrenierFlowAD(K_CHANNELS, s_len=TRAIL_LEN)),
            ("cae", ("Centered_AE", "Centered_AE_CompFlux"), lambda: ConvMLPAE(K_CHANNELS, s_len=TRAIL_LEN, center_dc=True)),
        ):
            torch.manual_seed(self.seed)
            mod, n_p = _fit_neural(ctor(), tr_sub, val_sub, self.mean_tr, self.std_tr, self.seed, device)
            self.models[key], self.n_params[m_a], self.n_params[m_b] = mod, n_p, n_p
        for key, arm, ctor in (
            ("chlm", "Centered_HelmholtzFluid", lambda: CenteredHelmholtzFluidNet(K_CHANNELS)),
            ("sns", "SpectralNS_ShockOnly", lambda: SpectralNSOperatorAD(K_CHANNELS, s_len=TRAIL_LEN)),
            ("ubre", "BrenierFlow_ShockOnly", lambda: BrenierFlowAD(K_CHANNELS, s_len=TRAIL_LEN)),
        ):
            torch.manual_seed(self.seed)
            self.models[key], self.n_params[arm] = _fit_neural(ctor(), tr_sub, val_sub, self.mean_tr, self.std_tr, self.seed, device)

        sp_obs = {sp_k: self._extract_all(splits[sp_k]) for sp_k in ("sel", "q", "va")}
        self.scorers, self.va_series, self.tau_cal = {}, {}, {}
        for arm in PROBE_MODELS:
            sc = TailMatchedUnion(**SHOCK_ONLY_CFG).fit(sp_obs["sel"][arm]["shock"], sp_obs["q"][arm]["shock"], sp_obs["sel"][arm]["state"], sp_obs["q"][arm]["state"])
            self.scorers[arm] = sc
            va_ob = sp_obs["va"][arm]
            va_sc = np.concatenate([sc.score(va_ob["shock"][: self.n_cal_w], va_ob["state"][: self.n_cal_w]), sc.score(va_ob["shock"][self.n_cal_w :], va_ob["state"][self.n_cal_w :])], axis=0).astype(np.float32)
            v_s, _, _ = _series((va_sc, va_sc[:1]), self.sp["len_va"], W, "trailing")
            h_s = len(v_s) // 2
            self.va_series[arm], self.tau_cal[arm] = (v_s[:h_s], v_s[h_s + S :]), float(_rate_threshold(v_s[:h_s], 0.005))

    def _extract_all(self, win: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        obs = _score_zero_param_windows(win, self.mean_tr, self.std_tr, self.sc_hlm, self.sc_148, self.device)
        obs["Classical_SpectralH1_ShockOnly"] = extract_classical_spectral_h1(win, self.mean_tr, self.std_tr, TRAIL_LEN)
        obs["Centered_BrenierFlow"], obs["Centered_Brenier_TailOnly"] = _extract_pair(self.models["cbre"], "brenier", win, self.device)
        obs["Centered_AE"], obs["Centered_AE_CompFlux"] = _extract_pair(self.models["cae"], "ae", win, self.device)
        obs["Centered_HelmholtzFluid"] = _extract_single(self.models["chlm"], win, self.device)
        obs["SpectralNS_ShockOnly"] = _extract_single(self.models["sns"], win, self.device)
        obs["BrenierFlow_ShockOnly"] = _extract_single(self.models["ubre"], win, self.device)
        return obs

    def score_test_stream(self, x_test: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        te_s = ((x_test.astype(np.float64, copy=False) - self.pre_mu) / self.pre_sc).astype(np.float32)
        obs = self._extract_all(slice_trailing(DataLoader.create_windows(te_s, W, step=1, copy=False), TRAIL_LEN))
        scores_tl, tm_ref = {}, None
        for arm in PROBE_MODELS:
            te_sc = self.scorers[arm].score(obs[arm]["shock"], obs[arm]["state"]).astype(np.float32)
            _, t_s, tm_ref = _series((te_sc[:1], te_sc), W, len(x_test), "trailing")
            scores_tl[arm] = t_s
        assert tm_ref is not None
        return scores_tl, tm_ref

    def close(self) -> None:
        self.models.clear()
        gc.collect()


def run_probes_suite(seeds: tuple[int, ...], out_csv: Path, out_json: Path, device: torch.device) -> None:
    a_rows, s_rows, r_rows = [], [], []
    t0 = time.perf_counter()
    for i, sd in enumerate(seeds, start=1):
        ts = time.perf_counter()
        bundle = OptionAProbeBundle(sd, device)
        for sc_name, x_te, y_te in _make_probe_a_streams(sd):
            scores_tl, tm = bundle.score_test_stream(x_te)
            y_tl = y_te[tm]
            segs = _fast_segs(y_tl)
            for arm in PROBE_MODELS:
                t_s, (c_, h_), tau_c = scores_tl[arm], bundle.va_series[arm], bundle.tau_cal[arm]
                ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
                on = [1.0 if np.any(t_s[a : min(b, a + S)] > tau_c) else 0.0 for a, b in segs]
                p_tp = sum(int(np.sum(t_s[a + S : b] > tau_c)) for a, b in segs if b > a + S)
                p_tot = sum(int(b - (a + S)) for a, b in segs if b > a + S)
                meta = {
                    "probe": "ProbeA", "scenario": sc_name, "seed": int(sd), "n_params": int(bundle.n_params[arm]),
                    "tau_cal005": float(tau_c), "exact_pauc_05": float(ep["exact_pauc_05"]), "exact_pauc_01": float(ep["exact_pauc_01"]),
                    "onset_er_cal005": float(np.mean(on)) if on else float("nan"), "plateau_recall_cal005": float(p_tp / p_tot) if p_tot > 0 else float("nan"),
                }
                eval_curve_and_rules(meta, arm, c_, h_, t_s, y_tl, segs, int(sd), a_rows, include_spot=True)

        t_step = 600
        x_bs = generate_nominal_telemetry(t_step + POST_HORIZON + 64, seed=sd * 100 + 77)
        base_sc, tm_s = bundle.score_test_stream(x_bs)
        i_st = t_step - int(np.flatnonzero(tm_s)[0])
        for c_amp in STEP_AMPS:
            x_st = x_bs.copy()
            x_st[t_step:, :] += float(c_amp)
            sc_st, _ = bundle.score_test_stream(x_st)
            for arm in PROBE_MODELS:
                tau = max(bundle.tau_cal[arm], 1e-6)
                sp_a, sn_a = sc_st[arm][i_st : i_st + POST_HORIZON], base_sc[arm][i_st : i_st + POST_HORIZON]
                settle, sat = _settling_time(sp_a, tau)
                s_rows.append({
                    "probe": "ProbeB_Step", "seed": int(sd), "model": arm, "step_sigma": float(c_amp), "tau_cal005": float(tau),
                    "max_score_to_cutoff": float(np.max(sp_a / tau)), "fa_steps_total_400": int(np.sum(sp_a > tau)),
                    "fa_steps_in_64": int(np.sum(sp_a[:S] > tau)), "fa_steps_post_64": int(np.sum(sp_a[S:] > tau)),
                    "post64_fpr": float(np.mean(sp_a[S:] > tau)), "settling_steps": int(settle), "permanently_saturated": int(sat),
                    "post64_max_abs_shift_err": float(np.max(np.abs(sp_a[S - 1 :] - sn_a[S - 1 :]))),
                    **{f"ratio_tau0_{t0:02d}": float(sp_a[(S - 1) - int(t0)] / tau) for t0 in TAU0_GRID},
                })

        t_ramp = 600
        x_br = generate_nominal_telemetry(t_ramp + max(RAMP_LENS) + POST_HORIZON + 64, seed=sd * 100 + 88)
        for l_ramp in RAMP_LENS:
            x_rmp = x_br[: t_ramp + l_ramp + POST_HORIZON + 32].copy()
            x_rmp[t_ramp : t_ramp + l_ramp, :] += np.linspace(0.0, 15.0, l_ramp, dtype=np.float32)[:, None]
            x_rmp[t_ramp + l_ramp :, :] += 15.0
            sc_rmp, tm_r = bundle.score_test_stream(x_rmp)
            i_s = t_ramp - int(np.flatnonzero(tm_r)[0])
            i_e = i_s + l_ramp
            for arm in PROBE_MODELS:
                tau = max(bundle.tau_cal[arm], 1e-6)
                s_d, s_a = sc_rmp[arm][i_s:i_e], sc_rmp[arm][i_e : i_e + POST_HORIZON]
                settle, sat = _settling_time(s_a, tau)
                r_rows.append({
                    "probe": "ProbeB_Ramp", "seed": int(sd), "model": arm, "ramp_sigma": 15.0, "ramp_len": int(l_ramp),
                    "tau_cal005": float(tau), "max_ratio_during_ramp": float(np.max(s_d / tau)),
                    "max_ratio_post_ramp": float(np.max(s_a / tau)), "fa_steps_during_ramp": int(np.sum(s_d > tau)),
                    "fa_rate_during_ramp": float(np.mean(s_d > tau)), "fa_steps_post_ramp_400": int(np.sum(s_a > tau)),
                    "fa_rate_post_ramp": float(np.mean(s_a > tau)), "fa_steps_total": int(np.sum(s_d > tau) + np.sum(s_a > tau)),
                    "settling_steps_after_ramp": int(settle), "permanently_saturated": int(sat),
                })

        bundle.close()
        atomic_write_csv(pd.concat([pd.DataFrame(a_rows), pd.DataFrame(s_rows), pd.DataFrame(r_rows)], ignore_index=True), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        print(f"[OPT-A PROBES {i}/{len(seeds)}] seed={sd} ({time.perf_counter() - ts:.1f}s, total={time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)

    df_a, df_s, df_r = pd.DataFrame(a_rows), pd.DataFrame(s_rows), pd.DataFrame(r_rows)
    order = {m: i for i, m in enumerate(PROBE_MODELS)}
    def _agg(df_in: pd.DataFrame, gcol: str, cols: list[str]) -> pd.DataFrame:
        return df_in.groupby([gcol, "model"], as_index=False)[cols].mean().assign(_o=lambda d: d["model"].map(order)).sort_values([gcol, "_o"]).drop(columns=["_o"])

    payload: dict[str, Any] = {
        "meta": {"seeds": list(seeds), "k_channels": K_CHANNELS, "helmholtz_lags": list(HELMHOLTZ_LAGS), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "probe_a": {}, "probe_b_steps": [], "probe_b_ramps": [],
    }
    spot_pr = df_a[df_a["rule"] == "SPOT"][["scenario", "seed", "model", "pr_auc"]]
    for rule in ("cal0.005", "SPOT", "posthoc_f01"):
        sub = df_a[df_a["rule"] == rule].drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["scenario", "seed", "model"], how="left")
        cols = [c for c in ("event_recall", "onset_er_cal005", "plateau_recall_cal005", "f1", "pr_auc", "pauc_er_05", "pauc_er_01", "test_fpr", "hold_fpr", "mean_delay") if c in sub.columns]
        g = _agg(sub, "scenario", cols)
        payload["probe_a"][rule] = g.to_dict("records")
        if rule == "cal0.005":
            print("\n=== OPTION-A PROBE A (cal0.005, 5-seed mean) ===\n" + g.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    g_s = _agg(df_s, "step_sigma", ["max_score_to_cutoff", "fa_steps_in_64", "fa_steps_post_64", "post64_fpr", "settling_steps", "permanently_saturated", "post64_max_abs_shift_err", *[f"ratio_tau0_{t0:02d}" for t0 in TAU0_GRID]])
    payload["probe_b_steps"] = g_s.to_dict("records")
    print("\n=== OPTION-A PROBE B1 STEPS (+15 sigma) ===\n" + g_s[g_s["step_sigma"] == 15.0][["model", "max_score_to_cutoff", "fa_steps_in_64", "fa_steps_post_64", "settling_steps", "permanently_saturated", "post64_max_abs_shift_err"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    g_r = _agg(df_r, "ramp_len", ["max_ratio_during_ramp", "max_ratio_post_ramp", "fa_steps_during_ramp", "fa_rate_during_ramp", "fa_steps_post_ramp_400", "settling_steps_after_ramp", "permanently_saturated"])
    payload["probe_b_ramps"] = g_r.to_dict("records")
    print("\n=== OPTION-A PROBE B2 RAMPS (L=64 & L=1024) ===\n" + g_r[g_r["ramp_len"].isin([64, 1024])][["ramp_len", "model", "max_ratio_during_ramp", "fa_steps_during_ramp", "fa_steps_post_ramp_400", "settling_steps_after_ramp", "permanently_saturated"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    atomic_write_json(payload, out_json)
    print(f"\nSaved Probes CSV -> {out_csv}\nSaved Probes JSON -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("smoke", "dev19", "archive118", "holdout131", "probes", "summarize", "all"))
    ap.add_argument("--suite", choices=("dev19", "archive118", "holdout131"), default="dev19")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = {k: (ROOT / "reports" / f"option_a_{tag}.csv", ROOT / "reports" / f"option_a_{tag}.json")
             for k, tag in (("dev19", "dev19"), ("archive118", "arch118"), ("holdout131", "holdout131"), ("probes", "probes"))}
    seeds_real = tuple(int(s) for s in args.seeds) if args.seeds else SEEDS_REAL
    seeds_probe = tuple(int(s) for s in args.seeds) if args.seeds else SEEDS_PROBE

    if args.stage == "smoke":
        print(f"[OK] +15 sigma invariance & prefix-48 zero-leakage on {device}: {verify_invariance_and_leakage(device)}", flush=True)
        sm_csv, sm_json = ROOT / "reports" / "_smoke_option_a.csv", ROOT / "reports" / "_smoke_option_a.json"
        try:
            df = run_real_suite("dev19", _discover_streams("dev19")[:1], (42,), sm_csv, batch_size=2048, resume=False, device=device)
            summarize_real_suite("dev19", sm_csv, sm_json, (42,), device)
            print(f"[OK] 1-stream smoke complete: rows={len(df)}, models={df['model'].nunique()}", flush=True)
        finally:
            sm_csv.unlink(missing_ok=True)
            sm_json.unlink(missing_ok=True)
        return
    if args.stage == "summarize":
        summarize_real_suite(args.suite, *paths[args.suite], seeds_real, device)
        return

    verify_invariance_and_leakage(device)
    for st in (("dev19", "archive118", "holdout131", "probes") if args.stage == "all" else (args.stage,)):
        out_csv, out_json = paths[st]
        if st == "probes":
            run_probes_suite(seeds_probe, out_csv, out_json, device)
        else:
            run_real_suite(st, _discover_streams(st), seeds_real, out_csv, batch_size=int(args.batch_size), resume=args.resume, device=device)
            summarize_real_suite(st, out_csv, out_json, seeds_real, device)


if __name__ == "__main__":
    main()
