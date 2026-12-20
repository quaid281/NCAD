#!/usr/bin/env python3
"""Round-2 Core Ablations & Decisive Unseen Controls for SpectralNSOperatorAD.

Runs under the exact frozen 5-block chronological protocol (`TRAIL_LEN=64`, `EDDY_LEN=8`,
safe scaler, AdamW lr=1e-3, wd=1e-4, 12 epochs, patience 4, `cal0.005`, `SPOT`,
`posthoc_f01`, `posthoc_f05`, `ShockOnly` head):
  - Part A.1 (`dev19`, n=19, 3 seeds): `FullWindow_SpectralNS`, `VisibleOnly_SpectralNS`,
    `VisibleOnly_MaskedLoss`, `NoDCBranch_SpectralNS`, `ExactParsevalH1_SpectralNS`,
    `NoMeanSub_SpectralNS_Matched`, + 4 zero-parameter controls; logs `X_hold` masked-8
    MSE/R^2, Parseval H1/L2 ratio, and `+15 sigma` offset invariance & zero-leakage audit.
  - Part B (`archive118` n=118 & `holdout131` n=131, 3 seeds): 4 zero-parameter controls
    (`Centered_ZeroPred`, `VisCentered_ZeroPred`, `Classical_SpectralH1_ShockOnly`,
    `Classical_Fluid64_ShockOnly`) + `MeanSub_Linear`, `MeanSub_PlainSpectral`,
    `VisibleOnly_SpectralNS`, and `NoMeanSub_SpectralNS_Matched`.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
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

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.models.fluid_ad import (
    SpectralNSBlock,
    SpectralNSOperatorAD,
    TailMatchedUnion,
    extract_classical_fluid64,
    extract_classical_spectral_h1,
    score_split_blocks,
)
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    _stride_cap,
    compute_safe_scaler,
    rms_norm,
    slice_trailing,
    train_fluid_model,
)
from src.models.fluid_ad.spectral_ns_operator import EDDY_LEN

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats, _dataset_breakdown
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.run_spectral_ns_reviewer_ablations import AblatedSpectralNSAD, MeanSubLinearAD
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r6_audit.run_prospective_validation import discover_prospective_streams
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456)
SHOCK_ONLY_CFG: dict[str, Any] = {"fusion": "max", "use_clamp": True, "mode": "shock_only"}
ZERO_PARAM_MODELS = (
    "Centered_ZeroPred",
    "VisCentered_ZeroPred",
    "Classical_SpectralH1_ShockOnly",
    "Classical_Fluid64_ShockOnly",
)
DEV19_TRAINABLE = (
    "FullWindow_SpectralNS",
    "VisibleOnly_SpectralNS",
    "VisibleOnly_MaskedLoss",
    "NoDCBranch_SpectralNS",
    "ExactParsevalH1_SpectralNS",
    "NoMeanSub_SpectralNS_Matched",
)
PART_B_TRAINABLE = (
    "MeanSub_Linear",
    "MeanSub_PlainSpectral",
    "VisibleOnly_SpectralNS",
    "NoMeanSub_SpectralNS_Matched",
)
DEV19_ALL = (*DEV19_TRAINABLE, *ZERO_PARAM_MODELS)
PART_B_ALL = (*ZERO_PARAM_MODELS, *PART_B_TRAINABLE)


def _exact_parseval_h1(err: torch.Tensor) -> torch.Tensor:
    """Exact one-sided Parseval Sobolev H^1 semi-norm with c_f in {1, 2} and sum over frequency bins."""
    s_len = err.shape[1]
    fft = torch.fft.rfft(err, dim=1) / float(max(s_len, 1))
    f_bins = fft.shape[1]
    omega = torch.linspace(0.0, 1.0, f_bins, device=err.device, dtype=err.dtype).view(1, f_bins, 1)
    cf = torch.full((1, f_bins, 1), 2.0, device=err.device, dtype=err.dtype)
    cf[:, 0, :] = 1.0
    if s_len % 2 == 0 and f_bins > 1:
        cf[:, -1, :] = 1.0
    return torch.mean(torch.sum(cf * (omega ** 2) * (fft.real ** 2 + fft.imag ** 2), dim=1))


def _tail_shock_score(e_tail: torch.Tensor) -> torch.Tensor:
    fft = torch.fft.rfft(e_tail, dim=1) / float(max(e_tail.shape[1], 1))
    omega = torch.linspace(0.0, 1.0, fft.shape[1], device=e_tail.device, dtype=e_tail.dtype).view(1, -1, 1)
    h1_tail = torch.sqrt(torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2), dim=(1, 2)) + 1e-8)
    return 0.5 * rms_norm(e_tail, dim=-1).mean(dim=1) + 0.5 * h1_tail


def _forward_spectral_cached(
    model: nn.Module, x_in: torch.Tensor, obs_mask: torch.Tensor, cached_u: list[torch.Tensor | None], center_out: bool
) -> torch.Tensor:
    """Exact inference forward using precomputed Cayley matrices `U` (zero solve overhead)."""
    h = F.silu(model.in_proj(torch.cat([x_in, obs_mask], dim=-1)))  # type: ignore[operator]
    s_len = h.shape[1]
    f_bins = s_len // 2 + 1
    omega = torch.linspace(0.0, 1.0, f_bins, device=h.device, dtype=h.dtype).view(1, f_bins, 1)
    for blk, u_orth in zip(model.blocks, cached_u):  # type: ignore[arg-type]
        if u_orth is None:
            h = blk(h)
            continue
        u_hat = torch.fft.rfft(h, dim=1)
        re_rot, im_rot = u_hat.real @ u_orth.T, u_hat.imag @ u_orth.T
        ang = blk.phase_slope * omega
        c_ph, s_ph = torch.cos(ang), torch.sin(ang)
        visc = torch.exp(-blk.viscosity * (omega ** 2))
        h_spec = torch.fft.irfft(
            torch.complex((re_rot * c_ph - im_rot * s_ph) * visc, (re_rot * s_ph + im_rot * c_ph) * visc),
            n=s_len, dim=1,
        )
        h = h + h_spec + blk.mlp(blk.norm(h))
    out = model.out_head(model.out_norm(h))  # type: ignore[operator]
    return (out - out.mean(dim=1, keepdim=True)) if center_out else out


class Round2SpectralNSVariant(SpectralNSOperatorAD):
    """Unified Round-2 SpectralNS variant isolating centering, DC branch, masked loss, and Parseval H^1."""

    def __init__(
        self,
        k_ch: int,
        s_len: int = TRAIL_LEN,
        d_model: int = 32,
        center_mode: str = "full",
        use_dc_branch: bool = True,
        masked_loss: bool = False,
        exact_parseval: bool = False,
    ) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model)
        if center_mode not in ("full", "visible", "none"):
            raise ValueError(f"Unsupported center_mode '{center_mode}'.")
        self.center_mode = center_mode
        self.use_dc_branch = bool(use_dc_branch)
        self.masked_loss = bool(masked_loss)
        self.exact_parseval = bool(exact_parseval)
        if not self.use_dc_branch:
            del self.dc_net

    def _h1_loss(self, err: torch.Tensor) -> torch.Tensor:
        return _exact_parseval_h1(err) if self.exact_parseval else self._h1_enstrophy_loss(err)

    def _center(self, x_norm: torch.Tensor, obs_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.center_mode == "full":
            x_ref = x_norm.mean(dim=1, keepdim=True)
            return x_norm - x_ref, x_ref
        if self.center_mode == "visible":
            assert obs_mask is not None
            x_ref = (x_norm * obs_mask).sum(dim=1, keepdim=True) / obs_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            return x_norm - x_ref, x_ref
        return x_norm, x_norm.mean(dim=1, keepdim=True)

    def _forward_osc(self, x_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(torch.cat([x_in, obs_mask], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_head(self.out_norm(h))
        return (out - out.mean(dim=1, keepdim=True)) if self.center_mode == "full" else out

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        x_norm = (x_cur - self.mean) / self.std
        bsz, s_len, _ = x_norm.shape
        dev = x_norm.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        starts = torch.randint(0, max(1, s_len - eddy + 1), (bsz, 1), device=dev, generator=rng)
        t_idx = torch.arange(s_len, device=dev).view(1, s_len)
        obs_mask = ((t_idx < starts) | (t_idx >= starts + eddy)).float().unsqueeze(-1)
        tgt, x_ref = self._center(x_norm, obs_mask)

        eps = torch.randn(tgt.shape, device=dev, dtype=tgt.dtype, generator=rng)
        x_hat = self._forward_osc(obs_mask * (tgt + 0.25 * eps) + (1.0 - obs_mask) * self.mask_token, obs_mask)
        err = x_hat - tgt

        if self.masked_loss:
            patch_idx = starts + torch.arange(eddy, device=dev).view(1, eddy)
            err_m = torch.gather(err, dim=1, index=patch_idx.unsqueeze(-1).expand(-1, -1, self.k_ch))
            mse_m = torch.mean(err_m ** 2)
            mse_v = torch.sum((err ** 2) * obs_mask) / torch.clamp(obs_mask.sum() * float(self.k_ch), min=1.0)
            return mse_m + 0.25 * mse_v + 0.5 * self._h1_loss(err)

        if not self.use_dc_branch:
            return F.mse_loss(x_hat, tgt) + 0.5 * self._h1_loss(err)

        eps_dc = torch.randn(x_ref.shape, device=dev, dtype=x_ref.dtype, generator=rng)
        x_hat_dc = self.dc_net(x_ref + 0.15 * eps_dc)
        l_l2 = F.mse_loss(x_hat_dc + x_hat, x_norm) if self.center_mode == "full" else (
            F.mse_loss(x_hat, tgt) + F.mse_loss(x_hat_dc, x_ref)
        )
        return l_l2 + 0.5 * self._h1_loss(err)

    def _eval_residuals(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x_norm = (x_cur - self.mean) / self.std
        bsz, s_len, _ = x_norm.shape
        dev = x_norm.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        m_tail = torch.ones((bsz, s_len, 1), device=dev, dtype=x_norm.dtype)
        m_tail[:, -eddy:, :] = 0.0
        tgt, x_ref = self._center(x_norm, m_tail)
        m_full = torch.ones((bsz, s_len, 1), device=dev, dtype=tgt.dtype)
        noise = 0.25 * self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)
        x_in = torch.cat([m_tail * tgt + (1.0 - m_tail) * self.mask_token, tgt + noise, tgt - noise], dim=0)
        p_tail, p_pos, p_neg = self._forward_osc(x_in, torch.cat([m_tail, m_full, m_full], dim=0)).chunk(3, dim=0)
        e_dc = (self.dc_net(x_ref) - x_ref) if self.use_dc_branch else None
        return p_tail[:, -eddy:, :] - tgt[:, -eddy:, :], 0.5 * (p_pos + p_neg) - tgt, e_dc

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        e_tail, e_full, e_dc = self._eval_residuals(x_cur)
        if self.masked_loss:
            return torch.mean(e_tail ** 2) + 0.25 * torch.mean(e_full ** 2) + 0.5 * self._h1_loss(e_full)
        dc_term = torch.mean(e_dc ** 2) if (self.use_dc_branch and e_dc is not None) else 0.0
        return 0.5 * torch.mean(e_tail ** 2) + 0.5 * torch.mean(e_full ** 2) + dc_term + 0.5 * self._h1_loss(e_full)

    def eval_masked_tail_full(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x_cur - self.mean) / self.std
        bsz, s_len, _ = x_norm.shape
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        m_tail = torch.ones((bsz, s_len, 1), device=x_norm.device, dtype=x_norm.dtype)
        m_tail[:, -eddy:, :] = 0.0
        tgt, _ = self._center(x_norm, m_tail)
        return self._forward_osc(m_tail * tgt + (1.0 - m_tail) * self.mask_token, m_tail), tgt


def _build_model(name: str, k_ch: int, s_len: int) -> nn.Module:
    if name == "FullWindow_SpectralNS":
        return SpectralNSOperatorAD(k_ch, s_len=s_len)
    if name == "VisibleOnly_SpectralNS":
        return Round2SpectralNSVariant(k_ch, s_len=s_len, center_mode="visible", use_dc_branch=True)
    if name == "VisibleOnly_MaskedLoss":
        return Round2SpectralNSVariant(k_ch, s_len=s_len, center_mode="visible", use_dc_branch=True, masked_loss=True)
    if name == "NoDCBranch_SpectralNS":
        return Round2SpectralNSVariant(k_ch, s_len=s_len, center_mode="full", use_dc_branch=False)
    if name == "ExactParsevalH1_SpectralNS":
        return Round2SpectralNSVariant(k_ch, s_len=s_len, center_mode="full", use_dc_branch=True, exact_parseval=True)
    if name == "NoMeanSub_SpectralNS_Matched":
        return Round2SpectralNSVariant(k_ch, s_len=s_len, center_mode="none", use_dc_branch=True)
    if name == "MeanSub_Linear":
        return MeanSubLinearAD(k_ch, s_len=s_len)
    if name == "MeanSub_PlainSpectral":
        return AblatedSpectralNSAD(k_ch, s_len=s_len, mixer="plain", use_viscous=False)
    raise ValueError(f"Unknown trainable variant '{name}'.")


def _extract_shock_only_fast(
    model: nn.Module, name: str, windows_view: np.ndarray, device: torch.device, batch_size: int = 2048
) -> dict[str, np.ndarray]:
    """Single-pass trailing-8 ShockOnly extraction with precomputed Cayley `U` caching."""
    n_win = len(windows_view)
    if n_win == 0:
        empty = np.empty(0, dtype=np.float32)
        return {"shock": empty, "state": empty}
    model.eval()
    cached_u: list[torch.Tensor | None] = []
    if hasattr(model, "blocks"):
        with torch.inference_mode():
            for blk in model.blocks:  # type: ignore[attr-defined]
                cached_u.append(blk.cayley_orthogonal().detach() if isinstance(blk, SpectralNSBlock) else None)

    mode = "visible" if name in ("VisibleOnly_SpectralNS", "VisibleOnly_MaskedLoss") else (
        "raw" if name == "NoMeanSub_SpectralNS_Matched" else "full_center"
    )
    sh_buf: list[np.ndarray] = []
    with torch.inference_mode():
        s_len = int(windows_view.shape[1])
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        for i in range(0, n_win, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows_view[i : i + batch_size], dtype=np.float32)).to(device)
            x_norm = (xb - model.mean) / model.std  # type: ignore[operator]
            tgt = (
                x_norm - x_norm.mean(dim=1, keepdim=True)
                if mode == "full_center"
                else (x_norm - x_norm[:, :-eddy, :].mean(dim=1, keepdim=True) if mode == "visible" else x_norm)
            )
            m_tail = torch.ones((xb.shape[0], s_len, 1), device=device, dtype=tgt.dtype)
            m_tail[:, -eddy:, :] = 0.0
            x_in = m_tail * tgt + (1.0 - m_tail) * model.mask_token  # type: ignore[operator]
            p_tail = (
                model._forward_core(x_in, m_tail)
                if isinstance(model, MeanSubLinearAD)
                else _forward_spectral_cached(model, x_in, m_tail, cached_u, center_out=(mode == "full_center"))
            )
            sh_buf.append(_tail_shock_score(p_tail[:, -eddy:, :] - tgt[:, -eddy:, :]).cpu().numpy().astype(np.float32))
    sh_arr = np.concatenate(sh_buf, axis=0)
    return {"shock": sh_arr, "state": np.zeros_like(sh_arr)}


def _extract_zero_param_controls(
    splits_views: dict[str, np.ndarray], mean_tr: np.ndarray, std_tr: np.ndarray, device: torch.device, batch_size: int = 4096
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Compute all 4 zero-parameter ShockOnly controls in one batched pass per split."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in ZERO_PARAM_MODELS}
    mu32 = torch.as_tensor(mean_tr, dtype=torch.float32, device=device).view(1, 1, -1)
    sd32 = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, -1)
    mu64 = torch.as_tensor(mean_tr, dtype=torch.float64, device=device).view(1, 1, -1)
    sd64 = torch.as_tensor(std_tr, dtype=torch.float64, device=device).view(1, 1, -1)
    with torch.inference_mode():
        for sp_k, win_v in splits_views.items():
            n_win = len(win_v)
            if n_win == 0:
                empty = np.empty(0, dtype=np.float32)
                for m in ZERO_PARAM_MODELS:
                    out[m][sp_k] = {"shock": empty, "state": empty}
                continue
            s_len = int(win_v.shape[1])
            eddy = min(EDDY_LEN, max(1, s_len // 4))
            t16 = min(16, s_len)
            omega16 = torch.linspace(0.0, 1.0, t16 // 2 + 1, device=device, dtype=torch.float64).view(1, -1, 1)
            bufs: dict[str, list[np.ndarray]] = {m: [] for m in ZERO_PARAM_MODELS}
            for i in range(0, n_win, batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(win_v[i : i + batch_size], dtype=np.float32)).to(device)
                x_norm = (xb - mu32) / sd32
                x_osc = x_norm - x_norm.mean(dim=1, keepdim=True)
                bufs["Centered_ZeroPred"].append(_tail_shock_score(-x_osc[:, -eddy:, :]).cpu().numpy().astype(np.float32))
                x_vis = x_norm[:, :-eddy, :].mean(dim=1, keepdim=True)
                bufs["VisCentered_ZeroPred"].append(_tail_shock_score(x_norm[:, -eddy:, :] - x_vis).cpu().numpy().astype(np.float32))

                x64 = (xb.to(torch.float64) - mu64) / sd64
                tail16 = x64[:, -t16:, :]
                fft16 = torch.fft.rfft(tail16, dim=1) / float(max(t16, 1))
                sh_h1 = torch.sqrt(torch.mean((omega16 ** 2) * (fft16.real ** 2 + fft16.imag ** 2), dim=(1, 2)) + 1e-8)
                bufs["Classical_SpectralH1_ShockOnly"].append(sh_h1.cpu().numpy().astype(np.float32))
                diff16 = tail16[:, 1:, :] - tail16[:, :-1, :] if t16 >= 2 else torch.zeros_like(tail16)
                bufs["Classical_Fluid64_ShockOnly"].append(torch.sqrt(torch.mean(diff16 ** 2, dim=(1, 2)) + 1e-8).cpu().numpy().astype(np.float32))
            for m in ZERO_PARAM_MODELS:
                sh_arr = np.concatenate(bufs[m], axis=0)
                out[m][sp_k] = {"shock": sh_arr, "state": np.zeros_like(sh_arr)}
    return out


def _compute_hold_recon_and_h1(model: nn.Module, name: str, hold_w: np.ndarray, device: torch.device) -> dict[str, float]:
    """Measure held-out `X_hold` masked-8 MSE/R^2 plus training-style 0.5*H1 / L2 ratio."""
    if len(hold_w) == 0:
        return {k: float("nan") for k in ("hold_masked8_mse", "hold_visible56_mse", "hold_zero_masked8_mse", "hold_masked8_r2", "hold_h1_to_l2_ratio")}
    model.eval()
    m_sq = v_sq = z_sq = h1_sum = l2_sum = 0.0
    m_cnt = v_cnt = n_tot = 0
    eddy = min(EDDY_LEN, max(1, hold_w.shape[1] // 4))
    with torch.inference_mode():
        for i in range(0, len(hold_w), 1024):
            xb = torch.from_numpy(np.ascontiguousarray(hold_w[i : i + 1024], dtype=np.float32)).to(device)
            if isinstance(model, Round2SpectralNSVariant):
                p_tail, tgt = model.eval_masked_tail_full(xb)
            else:
                assert isinstance(model, SpectralNSOperatorAD)
                _, _, tgt = model._split_galilean(xb)
                m_tail = torch.ones((xb.shape[0], xb.shape[1], 1), device=device, dtype=tgt.dtype)
                m_tail[:, -eddy:, :] = 0.0
                p_tail = model._forward_osc(m_tail * tgt + (1.0 - m_tail) * model.mask_token, m_tail)
            err = p_tail - tgt
            h1_v = float((_exact_parseval_h1(err) if name == "ExactParsevalH1_SpectralNS" else SpectralNSOperatorAD._h1_enstrophy_loss(err)).item())
            h1_sum += 0.5 * h1_v * len(xb)
            l2_sum += float(torch.mean(err ** 2).item()) * len(xb)
            n_tot += len(xb)
            e64, t64 = err.to(torch.float64), tgt.to(torch.float64)
            m_sq += float(torch.sum(e64[:, -eddy:, :] ** 2).item())
            v_sq += float(torch.sum(e64[:, :-eddy, :] ** 2).item())
            z_sq += float(torch.sum(t64[:, -eddy:, :] ** 2).item())
            m_cnt += int(e64[:, -eddy:, :].numel())
            v_cnt += int(e64[:, :-eddy, :].numel())
    m_mse, v_mse, z_mse = m_sq / max(m_cnt, 1), v_sq / max(v_cnt, 1), z_sq / max(m_cnt, 1)
    return {
        "hold_masked8_mse": float(m_mse), "hold_visible56_mse": float(v_mse),
        "hold_zero_masked8_mse": float(z_mse), "hold_masked8_r2": float(1.0 - m_mse / max(z_mse, 1e-12)),
        "hold_h1_to_l2_ratio": float((h1_sum / max(n_tot, 1)) / max(l2_sum / max(n_tot, 1), 1e-12)),
    }


def _audit_invariance_and_leakage(model: nn.Module, name: str, hold_w: np.ndarray, std_tr: np.ndarray, device: torch.device) -> dict[str, float]:
    """Verify exact +15 sigma offset invariance and zero masked-target leakage on X_hold."""
    sub = hold_w[: min(256, len(hold_w))]
    if len(sub) == 0:
        return {}
    model.eval()
    eddy = min(EDDY_LEN, max(1, sub.shape[1] // 4))
    with torch.inference_mode():
        xb = torch.from_numpy(np.ascontiguousarray(sub, dtype=np.float32)).to(device)
        sd_t = torch.as_tensor(std_tr, dtype=torch.float32, device=device).view(1, 1, -1)
        signs = torch.where(torch.arange(sd_t.shape[-1], device=device) % 2 == 0, 1.0, -1.0).view(1, 1, -1)
        sh_base = _extract_shock_only_fast(model, name, sub, device, batch_size=256)["shock"]
        sh_unif = _extract_shock_only_fast(model, name, (xb + 15.0 * sd_t).cpu().numpy(), device, batch_size=256)["shock"]
        sh_alt = _extract_shock_only_fast(model, name, (xb + 15.0 * signs * sd_t).cpu().numpy(), device, batch_size=256)["shock"]

        xb_pert = xb.clone()
        xb_pert[:, -eddy:, :] = xb_pert[:, -eddy:, :] + 10.0 * sd_t
        if isinstance(model, Round2SpectralNSVariant):
            p_base, _ = model.eval_masked_tail_full(xb)
            p_pert, _ = model.eval_masked_tail_full(xb_pert)
        else:
            assert isinstance(model, SpectralNSOperatorAD)
            _, _, x_o1 = model._split_galilean(xb)
            _, _, x_o2 = model._split_galilean(xb_pert)
            m_tail = torch.ones((xb.shape[0], xb.shape[1], 1), device=device, dtype=xb.dtype)
            m_tail[:, -eddy:, :] = 0.0
            p_base = model._forward_osc(m_tail * x_o1 + (1.0 - m_tail) * model.mask_token, m_tail)
            p_pert = model._forward_osc(m_tail * x_o2 + (1.0 - m_tail) * model.mask_token, m_tail)
        denom = np.maximum(np.abs(sh_base), 1e-8)
        return {
            "offset15_unif_max_abs": float(np.max(np.abs(sh_unif - sh_base))),
            "offset15_unif_max_rel": float(np.max(np.abs(sh_unif - sh_base) / denom)),
            "offset15_alt_max_abs": float(np.max(np.abs(sh_alt - sh_base))),
            "offset15_alt_max_rel": float(np.max(np.abs(sh_alt - sh_base) / denom)),
            "tail_perturb10_ptail_max_abs": float(torch.max(torch.abs(p_pert - p_base)).item()),
        }


def _discover_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "dev19":
        return load_streams_19()
    if suite == "archive118":
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        return [(d, c) for d, c in (tuple(ln.strip().split(":")) for ln in lines if ln.strip()) if (d.lower(), c) not in DEVELOPMENT_STREAMS]
    if suite == "holdout131":
        return discover_prospective_streams()
    raise ValueError(f"Unknown suite '{suite}'.")


def _slice_post_views(post_w: np.ndarray, te_w: np.ndarray, sp: dict[str, Any], s_len: int) -> tuple[dict[str, np.ndarray], int]:
    offset_va = int(sp["offset_va"])
    va_w = post_w[offset_va:]
    sel_end = int(sp["n_sel_w"])
    s_eff = min(int(s_len), int(post_w.shape[1]))
    views = {
        "sel": post_w[slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end), -s_eff:, :],
        "q": post_w[slice(int(sp["q_start"]), int(sp["q_end"])), -s_eff:, :],
        "va": va_w[:, -s_eff:, :],
        "te": te_w[:, -s_eff:, :],
    }
    return views, int(len(va_w) // 2)


def _record_variant(
    name: str, obs: dict[str, dict[str, np.ndarray]], n_cal_w: int, sp: dict[str, Any],
    ds: str, ch: str, k_ch: int, t_nom: int, sd: int, n_params: int, seed_dt: float,
    recon: dict[str, float], y: np.ndarray, cache: dict[str, Any], rows: list[dict[str, Any]],
) -> None:
    sc = TailMatchedUnion(**SHOCK_ONLY_CFG).fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    va_s, te_s = score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)
    if not (np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))):
        raise RuntimeError(f"Non-finite scores produced for {name} on {ds}:{ch} seed={sd}.")
    v_s, t_s, tm = _series((va_s, te_s), sp["len_va"], sp["len_test"], "trailing")
    h_s = len(v_s) // 2
    if "y_tl" not in cache:
        y_tl = y[tm]
        segs = _fast_segs(y_tl)
        cache["y_tl"], cache["segs"] = y_tl, segs
        cache["has_both"] = bool(np.any(y_tl == 0) and np.any(y_tl == 1) and segs)
    y_tl, segs = cache["y_tl"], cache["segs"]
    ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01)) if cache["has_both"] else {"exact_pauc_05": float("nan"), "exact_pauc_01": float("nan")}
    meta = {
        "dataset": str(ds), "channel": str(ch), "k_channels": int(k_ch), "t_nom": int(t_nom),
        "seed": int(sd), "n_cal": float(len(sp["va_w"]) // 2), "n_params": int(n_params),
        "seed_time_s": float(seed_dt), "exact_pauc_05": float(ep["exact_pauc_05"]), "exact_pauc_01": float(ep["exact_pauc_01"]), **recon,
    }
    eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_suite(
    suite: str, streams: list[tuple[str, str]], seeds: tuple[int, ...], out_csv: Path, batch_size: int, resume: bool
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    trainable = DEV19_TRAINABLE if suite == "dev19" else PART_B_TRAINABLE
    expected = DEV19_ALL if suite == "dev19" else PART_B_ALL
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    audit_records: list[dict[str, Any]] = []

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), m) in done for sd in seeds for m in expected):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
        val_src = sp["val_mon_w"] if len(sp["val_mon_w"]) > 0 else sp["tr_w"][-max(1, len(sp["tr_w"]) // 10) :]
        val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
        mean_tr, std_tr = compute_safe_scaler(tr_sub)
        splits_views, n_cal_w = _slice_post_views(sp["post_w"], sp["te_w"], sp, TRAIL_LEN)
        hold_w = (
            np.ascontiguousarray(splits_views["va"][n_cal_w + S :] if len(splits_views["va"]) > n_cal_w + S else splits_views["va"][n_cal_w:], dtype=np.float32)
            if suite == "dev19"
            else np.empty((0, TRAIL_LEN, k_ch), dtype=np.float32)
        )
        cache: dict[str, Any] = {}

        if any((str(ds), str(ch), int(sd), m) not in done for sd in seeds for m in ZERO_PARAM_MODELS):
            ts_z = time.perf_counter()
            z_obs = _extract_zero_param_controls(splits_views, mean_tr, std_tr, device, batch_size=max(batch_size, 4096))
            dt_z = float(time.perf_counter() - ts_z)
            for sd in seeds:
                for m in ZERO_PARAM_MODELS:
                    if (str(ds), str(ch), int(sd), m) in done:
                        continue
                    _record_variant(m, z_obs[m], n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), 0, dt_z / 4.0, {}, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), m))
            del z_obs

        for sd in seeds:
            for m in trainable:
                if (str(ds), str(ch), int(sd), m) in done:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                model = _build_model(m, k_ch, int(tr_sub.shape[1])).to(device)
                model.set_scaler(mean_tr, std_tr)  # type: ignore[operator]
                n_params = int(sum(p.numel() for p in model.parameters()))
                if n_params > 500_000:
                    raise RuntimeError(f"{m} parameter count {n_params} exceeds 500_000 limit.")
                train_fluid_model(model, tr_sub, val_sub, seed=int(sd), device=device)
                obs = {k: _extract_shock_only_fast(model, m, v, device, batch_size=batch_size) for k, v in splits_views.items()}
                dt = float(time.perf_counter() - ts)
                recon = _compute_hold_recon_and_h1(model, m, hold_w, device) if suite == "dev19" else {}
                if suite == "dev19" and m in ("VisibleOnly_SpectralNS", "FullWindow_SpectralNS"):
                    aud = _audit_invariance_and_leakage(model, m, hold_w, std_tr, device)
                    if aud:
                        audit_records.append({"stream": f"{ds}:{ch}", "seed": int(sd), "model": m, **aud})
                _record_variant(m, obs, n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, recon, y, cache, rows)
                done.add((str(ds), str(ch), int(sd), m))
                del model, obs
                gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        print(f"[R2-{suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)
    return pd.DataFrame(rows), audit_records


def _stream_rule_table(df: pd.DataFrame, rule: str, models: list[str]) -> pd.DataFrame:
    sub = df[(df["rule"] == rule) & (df["model"].isin(models))].copy()
    sub["stream"] = sub["dataset"].astype(str) + ":" + sub["channel"].astype(str)
    spot = df[(df["rule"] == "SPOT") & (df["model"].isin(models))].copy()
    spot["stream"] = spot["dataset"].astype(str) + ":" + spot["channel"].astype(str)
    spot_pr = spot.groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _paired_contrasts(s_avg: pd.DataFrame, base: str, comps: list[str], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    b_df = s_avg[s_avg["model"] == base].set_index("stream")
    if b_df.empty:
        return []
    out: list[dict[str, Any]] = []
    for col in metrics:
        raw: list[dict[str, Any]] = []
        for comp in comps:
            c_df = s_avg[s_avg["model"] == comp].set_index("stream")
            common = b_df.index.intersection(c_df.index)
            if len(common) < 2 or col not in b_df.columns or col not in c_df.columns:
                continue
            a, b = c_df.loc[common, col].to_numpy(dtype=np.float64), b_df.loc[common, col].to_numpy(dtype=np.float64)
            ds = b_df.loc[common, "dataset"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            a, b, ds = a[ok], b[ok], ds[ok]
            if len(a) < 2:
                continue
            diff = a - b
            pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            lo, hi = _boot_ci(diff, n_boot=4000, seed=42)
            p_cl, cl_lo, cl_hi = _cluster_stats(diff, ds, n_boot=4000, seed=42)
            raw.append({
                "comparator": comp, "baseline": base, "metric": col, "n_streams": int(len(a)),
                "comp_mean": float(np.mean(a)), "base_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)),
                "ci95_low": lo, "ci95_high": hi, "cluster_ci_low": cl_lo, "cluster_ci_high": cl_hi,
                "p_wilcoxon": pval, "p_cluster": p_cl,
            })
        for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
            r["p_bh"] = float(pb)
        out.extend(raw)
    return out


def summarize_suite(suite: str, out_csv: Path, out_json: Path, seeds: tuple[int, ...], audit_records: list[dict[str, Any]] | None = None) -> None:
    df_new = pd.read_csv(out_csv, dtype={"dataset": str, "channel": str})
    frames = [df_new]
    ref_models = ["SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly", "Classical_SpectralH1_Max", "Classical_Fluid64_Max"]
    if suite in ("archive118", "holdout131"):
        ref_p = ROOT / "reports" / ("fluid_ad_arch118.csv" if suite == "archive118" else "fluid_ad_holdout131.csv")
        base_model = "SpectralNS_ShockOnly"
        all_models = ["SpectralNS_ShockOnly", *PART_B_ALL, *ref_models[1:]]
        if ref_p.exists():
            ref_df = pd.read_csv(ref_p, dtype={"dataset": str, "channel": str})
            frames.append(ref_df[ref_df["model"].isin(ref_models)].copy())
    else:
        base_model = "FullWindow_SpectralNS"
        all_models = list(DEV19_ALL)
    df = pd.concat(frames, ignore_index=True)

    m_cols = [
        "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "er_excess_perm",
        "f1", "precision", "recall", "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params",
        "hold_masked8_mse", "hold_visible56_mse", "hold_zero_masked8_mse", "hold_masked8_r2", "hold_h1_to_l2_ratio",
    ]
    c_metrics = ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr")
    payload: dict[str, Any] = {
        "meta": {"suite": suite, "seeds": list(seeds), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "rules": {}, "contrasts_vs_baseline": {}, "extra_contrasts": {}, "per_dataset_cal005": [], "macro_cal005": [],
    }
    if suite == "dev19":
        ref_v4 = ROOT / "reports" / "fluid_ad_v4_dev19_ablation.csv"
        if ref_v4.exists():
            ref = pd.read_csv(ref_v4, dtype={"dataset": str, "channel": str})
            mrg = df_new[df_new["model"] == "FullWindow_SpectralNS"].merge(
                ref[ref["model"] == "SpectralNS_ShockOnly"], on=["dataset", "channel", "seed", "rule"], suffixes=("_cur", "_ref")
            )
            payload["exact_baseline_check"] = {
                "matched_rows": int(len(mrg)),
                "max_abs_diff": {k: float(np.max(np.abs(mrg[f"{k}_cur"].to_numpy(float) - mrg[f"{k}_ref"].to_numpy(float)))) for k in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "test_fpr") if len(mrg) > 0},
            }
        if audit_records:
            aud_df = pd.DataFrame(audit_records)
            payload["visible_only_invariance_and_leakage_audit"] = {
                m: {k: float(g[k].max()) for k in ("offset15_unif_max_abs", "offset15_unif_max_rel", "offset15_alt_max_abs", "offset15_alt_max_rel", "tail_perturb10_ptail_max_abs")}
                for m, g in aud_df.groupby("model")
            }

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    order = {m: i for i, m in enumerate(all_models)}
    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df, rule, all_models)
        tbl = s_avg.groupby("model", as_index=False)[[c for c in m_cols if c in s_avg.columns]].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        tbl = tbl.sort_values("model", key=lambda s: s.map(order))
        payload["rules"][rule] = tbl.to_dict("records")
        comps = [m for m in all_models if m != base_model and m in set(tbl["model"])]
        payload["contrasts_vs_baseline"][rule] = _paired_contrasts(s_avg, base_model, comps, c_metrics)
        if rule == "cal0.005":
            per_ds, macro = _dataset_breakdown(s_avg, all_models)
            payload["per_dataset_cal005"] = per_ds.to_dict("records")
            payload["macro_cal005"] = macro.to_dict("records")
            if "VisibleOnly_SpectralNS" in set(tbl["model"]) and "VisCentered_ZeroPred" in set(tbl["model"]):
                payload["extra_contrasts"]["VisibleOnly_vs_VisZeroPred_cal005"] = _paired_contrasts(s_avg, "VisCentered_ZeroPred", ["VisibleOnly_SpectralNS"], c_metrics)
        if rule in ("cal0.005", "SPOT", "posthoc_f01"):
            show = [c for c in ("model", "n_streams", "n_params", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr") if c in tbl.columns]
            print(f"\n=== {suite.upper()} ({rule}) ===")
            print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    if suite == "dev19":
        cal_s = _stream_rule_table(df_new, "cal0.005", list(DEV19_TRAINABLE))
        rc = ["hold_masked8_mse", "hold_visible56_mse", "hold_zero_masked8_mse", "hold_masked8_r2", "hold_h1_to_l2_ratio"]
        payload["hold_recon_mean"] = cal_s.groupby("model", as_index=False)[rc].mean().to_dict("records")
        payload["hold_recon_median"] = cal_s.groupby("model", as_index=False)[rc].median().to_dict("records")
        print("\n=== DEV-19 HELD-OUT RECON & PARSEVAL H1/L2 RATIO (MEDIAN) ===")
        print(pd.DataFrame(payload["hold_recon_median"]).to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    atomic_write_json(payload, out_json)
    print(f"\nSaved -> {out_json}", flush=True)


def run_smoke_test(device: torch.device) -> None:
    print("=== SMOKE TEST: MATHEMATICAL INVARIANTS & SPEED CHECK ===", flush=True)
    x_rand = torch.randn(16, 64, 9, device=device)
    fft = torch.fft.rfft(x_rand, dim=1) / 64.0
    cf = torch.full((1, 33, 1), 2.0, device=device)
    cf[:, 0, :], cf[:, -1, :] = 1.0, 1.0
    assert abs(float(torch.mean(torch.sum(cf * (fft.real ** 2 + fft.imag ** 2), dim=1)).item()) - float(torch.mean(x_rand ** 2).item())) < 1e-5

    p_base = sum(p.numel() for p in _build_model("FullWindow_SpectralNS", 25, 64).parameters())
    p_match = sum(p.numel() for p in _build_model("NoMeanSub_SpectralNS_Matched", 25, 64).parameters())
    p_nodc = sum(p.numel() for p in _build_model("NoDCBranch_SpectralNS", 25, 64).parameters())
    assert p_base == p_match and p_nodc < p_base
    print(f"[OK] Params K=25: Full={p_base} == NoMeanSub_Matched={p_match}, NoDC={p_nodc}")

    win_np = np.random.default_rng(0).normal(size=(128, 64, 9)).astype(np.float32)
    mean_tr, std_tr = compute_safe_scaler(win_np)
    z_gpu = _extract_zero_param_controls({"w": win_np}, mean_tr, std_tr, device, batch_size=64)
    assert float(np.max(np.abs(z_gpu["Classical_SpectralH1_ShockOnly"]["w"]["shock"] - extract_classical_spectral_h1(win_np, mean_tr, std_tr, 64)["shock"]))) < 1e-6
    assert float(np.max(np.abs(z_gpu["Classical_Fluid64_ShockOnly"]["w"]["shock"] - extract_classical_fluid64(win_np, mean_tr, std_tr, 64)["shock"]))) < 1e-6

    tmp_csv = ROOT / "reports" / "_smoke_round2_core.csv"
    df_d, aud = run_suite("dev19", _discover_streams("dev19")[:1], (42,), tmp_csv, batch_size=2048, resume=False)
    for r in aud:
        if r["model"] == "VisibleOnly_SpectralNS":
            assert r["offset15_unif_max_rel"] < 1e-4 and r["offset15_alt_max_rel"] < 1e-4 and r["tail_perturb10_ptail_max_abs"] == 0.0
    print(f"[OK] Dev-19 1-stream smoke rows={len(df_d)}, audit={aud}")
    tmp_csv.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("smoke", "dev19", "archive118", "holdout131", "summarize"))
    ap.add_argument("--suite", choices=("dev19", "archive118", "holdout131"), default="dev19")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    if args.stage == "smoke":
        run_smoke_test(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        return
    paths = {
        "dev19": (ROOT / "reports" / "spectralns_round2_dev19.csv", ROOT / "reports" / "spectralns_round2_dev19.json"),
        "archive118": (ROOT / "reports" / "spectralns_round2_arch118.csv", ROOT / "reports" / "spectralns_round2_arch118.json"),
        "holdout131": (ROOT / "reports" / "spectralns_round2_holdout131.csv", ROOT / "reports" / "spectralns_round2_holdout131.json"),
    }
    if args.stage == "summarize":
        summarize_suite(args.suite, paths[args.suite][0], paths[args.suite][1], seeds)
        return
    out_csv, out_json = paths[args.stage]
    _, aud = run_suite(args.stage, _discover_streams(args.stage), seeds, out_csv, batch_size=int(args.batch_size), resume=args.resume)
    summarize_suite(args.stage, out_csv, out_json, seeds, audit_records=aud)


if __name__ == "__main__":
    main()
