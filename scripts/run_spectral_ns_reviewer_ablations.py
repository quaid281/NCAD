#!/usr/bin/env python3
"""Suite 1 Reviewer Ablations for SpectralNSOperatorAD on Dev-19 (n=19, 3 seeds).

Evaluates two controlled ablation suites under the exact 5-block Dev-19 protocol
(`TRAIL_LEN=64`, `EDDY_LEN=8`, safe scaler, AdamW lr=1e-3, wd=1e-4, 12 epochs,
patience 4, `cal0.005`, `SPOT`, `posthoc_f01`, `posthoc_f05`, `ShockOnly` scoring):

  - Suite 1A (Masked Reconstruction Loss Ablation — Major Concern 2):
      1. `FullWindow_Baseline`  : exact deployed `MSE_full + 0.5 * H1_full`
      2. `MaskedOnly_L2`        : `MSE` strictly on 8 masked steps (`M=0`), zero visible, zero H1
      3. `MaskedOnly_L2_H1`     : `MSE_masked + 0.5 * H1_masked` (strictly 8-step masked patch)
      4. `Combined_lam025`      : `MSE_masked + 0.25 * MSE_visible + 0.5 * H1_full`
      5. `Combined_lam050`      : `MSE_masked + 0.50 * MSE_visible + 0.5 * H1_full`
      Logs held-out nominal (`X_hold`) masked 8-step MSE vs visible 56-step MSE & masked R^2.

  - Suite 1B (Component Isolation Ablation — Major Concern 5):
      1. `MeanSub_Linear`       : zero-mean centering + strictly linear masked predictor
      2. `MeanSub_PlainSpectral`: rFFT unconstrained linear channel mixer, NO Cayley, NO viscous damper
      3. `MeanSub_NoViscous`    : Cayley mixer kept, viscous damper fixed at 1.0
      4. `MeanSub_QROrthogonal` : Householder-QR orthogonal mixer (`parametrizations.orthogonal`)
      5. `MeanSub_NoH1Loss`     : `gamma=0` during training, `RMS + H1` at inference
      6. `MeanSub_L2ScoreOnly`  : exact full model checkpoint, RMS-only inference without H1 enstrophy
      7. `NoMeanSub_SpectralNS` : removes `x_dc` subtraction so raw `x_norm` enters spectral blocks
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
from torch.nn.utils.parametrizations import orthogonal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import src.models BEFORE scripts.tnnls_revision / src.scoring.
from src.models.fluid_ad import (
    SpectralNSBlock,
    SpectralNSOperatorAD,
    TailMatchedUnion,
    score_split_blocks,
)
from src.models.fluid_ad._common import (
    EXTRACT_BATCH_SIZE,
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    _stride_cap,
    compute_safe_scaler,
    extract_model_observables,
    rms_norm,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)
from src.models.fluid_ad.spectral_ns_operator import EDDY_LEN

from scripts.analyze_fluid_vs_sota import _bh_adjust
from scripts.run_laminar_paired_benchmarks import S, load_stream
from scripts.tnnls_revision.common_eval import (
    _series,
    atomic_write_csv,
    atomic_write_json,
    load_streams_19,
)
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_segs, _split_nominal_5block_post

SEEDS_DEFAULT = (42, 123, 456)
SHOCK_ONLY_CFG: dict[str, Any] = {"fusion": "max", "use_clamp": True, "mode": "shock_only"}

SUITE_1A_MODELS = (
    "FullWindow_Baseline",
    "MaskedOnly_L2",
    "MaskedOnly_L2_H1",
    "Combined_lam025",
    "Combined_lam050",
)
SUITE_1B_MODELS = (
    "FullWindow_Baseline",
    "MeanSub_Linear",
    "MeanSub_PlainSpectral",
    "MeanSub_NoViscous",
    "MeanSub_QROrthogonal",
    "MeanSub_NoH1Loss",
    "MeanSub_L2ScoreOnly",
    "NoMeanSub_SpectralNS",
)
ALL_ABLATION_MODELS = (
    "FullWindow_Baseline",
    "MaskedOnly_L2",
    "MaskedOnly_L2_H1",
    "Combined_lam025",
    "Combined_lam050",
    "MeanSub_Linear",
    "MeanSub_PlainSpectral",
    "MeanSub_NoViscous",
    "MeanSub_QROrthogonal",
    "MeanSub_NoH1Loss",
    "MeanSub_L2ScoreOnly",
    "NoMeanSub_SpectralNS",
)


def _h1_enstrophy(err: torch.Tensor) -> torch.Tensor:
    s_len = err.shape[1]
    fft = torch.fft.rfft(err, dim=1) / float(max(s_len, 1))
    omega = torch.linspace(0.0, 1.0, fft.shape[1], device=err.device, dtype=err.dtype).view(1, -1, 1)
    return torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2))


def _tail_shock_score(e_tail: torch.Tensor, include_h1: bool = True) -> torch.Tensor:
    rms = rms_norm(e_tail, dim=-1).mean(dim=1)
    if not include_h1:
        return rms
    fft = torch.fft.rfft(e_tail, dim=1) / float(max(e_tail.shape[1], 1))
    omega = torch.linspace(0.0, 1.0, fft.shape[1], device=e_tail.device, dtype=e_tail.dtype).view(1, -1, 1)
    h1_tail = torch.sqrt(torch.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2), dim=(1, 2)) + 1e-8)
    return 0.5 * rms + 0.5 * h1_tail


class SpectralNSLossVariant(SpectralNSOperatorAD):
    """Exact SpectralNSOperatorAD architecture with configurable loss objective (Suite 1A + NoH1Loss)."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32, loss_mode: str = "full_window") -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model)
        self.loss_mode = str(loss_mode)

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        if self.loss_mode == "full_window":
            return super().compute_loss(x_cur, rng=rng)

        x_norm, x_dc, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        dev = x_osc.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))

        starts = torch.randint(0, max(1, s_len - eddy + 1), (bsz, 1), device=dev, generator=rng)
        t_idx = torch.arange(s_len, device=dev).view(1, s_len)
        obs_mask = ((t_idx < starts) | (t_idx >= starts + eddy)).float().unsqueeze(-1)

        eps = torch.randn(x_osc.shape, device=dev, dtype=x_osc.dtype, generator=rng)
        x_in = obs_mask * (x_osc + 0.25 * eps) + (1.0 - obs_mask) * self.mask_token
        x_hat_osc = self._forward_osc(x_in, obs_mask)
        err_osc = x_hat_osc - x_osc

        if self.loss_mode == "full_no_h1":
            eps_dc = torch.randn(x_dc.shape, device=dev, dtype=x_dc.dtype, generator=rng)
            x_hat_dc = self.dc_net(x_dc + 0.15 * eps_dc)
            return F.mse_loss(x_hat_dc + x_hat_osc, x_norm)

        patch_idx = starts + torch.arange(eddy, device=dev).view(1, eddy)
        err_masked = torch.gather(err_osc, dim=1, index=patch_idx.unsqueeze(-1).expand(-1, -1, self.k_ch))
        mse_masked = torch.mean(err_masked ** 2)

        if self.loss_mode == "masked_only_l2":
            return mse_masked
        if self.loss_mode == "masked_only_l2_h1":
            return mse_masked + 0.5 * self._h1_enstrophy_loss(err_masked)

        vis_denom = torch.clamp(obs_mask.sum() * float(self.k_ch), min=1.0)
        mse_visible = torch.sum((err_osc ** 2) * obs_mask) / vis_denom
        l_h1_full = self._h1_enstrophy_loss(err_osc)
        if self.loss_mode == "combined_lam025":
            return mse_masked + 0.25 * mse_visible + 0.5 * l_h1_full
        if self.loss_mode == "combined_lam050":
            return mse_masked + 0.50 * mse_visible + 0.5 * l_h1_full
        raise ValueError(f"Unsupported loss_mode '{self.loss_mode}'.")

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        if self.loss_mode == "full_window":
            return super().val_loss(x_cur)
        e_tail, e_full, e_dc, _ = self._eval_eddy_residuals(x_cur)
        if self.loss_mode == "full_no_h1":
            return 0.5 * torch.mean(e_tail ** 2) + 0.5 * torch.mean(e_full ** 2) + torch.mean(e_dc ** 2)
        if self.loss_mode == "masked_only_l2":
            return torch.mean(e_tail ** 2)
        if self.loss_mode == "masked_only_l2_h1":
            return torch.mean(e_tail ** 2) + 0.5 * self._h1_enstrophy_loss(e_tail)
        if self.loss_mode == "combined_lam025":
            return torch.mean(e_tail ** 2) + 0.25 * torch.mean(e_full ** 2) + 0.5 * self._h1_enstrophy_loss(e_full)
        if self.loss_mode == "combined_lam050":
            return torch.mean(e_tail ** 2) + 0.50 * torch.mean(e_full ** 2) + 0.5 * self._h1_enstrophy_loss(e_full)
        raise ValueError(f"Unsupported loss_mode '{self.loss_mode}'.")

    def eval_masked_tail_full(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(p_tail, x_osc)` on the deterministic trailing-8 mask for held-out MSE diagnostics."""
        _, _, x_osc = self._split_galilean(x_cur)
        bsz, s_len, _ = x_osc.shape
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        m_tail = torch.ones((bsz, s_len, 1), device=x_osc.device, dtype=x_osc.dtype)
        m_tail[:, -eddy:, :] = 0.0
        p_tail = self._forward_osc(m_tail * x_osc + (1.0 - m_tail) * self.mask_token, m_tail)
        return p_tail, x_osc


class AblatedSpectralBlock(nn.Module):
    """Configurable spectral block for isolating Cayley orthogonality, Householder-QR, and viscosity."""

    def __init__(self, d_model: int, mixer: str = "cayley", use_viscous: bool = True) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mixer = str(mixer)
        self.use_viscous = bool(use_viscous)

        if self.mixer == "cayley":
            self.skew_raw = nn.Parameter(0.05 * torch.randn(self.d_model, self.d_model))
        elif self.mixer == "plain":
            init_w = torch.eye(self.d_model) + 0.05 * torch.randn(self.d_model, self.d_model)
            self.w_plain = nn.Parameter(init_w)
        elif self.mixer == "qr_householder":
            lin = orthogonal(nn.Linear(self.d_model, self.d_model, bias=False), orthogonal_map="householder")
            q_init, _ = torch.linalg.qr(torch.eye(self.d_model) + 0.05 * torch.randn(self.d_model, self.d_model))
            lin.weight = q_init
            self.orth_mix = lin
        else:
            raise ValueError(f"Unknown mixer '{self.mixer}'.")

        self.phase_slope = nn.Parameter(torch.zeros(1, 1, self.d_model))
        if self.use_viscous:
            self.raw_nu = nn.Parameter(torch.full((1, 1, self.d_model), -1.0))
        self.norm = nn.LayerNorm(self.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )

    def _mix_channels(self, u_re: torch.Tensor, u_im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mixer == "cayley":
            s_mat = 0.5 * (self.skew_raw - self.skew_raw.T)
            eye = torch.eye(self.d_model, device=s_mat.device, dtype=s_mat.dtype)
            u_orth = torch.linalg.solve(eye + s_mat, eye - s_mat)
            return u_re @ u_orth.T, u_im @ u_orth.T
        if self.mixer == "plain":
            return u_re @ self.w_plain.T, u_im @ self.w_plain.T
        return self.orth_mix(u_re), self.orth_mix(u_im)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s_len = h.shape[1]
        u_hat = torch.fft.rfft(h, dim=1)
        f_bins = u_hat.shape[1]
        omega = torch.linspace(0.0, 1.0, f_bins, device=h.device, dtype=h.dtype).view(1, f_bins, 1)

        re_rot, im_rot = self._mix_channels(u_hat.real, u_hat.imag)
        ang = self.phase_slope * omega
        c_ph, s_ph = torch.cos(ang), torch.sin(ang)
        if self.use_viscous:
            visc = torch.exp(-(F.softplus(self.raw_nu) + 1e-3) * (omega ** 2))
        else:
            visc = 1.0
        re_out = (re_rot * c_ph - im_rot * s_ph) * visc
        im_out = (re_rot * s_ph + im_rot * c_ph) * visc

        h_spec = torch.fft.irfft(torch.complex(re_out, im_out), n=s_len, dim=1)
        return h + h_spec + self.mlp(self.norm(h))


class AblatedSpectralNSAD(SpectralNSLossVariant):
    """SpectralNSOperatorAD with ablated spectral blocks (`PlainSpectral`, `NoViscous`, `QROrthogonal`)."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32, mixer: str = "cayley", use_viscous: bool = True) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model, loss_mode="full_window")
        self.blocks = nn.ModuleList([AblatedSpectralBlock(self.d_model, mixer=mixer, use_viscous=use_viscous) for _ in range(2)])


class _BaseMaskedWindowAD(nn.Module):
    """Shared scaler, contiguous 8-step masking, and antithetic evaluation for ablation backbones."""

    mean: torch.Tensor
    std: torch.Tensor
    eval_eps: torch.Tensor

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, center_dc: bool = True) -> None:
        super().__init__()
        self.k_ch, self.s_len, self.center_dc = int(k_ch), int(s_len), bool(center_dc)
        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        gen = torch.Generator().manual_seed(0)
        self.register_buffer("eval_eps", torch.randn((1, self.s_len, self.k_ch), generator=gen), persistent=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.k_ch))

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def _prep_target(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x_cur - self.mean) / self.std
        x_dc = x_norm.mean(dim=1, keepdim=True)
        return (x_norm - x_dc, x_dc) if self.center_dc else (x_norm, x_dc)

    def _forward_core(self, x_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        tgt, _ = self._prep_target(x_cur)
        bsz, s_len, _ = tgt.shape
        dev = tgt.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        starts = torch.randint(0, max(1, s_len - eddy + 1), (bsz, 1), device=dev, generator=rng)
        t_idx = torch.arange(s_len, device=dev).view(1, s_len)
        obs_mask = ((t_idx < starts) | (t_idx >= starts + eddy)).float().unsqueeze(-1)
        eps = torch.randn(tgt.shape, device=dev, dtype=tgt.dtype, generator=rng)
        x_hat = self._forward_core(obs_mask * (tgt + 0.25 * eps) + (1.0 - obs_mask) * self.mask_token, obs_mask)
        return F.mse_loss(x_hat, tgt) + 0.5 * _h1_enstrophy(x_hat - tgt)

    def _eval_residuals(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tgt, x_dc = self._prep_target(x_cur)
        bsz, s_len, _ = tgt.shape
        dev = tgt.device
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        m_tail = torch.ones((bsz, s_len, 1), device=dev, dtype=tgt.dtype)
        m_tail[:, -eddy:, :] = 0.0
        m_full = torch.ones((bsz, s_len, 1), device=dev, dtype=tgt.dtype)
        noise = 0.25 * self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)
        x_in = torch.cat([m_tail * tgt + (1.0 - m_tail) * self.mask_token, tgt + noise, tgt - noise], dim=0)
        p_tail, p_pos, p_neg = self._forward_core(x_in, torch.cat([m_tail, m_full, m_full], dim=0)).chunk(3, dim=0)
        return p_tail[:, -eddy:, :] - tgt[:, -eddy:, :], 0.5 * (p_pos + p_neg) - tgt, x_dc

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        e_tail, e_full, _ = self._eval_residuals(x_cur)
        return 0.5 * torch.mean(e_tail ** 2) + 0.5 * torch.mean(e_full ** 2) + 0.5 * _h1_enstrophy(e_full)

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        e_tail, e_full, x_dc = self._eval_residuals(x_cur)
        st_osc = rms_norm(e_full, dim=-1).mean(dim=1)
        state = 0.5 * st_osc + 0.5 * torch.sqrt(torch.mean(x_dc ** 2, dim=(1, 2)) + 1e-8) if self.center_dc else st_osc
        return {"shock": _tail_shock_score(e_tail, include_h1=True), "state": state}

    def eval_masked_tail_full(self, x_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tgt, _ = self._prep_target(x_cur)
        bsz, s_len, _ = tgt.shape
        eddy = min(EDDY_LEN, max(1, s_len // 4))
        m_tail = torch.ones((bsz, s_len, 1), device=tgt.device, dtype=tgt.dtype)
        m_tail[:, -eddy:, :] = 0.0
        return self._forward_core(m_tail * tgt + (1.0 - m_tail) * self.mask_token, m_tail), tgt


class MeanSubLinearAD(_BaseMaskedWindowAD):
    """Galilean zero-mean centering + strictly linear masked temporal-channel predictor (Suite 1B-1)."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, center_dc=True)
        self.in_proj = nn.Linear(self.k_ch + 1, int(d_model))
        self.time_mix = nn.Linear(self.s_len, self.s_len)
        self.out_proj = nn.Linear(int(d_model), self.k_ch)

    def _forward_core(self, x_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        h = self.time_mix(self.in_proj(torch.cat([x_in, obs_mask], dim=-1)).transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(h)
        return out - out.mean(dim=1, keepdim=True)


class NoMeanSubSpectralNSAD(_BaseMaskedWindowAD):
    """SpectralNSOperatorAD WITHOUT `x_dc` subtraction: raw `x_norm` enters spectral blocks (Suite 1B-7)."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, center_dc=False)
        d_bot = min(16, max(4, self.k_ch))
        self.in_proj = nn.Linear(self.k_ch + 1, int(d_model))
        self.blocks = nn.ModuleList([SpectralNSBlock(int(d_model)) for _ in range(2)])
        self.out_norm = nn.LayerNorm(int(d_model))
        self.out_head = nn.Sequential(nn.Linear(int(d_model), d_bot), nn.SiLU(), nn.Linear(d_bot, self.k_ch))

    def _forward_core(self, x_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(torch.cat([x_in, obs_mask], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(self.out_norm(h))


def _build_variant(name: str, k_ch: int, s_len: int) -> nn.Module:
    if name == "FullWindow_Baseline":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="full_window")
    if name == "MaskedOnly_L2":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="masked_only_l2")
    if name == "MaskedOnly_L2_H1":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="masked_only_l2_h1")
    if name == "Combined_lam025":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="combined_lam025")
    if name == "Combined_lam050":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="combined_lam050")
    if name == "MeanSub_Linear":
        return MeanSubLinearAD(k_ch, s_len=s_len)
    if name == "MeanSub_PlainSpectral":
        return AblatedSpectralNSAD(k_ch, s_len=s_len, mixer="plain", use_viscous=False)
    if name == "MeanSub_NoViscous":
        return AblatedSpectralNSAD(k_ch, s_len=s_len, mixer="cayley", use_viscous=False)
    if name == "MeanSub_QROrthogonal":
        return AblatedSpectralNSAD(k_ch, s_len=s_len, mixer="qr_householder", use_viscous=True)
    if name == "MeanSub_NoH1Loss":
        return SpectralNSLossVariant(k_ch, s_len=s_len, loss_mode="full_no_h1")
    if name == "NoMeanSub_SpectralNS":
        return NoMeanSubSpectralNSAD(k_ch, s_len=s_len)
    raise ValueError(f"Unknown trainable variant '{name}'.")


def _extract_l2_only_observables(
    model: SpectralNSOperatorAD, windows: np.ndarray, device: torch.device, batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, np.ndarray]:
    if len(windows) == 0:
        return {"shock": np.empty(0, dtype=np.float32), "state": np.empty(0, dtype=np.float32)}
    model.eval()
    sh_buf, st_buf = [], []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            e_tail, e_full, e_dc, x_dc = model._eval_eddy_residuals(xb)
            shock = rms_norm(e_tail, dim=-1).mean(dim=1)
            st_osc = rms_norm(e_full, dim=-1).mean(dim=1)
            st_dc = torch.sqrt(torch.mean(e_dc ** 2, dim=(1, 2)) + 0.25 * torch.mean(x_dc ** 2, dim=(1, 2)) + 1e-8)
            sh_buf.append(shock.detach().cpu().numpy().astype(np.float32))
            st_buf.append((0.5 * st_osc + 0.5 * st_dc).detach().cpu().numpy().astype(np.float32))
    return {"shock": np.concatenate(sh_buf, axis=0), "state": np.concatenate(st_buf, axis=0)}


def _compute_hold_recon_metrics(
    model: nn.Module, hold_windows: np.ndarray, device: torch.device, batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, float]:
    """Measure held-out nominal (`X_hold`) masked 8-step MSE vs visible 56-step MSE & masked R^2."""
    if len(hold_windows) == 0:
        return {
            "hold_masked8_mse": float("nan"),
            "hold_visible56_mse": float("nan"),
            "hold_zero_masked8_mse": float("nan"),
            "hold_masked8_r2": float("nan"),
        }
    model.eval()
    m_sq, v_sq, z_sq = 0.0, 0.0, 0.0
    m_cnt, v_cnt = 0, 0
    eddy = min(EDDY_LEN, max(1, hold_windows.shape[1] // 4))
    with torch.inference_mode():
        for i in range(0, len(hold_windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(hold_windows[i : i + batch_size])).float().to(device)
            p_tail, tgt = model.eval_masked_tail_full(xb)  # type: ignore[operator]
            err = (p_tail - tgt).to(torch.float64)
            tgt64 = tgt.to(torch.float64)
            e_m = err[:, -eddy:, :]
            e_v = err[:, :-eddy, :]
            t_m = tgt64[:, -eddy:, :]
            m_sq += float(torch.sum(e_m ** 2).detach().cpu().item())
            v_sq += float(torch.sum(e_v ** 2).detach().cpu().item())
            z_sq += float(torch.sum(t_m ** 2).detach().cpu().item())
            m_cnt += int(e_m.numel())
            v_cnt += int(e_v.numel())
    m_mse = m_sq / max(m_cnt, 1)
    v_mse = v_sq / max(v_cnt, 1)
    z_mse = z_sq / max(m_cnt, 1)
    r2 = 1.0 - (m_mse / max(z_mse, 1e-12))
    return {
        "hold_masked8_mse": float(m_mse),
        "hold_visible56_mse": float(v_mse),
        "hold_zero_masked8_mse": float(z_mse),
        "hold_masked8_r2": float(r2),
    }


def _record_variant(
    name: str,
    obs: dict[str, dict[str, np.ndarray]],
    n_cal_w: int,
    sp: dict[str, Any],
    ds: str,
    ch: str,
    k_ch: int,
    t_nom: int,
    sd: int,
    n_params: int,
    seed_dt: float,
    recon: dict[str, float],
    y: np.ndarray,
    cache: dict[str, Any],
    rows: list[dict[str, Any]],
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
    if cache["has_both"]:
        ep = exact_pauc_er(t_s, y_tl, segs, max_fprs=(0.05, 0.01))
        ep05, ep01 = float(ep["exact_pauc_05"]), float(ep["exact_pauc_01"])
    else:
        ep05, ep01 = float("nan"), float("nan")
    meta = {
        "dataset": str(ds),
        "channel": str(ch),
        "k_channels": int(k_ch),
        "t_nom": int(t_nom),
        "seed": int(sd),
        "n_cal": float(len(sp["va_w"]) // 2),
        "n_params": int(n_params),
        "seed_time_s": float(seed_dt),
        "exact_pauc_05": ep05,
        "exact_pauc_01": ep01,
        **recon,
    }
    eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_ablation_suite(
    streams: list[tuple[str, str]],
    seeds: tuple[int, ...],
    out_csv: Path,
    resume: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    trainable_variants = [m for m in ALL_ABLATION_MODELS if m != "MeanSub_L2ScoreOnly"]
    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), m) in done for sd in seeds for m in ALL_ABLATION_MODELS):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
        val_src = sp["val_mon_w"] if len(sp["val_mon_w"]) > 0 else sp["tr_w"][-max(1, len(sp["tr_w"]) // 10) :]
        val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
        mean_tr, std_tr = compute_safe_scaler(tr_sub)
        splits, n_cal_w = slice_post_blocks(sp["post_w"], sp["te_w"], sp, TRAIL_LEN)
        hold_w = splits["va"][n_cal_w + S :] if len(splits["va"]) > n_cal_w + S else splits["va"][n_cal_w:]
        cache: dict[str, Any] = {}

        for sd in seeds:
            if all((str(ds), str(ch), int(sd), m) in done for m in ALL_ABLATION_MODELS):
                continue
            for vname in trainable_variants:
                need_main = (str(ds), str(ch), int(sd), vname) not in done
                need_l2 = (vname == "FullWindow_Baseline") and ((str(ds), str(ch), int(sd), "MeanSub_L2ScoreOnly") not in done)
                if not need_main and not need_l2:
                    continue
                ts = time.perf_counter()
                torch.manual_seed(int(sd))
                model = _build_variant(vname, k_ch, int(tr_sub.shape[1])).to(device)
                model.set_scaler(mean_tr, std_tr)  # type: ignore[operator]
                n_params = int(sum(p.numel() for p in model.parameters()))
                if n_params > 500_000:
                    raise RuntimeError(f"{vname} parameter count {n_params} exceeds 500_000 limit.")
                train_fluid_model(model, tr_sub, val_sub, seed=int(sd), device=device)
                dt = float(time.perf_counter() - ts)
                recon = _compute_hold_recon_metrics(model, hold_w, device)

                if need_main:
                    obs = {k: extract_model_observables(model, v, device) for k, v in splits.items()}
                    _record_variant(vname, obs, n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, recon, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), vname))
                if need_l2:
                    assert isinstance(model, SpectralNSOperatorAD)
                    obs_l2 = {k: _extract_l2_only_observables(model, v, device) for k, v in splits.items()}
                    _record_variant("MeanSub_L2ScoreOnly", obs_l2, n_cal_w, sp, ds, ch, k_ch, t_nom, int(sd), n_params, dt, recon, y, cache, rows)
                    done.add((str(ds), str(ch), int(sd), "MeanSub_L2ScoreOnly"))
                del model
                gc.collect()

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        print(f"[ABL-D19 {idx:2d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)

    return pd.DataFrame(rows)


def _stream_rule_table(df: pd.DataFrame, rule: str, models: tuple[str, ...]) -> pd.DataFrame:
    sub = df[(df["rule"] == rule) & (df["model"].isin(models))].copy()
    sub["stream"] = sub["dataset"].astype(str) + ":" + sub["channel"].astype(str)
    spot = df[df["rule"] == "SPOT"].copy()
    spot["stream"] = spot["dataset"].astype(str) + ":" + spot["channel"].astype(str)
    spot_pr = spot.groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 2000, seed: int = 12345) -> tuple[float, float]:
    arr = vals[np.isfinite(vals)]
    if len(arr) < 2:
        m = float(arr[0]) if len(arr) == 1 else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_vs_baseline(df: pd.DataFrame, base: str, comps: tuple[str, ...]) -> list[dict[str, Any]]:
    tests = [
        ("cal0.005", ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr")),
        ("SPOT", ("event_recall", "er_excess_perm", "f1", "test_fpr")),
        ("posthoc_f01", ("event_recall", "er_excess_perm", "f1")),
        ("posthoc_f05", ("event_recall", "er_excess_perm", "f1")),
    ]
    raw: list[dict[str, Any]] = []
    for rule, cols in tests:
        s_avg = _stream_rule_table(df, rule, (base, *comps))
        b_df = s_avg[s_avg["model"] == base].set_index("stream")
        if b_df.empty:
            continue
        for comp in comps:
            c_df = s_avg[s_avg["model"] == comp].set_index("stream")
            common = b_df.index.intersection(c_df.index)
            for col in cols:
                if col not in b_df.columns or col not in c_df.columns:
                    continue
                diff = (c_df.loc[common, col] - b_df.loc[common, col]).to_numpy(dtype=np.float64)
                diff = diff[np.isfinite(diff)]
                if len(diff) < 2:
                    continue
                pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                lo, hi = _bootstrap_ci_mean(diff)
                raw.append({
                    "rule": rule,
                    "comparator": comp,
                    "baseline": base,
                    "metric": col,
                    "n_streams": int(len(diff)),
                    "comp_mean": float(np.mean(c_df.loc[common, col])),
                    "base_mean": float(np.mean(b_df.loc[common, col])),
                    "diff_mean": float(np.mean(diff)),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "p_wilcoxon": pval,
                })
    for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
        r["p_bh"] = float(pb)
    return raw


def _cross_check_v4(df: pd.DataFrame) -> dict[str, Any]:
    ref_path = ROOT / "reports" / "fluid_ad_v4_dev19_ablation.csv"
    if not ref_path.exists():
        return {"reference_exists": False}
    ref = pd.read_csv(ref_path, dtype={"dataset": str, "channel": str})
    ref_sub = ref[ref["model"] == "SpectralNS_ShockOnly"].copy()
    cur_sub = df[df["model"] == "FullWindow_Baseline"].copy()
    keys = ["dataset", "channel", "seed", "rule"]
    merged = cur_sub.merge(ref_sub, on=keys, suffixes=("_cur", "_ref"))
    metrics = ("pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc", "event_recall", "f1", "test_fpr", "hold_fpr")
    diffs: dict[str, float] = {}
    for m in metrics:
        a = merged[f"{m}_cur"].to_numpy(dtype=np.float64)
        b = merged[f"{m}_ref"].to_numpy(dtype=np.float64)
        valid = np.isfinite(a) & np.isfinite(b)
        diffs[m] = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else float("nan")
    return {
        "reference_exists": True,
        "reference_file": str(ref_path.name),
        "matched_rows": int(len(merged)),
        "max_abs_diff": diffs,
    }


def summarize_results(df: pd.DataFrame, out_json: Path, seeds: tuple[int, ...]) -> None:
    metric_cols = [
        "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc",
        "event_recall", "er_excess_perm", "f1", "precision", "recall",
        "hold_fpr", "test_fpr", "fa_ep_1k_test", "n_params",
        "hold_masked8_mse", "hold_visible56_mse", "hold_zero_masked8_mse", "hold_masked8_r2",
    ]
    payload: dict[str, Any] = {
        "meta": {
            "n_streams": int((df["dataset"].astype(str) + ":" + df["channel"].astype(str)).nunique()),
            "seeds": list(seeds),
            "masked_only_l2_h1_scope": "masked_8step_patch",
            "scorer": "TailMatchedUnion(mode='shock_only')",
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "exact_baseline_check": _cross_check_v4(df),
        "suite_1a": {},
        "suite_1b": {},
        "hold_recon": [],
        "contrasts_1a": _paired_vs_baseline(df, "FullWindow_Baseline", tuple(m for m in SUITE_1A_MODELS if m != "FullWindow_Baseline")),
        "contrasts_1b": _paired_vs_baseline(df, "FullWindow_Baseline", tuple(m for m in SUITE_1B_MODELS if m != "FullWindow_Baseline")),
    }

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    for label, mod_list in (("suite_1a", SUITE_1A_MODELS), ("suite_1b", SUITE_1B_MODELS)):
        for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
            s_avg = _stream_rule_table(df, rule, mod_list)
            cols = [c for c in metric_cols if c in s_avg.columns]
            tbl = s_avg.groupby("model", as_index=False)[cols].mean()
            tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
            order = {m: i for i, m in enumerate(mod_list)}
            tbl = tbl.sort_values("model", key=lambda s: s.map(order))
            payload[label][rule] = tbl.to_dict("records")
            if rule in ("cal0.005", "posthoc_f01"):
                show = ["model", "pauc_er_05", "pauc_er_01", "exact_pauc_05", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params"]
                show = [c for c in show if c in tbl.columns]
                print(f"\n=== {label.upper()} ({rule}) ===")
                print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    cal_all = _stream_rule_table(df, "cal0.005", ALL_ABLATION_MODELS)
    rec_cols = ["hold_masked8_mse", "hold_visible56_mse", "hold_zero_masked8_mse", "hold_masked8_r2"]
    order_all = {m: i for i, m in enumerate(ALL_ABLATION_MODELS)}
    rec_mean = cal_all.groupby("model", as_index=False)[rec_cols].mean().sort_values("model", key=lambda s: s.map(order_all))
    rec_med = cal_all.groupby("model", as_index=False)[rec_cols].median().sort_values("model", key=lambda s: s.map(order_all))
    payload["hold_recon"] = rec_mean.to_dict("records")
    payload["hold_recon_median"] = rec_med.to_dict("records")
    print("\n=== HELD-OUT NOMINAL (X_hold) RECONSTRUCTION DIAGNOSTICS (MEDIAN / MEAN) ===")
    print(rec_med.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
    print("\n=== EXACT BASELINE CROSS-CHECK VS fluid_ad_v4_dev19_ablation.csv ===")
    print(payload["exact_baseline_check"], flush=True)

    atomic_write_json(payload, out_json)
    print(f"\nSaved JSON summary -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="Run 1-stream, 1-seed smoke test first.")
    ap.add_argument("--summarize-only", action="store_true", help="Rebuild JSON summary from existing CSV.")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--out-csv", type=Path, default=ROOT / "reports" / "spectralns_reviewer_ablations_dev19.csv")
    ap.add_argument("--out-json", type=Path, default=ROOT / "reports" / "spectralns_reviewer_ablations_dev19.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds)
    if args.summarize_only:
        df = pd.read_csv(args.out_csv, dtype={"dataset": str, "channel": str})
        summarize_results(df, args.out_json, seeds)
        return
    streams = load_streams_19()
    if args.smoke:
        out_csv = ROOT / "reports" / "_smoke_spectralns_reviewer_ablations.csv"
        out_json = ROOT / "reports" / "_smoke_spectralns_reviewer_ablations.json"
        df = run_ablation_suite(streams[:1], (seeds[0],), out_csv, resume=False)
        summarize_results(df, out_json, (seeds[0],))
        out_csv.unlink(missing_ok=True)
        out_json.unlink(missing_ok=True)
        return
    summarize_results(run_ablation_suite(streams, seeds, args.out_csv, resume=args.resume), args.out_json, seeds)


if __name__ == "__main__":
    main()
