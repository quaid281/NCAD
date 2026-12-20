#!/usr/bin/env python3
"""Decisive Experiment 3: Fair 2x6 Factorial Comparison (Uncentered vs. Window-Mean-Centered).

Trains and calibrates all missing cells of the 2x6 (+ SpectralNS) factorial matrix from scratch
under identical 5-block chronological splits, 3 seeds {42, 123, 456}, and identical finite-window
mean subtraction (`x_osc = x_norm - mean(x_norm, dim=1, keepdim=True)`) applied per window BEFORE
encoding and as the reconstruction target across Dev-19 (n=19) and Archive-118 (n=118):
  1. `Uncentered_Linear`       : exact `MeanSub_Linear` twin without window-mean subtraction
  2. `Uncentered_AE`           : 2-layer Conv1d/MLP AE on trailing 64-step windows (~13k params)
  3. `Centered_AE`             : identical Conv1d/MLP AE with window-mean subtraction (~13k params)
  4. `Centered_BrenierFlow`    : exact `BrenierFlowAD` on window-mean-centered 64-step windows (`ShockOnly`)
  5. `Centered_HelmholtzFluid` : exact `HelmholtzFluidNet` on window-mean-centered 64-step windows (`ShockOnly`)
  6. `Centered_CATCH`          : exact repo `CATCH` on window-mean-centered windows
  7. `Centered_TimesNet`       : exact repo `TimesNet` on window-mean-centered windows
"""

from __future__ import annotations

import argparse
import gc
import glob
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
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.models.baselines import CATCH, TimesNet
from src.models.fluid_ad import BrenierFlowAD, HelmholtzFluidNet, TailMatchedUnion, score_split_blocks
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    TRAIN_EPOCHS,
    TRAIN_PATIENCE,
    _stride_cap,
    compute_safe_scaler,
    extract_model_observables,
    rms_norm,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)
from src.models.fluid_ad.spectral_ns_operator import EDDY_LEN

from scripts.analyze_fluid_vs_sota import _bh_adjust, _boot_ci, _cluster_stats
from scripts.run_laminar_paired_benchmarks import C, S, W, load_stream
from scripts.run_spectral_ns_reviewer_ablations import _BaseMaskedWindowAD
from scripts.tnnls_revision.common_eval import (
    DEVELOPMENT_STREAMS,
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
FACTORIAL_MODELS = (
    "Uncentered_Linear", "Uncentered_AE", "Centered_AE",
    "Centered_BrenierFlow", "Centered_HelmholtzFluid", "Centered_CATCH", "Centered_TimesNet",
)
FACTORIAL_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("Linear", "Uncentered_Linear", "MeanSub_Linear"),
    ("ConvMLP_AE", "Uncentered_AE", "Centered_AE"),
    ("BrenierFlow", "BrenierFlow_ShockOnly", "Centered_BrenierFlow"),
    ("HelmholtzFluid", "HelmholtzFluid_ShockOnly", "Centered_HelmholtzFluid"),
    ("CATCH", "CATCH", "Centered_CATCH"),
    ("TimesNet", "TimesNet", "Centered_TimesNet"),
    ("SpectralNS", "NoMeanSub_SpectralNS_Matched", "SpectralNS_ShockOnly"),
)


def _discover_streams(suite: str) -> list[tuple[str, str]]:
    if suite == "dev19":
        return load_streams_19()
    if suite == "archive118":
        lines = (ROOT / "reports" / "streams_141_tier2.txt").read_text(encoding="utf-8").splitlines()
        return [(d, c) for d, c in (tuple(ln.strip().split(":")) for ln in lines if ln.strip()) if (d.lower(), c) not in DEVELOPMENT_STREAMS]
    raise ValueError(f"Unsupported suite '{suite}'.")


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _center_window(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=1, keepdim=True)


class UncenteredLinearAD(_BaseMaskedWindowAD):
    """Exact `MeanSub_Linear` architecture WITHOUT window-mean subtraction (`center_dc=False`)."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 32) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, center_dc=False)
        self.in_proj = nn.Linear(self.k_ch + 1, int(d_model))
        self.time_mix = nn.Linear(self.s_len, self.s_len)
        self.out_proj = nn.Linear(int(d_model), self.k_ch)

    def _forward_core(self, x_in: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        h = self.time_mix(self.in_proj(torch.cat([x_in, obs_mask], dim=-1)).transpose(1, 2)).transpose(1, 2)
        return self.out_proj(h)


class ConvMLPAE(nn.Module):
    """Clean 2-layer strided Conv1d + MLP bottleneck AE on trailing 64-step windows (~13k params)."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_hid: int = 32, d_bot: int = 16, center_dc: bool = False) -> None:
        super().__init__()
        self.k_ch, self.s_len, self.center_dc = int(k_ch), int(s_len), bool(center_dc)
        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        self.in_proj = nn.Linear(self.k_ch, d_hid)
        self.enc_conv1 = nn.Conv1d(d_hid, d_hid, kernel_size=3, stride=2, padding=1)
        self.enc_conv2 = nn.Conv1d(d_hid, d_bot, kernel_size=3, stride=2, padding=1)
        self.bot_norm = nn.LayerNorm(d_bot)
        self.bot_mlp = nn.Sequential(nn.Linear(d_bot, d_hid), nn.SiLU(), nn.Linear(d_hid, d_bot))
        self.dec_conv1 = nn.ConvTranspose1d(d_bot, d_hid, kernel_size=4, stride=2, padding=1)
        self.dec_conv2 = nn.ConvTranspose1d(d_hid, d_hid, kernel_size=4, stride=2, padding=1)
        self.out_norm = nn.LayerNorm(d_hid)
        self.out_proj = nn.Linear(d_hid, self.k_ch)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def _prep(self, x_cur: torch.Tensor) -> torch.Tensor:
        x_norm = (x_cur - self.mean) / self.std
        return _center_window(x_norm) if self.center_dc else x_norm

    def _forward_ae(self, x_in: torch.Tensor) -> torch.Tensor:
        s_orig = x_in.shape[1]
        pad = (4 - (s_orig % 4)) % 4
        if pad > 0:
            x_in = F.pad(x_in, (0, 0, 0, pad))
        h = F.silu(self.enc_conv2(F.silu(self.enc_conv1(F.silu(self.in_proj(x_in)).transpose(1, 2)))))
        z = h.transpose(1, 2)
        z = z + self.bot_mlp(self.bot_norm(z))
        h = F.silu(self.dec_conv2(F.silu(self.dec_conv1(z.transpose(1, 2))))).transpose(1, 2)
        out = self.out_proj(self.out_norm(h))
        return out[:, :s_orig, :] if pad > 0 else out

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        tgt = self._prep(x_cur)
        eps = torch.randn(tgt.shape, device=tgt.device, dtype=tgt.dtype, generator=rng)
        return F.mse_loss(self._forward_ae(tgt + 0.15 * eps), tgt)

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        tgt = self._prep(x_cur)
        return F.mse_loss(self._forward_ae(tgt), tgt)

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        tgt = self._prep(x_cur)
        err = self._forward_ae(tgt) - tgt
        eddy = min(EDDY_LEN, max(1, err.shape[1] // 4))
        return {"shock": rms_norm(err[:, -eddy:, :], dim=-1).mean(dim=1), "state": rms_norm(err, dim=-1).mean(dim=1)}


class _CenteredScalerMixin:
    """Mixin applying safe global scaling + window-mean subtraction while keeping base `(mean=0, std=1)`."""

    k_ch: int
    orig_mean: torch.Tensor
    orig_std: torch.Tensor

    def _init_orig_scaler(self) -> None:
        self.register_buffer("orig_mean", torch.zeros(1, 1, self.k_ch), persistent=True)  # type: ignore[attr-defined]
        self.register_buffer("orig_std", torch.ones(1, 1, self.k_ch), persistent=True)  # type: ignore[attr-defined]

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.orig_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.orig_mean.device).view(1, 1, self.k_ch))
        self.orig_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.orig_std.device).view(1, 1, self.k_ch))

    def _center_norm(self, x_cur: torch.Tensor) -> torch.Tensor:
        return _center_window((x_cur - self.orig_mean) / self.orig_std)


class CenteredBrenierFlowAD(_CenteredScalerMixin, BrenierFlowAD):
    """Exact `BrenierFlowAD` trained & scored on window-mean-centered 64-step `x_osc`."""

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 48) -> None:
        super().__init__(k_ch=k_ch, s_len=s_len, d_model=d_model)
        self._init_orig_scaler()

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        return super().compute_loss(self._center_norm(x_cur), rng=rng)

    def _antithetic_quadrature_residuals(self, x_cur: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        return super()._antithetic_quadrature_residuals(self._center_norm(x_cur))


class CenteredHelmholtzFluidNet(_CenteredScalerMixin, HelmholtzFluidNet):
    """Exact `HelmholtzFluidNet` trained & scored on window-mean-centered 64-step `x_osc`."""

    def __init__(self, k_ch: int) -> None:
        super().__init__(k_ch=k_ch)
        self._init_orig_scaler()

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        return super().compute_loss(self._center_norm(x_cur), rng=rng)

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        return super().val_loss(self._center_norm(x_cur))

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        return super().extract_observables(self._center_norm(x_cur))

    @torch.inference_mode()
    def fit_forcing_whitener(self, tr_sub: np.ndarray, device: torch.device, batch_size: int = 256) -> None:
        chunks = [
            self._center_norm(torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).float().to(device)).detach().cpu().numpy()
            for i in range(0, len(tr_sub), batch_size)
        ]
        tr_osc = np.concatenate(chunks, axis=0) if chunks else np.empty_like(tr_sub)
        super().fit_forcing_whitener(tr_osc, device=device, batch_size=batch_size)


def _train_eval_trail64(
    model_name: str, tr_sub: np.ndarray, val_sub: np.ndarray, mean_tr: np.ndarray, std_tr: np.ndarray,
    splits: dict[str, np.ndarray], n_cal_w: int, k_ch: int, seed: int, device: torch.device,
    epochs_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    s_len = int(tr_sub.shape[1])
    builders: dict[str, nn.Module] = {
        "Uncentered_Linear": UncenteredLinearAD(k_ch, s_len=s_len),
        "Uncentered_AE": ConvMLPAE(k_ch, s_len=s_len, center_dc=False),
        "Centered_AE": ConvMLPAE(k_ch, s_len=s_len, center_dc=True),
        "Centered_BrenierFlow": CenteredBrenierFlowAD(k_ch, s_len=s_len),
        "Centered_HelmholtzFluid": CenteredHelmholtzFluidNet(k_ch),
    }
    if model_name not in builders:
        raise ValueError(f"Unknown trailing-64 model '{model_name}'.")
    model = builders[model_name].to(device)
    model.set_scaler(mean_tr, std_tr)  # type: ignore[operator]
    n_params = _count_params(model)
    epochs = int(epochs_override) if epochs_override is not None else TRAIN_EPOCHS
    patience = 0 if epochs_override is not None else TRAIN_PATIENCE
    train_fluid_model(model, tr_sub, val_sub, seed=int(seed), device=device, epochs=epochs, patience=patience)
    if isinstance(model, CenteredHelmholtzFluidNet):
        model.fit_forcing_whitener(tr_sub, device=device)

    obs = {k: extract_model_observables(model, v, device) for k, v in splits.items()}
    sc = TailMatchedUnion(**SHOCK_ONLY_CFG).fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    va_s, te_s = score_split_blocks(sc, obs["va"], obs["te"], n_cal_w)
    dt = float(time.perf_counter() - t0)
    del model
    gc.collect()
    return va_s, te_s, n_params, dt


def _train_eval_centered_catch(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device, epochs_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Exact repo `CATCH` trained & scored from scratch on window-mean-centered `(B, W, K)` windows."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device)
    n_params = _count_params(model)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = _center_window(torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device))
    val_gpu = _center_window(torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device))
    epochs = int(epochs_override) if epochs_override is not None else 10

    for _ in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(b)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            v_losses = [float(model.compute_loss(val_gpu[i : i + 64]).detach().cpu().item()) for i in range(0, len(val_gpu), 64)]
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-5:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if epochs_override is None and no_imp >= 4:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 256):
                b = _center_window(torch.from_numpy(np.ascontiguousarray(w[i : i + 256])).float().to(device))
                chunks.append(model.compute_anomaly_scores(b, context_len=C).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    va_s, te_s = _score(va_w), _score(te_w)
    dt = float(time.perf_counter() - t0)
    del model, tr_gpu, val_gpu, opt, best_state
    gc.collect()
    return va_s, te_s, n_params, dt


def _train_eval_centered_timesnet(
    tr_w: np.ndarray, val_mon_w: np.ndarray, va_w: np.ndarray, te_w: np.ndarray,
    k_ch: int, seed: int, device: torch.device, epochs_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Exact repo `TimesNet` trained & scored from scratch on window-mean-centered `(B, W, K)` windows."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    tr_sub = tr_w[np.linspace(0, len(tr_w) - 1, 1536, dtype=int)] if len(tr_w) > 1536 else tr_w
    model = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device)
    n_params = _count_params(model)
    epochs = int(epochs_override) if epochs_override is not None else 10
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = 64 if len(tr_sub) >= 256 else 16
    tr_gpu = _center_window(torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device))
    val_gpu = _center_window(torch.from_numpy(np.ascontiguousarray(val_mon_w)).float().to(device))

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_gpu), device=device)
        for i in range(0, len(perm), bs):
            b = tr_gpu[perm[i : i + bs]]
            loss = F.mse_loss(model(b), b)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        tot, n_v = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_gpu), 512):
                vb = val_gpu[i : i + 512]
                tot += float(F.mse_loss(model(vb), vb).detach().cpu().item()) * len(vb)
                n_v += len(vb)
        v_loss = tot / max(n_v, 1)
        if ep == 1 or v_loss < best_loss - 1e-4:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if epochs_override is None and ep >= 4 and no_imp >= 3:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _score(w: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(w), 1024):
                xb = _center_window(torch.from_numpy(np.ascontiguousarray(w[i : i + 1024])).float().to(device))
                chunks.append(model.compute_anomaly_scores(xb)[:, C:].mean(dim=-1).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    va_s, te_s = _score(va_w), _score(te_w)
    dt = float(time.perf_counter() - t0)
    del model, tr_gpu, val_gpu, opt, sched, best_state
    gc.collect()
    return va_s, te_s, n_params, dt


def verify_shift_invariance(device: torch.device) -> dict[str, float]:
    """Verify exact additive offset invariance (`+15 sigma`) on all 5 centered architectures."""
    rng = np.random.default_rng(42)
    k_ch = 9
    x64 = rng.standard_normal((8, TRAIL_LEN, k_ch)).astype(np.float32)
    x320 = rng.standard_normal((8, W, k_ch)).astype(np.float32)
    offset = (15.0 * rng.uniform(0.5, 2.0, size=(1, 1, k_ch))).astype(np.float32)
    z_mu, o_sd = np.zeros((1, 1, k_ch), dtype=np.float32), np.ones((1, 1, k_ch), dtype=np.float32)

    diffs: dict[str, float] = {}
    with torch.inference_mode():
        for name, mod in (
            ("Centered_AE", ConvMLPAE(k_ch, s_len=TRAIL_LEN, center_dc=True).to(device)),
            ("Centered_BrenierFlow", CenteredBrenierFlowAD(k_ch, s_len=TRAIL_LEN).to(device)),
            ("Centered_HelmholtzFluid", CenteredHelmholtzFluidNet(k_ch).to(device)),
        ):
            mod.set_scaler(z_mu, o_sd)
            mod.eval()
            s0 = mod.extract_observables(torch.from_numpy(x64).to(device))["shock"].detach().cpu().numpy()
            s1 = mod.extract_observables(torch.from_numpy(x64 + offset).to(device))["shock"].detach().cpu().numpy()
            diffs[name] = float(np.max(np.abs(s0 - s1)))

        t0, t1 = torch.from_numpy(x320).to(device), torch.from_numpy(x320 + offset).to(device)
        catch_m = CATCH(c_in=k_ch, seq_len=W, patch_size=16, d_model=48, n_heads=4, e_layers=2, d_ff=96, dropout=0.05).to(device).eval()
        s0 = catch_m.compute_anomaly_scores(_center_window(t0), context_len=C).detach().cpu().numpy()
        s1 = catch_m.compute_anomaly_scores(_center_window(t1), context_len=C).detach().cpu().numpy()
        diffs["Centered_CATCH"] = float(np.max(np.abs(s0 - s1)))

        tn_m = TimesNet(c_in=k_ch, d_model=48, d_ff=96, e_layers=2).to(device).eval()
        s0 = tn_m.compute_anomaly_scores(_center_window(t0))[:, C:].mean(dim=-1).detach().cpu().numpy()
        s1 = tn_m.compute_anomaly_scores(_center_window(t1))[:, C:].mean(dim=-1).detach().cpu().numpy()
        diffs["Centered_TimesNet"] = float(np.max(np.abs(s0 - s1)))

    for name, d in diffs.items():
        if not math.isfinite(d) or d > 1e-4:
            raise AssertionError(f"Shift-invariance violation for {name}: max_abs_diff={d:.3e}")
    return diffs


def _record_scores(
    name: str, va_s: np.ndarray, te_s: np.ndarray, sp: dict[str, Any], ds: str, ch: str,
    k_ch: int, t_nom: int, sd: int, n_params: int, seed_dt: float, y: np.ndarray,
    cache: dict[str, Any], rows: list[dict[str, Any]],
) -> None:
    if not (np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))):
        raise RuntimeError(f"Non-finite anomaly scores for {name} on {ds}:{ch} seed={sd}.")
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
        "seed_time_s": float(seed_dt), "exact_pauc_05": float(ep["exact_pauc_05"]), "exact_pauc_01": float(ep["exact_pauc_01"]),
    }
    eval_curve_and_rules(meta, name, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, int(sd), rows, include_spot=True)


def run_factorial_suite(
    streams: list[tuple[str, str]], models: tuple[str, ...], seeds: tuple[int, ...],
    out_csv: Path, tag: str, resume: bool, device: torch.device, epochs_override: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records") if (resume and out_csv.exists()) else []
    )
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"])) for r in rows if r.get("rule") == "cal0.005"}
    t0 = time.perf_counter()

    for idx, (ds, ch) in enumerate(streams, start=1):
        if all((str(ds), str(ch), int(sd), m) in done for sd in seeds for m in models):
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        k_ch, t_nom = int(train.shape[1]), int(len(train))

        tr_sub = slice_trailing(_stride_cap(sp["tr_w"], MAX_TRAIN_WINDOWS), TRAIL_LEN)
        val_src = sp["val_mon_w"] if len(sp["val_mon_w"]) > 0 else sp["tr_w"][-max(1, len(sp["tr_w"]) // 10) :]
        val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
        mean_tr, std_tr = compute_safe_scaler(tr_sub)
        splits, n_cal_w = slice_post_blocks(sp["post_w"], sp["te_w"], sp, TRAIL_LEN)
        cache: dict[str, Any] = {}

        for sd in seeds:
            for m in models:
                if (str(ds), str(ch), int(sd), m) in done:
                    continue
                if m == "Centered_CATCH":
                    va_s, te_s, n_p, dt = _train_eval_centered_catch(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, int(sd), device, epochs_override)
                elif m == "Centered_TimesNet":
                    va_s, te_s, n_p, dt = _train_eval_centered_timesnet(sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"], k_ch, int(sd), device, epochs_override)
                else:
                    va_s, te_s, n_p, dt = _train_eval_trail64(m, tr_sub, val_sub, mean_tr, std_tr, splits, n_cal_w, k_ch, int(sd), device, epochs_override)
                _record_scores(m, va_s, te_s, sp, ds, ch, k_ch, t_nom, int(sd), n_p, dt, y, cache, rows)
                done.add((str(ds), str(ch), int(sd), m))

        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if (device.type == "cuda" and torch.cuda.is_available()) else 0.0
        print(f"[{tag} {idx:3d}/{len(streams)}] {ds}:{ch} K={k_ch} ({time.perf_counter() - t0:.1f}s, peakVRAM={vram_mb:.0f}MB)", flush=True)

    return pd.DataFrame(rows)


def _load_reference_frames(suite: str, new_csv: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    new_df = pd.read_csv(new_csv, dtype={"dataset": str, "channel": str})
    frames, loaded_refs = [new_df], []
    specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            ("reports/fluid_ad_v4_dev19_ablation.csv", ("SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly")),
            ("reports/spectralns_reviewer_ablations_dev19.csv", ("MeanSub_Linear", "NoMeanSub_SpectralNS")),
            ("reports/spectralns_round2_dev19.csv", ("NoMeanSub_SpectralNS_Matched",)),
            ("reports/candidates_dev19_bakeoff.csv", ("CATCH", "TimesNet")),
        )
        if suite == "dev19"
        else (
            ("reports/fluid_ad_arch118.csv", ("SpectralNS_ShockOnly", "BrenierFlow_ShockOnly", "HelmholtzFluid_ShockOnly")),
            ("reports/r7_recent_ext_shard*.csv", ("CATCH",)),
            ("reports/r6_external_shard*.csv", ("TimesNet",)),
            ("reports/spectralns_round2_arch118.csv", ("MeanSub_Linear", "NoMeanSub_SpectralNS_Matched")),
        )
    )
    for pat, keep in specs:
        paths = sorted(glob.glob(str(ROOT / pat))) if "*" in pat else ([str(ROOT / pat)] if (ROOT / pat).exists() else [])
        if not paths:
            continue
        ref = pd.concat([pd.read_csv(p, dtype={"dataset": str, "channel": str}) for p in paths], ignore_index=True)
        sub = ref[ref["model"].isin(keep)].copy()
        if not sub.empty:
            frames.append(sub)
            loaded_refs.append(pat)

    df = pd.concat(frames, ignore_index=True)
    df["stream"] = df["dataset"].astype(str) + ":" + df["channel"].astype(str)
    new_streams = set(new_df["dataset"].astype(str) + ":" + new_df["channel"].astype(str))
    df = df[df["stream"].isin(new_streams)].copy()
    consistency = {
        "n_streams_new": int(len(new_streams)),
        "loaded_reference_sources": loaded_refs,
        "models_per_n_streams_cal005": df[df["rule"] == "cal0.005"].groupby("model")["stream"].nunique().to_dict(),
    }
    return df, consistency


def _stream_rule_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    sub = df[df["rule"] == rule].copy()
    spot_pr = df[df["rule"] == "SPOT"].groupby(["dataset", "stream", "seed", "model"], as_index=False)["pr_auc"].mean()
    sub = sub.drop(columns=["pr_auc"], errors="ignore").merge(spot_pr, on=["dataset", "stream", "seed", "model"], how="left")
    return sub.groupby(["dataset", "stream", "model"], as_index=False).mean(numeric_only=True)


def _paired_vs_spectralns(s_avg: pd.DataFrame, rule: str, metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    focal = "SpectralNS_ShockOnly"
    f_df = s_avg[s_avg["model"] == focal].set_index("stream")
    if f_df.empty:
        return []
    comps = [m for m in sorted(s_avg["model"].unique().tolist()) if m != focal]
    rows: list[dict[str, Any]] = []
    for col in metrics:
        if col not in f_df.columns:
            continue
        raw: list[dict[str, Any]] = []
        for bm in comps:
            b_df = s_avg[s_avg["model"] == bm].set_index("stream")
            common = f_df.index.intersection(b_df.index)
            if len(common) < 2 or col not in b_df.columns:
                continue
            a = f_df.loc[common, col].to_numpy(dtype=np.float64)
            b = b_df.loc[common, col].to_numpy(dtype=np.float64)
            ds = f_df.loc[common, "dataset"].to_numpy()
            valid = np.isfinite(a) & np.isfinite(b)
            a, b, ds = a[valid], b[valid], ds[valid]
            if len(a) < 2:
                continue
            diff = a - b
            pval = 1.0 if np.all(np.abs(diff) < 1e-12) else float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
            ci_lo, ci_hi = _boot_ci(diff, n_boot=4000, seed=42)
            p_c, cl_lo, cl_hi = _cluster_stats(diff, ds)
            raw.append({
                "rule": rule, "focal": focal, "comparator": bm, "metric": col, "n_streams": int(len(a)),
                "focal_mean": float(np.mean(a)), "comp_mean": float(np.mean(b)), "diff_mean": float(np.mean(diff)),
                "ci95_low": ci_lo, "ci95_high": ci_hi, "cluster_ci_low": cl_lo, "cluster_ci_high": cl_hi,
                "p_wilcoxon": pval, "p_cluster": p_c,
            })
        for r, pb in zip(raw, _bh_adjust([x["p_wilcoxon"] for x in raw])):
            r["p_bh"] = float(pb)
        rows.extend(raw)
    return rows


def _build_factorial_2x7(s_avg: pd.DataFrame) -> list[dict[str, Any]]:
    by_m = s_avg.groupby("model", as_index=False).mean(numeric_only=True).set_index("model")
    out: list[dict[str, Any]] = []
    for fam, unc, cen in FACTORIAL_FAMILIES:
        unc_eff = unc if unc in by_m.index else ("NoMeanSub_SpectralNS" if fam == "SpectralNS" and "NoMeanSub_SpectralNS" in by_m.index else unc)
        rec: dict[str, Any] = {"family": fam, "uncentered_model": unc_eff, "centered_model": cen}
        for col in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params"):
            u_val = float(by_m.loc[unc_eff, col]) if (unc_eff in by_m.index and col in by_m.columns) else float("nan")
            c_val = float(by_m.loc[cen, col]) if (cen in by_m.index and col in by_m.columns) else float("nan")
            rec[f"unc_{col}"], rec[f"cen_{col}"] = u_val, c_val
            rec[f"delta_{col}"] = (c_val - u_val) if (math.isfinite(u_val) and math.isfinite(c_val)) else float("nan")
        out.append(rec)
    return out


def _device_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return str(torch.cuda.get_device_name(0))
    return "cpu"


def summarize_suite(suite: str, out_csv: Path, out_json: Path, seeds: tuple[int, ...], device: torch.device) -> None:
    df, consistency = _load_reference_frames(suite, out_csv)
    metric_cols = [
        "pauc_er_05", "pauc_er_01", "exact_pauc_05", "exact_pauc_01", "pr_auc",
        "event_recall", "er_excess_perm", "f1", "precision", "recall",
        "hold_fpr", "test_fpr", "fa_ep_1k_test", "fa_burst_test", "n_params", "seed_time_s",
    ]
    contrast_metrics = ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "test_fpr", "hold_fpr")
    payload: dict[str, Any] = {
        "meta": {"suite": suite, "seeds": list(seeds), "n_boot": 4000, "device": _device_label(device)},
        "loader_consistency": consistency,
        "rules": {}, "factorial_2x7": {}, "contrasts_vs_spectralns": {},
        "per_dataset": {}, "macro_9dataset": {}, "gecco_exathlon": {},
    }
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)

    for rule in ("cal0.005", "SPOT", "posthoc_f01", "posthoc_f05"):
        s_avg = _stream_rule_table(df, rule)
        if s_avg.empty:
            continue
        present = [c for c in metric_cols if c in s_avg.columns]
        tbl = s_avg.groupby("model", as_index=False)[present].mean()
        tbl["n_streams"] = tbl["model"].map(s_avg.groupby("model")["stream"].nunique().to_dict())
        sort_col = "pauc_er_05" if (rule in ("cal0.005", "SPOT") and tbl["pauc_er_05"].notna().any()) else "er_excess_perm"
        tbl = tbl.sort_values(sort_col, ascending=False)
        payload["rules"][rule] = tbl.to_dict("records")
        payload["factorial_2x7"][rule] = _build_factorial_2x7(s_avg)
        payload["contrasts_vs_spectralns"][rule] = _paired_vs_spectralns(s_avg, rule, contrast_metrics)

        ds_cols = [c for c in ("pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr") if c in s_avg.columns]
        per_ds = s_avg.groupby(["dataset", "model"], as_index=False)[ds_cols].mean()
        macro = per_ds.groupby("model", as_index=False)[ds_cols].mean().sort_values(sort_col, ascending=False)
        ge_ex = per_ds[per_ds["dataset"].isin(["GECCO", "Exathlon"])].sort_values(["dataset", sort_col], ascending=[True, False])
        payload["per_dataset"][rule] = per_ds.to_dict("records")
        payload["macro_9dataset"][rule] = macro.to_dict("records")
        payload["gecco_exathlon"][rule] = ge_ex.to_dict("records")

        if rule in ("cal0.005", "SPOT", "posthoc_f01"):
            show = [c for c in ("model", "n_streams", "pauc_er_05", "pauc_er_01", "pr_auc", "event_recall", "er_excess_perm", "f1", "hold_fpr", "test_fpr", "n_params") if c in tbl.columns]
            print(f"\n=== {suite.upper()} FACTORIAL ({rule}) ===")
            print(tbl[show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
        if rule == "cal0.005":
            print(f"\n=== {suite.upper()} 2x7 FACTORIAL DELTA TABLE (cal0.005) ===")
            f27 = pd.DataFrame(payload["factorial_2x7"][rule])
            fshow = ["family", "unc_pauc_er_05", "cen_pauc_er_05", "delta_pauc_er_05", "unc_test_fpr", "cen_test_fpr", "delta_test_fpr", "unc_er_excess_perm", "cen_er_excess_perm"]
            print(f27[fshow].to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
            if not ge_ex.empty:
                print(f"\n=== {suite.upper()} GECCO & EXATHLON BREAKDOWN (cal0.005) ===")
                print(ge_ex.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))
            cdf = pd.DataFrame(payload["contrasts_vs_spectralns"][rule])
            if not cdf.empty:
                cshow = cdf[cdf["metric"].isin(["pauc_er_05", "test_fpr", "er_excess_perm", "f1"])][
                    ["comparator", "metric", "focal_mean", "comp_mean", "diff_mean", "ci95_low", "ci95_high", "p_wilcoxon", "p_bh"]
                ]
                print(f"\n=== {suite.upper()} PAIRED WILCOXON + 95% BOOTSTRAP CI VS SpectralNS_ShockOnly (cal0.005) ===")
                print(cshow.to_string(index=False, float_format=lambda x: f"{x:.4f}" if math.isfinite(x) else "nan"))

    atomic_write_json(payload, out_json)
    print(f"\nSaved summary JSON -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", choices=("dev19", "archive118"), default="dev19")
    ap.add_argument("--models", nargs="+", choices=FACTORIAL_MODELS, default=list(FACTORIAL_MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true", help="Strict CPU-only 1-stream 1-epoch smoke + shift-invariance test.")
    ap.add_argument("--gpu-smoke", action="store_true", help="Full-epoch 1-stream GPU timing/VRAM/NaN smoke test.")
    ap.add_argument("--smoke-stream", type=str, default=None, help="Optional dataset:channel for smoke test.")
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds)
    models = tuple(args.models)
    tag_s = "dev19" if args.suite == "dev19" else "arch118"
    out_csv = args.out_csv or (ROOT / "reports" / f"spectralns_factorial_{tag_s}.csv")
    out_json = args.out_json or (ROOT / "reports" / f"spectralns_factorial_{tag_s}.json")
    device = torch.device("cpu") if args.cpu_smoke else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.summarize_only:
        summarize_suite(args.suite, out_csv, out_json, seeds, device)
        return

    diffs = verify_shift_invariance(device)
    print(f"[SHIFT-INV +15sigma CHECK on {device}] max_abs_diff = {diffs}", flush=True)

    streams = _discover_streams(args.suite)
    if args.cpu_smoke or args.gpu_smoke:
        mode = "cpu" if args.cpu_smoke else "gpu"
        sm_csv = ROOT / "reports" / f"_smoke_{mode}_spectralns_factorial.csv"
        sm_json = ROOT / "reports" / f"_smoke_{mode}_spectralns_factorial.json"
        ep_ovr = 1 if args.cpu_smoke else None
        if args.smoke_stream:
            ds_s, ch_s = args.smoke_stream.split(":", 1)
            sm_streams = [(ds_s, ch_s)]
        else:
            sm_streams = streams[:1]
        try:
            run_factorial_suite(sm_streams, models, (seeds[0],), sm_csv, f"SMOKE-{mode.upper()}", resume=False, device=device, epochs_override=ep_ovr)
            summarize_suite(args.suite, sm_csv, sm_json, (seeds[0],), device)
        finally:
            sm_csv.unlink(missing_ok=True)
            sm_json.unlink(missing_ok=True)
        return

    run_factorial_suite(streams, models, seeds, out_csv, f"FACT-{args.suite.upper()}", resume=args.resume, device=device)
    summarize_suite(args.suite, out_csv, out_json, seeds, device)


if __name__ == "__main__":
    main()
