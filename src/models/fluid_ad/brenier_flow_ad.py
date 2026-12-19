"""Model 3: BrenierFlowAD — Benamou-Brenier Optimal Transport Flow-Matching Detector.

Grounded in Alien-Space #1 triplet `(8, 41, 92)` (Optimal Transport + Multivariate Time Series +
Reference-Driven Comparative Analysis) and `MATH_CATALOG #374/#360` (Brenier map stability).
Trains a FiLM-conditioned 1D-Conv velocity field `v_theta(x_tau, tau)` with the exact 1-term
Benamou-Brenier OT Flow Matching loss on trailing 64-step windows, and evaluates exact linear-OT
residuals (`x0_hat = x_tau - tau * v_pred`) via antithetic 2-point quadrature.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.candidates.pmi_diff_ad import SinusoidalTimeEmbedding
from src.models.fluid_ad._common import (
    MAX_TRAIN_WINDOWS,
    TRAIL_LEN,
    TailMatchedUnion,
    _stride_cap,
    compute_safe_scaler,
    extract_model_observables,
    rms_norm,
    score_split_blocks,
    slice_post_blocks,
    slice_trailing,
    train_fluid_model,
)

QUAD_TAUS = (0.20, 0.50)


class _FiLMConvBlock(nn.Module):
    """Time-conditioned FiLM depthwise-separable Conv1d residual block."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h_mod = self.norm1(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        y = self.pw_conv(F.silu(self.dw_conv(h_mod.transpose(1, 2)))).transpose(1, 2)
        h = h + y
        return h + self.mlp(self.norm2(h))


class BrenierFlowAD(nn.Module):
    """1-term Benamou-Brenier Optimal Transport Flow Matching velocity network."""

    mean: torch.Tensor
    std: torch.Tensor
    eval_eps: torch.Tensor

    def __init__(self, k_ch: int, s_len: int = TRAIL_LEN, d_model: int = 48) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.s_len = int(s_len)
        self.d_model = int(d_model)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        gen = torch.Generator().manual_seed(0)
        self.register_buffer("eval_eps", torch.randn((1, self.s_len, self.k_ch), generator=gen), persistent=True)

        self.in_proj = nn.Linear(self.k_ch, self.d_model)
        self.time_mlp = SinusoidalTimeEmbedding(self.d_model)
        self.blocks = nn.ModuleList([_FiLMConvBlock(self.d_model) for _ in range(2)])
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, self.k_ch)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def velocity(self, x_tau: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x_tau))
        t_emb = self.time_mlp(tau)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_head(self.out_norm(h))

    def compute_loss(self, x_cur: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        """Exact 1-term Benamou-Brenier Optimal Transport Flow Matching objective."""
        x0 = (x_cur - self.mean) / self.std
        bsz = x0.shape[0]
        tau = torch.rand((bsz, 1, 1), device=x0.device, dtype=x0.dtype, generator=rng)
        x1 = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=rng)
        x_tau = (1.0 - tau) * x0 + tau * x1
        v_pred = self.velocity(x_tau, tau.view(-1))
        return F.mse_loss(v_pred, x1 - x0)

    def _antithetic_quadrature_residuals(self, x_cur: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Single batched 2-point antithetic OT quadrature returning per-step residuals `x0_hat - x0`."""
        x0 = (x_cur - self.mean) / self.std
        bsz, s_len, _ = x0.shape
        eps = self.eval_eps[:, :s_len, :].expand(bsz, -1, -1)

        xs_in, taus_in, targets = [], [], []
        for tau_f in QUAD_TAUS:
            for sgn in (1.0, -1.0):
                e_s = sgn * eps
                xs_in.append((1.0 - tau_f) * x0 + tau_f * e_s)
                taus_in.append(torch.full((bsz,), tau_f, device=x0.device, dtype=x0.dtype))
                targets.append(e_s - x0)

        v_all = self.velocity(torch.cat(xs_in, dim=0), torch.cat(taus_in, dim=0))
        v_mse = F.mse_loss(v_all, torch.cat(targets, dim=0))
        chunks = v_all.chunk(2 * len(QUAD_TAUS), dim=0)

        res_list: list[torch.Tensor] = []
        for qi, tau_f in enumerate(QUAD_TAUS):
            x_hat_pos = xs_in[2 * qi] - tau_f * chunks[2 * qi]
            x_hat_neg = xs_in[2 * qi + 1] - tau_f * chunks[2 * qi + 1]
            # Antithetic averaging cancels first-order random-draw jitter
            res_list.append(0.5 * (x_hat_pos + x_hat_neg) - x0)
        return res_list, v_mse

    def val_loss(self, x_cur: torch.Tensor) -> torch.Tensor:
        _, v_mse = self._antithetic_quadrature_residuals(x_cur)
        return v_mse

    def extract_observables(self, x_cur: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single batched pass returning comparative flux `shock` and OT action `state`."""
        res_list, _ = self._antithetic_quadrature_residuals(x_cur)
        e_ot = torch.stack([rms_norm(r, dim=-1) for r in res_list], dim=0).mean(dim=0)  # (B, S)

        s_len = e_ot.shape[1]
        tail_n = min(8, max(1, s_len // 4))
        prev_n = max(1, s_len - 2 * tail_n)
        e_tail = e_ot[:, -tail_n:].mean(dim=1)
        e_prev = e_ot[:, :prev_n].mean(dim=1)
        shock = F.softplus(torch.log((e_tail + 1e-4) / (e_prev + 1e-4))) * e_tail
        state = torch.sqrt(torch.mean(e_ot ** 2, dim=1) + 1e-8)
        return {"shock": shock, "state": state}


def fit_and_extract_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train BrenierFlowAD on trailing 64-step windows and extract `(shock, state)` observables."""
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")
    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), TRAIL_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = BrenierFlowAD(int(k_ch), s_len=tr_sub.shape[1]).to(device)
    model.set_scaler(mean_tr, std_tr)
    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"BrenierFlowAD parameter count {n_params} exceeds 500_000 limit.")

    train_fluid_model(model, tr_sub, val_sub, seed=int(seed), device=device)
    splits, n_cal_w = slice_post_blocks(post_w, te_w, sp, TRAIL_LEN)
    obs = {k: extract_model_observables(model, v, device) for k, v in splits.items()}
    del model
    return {"obs": obs, "mean_tr": mean_tr, "std_tr": std_tr, "n_params": float(n_params), "n_cal_w": n_cal_w}


def fit_and_score_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Standard candidate contract returning `BrenierFlow_Max` and `BrenierFlow_Sum`."""
    ext = fit_and_extract_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch, seed, device)
    obs, n_cal_w = ext["obs"], int(ext["n_cal_w"])
    s_max = TailMatchedUnion(fusion="max").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    s_sum = TailMatchedUnion(fusion="sum").fit(obs["sel"]["shock"], obs["q"]["shock"], obs["sel"]["state"], obs["q"]["state"])
    return (
        {
            "BrenierFlow_Max": score_split_blocks(s_max, obs["va"], obs["te"], n_cal_w),
            "BrenierFlow_Sum": score_split_blocks(s_sum, obs["va"], obs["te"], n_cal_w),
        },
        {"n_params": float(ext["n_params"])},
    )
