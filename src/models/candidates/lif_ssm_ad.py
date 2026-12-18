"""Candidate 3: Multi-Timescale Selective SSM with Surrogate-Gradient LIF Accumulator.

Strictly causal per-window anomaly detector (`LIF-SelectiveSSM`) combining:
  1. Per-channel standardization fit strictly on `tr_w` so sustained shifts stay visible.
  2. Multi-timescale input-selective diagonal SSM (`tau in [4, 64]`) over `X_tgt`
     seeded by a bounded causal summary of `X_ctx`, solved via exact associative scan.
  3. Dual self-supervised objective: 1-step-ahead innovation MSE + LayerNorm-bounded
     bottleneck reconstruction MSE (blocking identity shortcuts on plateaus).
  4. Trainable Leaky Integrate-and-Fire (LIF) spiking accumulator with custom `atan`
     surrogate gradient and nominal energy calibration.
  5. Zero-leakage causal clamped IIR (`beta=0.99`) fit strictly on `(sel, q)` of `post_w`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F


class _AtanSpike(torch.autograd.Function):
    """Heaviside spike emission with smooth Cauchy/atan surrogate gradient."""

    @staticmethod
    def forward(ctx: Any, membrane_diff: torch.Tensor, gamma: float) -> torch.Tensor:
        ctx.save_for_backward(membrane_diff)
        ctx.gamma = float(gamma)
        return (membrane_diff >= 0.0).to(membrane_diff.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (membrane_diff,) = ctx.saved_tensors
        g = ctx.gamma
        surr = (1.0 / math.pi) * g / (g * g + membrane_diff * membrane_diff)
        return grad_output * surr, None


def _causal_diagonal_scan(
    a_seq: torch.Tensor,
    u_seq: torch.Tensor,
    h_init: torch.Tensor,
) -> torch.Tensor:
    """Exact associative Hillis-Steele causal scan for `h_t = a_t * h_{t-1} + u_t`."""
    bsz, seq_len, d_state = u_seq.shape
    if seq_len == 0:
        return torch.empty((bsz, 0, d_state), device=u_seq.device, dtype=u_seq.dtype)

    a_work = a_seq
    u_first = a_seq[:, 0, :] * h_init + u_seq[:, 0, :]
    u_work = torch.cat([u_first.unsqueeze(1), u_seq[:, 1:, :]], dim=1) if seq_len > 1 else u_first.unsqueeze(1)

    stride = 1
    while stride < seq_len:
        a_hi = a_work[:, stride:, :]
        u_hi = u_work[:, stride:, :]
        u_upd = a_hi * u_work[:, :-stride, :] + u_hi
        a_upd = a_hi * a_work[:, :-stride, :]
        u_work = torch.cat([u_work[:, :stride, :], u_upd], dim=1)
        a_work = torch.cat([a_work[:, :stride, :], a_upd], dim=1)
        stride *= 2
    return u_work


class LIFSelectiveSSM(nn.Module):
    """Multi-timescale selective diagonal SSM with surrogate-gradient LIF accumulator."""

    def __init__(
        self,
        k_ch: int,
        d_model: int = 48,
        d_state: int = 48,
        surrogate_gamma: float = 2.0,
        acc_beta: float = 0.75,
    ) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.surrogate_gamma = float(surrogate_gamma)
        self.acc_beta = float(acc_beta)
        d_bot = max(2, min(12, (self.k_ch + 1) // 2))

        taus = torch.logspace(math.log10(4.0), math.log10(64.0), steps=self.d_state)
        self.register_buffer("dt_scales", 1.0 / (taus * math.log(2.0)))

        self.ctx_proj = nn.Linear(2 * self.k_ch, self.d_state)
        self.in_proj = nn.Linear(self.k_ch, self.d_model)
        self.a_proj = nn.Linear(self.d_model, self.d_state)
        self.b_proj = nn.Linear(self.d_model, self.d_state)
        self.x_to_state = nn.Linear(self.k_ch, self.d_state)

        self.next_head = nn.Linear(self.d_state, self.k_ch)
        self.bot_enc = nn.Linear(self.d_state, d_bot)
        self.bot_norm = nn.LayerNorm(d_bot, elementwise_affine=False)
        self.bot_dec = nn.Linear(d_bot, self.k_ch)

        self.alpha_leak = nn.Parameter(torch.tensor(1.1))
        self.theta_raw = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_tgt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run causal SSM scan + dual prediction heads + LIF accumulator over `X_tgt`."""
        if x_ctx.shape[1] > 0:
            ctx_mean = x_ctx.mean(dim=1)
            ctx_std = x_ctx.std(dim=1, unbiased=False)
            ctx_feat = torch.cat([ctx_mean, ctx_std], dim=-1)
            h_init = torch.tanh(self.ctx_proj(ctx_feat))
        else:
            h_init = torch.zeros(
                (x_tgt.shape[0], self.d_state),
                device=x_tgt.device,
                dtype=x_tgt.dtype,
            )

        z_seq = F.silu(self.in_proj(x_tgt))
        delta_t = F.softplus(self.a_proj(z_seq)) * self.dt_scales
        a_seq = torch.exp(-delta_t)
        b_gate = 1.0 + 0.5 * torch.tanh(self.b_proj(z_seq))
        u_in = b_gate * self.x_to_state(x_tgt)

        h_seq = _causal_diagonal_scan(a_seq, u_in, h_init)

        # Head 1: 1-step-ahead innovation prediction from prior state h_{t-1}
        h_prev = torch.cat([h_init.unsqueeze(1), h_seq[:, :-1, :]], dim=1)
        x_next_pred = self.next_head(h_prev)

        # Head 2: LayerNorm-bounded bottleneck reconstruction (blocks off-manifold scaling)
        z_bot = torch.tanh(self.bot_norm(self.bot_enc(h_seq)))
        x_rec = self.bot_dec(z_bot)

        innov_sq = (x_tgt - x_next_pred).pow(2)
        rec_sq = (x_tgt - x_rec).pow(2)
        e_innov = torch.sqrt(0.5 * innov_sq.mean(dim=-1) + 0.5 * innov_sq.max(dim=-1).values + 1e-6)
        e_rec = torch.sqrt(0.5 * rec_sq.mean(dim=-1) + 0.5 * rec_sq.max(dim=-1).values + 1e-6)
        r_seq = 0.5 * e_innov + 0.5 * e_rec

        lam = torch.sigmoid(self.alpha_leak)
        theta = F.softplus(self.theta_raw) + 1e-2

        seq_len = r_seq.shape[1]
        u_mem = torch.zeros_like(r_seq[:, 0])
        s_prev = torch.zeros_like(r_seq[:, 0])
        acc = torch.zeros_like(r_seq[:, 0])
        u_list: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []

        for t_idx in range(seq_len):
            u_mem = lam * u_mem * (1.0 - s_prev) + r_seq[:, t_idx]
            s_cur = _AtanSpike.apply(u_mem - theta, self.surrogate_gamma)
            acc = self.acc_beta * acc + (1.0 - self.acc_beta) * (u_mem + theta * s_cur)
            u_list.append(u_mem)
            s_list.append(s_cur)
            s_prev = s_cur

        u_seq = torch.stack(u_list, dim=1)
        s_seq = torch.stack(s_list, dim=1)
        return {
            "x_next_pred": x_next_pred,
            "x_rec": x_rec,
            "r_seq": r_seq,
            "u_seq": u_seq,
            "s_seq": s_seq,
            "theta": theta,
            "mem_score": acc,
        }

    def compute_loss(self, x_ctx: torch.Tensor, x_tgt: torch.Tensor) -> torch.Tensor:
        """Dual self-supervised MSE + soft nominal LIF calibration loss."""
        out = self.forward(x_ctx, x_tgt)
        loss_innov = F.mse_loss(out["x_next_pred"], x_tgt)
        loss_rec = F.mse_loss(out["x_rec"], x_tgt)
        spike_rate = out["s_seq"].mean()
        mem_ratio = out["u_seq"].mean() / out["theta"]
        loss_lif = (spike_rate - 0.05).pow(2) + (mem_ratio - 0.50).pow(2)
        return loss_innov + loss_rec + 0.05 * loss_lif


def _split_ctx_tgt(windows: np.ndarray) -> tuple[int, int]:
    w_len = int(windows.shape[1])
    s_len = 64 if w_len >= 128 else max(8, w_len // 4)
    c_len = w_len - s_len
    return c_len, s_len


def _fit_train_scaler(tr_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr64 = np.asarray(tr_w, dtype=np.float64)
    mu = tr64.mean(axis=(0, 1), keepdims=True)
    sd_raw = tr64.std(axis=(0, 1), keepdims=True)
    sd = np.where(sd_raw < 1e-6, 1.0, np.maximum(sd_raw, 1e-3))
    return mu, sd


def _apply_scaler(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(arr.shape, dtype=np.float32)
    return ((np.asarray(arr, dtype=np.float64) - mu) / sd).astype(np.float32)


def _stride_cap(arr: np.ndarray, max_n: int = 2048) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return arr[idx]


def _causal_clamped_iir(
    scores: np.ndarray,
    init_base: float,
    clamp_tau: float,
    beta: float = 0.99,
) -> np.ndarray:
    """Strictly causal baseline shift tracker clamped at `clamp_tau` via SciPy `lfilter`."""
    x = np.asarray(scores, dtype=np.float64)
    if x.size == 0:
        return np.empty(0, dtype=np.float32)
    b0 = float(min(init_base, clamp_tau))
    c = np.minimum(x, float(clamp_tau))
    b_after, _ = lfilter(
        [1.0 - beta],
        [1.0, -beta],
        c,
        axis=0,
        zi=np.array([b0 * beta], dtype=np.float64),
    )
    base_hist = np.empty_like(x)
    base_hist[0] = b0
    if x.size > 1:
        base_hist[1:] = b_after[:-1]
    out = np.maximum(0.0, x - (base_hist - b0))
    return out.astype(np.float32)


def _score_windows(
    model: LIFSelectiveSSM,
    windows: np.ndarray,
    c_len: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch_np = np.ascontiguousarray(windows[start : start + batch_size])
            xb = torch.from_numpy(batch_np).float().to(device)
            out = model.forward(xb[:, :c_len, :], xb[:, c_len:, :])
            chunks.append(out["mem_score"].detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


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
    """Train `LIFSelectiveSSM` on `tr_w`, select via `val_mon_w`, and score strictly causally."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    mu, sd = _fit_train_scaler(tr_w)
    tr_s = _stride_cap(_apply_scaler(tr_w, mu, sd), max_n=2048)
    val_s = _stride_cap(_apply_scaler(val_mon_w, mu, sd), max_n=2048)
    post_s = _apply_scaler(post_w, mu, sd)
    te_s = _apply_scaler(te_w, mu, sd)

    c_len, _ = _split_ctx_tgt(tr_s)
    model = LIFSelectiveSSM(k_ch=int(k_ch)).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    batch_size = min(256, max(16, len(tr_s)))
    epochs = 12
    patience = 4

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    bad_epochs = 0

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_s))
        for start in range(0, len(tr_s), batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(np.ascontiguousarray(tr_s[idx])).float().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(xb[:, :c_len, :], xb[:, c_len:, :])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_losses: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(val_s), batch_size):
                vb = torch.from_numpy(np.ascontiguousarray(val_s[start : start + batch_size])).float().to(device)
                v_loss = model.compute_loss(vb[:, :c_len, :], vb[:, c_len:, :])
                val_losses.append(float(v_loss.detach().cpu().item()) * len(vb))
        cur_val = float(sum(val_losses) / max(1, len(val_s)))

        if cur_val < best_val - 1e-6:
            best_val = cur_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_s = post_s[int(sp["offset_va"]) :]
    n_cal_w = len(va_s) // 2
    sel_sl = slice(max(0, int(sp["n_sel_w"]) - 2048), int(sp["n_sel_w"]))
    q_sl = slice(int(sp["q_start"]), int(sp["q_end"]))

    sel_mem = _score_windows(model, post_s[sel_sl], c_len, device)
    q_mem = _score_windows(model, post_s[q_sl], c_len, device)
    va_mem = _score_windows(model, va_s, c_len, device)
    te_mem = _score_windows(model, te_s, c_len, device)

    ref_parts = [p for p in (sel_mem, q_mem) if len(p) > 0]
    ref_mem = np.concatenate(ref_parts, axis=0) if ref_parts else _score_windows(model, tr_s[:64], c_len, device)
    init_base = float(np.median(ref_mem))
    mad = float(np.median(np.abs(ref_mem - init_base)))
    q75, q25 = np.percentile(ref_mem, [75.0, 25.0])
    scale = max(1.4826 * mad, float(q75 - q25) / 1.349, float(np.std(ref_mem)), 1e-4)
    clamp_tau = init_base + 2.0 * scale

    va_cal_c = _causal_clamped_iir(va_mem[:n_cal_w], init_base, clamp_tau, beta=0.99)
    va_hld_c = _causal_clamped_iir(va_mem[n_cal_w:], init_base, clamp_tau, beta=0.99)
    va_clamped = np.concatenate([va_cal_c, va_hld_c], axis=0).astype(np.float32)
    te_clamped = _causal_clamped_iir(te_mem, init_base, clamp_tau, beta=0.99)

    return (
        {
            "LIF_SSM_Membrane": (va_mem.astype(np.float32), te_mem.astype(np.float32)),
            "LIF_SSM_Clamped": (va_clamped, te_clamped),
        },
        {"n_params": float(n_params)},
    )
