"""PMI-DiffAD: Order-Agnostic Diffusion / PMI Contrastive Anomaly Detector.

Standardizes windows `(B, W, K)` strictly from nominal training windows `tr_w`,
trains a compact 1D-Conv/Residual-MLP denoiser on `X_tgt = x[:, C:, :]` with
continuous-time noise/masking `t ~ U(0, 1)` and 50/50 Classifier-Free Guidance
(conditioning on `X_ctx = x[:, :C, :]` vs. a learned null-context token), and
scores windows deterministically via even-odd bipartite masking.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_TRAIN_WINDOWS = 2048
MAX_BATCH_SIZE = 256
TRAIN_EPOCHS = 12
TRAIN_PATIENCE = 4
CLAMP_BETA = 0.99


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous-time sinusoidal embedding projected to `d_model`."""

    freqs: torch.Tensor

    def __init__(self, d_model: int) -> None:
        super().__init__()
        half = d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        )
        self.register_buffer("freqs", freqs, persistent=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.view(-1, 1) * self.freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if emb.shape[-1] < self.mlp[0].in_features:
            emb = F.pad(emb, (0, self.mlp[0].in_features - emb.shape[-1]))
        return self.mlp(emb)


class ContextEncoder(nn.Module):
    """Compact strided 1D-Conv encoder summarizing `X_ctx` into `num_tokens` tokens."""

    def __init__(self, k_ch: int, d_model: int, num_tokens: int = 16) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.proj_in = nn.Linear(k_ch, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2)
        self.norm_out = nn.LayerNorm(d_model)
        self.null_ctx = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)

    def forward(self, x_ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm_in(self.proj_in(x_ctx))).transpose(1, 2)
        h = F.silu(self.conv1(h))
        h = F.silu(self.conv2(h))
        h = F.adaptive_avg_pool1d(h, self.num_tokens).transpose(1, 2)
        return self.norm_out(h)


class DenoiserBlock(nn.Module):
    """Time-modulated 1D-Conv + Context Cross-Attention + Residual-MLP block."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_model, d_model * 2)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        ctx_tokens: torch.Tensor,
    ) -> torch.Tensor:
        scale, shift = self.film(t_emb).chunk(2, dim=-1)
        h_mod = self.norm1(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = h + F.silu(self.conv(h_mod.transpose(1, 2)).transpose(1, 2))
        h_q = self.norm2(h)
        attn_out, _ = self.cross_attn(h_q, ctx_tokens, ctx_tokens, need_weights=False)
        h = h + attn_out
        return h + self.mlp(self.norm3(h))


class PMIDiffADModel(nn.Module):
    """Order-agnostic continuous-time masked/noisy denoiser with 50/50 CFG."""

    mean: torch.Tensor
    std: torch.Tensor
    eval_eps: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        ctx_len: int,
        tgt_len: int,
        d_model: int = 64,
    ) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.ctx_len = int(ctx_len)
        self.tgt_len = int(tgt_len)

        self.register_buffer("mean", torch.zeros(1, 1, k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, k_ch), persistent=True)
        gen = torch.Generator().manual_seed(0)
        eval_eps = torch.randn((1, tgt_len, k_ch), generator=gen, dtype=torch.float32)
        self.register_buffer("eval_eps", eval_eps, persistent=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, k_ch))
        self.pos_tgt = nn.Parameter(torch.randn(1, tgt_len, d_model) * 0.02)
        self.in_proj = nn.Linear(k_ch + 1, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.time_mlp = SinusoidalTimeEmbedding(d_model)
        self.ctx_enc = ContextEncoder(k_ch, d_model, num_tokens=16)
        self.blocks = nn.ModuleList([DenoiserBlock(d_model, n_heads=4) for _ in range(2)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, k_ch)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch)
        self.mean.copy_(m)
        self.std.copy_(s)

    def _standardize(self, x_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x_win - self.mean) / self.std
        return x[:, : self.ctx_len, :], x[:, self.ctx_len :, :]

    def denoise(
        self,
        x_in: torch.Tensor,
        obs_mask: torch.Tensor,
        t: torch.Tensor,
        ctx_tokens: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat([x_in, obs_mask], dim=-1)
        h = F.silu(self.in_norm(self.in_proj(inp))) + self.pos_tgt[:, : x_in.shape[1], :]
        t_emb = self.time_mlp(t)
        for blk in self.blocks:
            h = blk(h, t_emb, ctx_tokens)
        return self.out_head(self.out_norm(h))

    def compute_loss(
        self,
        x_win: torch.Tensor,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        x_ctx, x_tgt = self._standardize(x_win)
        bsz, s_len, _ = x_tgt.shape
        dev = x_tgt.device

        t = torch.rand((bsz, 1, 1), device=dev, generator=rng)
        eps = torch.randn(x_tgt.shape, device=dev, dtype=x_tgt.dtype, generator=rng)
        a = 0.85 * t
        x_noisy = torch.sqrt(1.0 - a * a) * x_tgt + a * eps
        p_mask = 0.15 + 0.70 * t
        obs_mask = (torch.rand((bsz, s_len, 1), device=dev, generator=rng) >= p_mask).float()
        x_in = obs_mask * x_noisy + (1.0 - obs_mask) * self.mask_token

        ctx_tokens = self.ctx_enc(x_ctx)
        null_tokens = self.ctx_enc.null_ctx.expand(bsz, -1, -1)

        pred_both = self.denoise(
            torch.cat([x_in, x_in], dim=0),
            torch.cat([obs_mask, obs_mask], dim=0),
            torch.cat([t.view(-1), t.view(-1)], dim=0),
            torch.cat([ctx_tokens, null_tokens], dim=0),
        )
        pred_cond, pred_uncond = pred_both.chunk(2, dim=0)
        return 0.5 * F.mse_loss(pred_cond, x_tgt) + 0.5 * F.mse_loss(pred_uncond, x_tgt)

    def _bipartite_eval(
        self,
        x_win: torch.Tensor,
        t_eval: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_ctx, x_tgt = self._standardize(x_win)
        bsz, s_len, _ = x_tgt.shape
        dev = x_tgt.device

        a = 0.85 * t_eval
        x_noisy = math.sqrt(1.0 - a * a) * x_tgt + a * self.eval_eps[:, :s_len, :]

        idx = torch.arange(s_len, device=dev)
        even_obs = (idx % 2 == 1).float().view(1, s_len, 1).expand(bsz, -1, -1)
        odd_obs = 1.0 - even_obs

        x_even = even_obs * x_noisy + (1.0 - even_obs) * self.mask_token
        x_odd = odd_obs * x_noisy + (1.0 - odd_obs) * self.mask_token

        ctx_tokens = self.ctx_enc(x_ctx)
        null_tokens = self.ctx_enc.null_ctx.expand(bsz, -1, -1)
        t_vec = torch.full((4 * bsz,), t_eval, device=dev, dtype=torch.float32)

        pred_all = self.denoise(
            torch.cat([x_even, x_odd, x_even, x_odd], dim=0),
            torch.cat([even_obs, odd_obs, even_obs, odd_obs], dim=0),
            t_vec,
            torch.cat([ctx_tokens, ctx_tokens, null_tokens, null_tokens], dim=0),
        )
        pc_e, pc_o, pu_e, pu_o = pred_all.chunk(4, dim=0)

        err_cond = torch.empty((bsz, s_len), device=dev, dtype=torch.float32)
        err_uncond = torch.empty((bsz, s_len), device=dev, dtype=torch.float32)
        err_cond[:, 0::2] = torch.sqrt(torch.mean((pc_e[:, 0::2] - x_tgt[:, 0::2]) ** 2, dim=-1) + 1e-8)
        err_cond[:, 1::2] = torch.sqrt(torch.mean((pc_o[:, 1::2] - x_tgt[:, 1::2]) ** 2, dim=-1) + 1e-8)
        err_uncond[:, 0::2] = torch.sqrt(torch.mean((pu_e[:, 0::2] - x_tgt[:, 0::2]) ** 2, dim=-1) + 1e-8)
        err_uncond[:, 1::2] = torch.sqrt(torch.mean((pu_o[:, 1::2] - x_tgt[:, 1::2]) ** 2, dim=-1) + 1e-8)

        val_mse = 0.25 * (
            F.mse_loss(pc_e, x_tgt)
            + F.mse_loss(pc_o, x_tgt)
            + F.mse_loss(pu_e, x_tgt)
            + F.mse_loss(pu_o, x_tgt)
        )
        return err_cond, err_uncond, val_mse

    def score_batch(self, x_win: torch.Tensor) -> torch.Tensor:
        err_cond, err_uncond, _ = self._bipartite_eval(x_win)
        pmi_step = torch.log((err_cond + 1e-4) / (err_uncond + 1e-4))
        step_score = F.softplus(pmi_step + err_cond)
        tail_len = min(8, step_score.shape[1])
        return 0.5 * step_score.mean(dim=1) + 0.5 * step_score[:, -tail_len:].mean(dim=1)


def _stride_cap(arr: np.ndarray, max_n: int = MAX_TRAIN_WINDOWS) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return arr[idx]


def _choose_d_model(k_ch: int, max_params: int = 500_000) -> int:
    for d in (64, 48, 32):
        # Upper-bound parameter check: blocks + convs + projections
        est = 45000 + 2 * 64000 + (3 * d + 128) * k_ch + 20 * d * d
        if est <= max_params:
            return d
    return 32


def _causal_clamped_iir(
    scores: np.ndarray,
    init_base: float,
    clamp_tau: float,
    beta: float = CLAMP_BETA,
) -> np.ndarray:
    if len(scores) == 0:
        return np.empty(0, dtype=np.float32)
    x64 = np.asarray(scores, dtype=np.float64)
    b0 = float(min(init_base, clamp_tau))
    c = np.minimum(x64, clamp_tau)
    bf = float(beta)
    one_m = 1.0 - bf
    zi = np.array([b0 * bf], dtype=np.float64)
    b_after, _ = lfilter([one_m], [1.0, -bf], c, axis=0, zi=zi)
    base_hist = np.empty_like(x64)
    base_hist[0] = b0
    if len(x64) > 1:
        base_hist[1:] = b_after[:-1]
    out = np.maximum(0.0, x64 - (base_hist - b0))
    return out.astype(np.float32)


def _score_windows(
    model: PMIDiffADModel,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = MAX_BATCH_SIZE,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            sc = model.score_batch(xb).detach().cpu().numpy().astype(np.float32)
            chunks.append(sc)
    return np.concatenate(chunks, axis=0)


def _train_model(
    model: PMIDiffADModel,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub)).float().to(device)
    bs = min(MAX_BATCH_SIZE, max(16, len(tr_t) // 4)) if len(tr_t) >= 32 else max(1, len(tr_t))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    rng_dev = torch.Generator(device=device).manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np_rng.permutation(len(tr_t))).to(device)
        for i in range(0, len(perm), bs):
            xb = tr_t[perm[i : i + bs]]
            loss = model.compute_loss(xb, rng=rng_dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_t), MAX_BATCH_SIZE):
                vb = val_t[i : i + MAX_BATCH_SIZE]
                _, _, v_mse = model._bipartite_eval(vb)
                val_losses.append(float(v_mse.detach().cpu().item()) * len(vb))
        val_metric = sum(val_losses) / max(len(val_t), 1)
        if ep == 1 or val_metric < best_val - 1e-4:
            best_val = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and ep >= 6 and no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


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
    """Train PMI-DiffAD on `tr_w` and return strictly causal `Raw` and `Clamped` scores."""
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    w_len = int(tr_w.shape[1])
    tgt_len = 64 if w_len > 64 else max(2, w_len // 5)
    if tgt_len % 2 != 0:
        tgt_len = max(2, tgt_len - 1)
    ctx_len = w_len - tgt_len

    tr_sub = _stride_cap(tr_w, MAX_TRAIN_WINDOWS)
    val_sub = _stride_cap(val_mon_w, MAX_TRAIN_WINDOWS) if len(val_mon_w) > 0 else tr_sub[-max(1, len(tr_sub) // 10) :]

    mean_tr = np.mean(tr_sub.astype(np.float64), axis=(0, 1), keepdims=True).astype(np.float32)
    std_tr = np.maximum(np.std(tr_sub.astype(np.float64), axis=(0, 1), keepdims=True), 1e-3).astype(np.float32)

    d_model = _choose_d_model(int(k_ch))
    torch.manual_seed(int(seed))
    model = PMIDiffADModel(int(k_ch), ctx_len=ctx_len, tgt_len=tgt_len, d_model=d_model).to(device)
    model.set_scaler(mean_tr, std_tr)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"PMI-DiffAD parameter count {n_params} exceeds 500_000 limit.")

    _train_model(model, tr_sub, val_sub, seed=int(seed), device=device)

    offset_va = int(sp["offset_va"])
    va_w = post_w[offset_va:]
    n_cal_w = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end)
    q_sl = slice(int(sp["q_start"]), int(sp["q_end"]))

    sel_scores = _score_windows(model, post_w[sel_sl], device)
    q_scores = _score_windows(model, post_w[q_sl], device)
    va_raw = _score_windows(model, va_w, device)
    te_raw = _score_windows(model, te_w, device)

    ref_parts = [p for p in (sel_scores, q_scores) if len(p) > 0]
    if ref_parts:
        ref_scores = np.concatenate(ref_parts, axis=0).astype(np.float64)
        init_base = float(np.median(q_scores)) if len(q_scores) > 0 else float(np.median(ref_scores))
        med = float(np.median(ref_scores))
        mad = float(np.median(np.abs(ref_scores - med))) * 1.4826
        q75, q25 = np.percentile(ref_scores, [75.0, 25.0])
        iqr = float(q75 - q25) / 1.349
        scale = max(mad, iqr, 1e-4)
        clamp_tau = med + 2.0 * scale
    else:
        init_base = 0.0
        clamp_tau = 1.0

    va_clamped_cal = _causal_clamped_iir(va_raw[:n_cal_w], init_base, clamp_tau, beta=CLAMP_BETA)
    va_clamped_hld = _causal_clamped_iir(va_raw[n_cal_w:], init_base, clamp_tau, beta=CLAMP_BETA)
    va_clamped = np.concatenate([va_clamped_cal, va_clamped_hld], axis=0).astype(np.float32)
    te_clamped = _causal_clamped_iir(te_raw, init_base, clamp_tau, beta=CLAMP_BETA)

    return (
        {
            "PMI_DiffAD_Raw": (va_raw.astype(np.float32), te_raw.astype(np.float32)),
            "PMI_DiffAD_Clamped": (va_clamped, te_clamped),
        },
        {"n_params": float(n_params)},
    )
