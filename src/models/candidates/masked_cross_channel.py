"""Masked-CrossChannel: Leave-Group-Out Cross-Channel & Temporal Patch Masked Reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_LEN = 8
TARGET_LEN = 64
TAIL_STEPS = 16
MAX_TRAIN_WINDOWS = 2048
EMA_BETA = 0.80
CLAMP_BETA = 0.99
CLAMP_SIGMA = 3.0


class _MultiHeadAttnBlock(nn.Module):
    """Pre-norm multi-head self/cross-attention with residual connection (no dropout)."""

    def __init__(self, d_model: int, n_heads: int, is_cross: bool = False) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model) if is_cross else None
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor | None = None) -> torch.Tensor:
        qn = self.norm_q(q_in)
        kvn = qn if kv_in is None else (self.norm_kv(kv_in) if self.norm_kv is not None else self.norm_q(kv_in))
        bsz, lq, _ = qn.shape
        lk = kvn.shape[1]
        q = self.q_proj(qn).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return q_in + self.out_proj(out)


class _FeedForwardBlock(nn.Module):
    """Pre-norm GELU feed-forward residual block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class _MultivariateMaskedXC(nn.Module):
    """Factorized Channel-Time Encoder-Decoder for leave-one-group-out cross-channel reconstruction."""

    def __init__(
        self,
        k_ch: int,
        seq_len: int = TARGET_LEN,
        patch_len: int = PATCH_LEN,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
    ) -> None:
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by patch_len={patch_len}.")
        self.k_ch = k_ch
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        self.n_groups = min(k_ch, 4)

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.chan_emb = nn.Parameter(torch.randn(1, k_ch, 1, d_model) * 0.02)
        self.patch_emb = nn.Parameter(torch.randn(1, 1, self.n_patches, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)

        self.enc_time_attn = _MultiHeadAttnBlock(d_model, n_heads)
        self.enc_chan_attn = _MultiHeadAttnBlock(d_model, n_heads)
        self.enc_ffn = _FeedForwardBlock(d_model, d_ff)
        self.dec_cross_attn = _MultiHeadAttnBlock(d_model, n_heads, is_cross=True)
        self.dec_time_attn = _MultiHeadAttnBlock(d_model, n_heads)
        self.dec_ffn = _FeedForwardBlock(d_model, d_ff)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, patch_len)

        for g in range(self.n_groups):
            m_idx = torch.tensor([c for c in range(k_ch) if c % self.n_groups == g], dtype=torch.long)
            u_idx = torch.tensor([c for c in range(k_ch) if c % self.n_groups != g], dtype=torch.long)
            self.register_buffer(f"mask_idx_{g}", m_idx, persistent=False)
            self.register_buffer(f"unmask_idx_{g}", u_idx, persistent=False)

    def _group_indices(self, g: int) -> tuple[torch.Tensor, torch.Tensor]:
        return getattr(self, f"mask_idx_{g}"), getattr(self, f"unmask_idx_{g}")

    def forward_group(self, x_tgt: torch.Tensor, g: int) -> torch.Tensor:
        """Predict masked channel group `g` of shape `(B, S, |g|)` strictly from unmasked peers."""
        bsz, seq_len, _ = x_tgt.shape
        mask_idx, unmask_idx = self._group_indices(g)
        k_m, k_u = int(mask_idx.numel()), int(unmask_idx.numel())

        x_u = x_tgt[:, :, unmask_idx].permute(0, 2, 1).reshape(bsz, k_u, self.n_patches, self.patch_len)
        h_u = self.patch_proj(x_u) + self.chan_emb[:, unmask_idx] + self.patch_emb
        h_u = self.enc_time_attn(h_u.reshape(bsz * k_u, self.n_patches, -1)).reshape(bsz, k_u, self.n_patches, -1)
        h_u = (
            self.enc_chan_attn(h_u.transpose(1, 2).reshape(bsz * self.n_patches, k_u, -1))
            .reshape(bsz, self.n_patches, k_u, -1)
            .transpose(1, 2)
        )
        h_u = self.enc_ffn(h_u)

        q_m = self.mask_token.expand(bsz, k_m, self.n_patches, -1) + self.chan_emb[:, mask_idx] + self.patch_emb
        h_m = (
            self.dec_cross_attn(
                q_m.transpose(1, 2).reshape(bsz * self.n_patches, k_m, -1),
                h_u.transpose(1, 2).reshape(bsz * self.n_patches, k_u, -1),
            )
            .reshape(bsz, self.n_patches, k_m, -1)
            .transpose(1, 2)
        )
        h_m = self.dec_time_attn(h_m.reshape(bsz * k_m, self.n_patches, -1)).reshape(bsz, k_m, self.n_patches, -1)
        h_m = self.dec_ffn(h_m)
        return self.out_proj(self.out_norm(h_m)).reshape(bsz, k_m, seq_len).permute(0, 2, 1)

    def compute_loss(self, x_tgt: torch.Tensor) -> torch.Tensor:
        """Compute leave-one-group-out MSE across all `G` interleaved channel groups."""
        bsz, seq_len, k_ch = x_tgt.shape
        total_sq = x_tgt.new_zeros(())
        for g in range(self.n_groups):
            mask_idx, _ = self._group_indices(g)
            total_sq = total_sq + F.mse_loss(self.forward_group(x_tgt, g), x_tgt[:, :, mask_idx], reduction="sum")
        return total_sq / float(bsz * seq_len * k_ch)

    def reconstruct_all(self, x_tgt: torch.Tensor) -> torch.Tensor:
        """Run one deterministic sweep over all `G` groups and assemble `(B, S, K)` predictions."""
        pred = torch.empty_like(x_tgt)
        for g in range(self.n_groups):
            mask_idx, _ = self._group_indices(g)
            pred[:, :, mask_idx] = self.forward_group(x_tgt, g)
        return pred


class _UnivariateMaskedPatchAE(nn.Module):
    """Zero-bias, L2-regularized bottlenecked encoder-decoder over strided temporal patch groups (`K=1`)."""

    def __init__(
        self,
        seq_len: int = TARGET_LEN,
        patch_len: int = PATCH_LEN,
        d_hidden: int = 32,
        d_bottleneck: int = 8,
        l2_reg: float = 1e-2,
    ) -> None:
        super().__init__()
        if seq_len % patch_len != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by patch_len={patch_len}.")
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        self.n_groups = min(self.n_patches, 4)
        self.l2_reg = float(l2_reg)

        self.enc1 = nn.Linear(seq_len, d_hidden, bias=False)
        self.enc2 = nn.Linear(d_hidden, d_bottleneck, bias=False)
        self.dec1 = nn.Linear(d_bottleneck, d_hidden, bias=False)
        self.dec2 = nn.Linear(d_hidden, seq_len, bias=False)

        for g in range(self.n_groups):
            m_idx = torch.tensor([p for p in range(self.n_patches) if p % self.n_groups == g], dtype=torch.long)
            keep = torch.ones((1, self.n_patches, 1), dtype=torch.float32)
            keep[:, m_idx, :] = 0.0
            self.register_buffer(f"mask_idx_{g}", m_idx, persistent=False)
            self.register_buffer(f"keep_mask_{g}", keep, persistent=False)

    def forward_group(self, x_tgt: torch.Tensor, g: int) -> torch.Tensor:
        """Predict masked patch group `g` of shape `(B, |g|, P)` using zero-bias tanh bottleneck."""
        bsz = x_tgt.shape[0]
        x_p = x_tgt.squeeze(-1).reshape(bsz, self.n_patches, self.patch_len)
        x_masked = (x_p * getattr(self, f"keep_mask_{g}")).reshape(bsz, self.seq_len)
        z = torch.tanh(self.enc2(torch.tanh(self.enc1(x_masked))))
        out = self.dec2(torch.tanh(self.dec1(z))).reshape(bsz, self.n_patches, self.patch_len)
        return out[:, getattr(self, f"mask_idx_{g}"), :]

    def compute_loss(self, x_tgt: torch.Tensor) -> torch.Tensor:
        """Compute leave-one-patch-group-out MSE plus explicit L2 parameter penalty."""
        bsz = x_tgt.shape[0]
        x_p = x_tgt.squeeze(-1).reshape(bsz, self.n_patches, self.patch_len)
        total_sq = x_tgt.new_zeros(())
        for g in range(self.n_groups):
            mask_idx = getattr(self, f"mask_idx_{g}")
            total_sq = total_sq + F.mse_loss(self.forward_group(x_tgt, g), x_p[:, mask_idx, :], reduction="sum")
        l2 = sum(p.pow(2).sum() for p in self.parameters())
        return total_sq / float(bsz * self.seq_len) + self.l2_reg * l2

    def reconstruct_all(self, x_tgt: torch.Tensor) -> torch.Tensor:
        """Run one deterministic sweep over all `G` patch groups and assemble `(B, S, 1)` predictions."""
        bsz = x_tgt.shape[0]
        pred_p = x_tgt.new_empty((bsz, self.n_patches, self.patch_len))
        for g in range(self.n_groups):
            mask_idx = getattr(self, f"mask_idx_{g}")
            pred_p[:, mask_idx, :] = self.forward_group(x_tgt, g)
        return pred_p.reshape(bsz, self.seq_len, 1)


def _fit_nominal_scaler(tr_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel mean/std strictly on training nominal windows `tr_w`."""
    tr64 = np.asarray(tr_w, dtype=np.float64)
    mu = tr64.mean(axis=(0, 1))
    sd = tr64.std(axis=(0, 1))
    sc = np.where(sd < 1e-8, 1.0, np.maximum(sd, 1e-4))
    return mu.astype(np.float32), sc.astype(np.float32)


def _extract_standardized_targets(windows: np.ndarray, ctx_len: int, mu: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Slice target horizon `[:, ctx_len:, :]` and standardize using train nominal moments."""
    if len(windows) == 0:
        return np.empty((0, windows.shape[1] - ctx_len, windows.shape[2]), dtype=np.float32)
    tgt = np.asarray(windows[:, ctx_len:, :], dtype=np.float32)
    return ((tgt - mu[None, None, :]) / sc[None, None, :]).astype(np.float32, copy=False)


def _cap_train_windows(tr_tgt: np.ndarray, max_windows: int = MAX_TRAIN_WINDOWS) -> np.ndarray:
    """Evenly stride training windows to at most `max_windows`."""
    if len(tr_tgt) <= max_windows:
        return tr_tgt
    return tr_tgt[np.linspace(0, len(tr_tgt) - 1, max_windows, dtype=np.int64)]


def _train_model(
    model: nn.Module,
    tr_tgt: np.ndarray,
    val_tgt: np.ndarray,
    k_ch: int,
    device: torch.device,
    epochs: int = 12,
    patience: int = 4,
) -> None:
    """Train with CosineAnnealingLR and host-CPU best-checkpoint restoration."""
    n_tr = len(tr_tgt)
    bs = min(256, max(16, n_tr // 4)) if n_tr >= 64 else max(1, n_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4 if k_ch >= 2 else 1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)

    tr_t = torch.from_numpy(np.ascontiguousarray(tr_tgt)).float().to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_tgt)).float().to(device) if len(val_tgt) > 0 else None
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np.random.permutation(n_tr)).to(device)
        for i in range(0, n_tr, bs):
            loss = model.compute_loss(tr_t[perm[i : i + bs]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        if val_t is not None:
            model.eval()
            val_sum = 0.0
            with torch.inference_mode():
                for i in range(0, len(val_t), 256):
                    vb = val_t[i : i + 256]
                    val_sum += float(model.compute_loss(vb).detach().cpu()) * len(vb)
            val_metric = val_sum / float(len(val_t))
        else:
            val_metric = float(loss.detach().cpu())

        if ep == 1 or val_metric < best_val - 1e-5:
            best_val = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if patience > 0 and ep >= 5 and no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.to(device).eval()


def _score_windows_raw_pointwise(
    model: nn.Module,
    tgt_arr: np.ndarray,
    device: torch.device,
    tail_steps: int = TAIL_STEPS,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute per-window peak-weighted tail reconstruction error `(0.5 * mean + 0.5 * max)`."""
    n_win = len(tgt_arr)
    if n_win == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n_win, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(0, n_win, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tgt_arr[i : i + batch_size])).float().to(device)
            pred = model.reconstruct_all(xb)
            ch_mse = (pred[:, -tail_steps:, :] - xb[:, -tail_steps:, :]).pow(2).mean(dim=1)
            sal = 0.5 * ch_mse.mean(dim=-1) + 0.5 * ch_mse.max(dim=-1).values
            out[i : i + batch_size] = sal.detach().cpu().numpy().astype(np.float32, copy=False)
    return out


def _causal_ema(x: np.ndarray, init_val: float, beta: float = EMA_BETA) -> np.ndarray:
    """Strictly causal exponential moving average via `scipy.signal.lfilter`."""
    x64 = np.asarray(x, dtype=np.float64)
    if len(x64) == 0:
        return np.empty(0, dtype=np.float32)
    b_f = float(beta)
    y, _ = lfilter([1.0 - b_f], [1.0, -b_f], x64, axis=0, zi=np.array([float(init_val) * b_f], dtype=np.float64))
    return y.astype(np.float32)


def _causal_clamped_iir(x: np.ndarray, init_base: float, clamp_tau: float, beta: float = CLAMP_BETA) -> np.ndarray:
    """Strictly causal clamped IIR baseline shift via `scipy.signal.lfilter`."""
    x64 = np.asarray(x, dtype=np.float64)
    if len(x64) == 0:
        return np.empty(0, dtype=np.float32)
    b0 = float(min(init_base, clamp_tau))
    b_f = float(beta)
    b_after, _ = lfilter(
        [1.0 - b_f],
        [1.0, -b_f],
        np.minimum(x64, float(clamp_tau)),
        axis=0,
        zi=np.array([b0 * b_f], dtype=np.float64),
    )
    base_hist = np.empty_like(x64)
    base_hist[0] = b0
    if len(x64) > 1:
        base_hist[1:] = b_after[:-1]
    return np.maximum(0.0, x64 - (base_hist - b0)).astype(np.float32)


def _fit_clamp_params(ref_scores: np.ndarray) -> tuple[float, float]:
    """Fit nominal baseline & MAD/IQR clamp threshold strictly on `(sel, q)` reference scores."""
    ref64 = np.asarray(ref_scores, dtype=np.float64)
    if len(ref64) == 0:
        return 0.0, 1.0
    med = float(np.median(ref64))
    mad = float(np.median(np.abs(ref64 - med))) * 1.4826
    q75, q25 = np.percentile(ref64, [75.0, 25.0])
    rob_scale = max(mad, float(q75 - q25) / 1.349, 1e-4)
    return med, med + CLAMP_SIGMA * rob_scale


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
    """Train Masked-CrossChannel on `tr_w` and return strictly causal `Raw` and `Clamped` score arms."""
    k_int = int(k_ch)
    if tr_w.ndim != 3 or tr_w.shape[-1] != k_int:
        raise ValueError(f"Expected tr_w shape (N, W, {k_int}), got {tr_w.shape}.")

    seq_len = int(sp.get("S", TARGET_LEN))
    ctx_len = int(sp.get("C", tr_w.shape[1] - seq_len))
    if ctx_len < 0 or tr_w.shape[1] - ctx_len != seq_len:
        raise ValueError(f"Expected target horizon S={seq_len} within window W={tr_w.shape[1]}.")

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    mu, sc = _fit_nominal_scaler(tr_w)
    tr_tgt = _cap_train_windows(_extract_standardized_targets(tr_w, ctx_len, mu, sc))
    val_tgt = _extract_standardized_targets(val_mon_w, ctx_len, mu, sc)

    model: nn.Module = (
        _MultivariateMaskedXC(k_int, seq_len=seq_len) if k_int >= 2 else _UnivariateMaskedPatchAE(seq_len=seq_len)
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"Model parameter budget exceeded: {n_params} > 500_000.")

    _train_model(model, tr_tgt, val_tgt, k_int, device, epochs=12, patience=4)

    offset_va = int(sp["offset_va"])
    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end)
    q_sl = slice(int(sp["q_start"]), int(sp["q_end"]))

    va_w = post_w[offset_va:]
    n_cal_w = int(sp["n_cal_w"]) if "n_cal_w" in sp else len(va_w) // 2

    sel_pt = _score_windows_raw_pointwise(model, _extract_standardized_targets(post_w[sel_sl], ctx_len, mu, sc), device)
    q_pt = _score_windows_raw_pointwise(model, _extract_standardized_targets(post_w[q_sl], ctx_len, mu, sc), device)
    va_pt = _score_windows_raw_pointwise(model, _extract_standardized_targets(va_w, ctx_len, mu, sc), device)
    te_pt = _score_windows_raw_pointwise(model, _extract_standardized_targets(te_w, ctx_len, mu, sc), device)

    ref_pt = np.concatenate([sel_pt, q_pt], axis=0)
    ema_init = float(np.median(ref_pt)) if len(ref_pt) > 0 else 0.0
    sel_raw = _causal_ema(sel_pt, ema_init)
    q_raw = _causal_ema(q_pt, ema_init)
    va_cal_raw = _causal_ema(va_pt[:n_cal_w], ema_init)
    va_hld_raw = _causal_ema(va_pt[n_cal_w:], ema_init)
    va_raw = np.concatenate([va_cal_raw, va_hld_raw], axis=0).astype(np.float32, copy=False)
    te_raw = _causal_ema(te_pt, ema_init)

    init_base, clamp_tau = _fit_clamp_params(np.concatenate([sel_raw, q_raw], axis=0))
    va_clamped = np.concatenate(
        [_causal_clamped_iir(va_cal_raw, init_base, clamp_tau), _causal_clamped_iir(va_hld_raw, init_base, clamp_tau)],
        axis=0,
    ).astype(np.float32, copy=False)
    te_clamped = _causal_clamped_iir(te_raw, init_base, clamp_tau)

    return {"MaskedXC_Raw": (va_raw, te_raw), "MaskedXC_Clamped": (va_clamped, te_clamped)}, {
        "n_params": float(n_params)
    }
