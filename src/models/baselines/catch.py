"""CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching (Wu et al., ICLR 2025).

Implements frequency-domain patching, patch-wise channel-affinity mask generation,
channel-masked Transformer blocks, and joint time+frequency reconstruction scoring.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyPatchMaskGenerator(nn.Module):
    """Generates patch-specific soft channel-affinity masks `(B, P, C, C)` in the frequency domain."""

    def __init__(self, patch_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(patch_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.scale = 1.0 / math.sqrt(float(d_model))

    def forward(self, freq_patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `(B, P, C, 2*patch_size)` to node embeddings `(B, P, C, d_model)` and masks `(B, P, C, C)`."""
        h = self.proj(freq_patches)
        q = self.q_lin(h)
        k = self.k_lin(h)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.sigmoid(logits)
        c_dim = probs.shape[-1]
        eye = torch.eye(c_dim, device=probs.device, dtype=probs.dtype).view(1, 1, c_dim, c_dim)
        masks = eye + (1.0 - eye) * probs
        return h, masks


class ChannelMaskedTransformerBlock(nn.Module):
    """Pre-Norm multi-head channel attention gated by soft frequency-patch masks."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, d_ff: int = 96, dropout: float = 0.05):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, self.d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """Apply masked channel attention over `(B, P, C, d_model)` with masks `(B, P, C, C)`."""
        bsz, n_p, c_dim, _ = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(bsz, n_p, c_dim, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        q = q.permute(0, 1, 3, 2, 4)  # (B, P, H, C, hd)
        k = k.permute(0, 1, 3, 2, 4)
        v = v.permute(0, 1, 3, 2, 4)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        attn = F.softmax(scores, dim=-1) * masks.unsqueeze(2)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        ctx = torch.matmul(self.drop(attn), v)
        ctx = ctx.permute(0, 1, 3, 2, 4).contiguous().view(bsz, n_p, c_dim, self.d_model)
        h = h + self.out_proj(ctx)
        h = h + self.ffn(self.norm2(h))
        return h


class CATCH(nn.Module):
    """Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching (ICLR 2025)."""

    def __init__(
        self,
        c_in: int,
        seq_len: int = 320,
        patch_size: int = 16,
        d_model: int = 48,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 96,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.c_in = int(c_in)
        self.seq_len = int(seq_len)
        self.patch_size = int(patch_size)
        self.n_freq = self.seq_len // 2 + 1
        self.n_patches = math.ceil(self.n_freq / self.patch_size)
        self.padded_freq = self.n_patches * self.patch_size
        patch_dim = 2 * self.patch_size

        self.mask_gen = FrequencyPatchMaskGenerator(patch_dim, d_model)
        self.blocks = nn.ModuleList([
            ChannelMaskedTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(e_layers)
        ])
        self.decoder = nn.Linear(d_model, patch_dim)

    def _encode_decode_freq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transform `(B, L, C)` to rFFT patches, reconstruct spectrum, and invert back to `(B, L, C)`."""
        bsz, seq_l, c_dim = x.shape
        x_f = torch.fft.rfft(x, dim=1)  # (B, n_freq, C)
        f_real = x_f.real.transpose(1, 2)  # (B, C, n_freq)
        f_imag = x_f.imag.transpose(1, 2)
        pad_f = self.padded_freq - self.n_freq
        if pad_f > 0:
            f_real = F.pad(f_real, (0, pad_f))
            f_imag = F.pad(f_imag, (0, pad_f))

        # (B, C, P, ps) -> (B, P, C, 2*ps)
        p_r = f_real.view(bsz, c_dim, self.n_patches, self.patch_size)
        p_i = f_imag.view(bsz, c_dim, self.n_patches, self.patch_size)
        patches = torch.cat([p_r, p_i], dim=-1).permute(0, 2, 1, 3).contiguous()

        h, masks = self.mask_gen(patches)
        for blk in self.blocks:
            h = blk(h, masks)

        dec = self.decoder(h).permute(0, 2, 1, 3).contiguous()  # (B, C, P, 2*ps)
        rec_r = dec[..., : self.patch_size].reshape(bsz, c_dim, self.padded_freq)[:, :, : self.n_freq].transpose(1, 2)
        rec_i = dec[..., self.patch_size :].reshape(bsz, c_dim, self.padded_freq)[:, :, : self.n_freq].transpose(1, 2)
        x_f_rec = torch.complex(rec_r, rec_i)
        x_rec = torch.fft.irfft(x_f_rec, n=seq_l, dim=1)
        return x_rec, x_f, x_f_rec, masks

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return time-domain reconstruction `(B, L, C)` and patch-channel masks `(B, P, C, C)`."""
        x_rec, _, _, masks = self._encode_decode_freq(x)
        return x_rec, masks

    def compute_loss(
        self,
        x: torch.Tensor,
        lambda_freq: float = 0.5,
        lambda_mask: float = 0.01,
    ) -> torch.Tensor:
        """Compute time MSE + frequency L1 reconstruction loss + mild off-diagonal mask sparsity."""
        x_rec, x_f, x_f_rec, masks = self._encode_decode_freq(x)
        loss_time = F.mse_loss(x_rec, x)
        loss_freq = (x_f.real - x_f_rec.real).abs().mean() + (x_f.imag - x_f_rec.imag).abs().mean()
        c_dim = masks.shape[-1]
        off_eye = 1.0 - torch.eye(c_dim, device=masks.device, dtype=masks.dtype).view(1, 1, c_dim, c_dim)
        loss_mask = (masks * off_eye).mean()
        return loss_time + float(lambda_freq) * loss_freq + float(lambda_mask) * loss_mask

    def compute_anomaly_scores(self, x: torch.Tensor, context_len: int = 256) -> torch.Tensor:
        """Compute per-window combined time-horizon MSE and spectral L1 anomaly score `(B,)`."""
        self.eval()
        with torch.inference_mode():
            x_rec, x_f, x_f_rec, _ = self._encode_decode_freq(x)
            t_err = ((x[:, context_len:, :] - x_rec[:, context_len:, :]) ** 2).mean(dim=(1, 2))
            f_err = ((x_f.real - x_f_rec.real).abs() + (x_f.imag - x_f_rec.imag).abs()).mean(dim=(1, 2))
            return (t_err + 0.5 * f_err).to(torch.float32)


__all__ = ["CATCH", "ChannelMaskedTransformerBlock", "FrequencyPatchMaskGenerator"]
