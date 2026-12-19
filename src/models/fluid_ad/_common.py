"""Shared primitives, 2-mechanism tail-matched union scorer, and classical controls for `fluid_ad`."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.models.candidates.pmi_diff_ad import (
    MAX_BATCH_SIZE,
    MAX_TRAIN_WINDOWS,
    TRAIN_EPOCHS,
    TRAIN_PATIENCE,
    _stride_cap,
)
from src.models.candidates.pmi_safe_ad import CausalClamp1D, compute_safe_scaler

TRAIL_LEN = 64
EXTRACT_BATCH_SIZE = 512


def slice_trailing(windows: np.ndarray, s_len: int = TRAIL_LEN) -> np.ndarray:
    """Slice trailing `min(s_len, W)` steps without touching 256-step context history."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows `(N, W, K)`, got shape {windows.shape}.")
    s_eff = min(int(s_len), int(windows.shape[1]))
    return np.ascontiguousarray(windows[:, -s_eff:, :], dtype=np.float32)


class TailMatchedUnion:
    """Strictly <= 2-mechanism scorer: CausalClamp1D on global state + excess tail-matched union.

    Free scalar parameters (3 <= 4 cap): `beta` (IIR decay), `q_pct` (clamp ceiling quantile),
    `q_scale` (excess-above-median tail alignment quantile fit strictly on `(X_sel, X_q)`).
    """

    def __init__(
        self,
        beta: float = 0.985,
        q_pct: float = 95.0,
        q_scale: float = 95.0,
        fusion: str = "max",
        use_clamp: bool = True,
        mode: str = "both",
    ) -> None:
        if fusion not in ("max", "sum"):
            raise ValueError(f"Unsupported fusion '{fusion}'. Expected 'max' or 'sum'.")
        if mode not in ("both", "shock_only", "state_only"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'both', 'shock_only', or 'state_only'.")
        self.beta = float(beta)
        self.q_pct = float(q_pct)
        self.q_scale = float(q_scale)
        self.fusion = fusion
        self.use_clamp = bool(use_clamp)
        self.mode = mode
        self.clamp_: CausalClamp1D | None = None
        self.med_shock_: float = 0.0
        self.med_state_: float = 0.0
        self.scale_shock_: float = 1.0
        self.scale_state_: float = 1.0

    def fit(
        self,
        sel_shock: np.ndarray,
        q_shock: np.ndarray,
        sel_state: np.ndarray,
        q_state: np.ndarray,
    ) -> "TailMatchedUnion":
        if self.use_clamp:
            self.clamp_ = CausalClamp1D(beta=self.beta, q_pct=self.q_pct).fit(sel_state, q_state)
            sel_st_adj = self.clamp_.score(sel_state)
            q_st_adj = self.clamp_.score(q_state)
        else:
            self.clamp_ = None
            sel_st_adj = np.asarray(sel_state, dtype=np.float32)
            q_st_adj = np.asarray(q_state, dtype=np.float32)

        ref_sh = np.concatenate([np.asarray(sel_shock, dtype=np.float64), np.asarray(q_shock, dtype=np.float64)], axis=0)
        ref_st = np.concatenate([sel_st_adj.astype(np.float64), q_st_adj.astype(np.float64)], axis=0)
        if len(ref_sh) == 0 or len(ref_st) == 0:
            raise ValueError("Cannot fit TailMatchedUnion on empty reference arrays.")
        self.med_shock_ = float(np.median(ref_sh))
        self.med_state_ = float(np.median(ref_st))
        self.scale_shock_ = float(max(np.percentile(ref_sh, self.q_scale) - self.med_shock_, 1e-4))
        self.scale_state_ = float(max(np.percentile(ref_st, self.q_scale) - self.med_state_, 1e-4))
        return self

    def score(self, shock: np.ndarray, state: np.ndarray) -> np.ndarray:
        if len(shock) == 0:
            return np.empty(0, dtype=np.float32)
        st_adj = self.clamp_.score(state) if (self.use_clamp and self.clamp_ is not None) else np.asarray(state, dtype=np.float32)
        z_sh = (np.asarray(shock, dtype=np.float64) - self.med_shock_) / self.scale_shock_
        z_st = (st_adj.astype(np.float64) - self.med_state_) / self.scale_state_
        if self.mode == "shock_only":
            return z_sh.astype(np.float32)
        if self.mode == "state_only":
            return z_st.astype(np.float32)
        out = np.maximum(z_sh, z_st) if self.fusion == "max" else (0.5 * z_sh + 0.5 * z_st)
        return out.astype(np.float32)


def rms_norm(r: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Clean L^2 RMS norm `sqrt(mean(r^2) + eps)`."""
    return torch.sqrt(torch.mean(r ** 2, dim=dim) + 1e-8)


def score_split_blocks(
    scorer: TailMatchedUnion,
    va_obs: dict[str, np.ndarray],
    te_obs: dict[str, np.ndarray],
    n_cal_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `X_cal`, `X_hold`, and `X_test` independently so causal IIR never crosses splits."""
    va_cal = scorer.score(va_obs["shock"][:n_cal_w], va_obs["state"][:n_cal_w])
    va_hld = scorer.score(va_obs["shock"][n_cal_w:], va_obs["state"][n_cal_w:])
    va_sc = np.concatenate([va_cal, va_hld], axis=0).astype(np.float32)
    te_sc = scorer.score(te_obs["shock"], te_obs["state"]).astype(np.float32)
    return va_sc, te_sc


def train_fluid_model(
    model: torch.nn.Module,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    """Shared AdamW + cosine training loop with host-CPU best-checkpoint snapshot."""
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub)).float().to(device)
    bs = min(MAX_BATCH_SIZE, max(16, len(tr_t) // 4)) if len(tr_t) >= 32 else max(1, len(tr_t))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    rng_dev = torch.Generator(device=device).manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np_rng.permutation(len(tr_t))).to(device)
        for i in range(0, len(perm), bs):
            xb = tr_t[perm[i : i + bs]]
            loss = model.compute_loss(xb, rng=rng_dev)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        tot_loss, n_val = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_t), MAX_BATCH_SIZE):
                vb = val_t[i : i + MAX_BATCH_SIZE]
                vl = model.val_loss(vb)
                tot_loss += float(vl.detach().cpu().item()) * len(vb)
                n_val += len(vb)
        v_metric = tot_loss / max(n_val, 1)
        if ep == 1 or v_metric < best_val - 1e-4:
            best_val = v_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if patience > 0 and ep >= 6 and no_imp >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def extract_model_observables(
    model: torch.nn.Module,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, np.ndarray]:
    if len(windows) == 0:
        return {"shock": np.empty(0, dtype=np.float32), "state": np.empty(0, dtype=np.float32)}
    model.eval()
    sh_buf, st_buf = [], []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            obs = model.extract_observables(xb)
            sh_buf.append(obs["shock"].detach().cpu().numpy().astype(np.float32))
            st_buf.append(obs["state"].detach().cpu().numpy().astype(np.float32))
    return {"shock": np.concatenate(sh_buf, axis=0), "state": np.concatenate(st_buf, axis=0)}


def extract_classical_fluid64(
    windows: np.ndarray,
    mean_tr: np.ndarray,
    std_tr: np.ndarray,
    s_len: int = TRAIL_LEN,
) -> dict[str, np.ndarray]:
    """Zero-neural classical control: trailing finite-difference velocity + global L2 state."""
    if len(windows) == 0:
        return {"shock": np.empty(0, dtype=np.float32), "state": np.empty(0, dtype=np.float32)}
    x_cur = (slice_trailing(windows, s_len).astype(np.float64) - mean_tr.astype(np.float64)) / std_tr.astype(np.float64)
    t16 = min(16, x_cur.shape[1])
    diff = np.diff(x_cur[:, -t16:, :], axis=1) if t16 >= 2 else np.zeros_like(x_cur)
    shock = np.sqrt(np.mean(diff ** 2, axis=(1, 2)) + 1e-8).astype(np.float32)
    state = np.sqrt(np.mean(x_cur ** 2, axis=(1, 2)) + 1e-8).astype(np.float32)
    return {"shock": shock, "state": state}


def extract_classical_spectral_h1(
    windows: np.ndarray,
    mean_tr: np.ndarray,
    std_tr: np.ndarray,
    s_len: int = TRAIL_LEN,
) -> dict[str, np.ndarray]:
    """Zero-neural classical control: trailing-16 Sobolev H^1 enstrophy + global L2 state."""
    if len(windows) == 0:
        return {"shock": np.empty(0, dtype=np.float32), "state": np.empty(0, dtype=np.float32)}
    x_cur = (slice_trailing(windows, s_len).astype(np.float64) - mean_tr.astype(np.float64)) / std_tr.astype(np.float64)
    t16 = min(16, x_cur.shape[1])
    tail = x_cur[:, -t16:, :]
    fft = np.fft.rfft(tail, axis=1) / float(max(t16, 1))
    omega = np.linspace(0.0, 1.0, fft.shape[1], dtype=np.float64)[None, :, None]
    shock = np.sqrt(np.mean((omega ** 2) * (fft.real ** 2 + fft.imag ** 2), axis=(1, 2)) + 1e-8).astype(np.float32)
    state = np.sqrt(np.mean(x_cur ** 2, axis=(1, 2)) + 1e-8).astype(np.float32)
    return {"shock": shock, "state": state}


def slice_post_blocks(
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    s_len: int = TRAIL_LEN,
) -> tuple[dict[str, np.ndarray], int]:
    offset_va = int(sp["offset_va"])
    va_w = post_w[offset_va:]
    n_cal_w = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end)
    q_sl = slice(int(sp["q_start"]), int(sp["q_end"]))
    splits = {
        "sel": slice_trailing(post_w[sel_sl], s_len),
        "q": slice_trailing(post_w[q_sl], s_len),
        "va": slice_trailing(va_w, s_len),
        "te": slice_trailing(te_w, s_len),
    }
    return splits, int(n_cal_w)


__all__ = [
    "EXTRACT_BATCH_SIZE",
    "MAX_BATCH_SIZE",
    "MAX_TRAIN_WINDOWS",
    "TRAIN_EPOCHS",
    "TRAIN_PATIENCE",
    "TRAIL_LEN",
    "TailMatchedUnion",
    "_stride_cap",
    "compute_safe_scaler",
    "extract_classical_fluid64",
    "extract_classical_spectral_h1",
    "extract_model_observables",
    "rms_norm",
    "score_split_blocks",
    "slice_post_blocks",
    "slice_trailing",
    "train_fluid_model",
]
