"""Safe-Scaled PMI-DiffAD (`SafePMIDiffAD`): Preserving PMI Contrast with Minimal Post-Hoc Control.

Fixes the dead-channel scaling explosion in `pmi_diff_ad.py` (`std_tr = 1.0` when `sd < 1e-6`,
floor `0.05` otherwise) while inheriting 100% of `PMIDiffADModel`'s denoiser layers, 2-term
CFG objective, and training loop (`[INV-NO-REDUNDANCY]`). Exposes strictly 0-2 post-hoc
mechanisms reusing `src.scoring.relational_dial_panel` primitives (`<= 4` free thresholds).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.models.candidates.pmi_diff_ad import (
    MAX_BATCH_SIZE,
    MAX_TRAIN_WINDOWS,
    PMIDiffADModel,
    TRAIN_EPOCHS,
    TRAIN_PATIENCE,
    _choose_d_model,
    _stride_cap,
    _train_model,
)
from src.scoring.relational_dial_panel import (
    causal_clamped_baseline_shift,
    group_floored_quantile,
    scale_normalized_saliency_rms,
)

EXTRACT_BATCH_SIZE = 512


def compute_safe_scaler(tr_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map constant-in-train channels (`sd < 1e-6`) to unit scale and floor tiny std at 0.05."""
    tr64 = np.asarray(tr_sub, dtype=np.float64)
    mean_tr = np.mean(tr64, axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.std(tr64, axis=(0, 1), keepdims=True)
    std_tr = np.where(sd < 1e-6, 1.0, np.maximum(sd, 0.05)).astype(np.float32)
    return mean_tr, std_tr


def _resolve_horizons(w_len: int) -> tuple[int, int]:
    tgt_len = 64 if w_len > 64 else max(2, w_len // 5)
    if tgt_len % 2 != 0:
        tgt_len = max(2, tgt_len - 1)
    return w_len - tgt_len, tgt_len


def _pool_horizon(seq: torch.Tensor) -> torch.Tensor:
    tail_len = min(8, seq.shape[1])
    return 0.5 * seq.mean(dim=1) + 0.5 * seq[:, -tail_len:].mean(dim=1)


class SafePMIDiffADModel(PMIDiffADModel):
    """Inherits PMIDiffADModel weights/loss/eval and extracts scalar & per-channel PMI features."""

    def extract_pmi_features(self, x_win: torch.Tensor, t_eval: float = 0.25) -> dict[str, torch.Tensor]:
        """Single `[4*B, S, K]` bipartite forward pass yielding `pmi_plus_cond`, `pure_pmi`, `pmi_ch`."""
        x_ctx, x_tgt = self._standardize(x_win)
        bsz, s_len, k_ch = x_tgt.shape
        dev = x_tgt.device

        a = 0.85 * float(t_eval)
        x_noisy = math.sqrt(1.0 - a * a) * x_tgt + a * self.eval_eps[:, :s_len, :]
        even_obs = (torch.arange(s_len, device=dev) % 2 == 1).float().view(1, s_len, 1).expand(bsz, -1, -1)
        odd_obs = 1.0 - even_obs

        x_even = even_obs * x_noisy + (1.0 - even_obs) * self.mask_token
        x_odd = odd_obs * x_noisy + (1.0 - odd_obs) * self.mask_token
        ctx_tokens = self.ctx_enc(x_ctx)
        null_tokens = self.ctx_enc.null_ctx.expand(bsz, -1, -1)
        t_vec = torch.full((4 * bsz,), float(t_eval), device=dev, dtype=torch.float32)

        pred_all = self.denoise(
            torch.cat([x_even, x_odd, x_even, x_odd], dim=0),
            torch.cat([even_obs, odd_obs, even_obs, odd_obs], dim=0),
            t_vec,
            torch.cat([ctx_tokens, ctx_tokens, null_tokens, null_tokens], dim=0),
        )
        pc_e, pc_o, pu_e, pu_o = pred_all.chunk(4, dim=0)

        sq_cond = torch.empty((bsz, s_len, k_ch), device=dev, dtype=torch.float32)
        sq_cond[:, 0::2, :] = (pc_e[:, 0::2, :] - x_tgt[:, 0::2, :]) ** 2
        sq_cond[:, 1::2, :] = (pc_o[:, 1::2, :] - x_tgt[:, 1::2, :]) ** 2
        sq_uncond = torch.empty((bsz, s_len, k_ch), device=dev, dtype=torch.float32)
        sq_uncond[:, 0::2, :] = (pu_e[:, 0::2, :] - x_tgt[:, 0::2, :]) ** 2
        sq_uncond[:, 1::2, :] = (pu_o[:, 1::2, :] - x_tgt[:, 1::2, :]) ** 2

        err_cond = torch.sqrt(sq_cond.mean(dim=-1) + 1e-8)
        err_uncond = torch.sqrt(sq_uncond.mean(dim=-1) + 1e-8)
        pmi_step = torch.log((err_cond + 1e-4) / (err_uncond + 1e-4))
        pmi_plus_cond = _pool_horizon(F.softplus(pmi_step + err_cond))
        pure_pmi = _pool_horizon(F.softplus(pmi_step))

        e_c = torch.sqrt(sq_cond + 1e-8)
        e_u = torch.sqrt(sq_uncond + 1e-8)
        sc = F.softplus(torch.log((e_c + 1e-4) / (e_u + 1e-4)) + e_c)
        pmi_ch = _pool_horizon(sc)
        return {"pmi_plus_cond": pmi_plus_cond, "pure_pmi": pure_pmi, "pmi_ch": pmi_ch}


def extract_classical_pmi(
    windows: np.ndarray,
    mean_tr: np.ndarray,
    std_tr: np.ndarray,
    ctx_len: int,
) -> np.ndarray:
    """Zero-neural classical control using the exact safe-scaled `(X_ctx, X_tgt)` PMI formula."""
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    x = (np.asarray(windows, dtype=np.float64) - mean_tr.astype(np.float64)) / std_tr.astype(np.float64)
    x_ctx = x[:, :ctx_len, :]
    x_tgt = x[:, ctx_len:, :]
    mu_ctx = np.mean(x_ctx, axis=1, keepdims=True)
    err_cond = np.sqrt(np.mean((x_tgt - mu_ctx) ** 2, axis=-1) + 1e-8)
    err_uncond = np.sqrt(np.mean(x_tgt ** 2, axis=-1) + 1e-8)
    z = np.log((err_cond + 1e-4) / (err_uncond + 1e-4)) + err_cond
    step_sc = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
    tail_len = min(8, step_sc.shape[1])
    return (0.5 * step_sc.mean(axis=1) + 0.5 * step_sc[:, -tail_len:].mean(axis=1)).astype(np.float32)


class CausalClamp1D:
    """Single-mechanism clamped baseline shift (`beta`, `q_pct`) on a 1D score series."""

    def __init__(self, beta: float = 0.985, q_pct: float = 95.0) -> None:
        self.beta = float(beta)
        self.q_pct = float(q_pct)
        self.init_mu_: np.ndarray | None = None
        self.clamp_tau_: np.ndarray | None = None

    def fit(self, sel_scores: np.ndarray, q_scores: np.ndarray) -> "CausalClamp1D":
        sel = np.asarray(sel_scores, dtype=np.float64).reshape(-1)
        q = np.asarray(q_scores, dtype=np.float64).reshape(-1)
        if len(sel) == 0 and len(q) == 0:
            raise ValueError("Cannot fit CausalClamp1D on empty reference arrays.")
        init_val = float(np.mean(q)) if len(q) > 0 else float(np.mean(sel))
        sel_q = float(np.percentile(sel, self.q_pct)) if len(sel) > 0 else init_val
        q_q = float(np.percentile(q, self.q_pct)) if len(q) > 0 else init_val
        self.init_mu_ = np.array([init_val], dtype=np.float64)
        self.clamp_tau_ = np.array([max(sel_q, q_q) + 1e-4], dtype=np.float64)
        return self

    def score(self, scores: np.ndarray) -> np.ndarray:
        if self.init_mu_ is None or self.clamp_tau_ is None:
            raise RuntimeError("CausalClamp1D must be fitted before scoring.")
        if len(scores) == 0:
            return np.empty(0, dtype=np.float32)
        adj = causal_clamped_baseline_shift(
            np.asarray(scores, dtype=np.float64)[:, None],
            self.init_mu_,
            self.clamp_tau_,
            beta=self.beta,
        )
        return adj[:, 0].astype(np.float32)


class ChannelClampSaliency:
    """Two-mechanism per-channel clamped tracking + scale-normalized saliency pooling."""

    def __init__(
        self,
        beta: float = 0.985,
        q_pct: float = 95.0,
        tau_s: float = 0.5,
        alpha: float = 0.5,
        use_clamp: bool = True,
        use_saliency: bool = True,
    ) -> None:
        self.beta = float(beta)
        self.q_pct = float(q_pct)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.use_clamp = bool(use_clamp)
        self.use_saliency = bool(use_saliency)
        self.init_mu_: np.ndarray | None = None
        self.tau_ch_: np.ndarray | None = None

    def fit(self, sel_ch: np.ndarray, q_ch: np.ndarray) -> "ChannelClampSaliency":
        sel = np.asarray(sel_ch, dtype=np.float64)
        q = np.asarray(q_ch, dtype=np.float64)
        if sel.ndim != 2 or q.ndim != 2:
            raise ValueError(f"Expected 2D `(N, K)` arrays, got {sel.shape} and {q.shape}.")
        if len(sel) == 0 and len(q) == 0:
            raise ValueError("Cannot fit ChannelClampSaliency on empty reference arrays.")
        self.init_mu_ = np.mean(q, axis=0) if len(q) > 0 else np.mean(sel, axis=0)
        sel_q = group_floored_quantile(sel, self.q_pct, num_groups=1) if len(sel) > 0 else np.zeros(q.shape[1])
        q_q = group_floored_quantile(q, self.q_pct, num_groups=1) if len(q) > 0 else np.zeros(sel.shape[1])
        self.tau_ch_ = np.maximum(sel_q, q_q) + 1e-4
        return self

    def score(self, scores_ch: np.ndarray) -> np.ndarray:
        if self.init_mu_ is None or self.tau_ch_ is None:
            raise RuntimeError("ChannelClampSaliency must be fitted before scoring.")
        if len(scores_ch) == 0:
            return np.empty(0, dtype=np.float32)
        d = np.asarray(scores_ch, dtype=np.float64)
        d_adj = causal_clamped_baseline_shift(d, self.init_mu_, self.tau_ch_, beta=self.beta).astype(np.float64) if self.use_clamp else d
        u = np.maximum(0.0, d_adj) / self.tau_ch_[None, :]
        alpha_eff = self.alpha if self.use_saliency else 0.0
        return scale_normalized_saliency_rms(u, tau_s=self.tau_s, alpha=alpha_eff).astype(np.float32)


def score_split_blocks(
    scorer: CausalClamp1D | ChannelClampSaliency,
    va_arr: np.ndarray,
    te_arr: np.ndarray,
    n_cal_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `X_cal`, `X_hold`, and `X_test` independently so causal state never crosses boundaries."""
    va_sc = np.concatenate([scorer.score(va_arr[:n_cal_w]), scorer.score(va_arr[n_cal_w:])], axis=0).astype(np.float32)
    return va_sc, scorer.score(te_arr).astype(np.float32)


def _extract_neural_features(
    model: SafePMIDiffADModel,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, np.ndarray]:
    k_ch = model.k_ch
    if len(windows) == 0:
        return {
            "pmi_plus_cond": np.empty(0, dtype=np.float32),
            "pure_pmi": np.empty(0, dtype=np.float32),
            "pmi_ch": np.empty((0, k_ch), dtype=np.float32),
        }
    model.eval()
    keys = ("pmi_plus_cond", "pure_pmi", "pmi_ch")
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            feats = model.extract_pmi_features(xb)
            for k in keys:
                bufs[k].append(feats[k].detach().cpu().numpy().astype(np.float32))
    return {k: np.concatenate(bufs[k], axis=0) for k in keys}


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
    """Train SafePMIDiffADModel once and return extracted neural + classical PMI features."""
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    ctx_len, tgt_len = _resolve_horizons(int(tr_w.shape[1]))
    tr_sub = _stride_cap(tr_w, MAX_TRAIN_WINDOWS)
    val_sub = _stride_cap(val_mon_w, MAX_TRAIN_WINDOWS) if len(val_mon_w) > 0 else tr_sub[-max(1, len(tr_sub) // 10) :]
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    d_model = _choose_d_model(int(k_ch))
    torch.manual_seed(int(seed))
    model = SafePMIDiffADModel(int(k_ch), ctx_len=ctx_len, tgt_len=tgt_len, d_model=d_model).to(device)
    model.set_scaler(mean_tr, std_tr)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > 500_000:
        raise RuntimeError(f"SafePMIDiffAD parameter count {n_params} exceeds 500_000 limit.")

    _train_model(model, tr_sub, val_sub, seed=int(seed), device=device, epochs=TRAIN_EPOCHS, patience=TRAIN_PATIENCE)

    offset_va = int(sp["offset_va"])
    va_w = post_w[offset_va:]
    n_cal_w = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_sl = slice(max(0, sel_end - MAX_TRAIN_WINDOWS), sel_end)
    q_sl = slice(int(sp["q_start"]), int(sp["q_end"]))
    splits = {"sel": post_w[sel_sl], "q": post_w[q_sl], "va": va_w, "te": te_w}

    out = {
        "neural": {k: _extract_neural_features(model, v, device) for k, v in splits.items()},
        "classical": {k: extract_classical_pmi(v, mean_tr, std_tr, ctx_len) for k, v in splits.items()},
        "n_params": float(n_params),
        "n_cal_w": int(n_cal_w),
    }
    del model
    return out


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
    """Standard candidate contract returning Raw, Clamp, ChClamp, and Classical_PMI_Clamp."""
    ext = fit_and_extract_stream(tr_w, val_mon_w, post_w, te_w, sp, k_ch, seed, device)
    n_cal_w = int(ext["n_cal_w"])
    neu, cls = ext["neural"], ext["classical"]

    clamp_1d = CausalClamp1D().fit(neu["sel"]["pmi_plus_cond"], neu["q"]["pmi_plus_cond"])
    va_cl, te_cl = score_split_blocks(clamp_1d, neu["va"]["pmi_plus_cond"], neu["te"]["pmi_plus_cond"], n_cal_w)

    ch_panel = ChannelClampSaliency().fit(neu["sel"]["pmi_ch"], neu["q"]["pmi_ch"])
    va_ch, te_ch = score_split_blocks(ch_panel, neu["va"]["pmi_ch"], neu["te"]["pmi_ch"], n_cal_w)

    cls_panel = CausalClamp1D().fit(cls["sel"], cls["q"])
    va_cls, te_cls = score_split_blocks(cls_panel, cls["va"], cls["te"], n_cal_w)

    return (
        {
            "PMI_Safe_Raw": (neu["va"]["pmi_plus_cond"].astype(np.float32), neu["te"]["pmi_plus_cond"].astype(np.float32)),
            "PMI_Safe_Clamp": (va_cl, te_cl),
            "PMI_Safe_ChClamp": (va_ch, te_ch),
            "Classical_PMI_Clamp": (va_cls, te_cls),
        },
        {"n_params": float(ext["n_params"])},
    )
