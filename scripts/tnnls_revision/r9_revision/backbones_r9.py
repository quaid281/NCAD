"""Backbone x Scoring-Head Residual Extractors for R9 Non-JEPA Isolation Factorial.

Provides matched-interface `(N, M, D)` raw and resolvent-whitened residuals under the
strictly disjoint 5-block protocol for:
  1. `PCA-LinPred-3H`: multi-horizon 32D PCA linear forecaster with LayerNorm (GPU-accelerated).
  2. `TCN-Obs-3H`: TCN encoder + MLP decoder predicting raw 64-step observations, with
     chunked 32D training-residual PCA projection across `{16, 32, 64}` prefixes.
  3. `1H-JEPA`: single-horizon Laminar-JEPA-Lite (`M = 1, D = 32`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from scripts.run_laminar_paired_benchmarks import C, S
from src.models._jepa_utils import resolvent_precision, symmetric_sqrt_precision
from src.models.laminar_lite import LaminarLiteEncoder


@torch.no_grad()
def _exact_top_k_pca_gpu(x_2d: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact mean and top-`k` principal directions `(k, P)` via smaller-side Gram `eigh`."""
    x_f = x_2d.to(torch.float32)
    mu = x_f.mean(dim=0)
    xc = x_f - mu
    n_s, p_dim = xc.shape
    k_eff = min(int(k), n_s, p_dim)
    v_out = torch.zeros((int(k), p_dim), device=x_f.device, dtype=torch.float32)
    if k_eff <= 0:
        return mu, v_out

    if n_s <= p_dim:
        gram = xc @ xc.T
        evals, evecs = torch.linalg.eigh(gram)
        top_ev = evals[-k_eff:].flip(0)
        top_u = evecs[:, -k_eff:].flip(1)
        valid = top_ev > 1e-10
        if bool(valid.any()):
            inv_s = torch.zeros_like(top_ev)
            inv_s[valid] = torch.rsqrt(top_ev[valid])
            v_top = (xc.T @ (top_u * inv_s.unsqueeze(0))).T
            # Normalize numerically to protect orthogonality on borderline directions
            norms = torch.linalg.norm(v_top, dim=1, keepdim=True).clamp_min(1e-12)
            v_top = torch.where(valid.unsqueeze(1), v_top / norms, torch.zeros_like(v_top))
            v_out[:k_eff] = v_top
    else:
        gram = xc.T @ xc
        evals, evecs = torch.linalg.eigh(gram)
        top_ev = evals[-k_eff:].flip(0)
        top_v = evecs[:, -k_eff:].flip(1).T
        valid = top_ev > 1e-10
        v_out[:k_eff] = torch.where(valid.unsqueeze(1), top_v, torch.zeros_like(top_v))

    return mu, v_out


def _fit_apply_resolvent_zca(
    raw_tr: np.ndarray,
    raw_post: np.ndarray,
    raw_te: np.ndarray,
    device: torch.device,
    reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit training-only `(M*D) x (M*D)` resolvent ZCA on `raw_tr` and whiten `post`/`te`."""
    n_tr, m_cnt, d_dim = raw_tr.shape
    flat_dim = m_cnt * d_dim
    tr_flat = torch.from_numpy(np.ascontiguousarray(raw_tr.reshape(n_tr, flat_dim))).to(device=device, dtype=torch.float32)
    res_mean = tr_flat.mean(dim=0)
    centered = tr_flat - res_mean
    cov = (centered.T @ centered) / max(n_tr - 1, 1)
    prec = resolvent_precision(cov, u=reg)
    omega_sqrt = symmetric_sqrt_precision(prec)

    def _apply(arr: np.ndarray) -> np.ndarray:
        chunks: list[np.ndarray] = []
        n_a = len(arr)
        for i in range(0, n_a, 2048):
            b = torch.from_numpy(np.ascontiguousarray(arr[i : i + 2048].reshape(-1, flat_dim))).to(
                device=device, dtype=torch.float32
            )
            w_b = (b - res_mean) @ omega_sqrt
            chunks.append(w_b.reshape(-1, m_cnt, d_dim).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    with torch.inference_mode():
        return _apply(raw_post), _apply(raw_te)


def _ln_t(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean(dim=-1, keepdim=True)) / (v.std(dim=-1, unbiased=False, keepdim=True) + 1e-6)


@torch.no_grad()
def run_pca_linpred_3h(
    tr_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    device: torch.device,
    prefixes: tuple[int, ...] = (16, 32, 64),
    d_lat: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit deterministic 3-horizon LayerNorm PCA linear forecaster on GPU and return residuals."""
    idx_sub = np.linspace(0, len(tr_w) - 1, min(len(tr_w), 1536), dtype=int)
    tr_sub_t = torch.from_numpy(np.ascontiguousarray(tr_w[idx_sub])).to(device=device, dtype=torch.float32)

    xc = tr_sub_t[:, :C, :].reshape(len(tr_sub_t), -1)
    muc, vc = _exact_top_k_pca_gpu(xc, d_lat)
    cc = (xc - muc) @ vc.T
    cov_c = cc.T @ cc
    lam = 1e-3 * torch.trace(cov_c) / max(len(cc), 1)
    lhs = cov_c + lam * torch.eye(d_lat, device=device, dtype=torch.float32)

    models: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    for s_m in prefixes:
        xt = tr_sub_t[:, C : C + s_m, :].reshape(len(tr_sub_t), -1)
        mut, vt = _exact_top_k_pca_gpu(xt, d_lat)
        ct = (xt - mut) @ vt.T
        w_map = torch.linalg.solve(lhs, cc.T @ ct)
        models.append((mut, vt, w_map, s_m))
    del tr_sub_t

    def _raw_res(windows: np.ndarray) -> np.ndarray:
        out = np.empty((len(windows), len(prefixes), d_lat), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(windows), 1024):
                sl = torch.from_numpy(np.ascontiguousarray(windows[i : i + 1024])).to(device=device, dtype=torch.float32)
                c_proj = _ln_t((sl[:, :C, :].reshape(len(sl), -1) - muc) @ vc.T)
                for m_idx, (mut, vt, w_map, s_m) in enumerate(models):
                    z_p = _ln_t(c_proj @ w_map)
                    z_t = _ln_t((sl[:, C : C + s_m, :].reshape(len(sl), -1) - mut) @ vt.T)
                    out[i : i + len(sl), m_idx, :] = (z_t - z_p).detach().cpu().numpy()
        return out

    raw_tr = _raw_res(tr_w)
    raw_post = _raw_res(post_w)
    raw_te = _raw_res(te_w)
    white_post, white_te = _fit_apply_resolvent_zca(raw_tr, raw_post, raw_te, device)
    return raw_post, white_post, raw_te, white_te


class TCNObsForecaster3H(nn.Module):
    """Observation-space forecaster sharing `LaminarLiteEncoder` capacity and horizon prefixes."""

    def __init__(self, input_dim: int, suspect_len: int = S, latent_dim: int = 32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.suspect_len = int(suspect_len)
        self.encoder = LaminarLiteEncoder(
            input_dim=input_dim, latent_dim=latent_dim, filters=48, tcn_layers=4
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, self.suspect_len * self.input_dim),
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        z = self.encoder(ctx)
        return self.decoder(z).view(-1, self.suspect_len, self.input_dim)


def train_eval_tcn_obs_3h(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    k_ch: int,
    seed: int,
    device: torch.device,
    prefixes: tuple[int, ...] = (16, 32, 64),
    d_lat: int = 32,
) -> dict[str, np.ndarray]:
    """Train observation-space TCN forecaster and return MSE scores plus chunked 3H PCA residuals."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TCNObsForecaster3H(input_dim=k_ch, suspect_len=S, latent_dim=d_lat).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    bs = min(128, max(16, len(tr_w) // 8))
    best_loss, no_imp = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tr_ctx = torch.from_numpy(np.ascontiguousarray(tr_w[:, :C, :])).float()
    tr_tgt = torch.from_numpy(np.ascontiguousarray(tr_w[:, C:, :])).float()
    val_ctx = torch.from_numpy(np.ascontiguousarray(val_mon_w[:, :C, :])).float().to(device)
    val_tgt = torch.from_numpy(np.ascontiguousarray(val_mon_w[:, C:, :])).float().to(device)

    for epoch in range(1, 13):
        model.train()
        perm = torch.randperm(len(tr_ctx))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb = tr_ctx[idx].to(device)
            yb = tr_tgt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_losses: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(val_ctx), 256):
                v_losses.append(float(F.mse_loss(model(val_ctx[i : i + 256]), val_tgt[i : i + 256]).item()))
        v_loss = float(np.mean(v_losses)) if v_losses else float("inf")
        if v_loss < best_loss - 1e-4:
            best_loss, no_imp = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch >= 6:
            no_imp += 1
            if no_imp >= 4:
                break

    model.load_state_dict(best_state)
    model.eval()
    del tr_ctx, tr_tgt, val_ctx, val_tgt

    # Fit 32D PCA bases on training forecast errors via GPU Gram eigh
    idx_sub = np.linspace(0, len(tr_w) - 1, min(len(tr_w), 1536), dtype=int)
    tr_sub = tr_w[idx_sub]
    with torch.inference_mode():
        err_sub_list: list[torch.Tensor] = []
        for i in range(0, len(tr_sub), 512):
            ctx_b = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + 512, :C, :])).to(device=device, dtype=torch.float32)
            tgt_b = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + 512, C:, :])).to(device=device, dtype=torch.float32)
            err_sub_list.append(tgt_b - model(ctx_b))
        err_sub = torch.cat(err_sub_list, dim=0)
        proj_bases: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for s_m in prefixes:
            mu_m, vt_m = _exact_top_k_pca_gpu(err_sub[:, :s_m, :].reshape(len(err_sub), -1), d_lat)
            proj_bases.append((mu_m, vt_m, s_m))
        del err_sub_list, err_sub

    def _extract_projected_and_mse(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_w = len(windows)
        mse_out = np.empty(n_w, dtype=np.float32)
        raw_out = np.empty((n_w, len(prefixes), d_lat), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, n_w, 512):
                sl = windows[i : i + 512]
                ctx_b = torch.from_numpy(np.ascontiguousarray(sl[:, :C, :])).to(device=device, dtype=torch.float32)
                tgt_b = torch.from_numpy(np.ascontiguousarray(sl[:, C:, :])).to(device=device, dtype=torch.float32)
                err_b = tgt_b - model(ctx_b)
                mse_out[i : i + len(sl)] = torch.mean(err_b * err_b, dim=(1, 2)).detach().cpu().numpy()
                for m_idx, (mu_m, vt_m, s_m) in enumerate(proj_bases):
                    flat_m = err_b[:, :s_m, :].reshape(len(sl), -1) - mu_m
                    raw_out[i : i + len(sl), m_idx, :] = (flat_m @ vt_m.T).detach().cpu().numpy()
        return mse_out, raw_out

    _, raw_tr = _extract_projected_and_mse(tr_w)
    mse_post, raw_post = _extract_projected_and_mse(post_w)
    mse_te, raw_te = _extract_projected_and_mse(te_w)
    white_post, white_te = _fit_apply_resolvent_zca(raw_tr, raw_post, raw_te, device)
    del model
    return {
        "mse_post": mse_post,
        "mse_te": mse_te,
        "raw_post": raw_post,
        "white_post": white_post,
        "raw_te": raw_te,
        "white_te": white_te,
    }


__all__ = ["TCNObsForecaster3H", "run_pca_linpred_3h", "train_eval_tcn_obs_3h"]
