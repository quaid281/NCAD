"""Strictly Causal Online-Adaptive & Fast-Weight Baselines for TwoPopNeuralBTSPModel."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn

from src.models._jepa_utils import carry_forward_missing
from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _build_whitener_from_residuals,
    _fit_standardizer,
    _phase2_episodes,
    _training_tail,
    _uni_ema_traces_numba,
)

_UNI_L0 = float(1.0 / (1.0 + np.exp(-0.5)))
_UNI_L1 = float(1.0 / (1.0 + np.exp(-2.6)))


def _extract_tr_moments(tr_wins: np.ndarray, k_ch: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_tr = _training_tail(tr_wins)
    return (x_tr, *_fit_standardizer(x_tr))


def _to_asinh(x_raw: np.ndarray, x_mu: np.ndarray, x_sd: np.ndarray) -> np.ndarray:
    """Standardize and compress ``(T, K)`` readings, carrying the last finite value over gaps."""
    x_std = (x_raw.astype(np.float64, copy=False) - x_mu.astype(np.float64)) / x_sd.astype(np.float64)
    return np.ascontiguousarray(np.arcsinh(carry_forward_missing(torch.from_numpy(x_std), dim=0).numpy()), dtype=np.float64)


def _fit_loo_ridge_init(y_tr: np.ndarray, alpha: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    """Fit regularized LOO initial weights on ``y_tr`` (exact ``W_kk == 0`` for K>=2)."""
    n_obs, k_ch = y_tr.shape
    if k_ch == 1:
        tr_buf = _uni_ema_traces_numba(y_tr, _UNI_L0, _UNI_L1)
        warm = min(4, max(0, n_obs - 2))
        phi = np.concatenate([tr_buf[warm:], np.ones((n_obs - warm, 1), dtype=np.float64)], axis=1)
        tgt = y_tr[warm:, 0]
        gram = (phi.T @ phi) / float(max(len(tgt), 1)) + np.diag([alpha, alpha, 1e-4])
        coef = np.linalg.solve(gram, (phi.T @ tgt) / float(max(len(tgt), 1)))
        return coef[:2].reshape(1, 2).astype(np.float64), np.array([float(coef[2])], dtype=np.float64)
    x_aug = np.concatenate([y_tr, np.ones((n_obs, 1), dtype=np.float64)], axis=1)
    gram = (x_aug.T @ x_aug) / float(max(n_obs, 1)) + np.diag(np.r_[np.full(k_ch, alpha), 1e-4])
    w0, b0 = np.zeros((k_ch, k_ch), dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    for k in range(k_ch):
        idx = [j for j in range(k_ch + 1) if j != k]
        coef = np.linalg.solve(gram[np.ix_(idx, idx)], gram[idx, k])
        for pos, j in enumerate(idx[:-1]):
            w0[k, j] = float(coef[pos])
        b0[k] = float(coef[-1])
    return w0, b0


@njit(cache=True)
def _loo_nlms_numba(y_seq: np.ndarray, w0: np.ndarray, b0: np.ndarray, mu: float) -> Tuple[np.ndarray, float]:
    """Strictly causal leave-one-out NLMS filter (``W_kk == 0`` identically)."""
    n_steps, k_ch = y_seq.shape
    w, b, res_out, max_w = w0.copy(), b0.copy(), np.empty((n_steps, k_ch), dtype=np.float64), 0.0
    for t in range(n_steps):
        yt = y_seq[t]
        norm_all = 1.0 + float(np.dot(yt, yt))
        for k in range(k_ch):
            err = yt[k] - (b[k] + float(np.dot(w[k], yt)))
            res_out[t, k] = err
            step = mu * err / max(1.0, norm_all - yt[k] * yt[k])
            w[k] += step * yt
            w[k, k] = 0.0
            b[k] += step
            mw = max(float(np.max(np.abs(w[k]))), abs(float(b[k])))
            if mw > max_w:
                max_w = mw
    return res_out, max_w


@njit(cache=True)
def _uni_nlms_numba(
    y_seq: np.ndarray, w0: np.ndarray, b0: np.ndarray, mu: float, l0: float, l1: float
) -> Tuple[np.ndarray, float]:
    """Strictly causal 2-timescale EMA trace NLMS filter for K=1."""
    tr_buf = _uni_ema_traces_numba(y_seq, l0, l1)
    n_steps = len(y_seq)
    w0_v, w1_v, bv = float(w0[0, 0]), float(w0[0, 1]), float(b0[0])
    res_out, max_w = np.empty((n_steps, 1), dtype=np.float64), 0.0
    for t in range(n_steps):
        h0, h1 = tr_buf[t, 0], tr_buf[t, 1]
        err = float(y_seq[t, 0]) - (w0_v * h0 + w1_v * h1 + bv)
        res_out[t, 0] = err
        step = mu * err / (1.0 + h0 * h0 + h1 * h1)
        w0_v += step * h0
        w1_v += step * h1
        bv += step
        max_w = max(max_w, abs(w0_v), abs(w1_v), abs(bv))
    return res_out, max_w


@njit(cache=True)
def _trace_bounded_psd_guard(p_mat: np.ndarray, tr_max: float) -> None:
    """Symmetrize, Tikhonov-floor, and scalar-cap trace(P) in-place (Constant-Trace RLS)."""
    m = p_mat.shape[0]
    tr = 0.0
    for i in range(m):
        p_mat[i, i] += 1e-5
        tr += p_mat[i, i]
        for j in range(i + 1, m):
            v = 0.5 * (p_mat[i, j] + p_mat[j, i])
            p_mat[i, j], p_mat[j, i] = v, v
    if tr > tr_max:
        sc = tr_max / tr
        for i in range(m):
            for j in range(m):
                p_mat[i, j] *= sc


@njit(cache=True)
def _rls_rank1_step(
    p_mat: np.ndarray, w_vec: np.ndarray, phi: np.ndarray, err: float, lam: float, inv_lam: float, tr_max: float
) -> None:
    """In-place Constant-Trace Sherman-Morrison RLS update for one target vector."""
    m = len(phi)
    g_vec = p_mat @ phi
    alpha = float(np.dot(phi, g_vec))
    if not np.isfinite(alpha) or alpha < -1e-9:
        p_mat[:, :] = 0.0
        for i in range(m):
            p_mat[i, i] = 1.0
        g_vec = phi.copy()
        alpha = float(np.dot(phi, g_vec))
    k_vec = g_vec / (lam + max(alpha, 0.0))
    w_vec += err * k_vec
    for i in range(m):
        ki, gi = k_vec[i], g_vec[i]
        for j in range(i, m):
            v = (p_mat[i, j] - 0.5 * (ki * g_vec[j] + k_vec[j] * gi)) * inv_lam
            p_mat[i, j], p_mat[j, i] = v, v
    _trace_bounded_psd_guard(p_mat, tr_max)


@njit(cache=True)
def _loo_rls_numba(
    y_seq: np.ndarray, w0: np.ndarray, b0: np.ndarray, lam: float, p_init: float = 1.0
) -> Tuple[np.ndarray, float]:
    """Strictly causal leave-one-out Constant-Trace Sherman-Morrison RLS (O(K^2)/channel)."""
    n_steps, k_ch = y_seq.shape
    w_aug = np.empty((k_ch, k_ch), dtype=np.float64)
    p_all = np.zeros((k_ch, k_ch, k_ch), dtype=np.float64)
    for k in range(k_ch):
        pos = 0
        for j in range(k_ch):
            p_all[k, j, j] = p_init
            if j != k:
                w_aug[k, pos] = w0[k, j]
                pos += 1
        w_aug[k, k_ch - 1] = b0[k]
    res_out, inv_lam, max_w, tr_max = np.empty((n_steps, k_ch), dtype=np.float64), 1.0 / lam, 0.0, 2.0 * float(k_ch)
    phi_k = np.empty(k_ch, dtype=np.float64)
    for t in range(n_steps):
        yt = y_seq[t]
        for k in range(k_ch):
            pos = 0
            for j in range(k_ch):
                if j != k:
                    phi_k[pos] = yt[j]
                    pos += 1
            phi_k[k_ch - 1] = 1.0
            err = yt[k] - float(np.dot(w_aug[k], phi_k))
            res_out[t, k] = err
            _rls_rank1_step(p_all[k], w_aug[k], phi_k, err, lam, inv_lam, tr_max)
            mw = float(np.max(np.abs(w_aug[k])))
            if mw > max_w:
                max_w = mw
    return res_out, max_w


@njit(cache=True)
def _uni_rls_numba(
    y_seq: np.ndarray, w0: np.ndarray, b0: np.ndarray, lam: float, l0: float, l1: float, p_init: float = 1.0
) -> Tuple[np.ndarray, float]:
    """Strictly causal 2-timescale EMA trace RLS filter for K=1."""
    tr_buf = _uni_ema_traces_numba(y_seq, l0, l1)
    n_steps = len(y_seq)
    w = np.array([w0[0, 0], w0[0, 1], b0[0]], dtype=np.float64)
    p_mat, res_out = np.eye(3, dtype=np.float64) * p_init, np.empty((n_steps, 1), dtype=np.float64)
    inv_lam, max_w, phi = 1.0 / lam, 0.0, np.ones(3, dtype=np.float64)
    for t in range(n_steps):
        phi[0], phi[1] = tr_buf[t, 0], tr_buf[t, 1]
        err = float(y_seq[t, 0]) - float(np.dot(w, phi))
        res_out[t, 0] = err
        _rls_rank1_step(p_mat, w, phi, err, lam, inv_lam, 6.0)
        max_w = max(max_w, float(np.max(np.abs(w))))
    return res_out, max_w


@njit(cache=True)
def _orthonormalize_rows(w_t: np.ndarray) -> None:
    """In-place C-contiguous Modified Gram-Schmidt row orthonormalization for PAST."""
    r, k_ch = w_t.shape
    for c in range(r):
        for prev in range(c):
            w_t[c] -= float(np.dot(w_t[prev], w_t[c])) * w_t[prev]
        nrm = float(np.sqrt(np.dot(w_t[c], w_t[c])))
        if nrm > 1e-6:
            w_t[c] /= nrm
        else:
            for j in range(k_ch):
                w_t[c], w_t[c, j] = 0.0, 1.0
                for prev in range(c):
                    w_t[c] -= float(np.dot(w_t[prev], w_t[c])) * w_t[prev]
                ns = float(np.sqrt(np.dot(w_t[c], w_t[c])))
                if ns > 1e-4:
                    w_t[c] /= ns
                    break


@njit(cache=True)
def _past_pca_numba(
    y_seq: np.ndarray, mu0: np.ndarray, w0_t: np.ndarray, d0: np.ndarray, beta: float
) -> Tuple[np.ndarray, float]:
    """Yang (1995) PAST adaptive PCA subspace tracker returning causal SPE residual vectors."""
    n_steps, k_ch = y_seq.shape
    mu, w_t = mu0.copy(), w0_t.copy()
    p_mat = np.diag(1.0 / np.maximum(d0, 1e-4))
    res_out = np.empty((n_steps, k_ch), dtype=np.float64)
    inv_b, one_m_b = 1.0 / beta, 1.0 - beta
    for t in range(n_steps):
        x_c = y_seq[t] - mu
        z = w_t @ x_c
        e = x_c - z @ w_t
        res_out[t] = e
        h = p_mat @ z
        denom = beta + float(np.dot(z, h))
        if denom > 1e-8 and np.isfinite(denom):
            g = h / denom
            p_mat = (p_mat - np.outer(g, h)) * inv_b
            _trace_bounded_psd_guard(p_mat, 100.0 * float(p_mat.shape[0]))
            w_t += np.outer(g, e)
            _orthonormalize_rows(w_t)
        mu = beta * mu + one_m_b * y_seq[t]
    return res_out, float(np.max(np.abs(w_t)))


@njit(cache=True)
def _uni_ewma_z_numba(y_seq: np.ndarray, mu0: float, var0: float, beta: float) -> Tuple[np.ndarray, float]:
    """Strictly causal univariate EWMA z-score fallback for K=1."""
    n_steps = len(y_seq)
    mu, var, one_m_b = mu0, max(var0, 1e-4), 1.0 - beta
    res_out = np.empty((n_steps, 1), dtype=np.float64)
    for t in range(n_steps):
        yt = float(y_seq[t, 0])
        diff = yt - mu
        res_out[t, 0] = diff / np.sqrt(var + 1e-6)
        mu = beta * mu + one_m_b * yt
        var = max(beta * var + one_m_b * diff * diff, 1e-6)
    return res_out, 1.0


@torch.jit.script
def _delta_fwp_rollout_jit(
    y_ec3: torch.Tensor, y_base: torch.Tensor, phi_all: torch.Tensor, eta: torch.Tensor, rho: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal ungated single-population Delta-Rule fast-weight rollout."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[3]
    dev, dtp = y_ec3.device, y_ec3.dtype
    w_mat = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    b_vec = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    d_pl_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    max_w, one_m_rho = torch.zeros((), device=dev, dtype=dtp), 1.0 - rho
    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_pl = (y_ec3[:, t, :] - y_base[:, t, :]) - (torch.sum(w_mat * phi_t, dim=-1) + b_vec)
        d_pl_out[:, t, :] = d_pl
        denom = torch.sum(phi_t * phi_t, dim=-1, keepdim=True) + 1.0
        w_mat = one_m_rho * w_mat + (eta * (d_pl.unsqueeze(-1) * phi_t) / denom)
        b_vec = one_m_rho * b_vec + eta * d_pl / denom.squeeze(-1)
        max_w = torch.maximum(max_w, torch.maximum(torch.max(w_mat.abs()), torch.max(b_vec.abs())))
    return d_pl_out, max_w


@njit(cache=True)
def _delta_fwp_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray, eta: float, rho: float
) -> Tuple[np.ndarray, float]:
    """Numba mirror of ``_delta_fwp_rollout_jit`` for fast inference."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    w_mat, b_vec = np.zeros((k_ch, d_ca3), dtype=np.float64), np.zeros(k_ch, dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)
    one_m_rho, max_w = 1.0 - rho, 0.0
    for t in range(n_steps):
        for k in range(k_ch):
            ph = phi_all[t, k]
            dpl = (y_ec3[t, k] - y_base[t, k]) - (b_vec[k] + float(np.dot(w_mat[k], ph)))
            d_pl_out[t, k] = dpl
            scale = eta * dpl / (1.0 + float(np.dot(ph, ph)))
            w_mat[k] = one_m_rho * w_mat[k] + scale * ph
            b_vec[k] = one_m_rho * b_vec[k] + scale
            mw = max(float(np.max(np.abs(w_mat[k]))), abs(float(b_vec[k])))
            if mw > max_w:
                max_w = mw
    return d_pl_out, max_w


class _BaseOnlineAdaptiveBaseline:
    """Shared standardized-asinh + (X_sel, X_q) hyperparameter selection & resolvent whitening."""

    grid: Tuple[float, ...] = ()
    hp_name: str = "hp"

    def __init__(self, input_dim: int, gain_floor: float = 0.0) -> None:
        self.input_dim, self.gain_floor = int(input_dim), float(gain_floor)
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self._whiten: Optional[Dict[str, np.ndarray]] = None
        self.selected_hp_: float = 0.0
        self.telemetry_: Dict[str, float] = {}

    def _fit_tr_state(self, y_tr: np.ndarray) -> None:
        raise NotImplementedError

    def _run_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, float]:
        raise NotImplementedError

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> Dict[str, float]:
        x_tr, self.x_mu_, self.x_sd_ = _extract_tr_moments(tr_wins, self.input_dim)
        y_tr = _to_asinh(x_tr, self.x_mu_, self.x_sd_)
        y_sel = _to_asinh(sel_wins[:, -1, :], self.x_mu_, self.x_sd_)
        y_q = _to_asinh(q_wins[:, -1, :], self.x_mu_, self.x_sd_)
        self._fit_tr_state(y_tr)
        best_hp, best_mse, best_res = float(self.grid[0]), float("inf"), None
        w_s, w_q = min(16, max(0, len(y_sel) // 4)), min(16, max(0, len(y_q) // 4))
        for hp in self.grid:
            rs, _ = self._run_residuals(y_sel, float(hp))
            rq, _ = self._run_residuals(y_q, float(hp))
            mse = 0.5 * (float(np.mean(rs[w_s:] ** 2)) + float(np.mean(rq[w_q:] ** 2)))
            if np.isfinite(mse) and (mse < best_mse or best_res is None):
                best_mse, best_hp, best_res = mse, float(hp), (rs, rq)
        assert best_res is not None
        self.selected_hp_ = best_hp
        self._whiten = _build_whitener_from_residuals([best_res[0], best_res[1]], gain_floor=self.gain_floor)
        self.telemetry_ = {f"selected_{self.hp_name}": best_hp, "sel_q_mse": best_mse}
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self._whiten is None or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError(f"{type(self).__name__} must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0}
        res, max_w = self._run_residuals(_to_asinh(wins[:, -1, :], self.x_mu_, self.x_sd_), self.selected_hp_)
        sc = np.linalg.norm((res - self._whiten["mu_d"][None, :]) @ self._whiten["w_d"], axis=1).astype(np.float32)
        return sc, {"max_abs_w": float(max_w), f"selected_{self.hp_name}": float(self.selected_hp_)}


class OnlineLOO_NLMS(_BaseOnlineAdaptiveBaseline):
    """Leave-one-out cross-channel Normalized LMS baseline."""
    grid, hp_name = (0.01, 0.05, 0.15, 0.30), "mu"
    def _fit_tr_state(self, y_tr: np.ndarray) -> None:
        self.w0_, self.b0_ = _fit_loo_ridge_init(y_tr)
    def _run_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, float]:
        return _uni_nlms_numba(y_seq, self.w0_, self.b0_, hp, _UNI_L0, _UNI_L1) if self.input_dim == 1 else _loo_nlms_numba(y_seq, self.w0_, self.b0_, hp)


class OnlineLOO_RLS(_BaseOnlineAdaptiveBaseline):
    """Leave-one-out exponentially weighted Recursive Least Squares baseline."""
    grid, hp_name = (0.98, 0.995, 0.999), "lam"
    def _fit_tr_state(self, y_tr: np.ndarray) -> None:
        self.w0_, self.b0_ = _fit_loo_ridge_init(y_tr)
    def _run_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, float]:
        return _uni_rls_numba(y_seq, self.w0_, self.b0_, hp, _UNI_L0, _UNI_L1) if self.input_dim == 1 else _loo_rls_numba(y_seq, self.w0_, self.b0_, hp)


class OnlinePAST_PCA(_BaseOnlineAdaptiveBaseline):
    """Yang (1995) PAST adaptive PCA subspace tracker baseline."""
    grid, hp_name = (0.98, 0.995, 0.999), "beta"

    def _fit_tr_state(self, y_tr: np.ndarray) -> None:
        self.mu0_ = y_tr.mean(axis=0).astype(np.float64)
        if self.input_dim == 1:
            self.var0_ = float(max(np.var(y_tr[:, 0]), 1e-4))
            return
        yc = y_tr - self.mu0_[None, :]
        evals, evecs = np.linalg.eigh(np.atleast_2d((yc.T @ yc) / float(max(len(yc) - 1, 1))))
        idx = np.argsort(evals)[::-1]
        evals, evecs = np.maximum(evals[idx], 0.0), evecs[:, idx]
        tot = float(np.sum(evals))
        r = max(1, min(1 if tot <= 1e-12 else int(np.searchsorted(np.cumsum(evals) / tot, 0.90)) + 1, self.input_dim - 1))
        self.w0_t_, self.d0_ = np.ascontiguousarray(evecs[:, :r].T, dtype=np.float64), np.ascontiguousarray(np.maximum(evals[:r], 1e-4), dtype=np.float64)

    def _run_residuals(self, y_seq: np.ndarray, hp: float) -> Tuple[np.ndarray, float]:
        return _uni_ewma_z_numba(y_seq, float(self.mu0_[0]), self.var0_, hp) if self.input_dim == 1 else _past_pca_numba(y_seq, self.mu0_, self.w0_t_, self.d0_, hp)


def _stride1_phase2_episodes(
    enc_sel: Tuple[np.ndarray, np.ndarray, np.ndarray],
    enc_q: Tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build stride-1 Phase-2 episodes matching ``CellAutonomousNeuralBTSPModel``."""
    ep_y, ep_yb, ep_phi = [], [], []
    blk_pairs = [(by, byb, bph) for by, byb, bph in (enc_sel, enc_q) if len(by) >= 16]
    if not blk_pairs:
        return None
    l_ep = min(192, min(len(b[0]) for b in blk_pairs))
    for b_y, b_yb, b_ph in blk_pairs:
        n_b = len(b_y)
        hop = max(32, (n_b - l_ep) // 31 + 1) if n_b > l_ep else 1
        for s in range(0, n_b - l_ep + 1, hop):
            ep_y.append(torch.from_numpy(b_y[s : s + l_ep].astype(np.float32)))
            ep_yb.append(torch.from_numpy(b_yb[s : s + l_ep].astype(np.float32)))
            ep_phi.append(torch.from_numpy(b_ph[s : s + l_ep].astype(np.float32)))
    if not ep_y:
        return None
    return torch.stack(ep_y, dim=0).to(device), torch.stack(ep_yb, dim=0).to(device), torch.stack(ep_phi, dim=0).to(device)


class NeuralDeltaFWP(nn.Module):
    """Matched-capacity Neural DeltaNet FWP sharing frozen Phase-1 LOO CA3 encoder."""

    def __init__(
        self, input_dim: int, d_node: int = 16, d_ca3: int = 24, eta_l1: float = 0.01, meta_stride: int = 4,
        gain_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.gain_floor = float(gain_floor)
        self.backbone = TwoPopNeuralBTSPModel(
            input_dim=input_dim, d_node=d_node, d_ca3=d_ca3, eta_l1=eta_l1, meta_stride=meta_stride
        )
        self.raw_eta, self.raw_rho = nn.Parameter(torch.tensor(-2.0)), nn.Parameter(torch.tensor(-4.5))
        self._whiten: Optional[Dict[str, np.ndarray]] = None
        self.w_skill_: float = 0.0
        self.telemetry_: Dict[str, float] = {}

    def phase1_param_count(self) -> int:
        return int(sum(p.numel() for p in self.backbone.phase1_parameters()) + 2)

    def _eta_rho_float(self) -> Tuple[float, float]:
        return float((0.95 * torch.sigmoid(self.raw_eta)).item()), float((0.02 * torch.sigmoid(self.raw_rho)).item())

    def fit_two_phase(
        self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
        p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42, phase1_source: Optional[TwoPopNeuralBTSPModel] = None,
    ) -> Dict[str, float]:
        """Reuse frozen Phase-1 ``TwoPopNeuralBTSPModel`` CA3 encoder, then meta-learn Delta-Rule."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)
        if phase1_source is not None:
            assert phase1_source.x_mu_ is not None and phase1_source.x_sd_ is not None
            snap = {k: v.detach().cpu().clone() for k, v in phase1_source.state_dict().items()}
            self.backbone.load_state_dict({k: v.to(device) for k, v in snap.items()})
            self.backbone.x_mu_, self.backbone.x_sd_ = phase1_source.x_mu_.copy(), phase1_source.x_sd_.copy()
            p1_val_mse = float(phase1_source.telemetry_.get("p1_val_mse", 0.0))
        else:
            p1_val_mse = float(self.backbone.fit_two_phase(
                tr_wins, sel_wins, q_wins, device, p1_epochs=p1_epochs, p2_epochs=1, seed=seed
            )["p1_val_mse"])
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        x_sel, x_q = sel_wins[:, -1, :].astype(np.float32, copy=False), q_wins[:, -1, :].astype(np.float32, copy=False)
        enc_sel = self.backbone._encode_ca3_batched(x_sel)
        enc_q = self.backbone._encode_ca3_batched(x_q)
        episodes = _stride1_phase2_episodes(enc_sel, enc_q, device)

        p2_meta_mse = p1_val_mse
        if episodes is not None and p2_epochs > 0:
            bat_y, bat_yb, bat_phi = episodes
            opt2 = torch.optim.AdamW([self.raw_eta, self.raw_rho], lr=3e-2, weight_decay=1e-2)
            warm = min(12, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta, rho = 0.95 * torch.sigmoid(self.raw_eta), 0.02 * torch.sigmoid(self.raw_rho)
                d_pl, _ = _delta_fwp_rollout_jit(bat_y, bat_yb, bat_phi, eta, rho)
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                ((mse_pl / mse_st) + self.backbone.eta_l1 * eta).backward()
                torch.nn.utils.clip_grad_norm_([self.raw_eta, self.raw_rho], 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        eta_v, rho_v = self._eta_rho_float()
        ys, ybs, phs = enc_sel
        yq, ybq, phq = enc_q
        ds_p, _ = _delta_fwp_rollout_numba(ys, ybs, phs, eta_v, rho_v)
        dq_p, _ = _delta_fwp_rollout_numba(yq, ybq, phq, eta_v, rho_v)
        self._whiten = _build_whitener_from_residuals([ds_p, dq_p], gain_floor=self.gain_floor)
        y_ref = np.concatenate([ys[min(16, len(ys) // 4) :], yq[min(16, len(yq) // 4) :]], axis=0)
        p_ref = np.concatenate([ds_p[min(16, len(ds_p) // 4) :], dq_p[min(16, len(dq_p) // 4) :]], axis=0)
        self.w_skill_ = float(np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0))
        self.telemetry_ = {
            "learned_eta": eta_v, "learned_rho": rho_v, "w_skill_r2": self.w_skill_,
            "p1_val_mse": p1_val_mse, "p2_meta_mse": p2_meta_mse,
        }
        return dict(self.telemetry_)

    def score_block(self, wins: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self._whiten is None:
            raise RuntimeError("NeuralDeltaFWP must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0}
        ye, yb, ph = self.backbone._encode_ca3_batched(wins[:, -1, :].astype(np.float32, copy=False))
        eta_v, rho_v = self._eta_rho_float()
        d_pl, max_w = _delta_fwp_rollout_numba(ye, yb, ph, eta_v, rho_v)
        sc = np.linalg.norm((d_pl - self._whiten["mu_d"][None, :]) @ self._whiten["w_d"], axis=1).astype(np.float32)
        return sc, {"max_abs_w": float(max_w), "learned_eta": eta_v, "learned_rho": rho_v}


__all__ = ["NeuralDeltaFWP", "OnlineLOO_NLMS", "OnlineLOO_RLS", "OnlinePAST_PCA", "_delta_fwp_rollout_jit", "_delta_fwp_rollout_numba"]
