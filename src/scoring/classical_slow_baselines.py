"""Classical multivariate statistical process-control slow-drift baselines.

All baselines fit strictly on nominal ``tr_wins[:, -1, :]`` and score blocks
strictly causally without lookahead:
  - ``MultivariateCUSUMBaseline`` (Crosier 1988 vector CUSUM)
  - ``MultivariateEWMABaseline`` (Lowry et al. 1992 MEWMA)
  - ``PCASPEBaseline`` (Jackson & Mudholkar 1979 PCA Squared Prediction Error)
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scoring.btsp_monodict import _fit_resolvent_whitener


@njit(cache=True)
def _mcusum_scan_numba(u: np.ndarray, k_ref: float) -> np.ndarray:
    """Strictly causal Crosier (1988) vector CUSUM scan."""
    n_steps, k_ch = u.shape
    out = np.zeros(n_steps, dtype=np.float32)
    s = np.zeros(k_ch, dtype=np.float64)
    for t in range(n_steps):
        sq = 0.0
        for j in range(k_ch):
            v = s[j] + u[t, j]
            s[j] = v
            sq += v * v
        norm = np.sqrt(sq)
        if norm > k_ref and norm > 1e-12:
            shrink = 1.0 - k_ref / norm
            for j in range(k_ch):
                s[j] *= shrink
            out[t] = np.float32(norm - k_ref)
        else:
            for j in range(k_ch):
                s[j] = 0.0
            out[t] = np.float32(0.0)
    return out


@njit(cache=True)
def _mewma_scan_numba(u: np.ndarray, lam: float) -> np.ndarray:
    """Strictly causal Lowry et al. (1992) MEWMA scan."""
    n_steps, k_ch = u.shape
    out = np.zeros(n_steps, dtype=np.float32)
    z = np.zeros(k_ch, dtype=np.float64)
    scale = 1.0 / np.sqrt(max(lam / (2.0 - lam), 1e-12))
    one_m = 1.0 - lam
    for t in range(n_steps):
        sq = 0.0
        for j in range(k_ch):
            v = lam * u[t, j] + one_m * z[j]
            z[j] = v
            sq += v * v
        out[t] = np.float32(np.sqrt(sq) * scale)
    return out


class MultivariateCUSUMBaseline:
    """Crosier (1988) vector CUSUM on resolvent-whitened trailing endpoints."""

    def __init__(self, k_ref: float = 0.5) -> None:
        self.k_ref = float(k_ref)
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None

    def fit(self, tr_wins: np.ndarray) -> "MultivariateCUSUMBaseline":
        """Fit resolvent whitener strictly on nominal training endpoints."""
        x_tr = tr_wins[:, -1, :].astype(np.float64, copy=False)
        mu_f32, ws_f32 = _fit_resolvent_whitener(x_tr, np.ones(x_tr.shape[1], dtype=bool))
        self.mu_r_ = mu_f32.astype(np.float64)
        self.w_sqrt_ = ws_f32.astype(np.float64)
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        """Compute strictly causal window scores of shape ``(N,)``."""
        if self.mu_r_ is None or self.w_sqrt_ is None:
            raise RuntimeError("MultivariateCUSUMBaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        u = np.ascontiguousarray(
            (wins[:, -1, :].astype(np.float64, copy=False) - self.mu_r_[None, :]) @ self.w_sqrt_,
            dtype=np.float64,
        )
        return _mcusum_scan_numba(u, self.k_ref)


class MultivariateEWMABaseline:
    """Lowry et al. (1992) MEWMA on resolvent-whitened trailing endpoints."""

    def __init__(self, lam: float = 0.05) -> None:
        self.lam = float(lam)
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None

    def fit(self, tr_wins: np.ndarray) -> "MultivariateEWMABaseline":
        """Fit resolvent whitener strictly on nominal training endpoints."""
        x_tr = tr_wins[:, -1, :].astype(np.float64, copy=False)
        mu_f32, ws_f32 = _fit_resolvent_whitener(x_tr, np.ones(x_tr.shape[1], dtype=bool))
        self.mu_r_ = mu_f32.astype(np.float64)
        self.w_sqrt_ = ws_f32.astype(np.float64)
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        """Compute strictly causal window scores of shape ``(N,)``."""
        if self.mu_r_ is None or self.w_sqrt_ is None:
            raise RuntimeError("MultivariateEWMABaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        u = np.ascontiguousarray(
            (wins[:, -1, :].astype(np.float64, copy=False) - self.mu_r_[None, :]) @ self.w_sqrt_,
            dtype=np.float64,
        )
        return _mewma_scan_numba(u, self.lam)


class PCASPEBaseline:
    """Jackson & Mudholkar (1979) PCA Squared Prediction Error (SPE / Q-stat)."""

    def __init__(self, var_keep: float = 0.90) -> None:
        self.var_keep = float(var_keep)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.proj_: np.ndarray | None = None

    def fit(self, tr_wins: np.ndarray) -> "PCASPEBaseline":
        """Fit feature standardization and nominal PCA subspace strictly on ``tr_wins``."""
        x_tr = tr_wins[:, -1, :].astype(np.float64, copy=False)
        self.mu_ = x_tr.mean(axis=0)
        self.sd_ = np.maximum(x_tr.std(axis=0), 1e-6)
        xz = (x_tr - self.mu_[None, :]) / self.sd_[None, :]
        k_ch = xz.shape[1]
        if k_ch <= 1:
            self.proj_ = None
            return self
        cov = np.atleast_2d((xz.T @ xz) / float(max(len(xz) - 1, 1)))
        ev, evec = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1]
        ev = np.maximum(ev[order], 0.0)
        evec = evec[:, order]
        tot = float(np.sum(ev))
        if tot <= 1e-12:
            self.proj_ = None
            return self
        cum = np.cumsum(ev) / tot
        r = int(np.searchsorted(cum, self.var_keep, side="left")) + 1
        r = max(1, min(r, k_ch))
        self.proj_ = evec[:, :r] if r < k_ch else None
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        """Compute strictly causal squared prediction error of shape ``(N,)``."""
        if self.mu_ is None or self.sd_ is None:
            raise RuntimeError("PCASPEBaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        xz = (wins[:, -1, :].astype(np.float64, copy=False) - self.mu_[None, :]) / self.sd_[None, :]
        res = xz if self.proj_ is None else xz - (xz @ self.proj_) @ self.proj_.T
        return np.sum(res * res, axis=1).astype(np.float32)


@njit(cache=True)
def _uni_ema_numba_base(y_flat: np.ndarray, l0: float, l1: float) -> np.ndarray:
    """Strictly causal two-timescale EMA basis for univariate (K=1) inputs."""
    n_steps = len(y_flat)
    out = np.ones((n_steps, 3), dtype=np.float64)
    h0 = 0.0
    h1 = 0.0
    om0 = 1.0 - l0
    om1 = 1.0 - l1
    for t in range(n_steps):
        out[t, 0] = h0
        out[t, 1] = h1
        yt = float(y_flat[t])
        h0 = l0 * h0 + om0 * yt
        h1 = l1 * h1 + om1 * yt
    return out


@njit(cache=True)
def _loo_nlms_rollout_numba(
    y_seq: np.ndarray, z_feat: np.ndarray, w0: np.ndarray, eta: float, rho: float
) -> np.ndarray:
    """Strictly causal leave-one-out normalized LMS linear adaptive filter."""
    n_steps, k_ch = y_seq.shape
    d_feat = z_feat.shape[2]
    res = np.empty((n_steps, k_ch), dtype=np.float64)
    w = w0.copy()
    one_m_rho = 1.0 - rho
    for t in range(n_steps):
        for k in range(k_ch):
            pred = 0.0
            z_sq = 1.0
            for d in range(d_feat):
                zd = z_feat[t, k, d]
                pred += w[k, d] * zd
                z_sq += zd * zd
            rk = y_seq[t, k] - pred
            res[t, k] = rk
            if eta > 0.0:
                step = (eta * rk) / z_sq
                for d in range(d_feat):
                    wn = one_m_rho * w[k, d] + step * z_feat[t, k, d]
                    if wn > 1e4:
                        wn = 1e4
                    elif wn < -1e4:
                        wn = -1e4
                    w[k, d] = wn
    return res


@njit(cache=True)
def _loo_rls_rollout_numba(
    y_seq: np.ndarray, z_feat: np.ndarray, w0: np.ndarray, lam: float
) -> np.ndarray:
    """Strictly causal stabilized forgetting-factor RLS over leave-one-out features."""
    n_steps, k_ch = y_seq.shape
    d_feat = z_feat.shape[2]
    res = np.empty((n_steps, k_ch), dtype=np.float64)
    w = w0.copy()
    p_mat = np.zeros((k_ch, d_feat, d_feat), dtype=np.float64)
    for k in range(k_ch):
        for d in range(d_feat):
            p_mat[k, d, d] = 0.5
    pz = np.empty(d_feat, dtype=np.float64)
    one_m_lam = 1.0 - lam
    for t in range(n_steps):
        for k in range(k_ch):
            pred = 0.0
            for d in range(d_feat):
                pred += w[k, d] * z_feat[t, k, d]
            rk = y_seq[t, k] - pred
            res[t, k] = rk

            zpz = 0.0
            for i in range(d_feat):
                acc = 0.0
                for j in range(d_feat):
                    acc += p_mat[k, i, j] * z_feat[t, k, j]
                pz[i] = acc
                zpz += z_feat[t, k, i] * acc
            inv_den = 1.0 / (1.0 + zpz)
            for i in range(d_feat):
                w[k, i] += rk * pz[i] * inv_den
            if lam < 1.0 - 1e-9:
                for i in range(d_feat):
                    pzi = pz[i] * inv_den
                    for j in range(i, d_feat):
                        pij = lam * (p_mat[k, i, j] - pzi * pz[j])
                        if i == j:
                            pij += 0.5 * one_m_lam
                        p_mat[k, i, j] = pij
                        p_mat[k, j, i] = pij
            else:
                for i in range(d_feat):
                    pzi = pz[i] * inv_den
                    for j in range(i, d_feat):
                        pij = p_mat[k, i, j] - pzi * pz[j]
                        p_mat[k, i, j] = pij
                        p_mat[k, j, i] = pij
    return res


@njit(cache=True)
def _ewma_residual_track_numba(r_seq: np.ndarray, lam: float) -> np.ndarray:
    """Strictly causal EWMA mean-shift removal for signed vector residuals."""
    n_steps, k_ch = r_seq.shape
    out = np.empty((n_steps, k_ch), dtype=np.float64)
    if lam >= 1.0 - 1e-9:
        for t in range(n_steps):
            for k in range(k_ch):
                out[t, k] = r_seq[t, k]
        return out
    mu = np.zeros(k_ch, dtype=np.float64)
    om = 1.0 - lam
    for t in range(n_steps):
        for k in range(k_ch):
            rt = r_seq[t, k]
            out[t, k] = rt - mu[k]
            mu[k] = lam * mu[k] + om * rt
    return out


class _BaseAsinhOnlineMonitor:
    """Shared global asinh compression, LOO feature map, and nominal whitener."""

    def __init__(self) -> None:
        self.x_mu_: np.ndarray | None = None
        self.x_sd_: np.ndarray | None = None
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None
        self.w0_: np.ndarray | None = None
        self.best_param_: float = 0.0

    def _fit_stats(self, x_tr: np.ndarray) -> None:
        self.x_mu_ = x_tr.mean(axis=0).astype(np.float64)
        self.x_sd_ = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float64)

    def _compress(self, x_raw: np.ndarray) -> np.ndarray:
        assert self.x_mu_ is not None and self.x_sd_ is not None
        xz = (x_raw.astype(np.float64, copy=False) - self.x_mu_[None, :]) / self.x_sd_[None, :]
        return np.ascontiguousarray(np.arcsinh(xz), dtype=np.float64)

    @staticmethod
    def _build_loo_z(y_seq: np.ndarray) -> np.ndarray:
        n_steps, k_ch = y_seq.shape
        if k_ch == 1:
            return np.ascontiguousarray(_uni_ema_numba_base(y_seq[:, 0], 0.62, 0.93)[:, None, :], dtype=np.float64)
        z = np.broadcast_to(y_seq[:, None, :], (n_steps, k_ch, k_ch)).copy()
        idx = np.arange(k_ch)
        z[:, idx, idx] = 1.0
        return np.ascontiguousarray(z, dtype=np.float64)

    def _fit_ridge_w0(self, tr_wins: np.ndarray, ridge: float = 1e-2) -> None:
        k_ch = tr_wins.shape[2]
        n_tail = min(16, tr_wins.shape[1]) if (k_ch > 1 and tr_wins.shape[1] > 1) else 1
        x_tr = (
            tr_wins[:, -n_tail:, :].reshape(-1, k_ch)
            if n_tail > 1
            else tr_wins[:, -1, :]
        )
        self._fit_stats(x_tr)
        if len(x_tr) > 6000 and k_ch > 1:
            x_sub = x_tr[np.linspace(0, len(x_tr) - 1, 6000, dtype=int)]
        else:
            x_sub = x_tr
        y_sub = self._compress(x_sub)
        z_sub = self._build_loo_z(y_sub)
        d_feat = z_sub.shape[2]
        w0 = np.zeros((k_ch, d_feat), dtype=np.float64)
        eye = ridge * np.eye(d_feat, dtype=np.float64)
        n_samp = float(max(len(y_sub), 1))
        for k in range(k_ch):
            zk = z_sub[:, k, :]
            gram = (zk.T @ zk) / n_samp + eye
            rhs = (zk.T @ y_sub[:, k]) / n_samp
            w0[k] = np.linalg.solve(gram, rhs)
        self.w0_ = w0

    def _fit_disjoint_whitener(self, r_sel: np.ndarray, r_q: np.ndarray, min_warm: int = 16) -> None:
        blocks = [b[min(min_warm, max(0, len(b) // 4)) :] for b in (r_sel, r_q) if len(b) > 0]
        r_cat = np.concatenate(blocks, axis=0)
        ones = np.ones(r_cat.shape[1], dtype=bool)
        mu, w_s = _fit_resolvent_whitener(r_cat.astype(np.float64), ones)
        self.mu_r_ = mu.astype(np.float64)
        self.w_sqrt_ = w_s.astype(np.float64)

    def _whiten_norm(self, r_seq: np.ndarray) -> np.ndarray:
        assert self.mu_r_ is not None and self.w_sqrt_ is not None
        return np.linalg.norm((r_seq - self.mu_r_[None, :]) @ self.w_sqrt_, axis=1).astype(np.float32)


class OnlineLOONLMSBaseline(_BaseAsinhOnlineMonitor):
    """Matched online leave-one-out NLMS adaptive baseline over global asinh(x)."""

    def __init__(self, eta_grid: tuple[float, ...] = (0.0, 0.005, 0.02, 0.05, 0.15), rho: float = 1e-3) -> None:
        super().__init__()
        self.eta_grid = eta_grid
        self.rho = float(rho)

    def _rollout(self, x_raw: np.ndarray, eta: float) -> np.ndarray:
        assert self.w0_ is not None
        y = self._compress(x_raw)
        z = self._build_loo_z(y)
        return _loo_nlms_rollout_numba(y, z, self.w0_, float(eta), self.rho)

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> "OnlineLOONLMSBaseline":
        self._fit_ridge_w0(tr_wins)
        x_sel, x_q = sel_wins[:, -1, :], q_wins[:, -1, :]
        best_mse, best_eta, best_rs, best_rq = float("inf"), 0.0, None, None
        w_s, w_q = min(16, max(0, len(x_sel) // 4)), min(16, max(0, len(x_q) // 4))
        for eta in self.eta_grid:
            rs = self._rollout(x_sel, eta)
            rq = self._rollout(x_q, eta)
            mse = float(np.mean(np.concatenate([rs[w_s:], rq[w_q:]], axis=0) ** 2))
            if mse < best_mse:
                best_mse, best_eta, best_rs, best_rq = mse, float(eta), rs, rq
        assert best_rs is not None and best_rq is not None
        self.best_param_ = best_eta
        self._fit_disjoint_whitener(best_rs, best_rq)
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        if self.w0_ is None or self.w_sqrt_ is None:
            raise RuntimeError("OnlineLOONLMSBaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        return self._whiten_norm(self._rollout(wins[:, -1, :], self.best_param_))


class OnlineLOORLSBaseline(_BaseAsinhOnlineMonitor):
    """Matched online leave-one-out stabilized forgetting-factor RLS over asinh(x)."""

    def __init__(self, lam_grid: tuple[float, ...] = (0.99, 0.995, 0.999, 1.0)) -> None:
        super().__init__()
        self.lam_grid = lam_grid

    def _rollout(self, x_raw: np.ndarray, lam: float) -> np.ndarray:
        assert self.w0_ is not None
        y = self._compress(x_raw)
        z = self._build_loo_z(y)
        return _loo_rls_rollout_numba(y, z, self.w0_, float(lam))

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> "OnlineLOORLSBaseline":
        self._fit_ridge_w0(tr_wins)
        x_sel, x_q = sel_wins[:, -1, :], q_wins[:, -1, :]
        best_mse, best_lam, best_rs, best_rq = float("inf"), 1.0, None, None
        w_s, w_q = min(16, max(0, len(x_sel) // 4)), min(16, max(0, len(x_q) // 4))
        for lam in self.lam_grid:
            rs = self._rollout(x_sel, lam)
            rq = self._rollout(x_q, lam)
            mse = float(np.mean(np.concatenate([rs[w_s:], rq[w_q:]], axis=0) ** 2))
            if mse < best_mse:
                best_mse, best_lam, best_rs, best_rq = mse, float(lam), rs, rq
        assert best_rs is not None and best_rq is not None
        self.best_param_ = best_lam
        self._fit_disjoint_whitener(best_rs, best_rq)
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        if self.w0_ is None or self.w_sqrt_ is None:
            raise RuntimeError("OnlineLOORLSBaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        return self._whiten_norm(self._rollout(wins[:, -1, :], self.best_param_))


class AdaptiveEWMAPCABaseline(_BaseAsinhOnlineMonitor):
    """PCA minor-subspace vector residual with causal EWMA mean-shift tracking."""

    def __init__(self, var_keep: float = 0.90, lam_grid: tuple[float, ...] = (0.95, 0.99, 0.995, 1.0)) -> None:
        super().__init__()
        self.var_keep = float(var_keep)
        self.lam_grid = lam_grid
        self.proj_: np.ndarray | None = None

    def _minor_vec(self, x_raw: np.ndarray) -> np.ndarray:
        y = self._compress(x_raw)
        if self.proj_ is None:
            return y
        return np.ascontiguousarray(y - (y @ self.proj_) @ self.proj_.T, dtype=np.float64)

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> "AdaptiveEWMAPCABaseline":
        x_tr = tr_wins[:, -1, :]
        self._fit_stats(x_tr)
        y_tr = self._compress(x_tr)
        k_ch = y_tr.shape[1]
        if k_ch > 1:
            cov = np.atleast_2d((y_tr.T @ y_tr) / float(max(len(y_tr) - 1, 1)))
            ev, evec = np.linalg.eigh(cov)
            order = np.argsort(ev)[::-1]
            ev, evec = np.maximum(ev[order], 0.0), evec[:, order]
            tot = float(np.sum(ev))
            if tot > 1e-12:
                r = int(np.searchsorted(np.cumsum(ev) / tot, self.var_keep, side="left")) + 1
                r = max(1, min(r, k_ch))
                self.proj_ = evec[:, :r] if r < k_ch else None

        rs_raw, rq_raw = self._minor_vec(sel_wins[:, -1, :]), self._minor_vec(q_wins[:, -1, :])
        w_s, w_q = min(16, max(0, len(rs_raw) // 4)), min(16, max(0, len(rq_raw) // 4))
        best_mse, best_lam, best_rs, best_rq = float("inf"), 1.0, None, None
        for lam in self.lam_grid:
            rs = _ewma_residual_track_numba(rs_raw, float(lam))
            rq = _ewma_residual_track_numba(rq_raw, float(lam))
            mse = float(np.mean(np.concatenate([rs[w_s:], rq[w_q:]], axis=0) ** 2))
            if mse < best_mse:
                best_mse, best_lam, best_rs, best_rq = mse, float(lam), rs, rq
        assert best_rs is not None and best_rq is not None
        self.best_param_ = best_lam
        self._fit_disjoint_whitener(best_rs, best_rq)
        return self

    def score_windows(self, wins: np.ndarray) -> np.ndarray:
        if self.w_sqrt_ is None:
            raise RuntimeError("AdaptiveEWMAPCABaseline must be fit before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32)
        return self._whiten_norm(_ewma_residual_track_numba(self._minor_vec(wins[:, -1, :]), self.best_param_))


__all__ = [
    "AdaptiveEWMAPCABaseline",
    "MultivariateCUSUMBaseline",
    "MultivariateEWMABaseline",
    "OnlineLOONLMSBaseline",
    "OnlineLOORLSBaseline",
    "PCASPEBaseline",
]
