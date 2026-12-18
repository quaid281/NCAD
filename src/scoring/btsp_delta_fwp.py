"""BTSP NTK-Leverage & Delta-Rule Fast Weight Memory (Idea B).

Combines closed-form cross-window level-increment Ridge base weights and exact
resolvent whitening (matching `btsp_dual_crosswin.py`) with a strictly causal
contractive delta-rule update braked by both instantaneous residual surprise AND
empirical NTK leverage:
    err_t = (f_t - f_{t-s}) - k_t^T W_{t-1}
    h_t   = k_t^T C_0^{-1} k_t
    pi_t  = ext_gate[t] * exp(-4 * max(0, s_t / s_gate - 1)^2)
                        * exp(-4 * max(0, h_t / h_ref - 1)^2)
    W_t   = W_{t-1} + lam * (W_0 - W_{t-1}) + (eta * pi_t / (||k_t||^2 + 1)) * k_t err_t^T
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from src.models.btsp_dual_crosswin import (
    compute_level_lags_and_eligibility,
    compute_stationarity_gate,
)
from src.scoring.btsp_cam_memory import _extract_level_features


@njit(cache=True)
def _delta_fwp_lag_scan_numba(
    f_blk: np.ndarray,
    step_s: int,
    w0: np.ndarray,
    mu_r: np.ndarray,
    w_sqrt: np.ndarray,
    c0_inv: np.ndarray,
    d_eff: float,
    s_gate: float,
    h_ref: float,
    eta: float,
    lam_decay: float,
    ext_gate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal per-lag delta-rule scan with resolvent whitening and NTK brake."""
    n_steps, k_ch = f_blk.shape
    d_k = 2 * k_ch + 1
    w_cur = w0.copy()
    raw_err = np.zeros((n_steps, k_ch), dtype=np.float32)
    e_white = np.zeros((n_steps, k_ch), dtype=np.float32)
    s_scalar = np.zeros(n_steps, dtype=np.float32)
    pi_trace = np.ones(n_steps, dtype=np.float32)

    k_buf = np.empty(d_k, dtype=np.float32)
    err_buf = np.empty(k_ch, dtype=np.float32)
    inv_sqrt_d = 1.0 / np.sqrt(max(1.0, d_eff))

    for t in range(n_steps):
        if t < step_s:
            pi_trace[t] = ext_gate[t]
            continue

        i1 = t - step_s
        i2 = t - 2 * step_s
        if i2 < 0:
            i2 = 0

        k_norm_sq = 0.0
        for c in range(k_ch):
            v1 = 6.0 * float(np.tanh(float(f_blk[i1, c]) / 6.0))
            v2 = 6.0 * float(np.tanh(float(f_blk[i1, c] - f_blk[i2, c]) / 6.0))
            k_buf[c] = np.float32(v1)
            k_buf[k_ch + c] = np.float32(v2)
            k_norm_sq += v1 * v1 + v2 * v2
        k_buf[2 * k_ch] = np.float32(1.0)
        k_norm_sq += 1.0

        # Strictly causal prediction & increment residual BEFORE updating W_cur.
        for j in range(k_ch):
            acc = 0.0
            for i in range(d_k):
                acc += float(k_buf[i]) * float(w_cur[i, j])
            e_val = float(f_blk[t, j] - f_blk[i1, j]) - acc
            err_buf[j] = np.float32(e_val)
            raw_err[t, j] = np.float32(e_val)

        # Resolvent whitening + peak per-channel whitened surprise.
        s_peak = 0.0
        for j in range(k_ch):
            w_acc = 0.0
            for c in range(k_ch):
                w_acc += float(err_buf[c] - mu_r[c]) * float(w_sqrt[c, j])
            e_white[t, j] = np.float32(w_acc)
            abs_w = abs(w_acc)
            if abs_w > s_peak:
                s_peak = abs_w
        s_t = float(s_peak)
        s_scalar[t] = np.float32(s_t)

        # Empirical NTK leverage h_t = k_t^T C_0^{-1} k_t.
        h_t = 0.0
        for i in range(d_k):
            row_dot = 0.0
            for j in range(d_k):
                row_dot += float(c0_inv[i, j]) * float(k_buf[j])
            h_t += float(k_buf[i]) * row_dot

        ex_s = s_t / s_gate - 1.0
        if ex_s < 0.0:
            ex_s = 0.0
        ex_h = h_t / h_ref - 1.0
        if ex_h < 0.0:
            ex_h = 0.0
        pi_t = float(ext_gate[t]) * float(np.exp(-4.0 * ex_s * ex_s)) * float(np.exp(-4.0 * ex_h * ex_h))
        pi_trace[t] = np.float32(pi_t)

        step_scale = (eta * pi_t) / (k_norm_sq + 1.0)
        for i in range(d_k):
            k_scaled = step_scale * float(k_buf[i])
            for j in range(k_ch):
                wij = float(w_cur[i, j])
                w_next = wij + lam_decay * (float(w0[i, j]) - wij) + k_scaled * float(err_buf[j])
                w_cur[i, j] = np.float32(w_next)

    return e_white, raw_err, s_scalar, pi_trace, w_cur


@dataclass
class _LagModel:
    lag: int
    w0: np.ndarray
    mu_r: np.ndarray
    w_sqrt: np.ndarray
    c0_inv: np.ndarray
    s_gate: float
    h_ref: float


def _build_lag_keys(f_blk: np.ndarray, idx: np.ndarray, s: int) -> np.ndarray:
    """Build bounded lagged feature matrix [6*tanh(x_0/6), 6*tanh((x_0 - x_prev)/6), 1]."""
    x0 = f_blk[np.maximum(0, idx - s)]
    x_prev = f_blk[np.maximum(0, idx - 2 * s)]
    return np.concatenate(
        [
            6.0 * np.tanh(x0 / 6.0),
            6.0 * np.tanh((x0 - x_prev) / 6.0),
            np.ones((len(idx), 1), dtype=np.float64),
        ],
        axis=1,
    )


class BTSPDeltaFWPMemory:
    """NTK-leverage & surprise-braked elastic delta-rule FWP memory per lag."""

    def __init__(
        self,
        context_len: int = 256,
        eta: float = 0.0004,
        lam_decay: float = 1e-3,
        lags: tuple[int, int] | None = None,
    ) -> None:
        self.context_len = int(context_len)
        self.eta = float(eta)
        self.lam_decay = float(lam_decay)
        self.explicit_lags = lags

        self.eligible_: bool = False
        self.lags_: tuple[int, int] | None = None
        self.g_: np.ndarray | None = None
        self.d_eff_: float = 1.0
        self.lag_models_: list[_LagModel] = []
        self.w0_list_: list[np.ndarray] = []
        self.r2_q_: float = 0.0
        self.w_fwp_: float = 0.0

    def _gated_levels(self, wins: np.ndarray) -> np.ndarray:
        mu, _ = _extract_level_features(wins, self.context_len)
        return (mu.astype(np.float64) * self.g_[None, :]).astype(np.float32)

    def _idx_lag(self, lag: int, step: int) -> int:
        return max(1, int(round(float(lag) / float(step))))

    def _set_ineligible(self, k_ch: int) -> "BTSPDeltaFWPMemory":
        self.eligible_ = False
        self.w_fwp_ = 0.0
        self.r2_q_ = 0.0
        self.lag_models_ = []
        self.w0_list_ = [np.zeros((2 * k_ch + 1, k_ch), dtype=np.float32) for _ in range(2)]
        return self

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
        ext_gate_sel: np.ndarray | None = None,
        ext_gate_q: np.ndarray | None = None,
        min_blk_len: int | None = None,
    ) -> "BTSPDeltaFWPMemory":
        """Fit per-lag W_0, resolvent whitener, and NTK Gram on X_fit; calibrate w_fwp_ on (X_sel, X_q)."""
        eff_min_len = int(min_blk_len if min_blk_len is not None else min(len(sel_wins), len(q_wins)))
        if self.explicit_lags is not None:
            self.lags_ = (int(self.explicit_lags[0]), int(self.explicit_lags[1]))
        else:
            self.lags_ = compute_level_lags_and_eligibility(
                len(tr_wins), eff_min_len, context_len=self.context_len, tr_step=tr_step
            )

        tr_mu, _ = _extract_level_features(tr_wins, self.context_len)
        sel_mu, _ = _extract_level_features(sel_wins, self.context_len)
        q_mu, _ = _extract_level_features(q_wins, self.context_len)
        self.g_ = compute_stationarity_gate(tr_mu, sel_mu, q_mu).astype(np.float32)
        k_ch = int(tr_mu.shape[1])

        if self.lags_ is None or not np.any(self.g_ > 0.0):
            return self._set_ineligible(k_ch)

        f_tr = self._gated_levels(tr_wins).astype(np.float64)
        self.d_eff_ = max(1.0, float(np.sum(self.g_ > 0.0)))
        d_k = 2 * k_ch + 1
        reg = max(0.1, 0.05 * d_k * max(1.0, d_k / max(len(f_tr), 1)))

        lag_models: list[_LagModel] = []
        w0_list: list[np.ndarray] = []
        for lag in self.lags_:
            s_tr = self._idx_lag(lag, tr_step)
            idx_tr = np.arange(s_tr, len(f_tr)) if len(f_tr) > s_tr + 4 else np.arange(len(f_tr))
            if len(idx_tr) < 4:
                return self._set_ineligible(k_ch)

            k_tr = _build_lag_keys(f_tr, idx_tr, s_tr)
            y_delta = f_tr[idx_tr] - f_tr[np.maximum(0, idx_tr - s_tr)]
            w0 = np.linalg.solve(k_tr.T @ k_tr + reg * np.eye(d_k), k_tr.T @ y_delta)
            e_tr = y_delta - k_tr @ w0

            mu_r = e_tr.mean(axis=0)
            xc = e_tr - mu_r[None, :]
            cov = np.atleast_2d((xc.T @ xc) / max(len(xc) - 1, 1))
            ev, evec = np.linalg.eigh(cov)
            ev = np.maximum(ev, 0.0)
            u_reg = max(2e-2, 0.05 * float(np.median(ev) + 1e-4))
            w_sqrt = evec @ np.diag(np.sqrt(ev) / (ev + u_reg)) @ evec.T

            active_f = (self.g_ > 0.0).astype(np.float64)
            w_sqrt = w_sqrt * active_f[:, None] * active_f[None, :]

            e_tr_white = xc @ w_sqrt
            s_tr_v = np.max(np.abs(e_tr_white), axis=1)
            s_gate = max(float(np.percentile(s_tr_v, 95)), 0.5)

            gram_avg = (k_tr.T @ k_tr) / float(max(len(k_tr), 1)) + 0.1 * np.eye(d_k)
            c0_inv = np.linalg.inv(gram_avg)
            h_tr = np.einsum("ni,ij,nj->n", k_tr, c0_inv, k_tr)
            h_ref = max(float(np.percentile(h_tr, 95)), 1.0)

            w0_f32 = w0.astype(np.float32)
            w0_list.append(w0_f32)
            lag_models.append(
                _LagModel(
                    lag=int(lag),
                    w0=w0_f32,
                    mu_r=mu_r.astype(np.float32),
                    w_sqrt=w_sqrt.astype(np.float32),
                    c0_inv=c0_inv.astype(np.float32),
                    s_gate=s_gate,
                    h_ref=h_ref,
                )
            )

        self.eligible_ = True
        self.lag_models_ = lag_models
        self.w0_list_ = w0_list

        max_s = max(self._idx_lag(m.lag, 1) for m in lag_models)
        if min(len(sel_wins), len(q_wins)) <= max_s + 8:
            return self._set_ineligible(k_ch)

        _, raw_sel, s_sel, _, _ = self._scan_internal(sel_wins, step=1, ext_gate=ext_gate_sel)
        _, raw_q, s_q, _, _ = self._scan_internal(q_wins, step=1, ext_gate=ext_gate_q)

        f_q = self._gated_levels(q_wins).astype(np.float64)
        r2_list: list[float] = []
        for j, m in enumerate(lag_models):
            s_q_lag = self._idx_lag(m.lag, 1)
            mse_q = float(np.mean(raw_q[s_q_lag:, j] ** 2))
            var_q = float(np.mean((f_q[s_q_lag:] - f_q[:-s_q_lag]) ** 2)) + 1e-6
            r2_list.append(1.0 - mse_q / var_q)

        self.r2_q_ = float(np.mean(r2_list)) if r2_list else 0.0
        p90_sel = float(np.percentile(s_sel[max_s:], 90))
        p90_q = float(np.percentile(s_q[max_s:], 90))
        r_drift = max((p90_q + 0.10) / (p90_sel + 0.10), (p90_sel + 0.10) / (p90_q + 0.10))
        gate_drift = float(np.clip(1.0 - max(0.0, r_drift - 1.35) / 0.90, 0.0, 1.0))
        self.w_fwp_ = float(np.clip(self.r2_q_ / 0.20, 0.0, 1.0) * gate_drift)
        return self

    def _scan_internal(
        self, wins: np.ndarray, step: int = 1, ext_gate: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        """Run strictly causal per-lag scans and also return final fast weights W_T."""
        n_steps = wins.shape[0]
        k_ch = len(self.g_)
        n_lags = len(self.lags_) if self.lags_ is not None else 2
        if not self.eligible_ or n_steps == 0:
            z_ew = np.zeros((n_steps, n_lags, k_ch), dtype=np.float32)
            z_s = np.zeros(n_steps, dtype=np.float32)
            o_pi = np.ones(n_steps, dtype=np.float32)
            return z_ew, z_ew, z_s, o_pi, [w.copy() for w in self.w0_list_]

        f_blk = self._gated_levels(wins)
        ext_arr = (
            np.ones(n_steps, dtype=np.float32)
            if ext_gate is None
            else np.clip(np.asarray(ext_gate, dtype=np.float32), 0.0, 1.0)
        )

        ew_list, raw_list, s_list, pi_list, w_finals = [], [], [], [], []
        for m in self.lag_models_:
            step_s = self._idx_lag(m.lag, step)
            ew_j, raw_j, s_j, pi_j, wf_j = _delta_fwp_lag_scan_numba(
                f_blk, step_s, m.w0, m.mu_r, m.w_sqrt, m.c0_inv,
                self.d_eff_, m.s_gate, m.h_ref, self.eta, self.lam_decay, ext_arr,
            )
            ew_list.append(ew_j)
            raw_list.append(raw_j)
            s_list.append(s_j)
            pi_list.append(pi_j)
            w_finals.append(wf_j)

        ew_stack = np.stack(ew_list, axis=1).astype(np.float32)
        raw_stack = np.stack(raw_list, axis=1).astype(np.float32)
        s_comb = np.sqrt(np.mean(np.stack(s_list, axis=1) ** 2, axis=1)).astype(np.float32)
        pi_min = np.min(np.stack(pi_list, axis=1), axis=1).astype(np.float32)
        return ew_stack, raw_stack, s_comb, pi_min, w_finals

    def transform_block(
        self, wins: np.ndarray, step: int = 1, ext_gate: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal residual transform returning ((N, 2, K), (N,), (N,))."""
        if not self.w0_list_:
            raise RuntimeError("BTSPDeltaFWPMemory must be fit before calling transform_block.")
        ew_stack, _, s_comb, pi_min, _ = self._scan_internal(wins, step=step, ext_gate=ext_gate)
        return (
            (self.w_fwp_ * ew_stack).astype(np.float32),
            (self.w_fwp_ * s_comb).astype(np.float32),
            pi_min,
        )
