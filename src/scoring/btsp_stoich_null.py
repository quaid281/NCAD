"""Stoichiometric Conservation Null-Space + Signed Conformal LIF (Proposal 2).

Decomposes standardized nominal slow levels strictly on `X_fit` via eigendecomposition
into a plastic common-mode load subspace `U_parallel` (discarded so correlated server or
environmental regime shifts are depotentiated harmlessly) and a locked stoichiometric
conservation null-space `U_perp`, then runs Proposal 1's shift-invariant `vel_lag=64`
Signed Conformal LIF scan inside `U_perp` (with spectral floor `ev_floor` and rank-1
fallback when a stream has a single collapsed mode `top1_var > max_top1_var`).
"""

from __future__ import annotations

import numpy as np

from src.scoring.btsp_monodict import (
    _cross_block_drift_gate,
    _fit_resolvent_whitener,
    compute_anova_slow_gate,
    compute_macro_drift_ratio,
    compute_stream_slow_icc,
)
from src.scoring.btsp_signed_if import _signed_lif_scan_numba, conformal_signed_rank


class BTSPStoichNullIFMemory:
    """Stoichiometric null-space + Signed Conformal LIF memory for slow-ramp AD."""

    def __init__(
        self,
        context_len: int = 256,
        vel_lag: int = 64,
        gamma: float = 0.999,
        kappa: float = 0.05,
        load_var_frac: float = 0.50,
        ev_floor: float = 1e-4,
        max_top1_var: float | None = 0.80,
        max_macro_drift: float | None = 0.15,
    ) -> None:
        self.context_len = int(context_len)
        self.vel_lag = int(vel_lag)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.load_var_frac = float(load_var_frac)
        self.ev_floor = float(ev_floor)
        self.max_top1_var = float(max_top1_var) if max_top1_var is not None else None
        self.max_macro_drift = float(max_macro_drift) if max_macro_drift is not None else None

        self.eligible_: bool = False
        self.g_slow_: np.ndarray | None = None
        self.icc_c_: np.ndarray | None = None
        self.icc_tot_: float = 0.0
        self.macro_drift_: float = 0.0
        self.top1_var_: float = 0.0
        self.erank_: float = 0.0
        self.used_null_space_: bool = False
        self.n_null_modes_: int = 0
        self.act_mask_: np.ndarray | None = None
        self.mu_v_: np.ndarray | None = None
        self.proj_: np.ndarray | None = None
        self.ref_sorted_: np.ndarray | None = None
        self.ch_scale_: np.ndarray | None = None
        self.w_if_: float = 0.0

    def _set_ineligible(self) -> "BTSPStoichNullIFMemory":
        self.eligible_ = False
        self.w_if_ = 0.0
        self.used_null_space_ = False
        self.n_null_modes_ = 0
        self.act_mask_ = np.zeros(len(self.g_slow_) if self.g_slow_ is not None else 1, dtype=bool)
        self.mu_v_ = None
        self.proj_ = None
        self.ref_sorted_ = None
        self.ch_scale_ = None
        return self

    def _extract_active(self, wins: np.ndarray) -> np.ndarray:
        assert self.act_mask_ is not None
        mu = wins[:, self.context_len :, :].astype(np.float64, copy=False).mean(axis=1)
        return mu[:, self.act_mask_]

    def _project_velocity(self, f_blk: np.ndarray, step: int) -> tuple[np.ndarray, int]:
        assert self.mu_v_ is not None and self.proj_ is not None
        n_steps = len(f_blk)
        s = max(1, int(round(float(self.vel_lag) / float(step))))
        idx = np.arange(n_steps)
        valid = (idx >= s)[:, None]
        df = f_blk - f_blk[np.maximum(0, idx - s)]
        u = ((df - self.mu_v_[None, :]) @ self.proj_) * valid
        return u, s

    def _scan_lif(self, u: np.ndarray, warmup: int) -> np.ndarray:
        assert self.ref_sorted_ is not None
        r = conformal_signed_rank(self.ref_sorted_, u)
        r[: min(warmup, len(r))] = 0.0
        return _signed_lif_scan_numba(r, self.gamma, self.kappa)

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
    ) -> "BTSPStoichNullIFMemory":
        """Fit level SVD null-space (with rank-1 fallback) on `X_fit` and LIF on `(X_sel, X_q)`."""
        self.g_slow_, self.icc_c_ = compute_anova_slow_gate(
            tr_wins, sel_wins, q_wins, context_len=self.context_len
        )
        k_ch = len(self.g_slow_)
        act = self.g_slow_ > 0.05
        n_act = int(np.sum(act))
        min_act = 2 if k_ch >= 4 else 1
        self.icc_tot_ = compute_stream_slow_icc(tr_wins, context_len=self.context_len)
        self.macro_drift_ = (
            compute_macro_drift_ratio(tr_wins, self.g_slow_, context_len=self.context_len)
            if n_act >= min_act
            else 0.0
        )
        self.top1_var_ = 0.0
        self.erank_ = 0.0
        s_tr = max(1, int(round(float(self.vel_lag) / float(tr_step))))
        if (
            self.icc_tot_ < 0.25
            or n_act < min_act
            or float(self.g_slow_.max()) < 0.05
            or (self.max_macro_drift is not None and self.macro_drift_ > self.max_macro_drift)
            or len(tr_wins) <= s_tr + 4
            or min(len(sel_wins), len(q_wins)) <= self.vel_lag + 16
        ):
            return self._set_ineligible()

        self.act_mask_ = act
        f_tr = self._extract_active(tr_wins)
        mu_l = f_tr.mean(axis=0)
        sd_l = f_tr.std(axis=0) + 1e-4
        z_tr = (f_tr - mu_l[None, :]) / sd_l[None, :]
        cov_l = np.atleast_2d((z_tr.T @ z_tr) / float(max(len(z_tr) - 1, 1)))
        ev, evec = np.linalg.eigh(cov_l)
        ev = np.maximum(ev, 0.0)
        p = ev / (float(ev.sum()) + 1e-12)
        self.top1_var_ = float(p[-1])
        pos_p = p[p > 1e-12]
        self.erank_ = float(np.exp(-np.sum(pos_p * np.log(pos_p))))

        if n_act >= 3 and (self.max_top1_var is None or self.top1_var_ <= self.max_top1_var):
            self.used_null_space_ = True
            cum_top = np.cumsum(ev[::-1]) / (float(ev.sum()) + 1e-12)
            n_drop = int(np.searchsorted(cum_top, self.load_var_frac) + 1)
            n_hi = max(2, n_act - n_drop)
            keep_mask = np.arange(n_act) < n_hi
            if self.ev_floor > 0.0:
                ev_mean = float(np.mean(ev)) + 1e-12
                fl_mask = (ev / ev_mean) >= self.ev_floor
                if int(np.sum(keep_mask & fl_mask)) >= 1:
                    keep_mask = keep_mask & fl_mask
            ev_k = ev[keep_mask]
            u_k = evec[:, keep_mask]
            u_reg = max(2e-2, 0.05 * float(np.median(ev) + 1e-4))
            scale_k = np.sqrt(ev_k) / (ev_k + u_reg)
            self.n_null_modes_ = int(np.sum(keep_mask))
            self.mu_v_ = np.zeros(n_act, dtype=np.float64)
            self.proj_ = (u_k * scale_k[None, :]) / sd_l[:, None]
        else:
            self.used_null_space_ = False
            self.n_null_modes_ = n_act
            df_tr = f_tr[s_tr:] - f_tr[:-s_tr]
            mu_r, ws_f32 = _fit_resolvent_whitener(df_tr, np.ones(n_act, dtype=bool))
            self.mu_v_ = mu_r.astype(np.float64)
            self.proj_ = ws_f32.astype(np.float64)

        u_sel, s_sel_lag = self._project_velocity(self._extract_active(sel_wins), step=1)
        u_q, s_q_lag = self._project_velocity(self._extract_active(q_wins), step=1)
        u_ref = np.concatenate([u_sel[s_sel_lag:], u_q[s_q_lag:]], axis=0)
        if len(u_ref) < 8:
            return self._set_ineligible()
        self.ref_sorted_ = np.sort(u_ref, axis=0)

        m_sel = self._scan_lif(u_sel, s_sel_lag)
        m_q = self._scan_lif(u_q, s_q_lag)
        m_ref = np.concatenate([m_sel[s_sel_lag:], m_q[s_q_lag:]], axis=0)
        self.ch_scale_ = np.maximum(np.percentile(m_ref, 95.0, axis=0), 1.0).astype(np.float64)

        sc_sel = (m_sel / self.ch_scale_[None, :]).max(axis=1)
        sc_q = (m_q / self.ch_scale_[None, :]).max(axis=1)
        self.w_if_ = _cross_block_drift_gate(sc_sel, sc_q, warmup=self.vel_lag)
        self.eligible_ = True
        return self

    def transform_block(self, wins: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal stoichiometric null-space LIF returning `((N, 1, D_null), (N,))`."""
        if self.g_slow_ is None:
            raise RuntimeError("BTSPStoichNullIFMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        d_out = max(1, self.n_null_modes_)
        if not self.eligible_ or n_steps == 0:
            return np.zeros((n_steps, 1, d_out), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        assert self.ch_scale_ is not None
        u_blk, s = self._project_velocity(self._extract_active(wins), step=step)
        m_blk = self._scan_lif(u_blk, s)
        m_norm = (m_blk / self.ch_scale_[None, :]).astype(np.float32)
        s_peak = np.max(m_norm, axis=1).astype(np.float32)
        return m_norm[:, None, :], s_peak


__all__ = ["BTSPStoichNullIFMemory"]
