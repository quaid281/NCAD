"""Episodic Escape Bank with settled-plateau replay consolidation (Proposal 3).

Targets non-stationary regime-switching telemetry without decaying away real
anomalies:
  1. Applies the nominal ANOVA slow gate (`ICC_tot >= 0.25`, `g_slow > 0.05`,
     optional `DR_macro <= max_macro_drift`) strictly on `X_fit`.
  2. Fits a resolvent whitener on nominal `X_fit` endpoints and seeds a compact
     farthest-point l1 episodic prototype bank (`M0 = 48`).
  3. Scores strictly causal transitions via the resolvent-whitened Linf escape
     distance to the nearest prototype in mean l1, BEFORE any bank update.
  4. Consolidates only confirmed, settled nominal plateaus (`q_ema >= q_thresh`
     over `l_conf` lag with cooldown >= `l_conf`), optionally braked by
     Proposal 1's Signed Conformal LIF so sustained slow ramps are preserved.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scoring.btsp_monodict import (
    _fit_resolvent_whitener,
    compute_anova_slow_gate,
    compute_macro_drift_ratio,
    compute_stream_slow_icc,
)
from src.scoring.btsp_signed_if import BTSPSignedIFMemory


def _build_farthest_l1_bank(
    xw: np.ndarray, n_init: int = 48, max_candidates: int = 4000
) -> np.ndarray:
    """Seed a compact farthest-point prototype bank in mean l1 metric on whitened endpoints."""
    if len(xw) == 0:
        return np.zeros((1, xw.shape[1]), dtype=np.float64)
    step = max(1, len(xw) // max_candidates)
    sub = xw[::step].astype(np.float64, copy=False)
    idx = [0]
    dmin = np.full(len(sub), np.inf, dtype=np.float64)
    n_target = min(int(n_init), len(sub))
    for _ in range(n_target - 1):
        c = sub[idx[-1]]
        d = np.mean(np.abs(sub - c), axis=1)
        dmin = np.minimum(dmin, d)
        nxt = int(np.argmax(dmin))
        if dmin[nxt] <= 1e-8:
            break
        idx.append(nxt)
    return np.ascontiguousarray(sub[idx], dtype=np.float64)


@njit(cache=True)
def _episodic_escape_scan_numba(
    xw: np.ndarray,
    bank_init: np.ndarray,
    max_online: int,
    settle_thr: float,
    l_conf: int,
    brake_mask: np.ndarray,
    q_thresh: float = 0.80,
    ring_buffer: bool = False,
    rel_settle_frac: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Strictly causal nearest-prototype escape scan with settled-plateau replay."""
    n_steps, k_ch = xw.shape
    m0 = bank_init.shape[0]
    m_cap = m0 + (max_online if max_online > 0 else 0)
    bank = np.empty((m_cap, k_ch), dtype=np.float64)
    for i in range(m0):
        for j in range(k_ch):
            bank[i, j] = bank_init[i, j]

    m = m0
    write_ptr = 0
    out = np.zeros(n_steps, dtype=np.float64)
    q_ema = 0.0
    alpha = 2.0 / (float(l_conf) + 1.0)
    since_add = l_conf
    n_add = 0

    for t in range(n_steps):
        best_l1 = 1e30
        best_i = 0
        for i in range(m):
            s = 0.0
            for j in range(k_ch):
                d = xw[t, j] - bank[i, j]
                if d < 0.0:
                    d = -d
                s += d
            if s < best_l1:
                best_l1 = s
                best_i = i

        mx = 0.0
        for j in range(k_ch):
            d = xw[t, j] - bank[best_i, j]
            if d < 0.0:
                d = -d
            if d > mx:
                mx = d
        out[t] = mx

        since_add += 1
        if max_online > 0 and t >= l_conf:
            disp = 0.0
            for j in range(k_ch):
                d = xw[t, j] - xw[t - l_conf, j]
                if d < 0.0:
                    d = -d
                if d > disp:
                    disp = d
            thr_eff = settle_thr
            if rel_settle_frac > 0.0 and rel_settle_frac * mx > thr_eff:
                thr_eff = rel_settle_frac * mx
            is_q = 1.0 if (disp <= thr_eff and brake_mask[t] == 0) else 0.0
            q_ema = (1.0 - alpha) * q_ema + alpha * is_q
            if q_ema >= q_thresh and since_add >= l_conf and mx > 0.5 * settle_thr:
                if m < m_cap:
                    slot = m
                    m += 1
                elif ring_buffer:
                    slot = m0 + (write_ptr % max_online)
                else:
                    slot = -1
                if slot >= 0:
                    for j in range(k_ch):
                        bank[slot, j] = xw[t, j]
                    write_ptr += 1
                    n_add += 1
                    since_add = 0
                    q_ema = 0.0

    return out, n_add


class BTSPEpisodicEscapeMemory:
    """ANOVA-gated resolvent-whitened l1 Episodic Escape Bank (Proposal 3)."""

    def __init__(
        self,
        context_len: int = 256,
        n_init: int = 48,
        max_online: int = 24,
        l_conf: int = 128,
        settle_q: float = 0.85,
        q_thresh: float = 0.80,
        consolidate: bool = True,
        use_lif_brake: bool = False,
        brake_q: float = 0.95,
        vel_lag: int = 64,
        gamma: float = 0.999,
        kappa: float = 0.05,
        max_macro_drift: float | None = None,
        ring_buffer: bool = False,
        rel_settle_frac: float = 0.0,
    ) -> None:
        self.context_len = int(context_len)
        self.n_init = int(n_init)
        self.max_online = int(max_online)
        self.l_conf = int(l_conf)
        self.settle_q = float(settle_q)
        self.q_thresh = float(q_thresh)
        self.consolidate = bool(consolidate)
        self.use_lif_brake = bool(use_lif_brake)
        self.brake_q = float(brake_q)
        self.vel_lag = int(vel_lag)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.max_macro_drift = float(max_macro_drift) if max_macro_drift is not None else None
        self.ring_buffer = bool(ring_buffer)
        self.rel_settle_frac = float(rel_settle_frac)

        self.eligible_: bool = False
        self.g_slow_: np.ndarray | None = None
        self.icc_c_: np.ndarray | None = None
        self.icc_tot_: float = 0.0
        self.macro_drift_: float = 0.0
        self.act_mask_: np.ndarray | None = None
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None
        self.bank_init_: np.ndarray | None = None
        self.settle_thr_: float = 1.0
        self.lif_brake_: BTSPSignedIFMemory | None = None
        self.lif_brake_thr_: float = np.inf
        self.w_ep_: float = 0.0
        self.last_n_added_: int = 0

    def _set_ineligible(self, act: np.ndarray) -> "BTSPEpisodicEscapeMemory":
        self.eligible_ = False
        self.w_ep_ = 0.0
        self.last_n_added_ = 0
        self.act_mask_ = act
        self.mu_r_ = None
        self.w_sqrt_ = None
        self.bank_init_ = None
        self.lif_brake_ = None
        self.lif_brake_thr_ = np.inf
        return self

    def _extract_active(self, wins: np.ndarray) -> np.ndarray:
        assert self.act_mask_ is not None
        return wins[:, -1, self.act_mask_].astype(np.float64, copy=False)

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
    ) -> "BTSPEpisodicEscapeMemory":
        """Fit resolvent whitener, initial l1 prototype bank, and optional LIF brake."""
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

        if (
            self.icc_tot_ < 0.25
            or n_act < min_act
            or float(self.g_slow_.max()) < 0.05
            or (self.max_macro_drift is not None and self.macro_drift_ > self.max_macro_drift)
            or len(tr_wins) < 16
        ):
            return self._set_ineligible(act)

        self.act_mask_ = act
        x_tr = self._extract_active(tr_wins)
        mu_f32, ws_f32 = _fit_resolvent_whitener(x_tr, np.ones(n_act, dtype=bool))
        self.mu_r_ = mu_f32.astype(np.float64)
        self.w_sqrt_ = ws_f32.astype(np.float64)
        xw_tr = np.ascontiguousarray((x_tr - self.mu_r_[None, :]) @ self.w_sqrt_, dtype=np.float64)

        self.bank_init_ = _build_farthest_l1_bank(xw_tr, n_init=self.n_init)
        l_tr = max(1, int(round(float(self.l_conf) / float(max(tr_step, 1)))))
        diffs = (
            np.max(np.abs(xw_tr[l_tr:] - xw_tr[:-l_tr]), axis=1)
            if len(xw_tr) > l_tr
            else np.array([1.0], dtype=np.float64)
        )
        self.settle_thr_ = max(float(np.quantile(diffs, self.settle_q)), 1e-4)

        self.lif_brake_ = None
        self.lif_brake_thr_ = np.inf
        if self.use_lif_brake and self.consolidate:
            lif = BTSPSignedIFMemory(
                context_len=self.context_len,
                vel_lag=self.vel_lag,
                gamma=self.gamma,
                kappa=self.kappa,
                max_macro_drift=None,
            ).fit(tr_wins, sel_wins, q_wins, tr_step=tr_step)
            if lif.eligible_:
                _, s_sel = lif.transform_block(sel_wins, step=1)
                _, s_q = lif.transform_block(q_wins, step=1)
                self.lif_brake_ = lif
                self.lif_brake_thr_ = float(np.quantile(np.concatenate([s_sel, s_q]), self.brake_q))

        self.w_ep_ = 1.0
        self.eligible_ = True
        self.last_n_added_ = 0
        return self

    def transform_block(self, wins: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal episodic escape scan returning `((N, 1, 1), (N,))`."""
        if self.g_slow_ is None:
            raise RuntimeError("BTSPEpisodicEscapeMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        if not self.eligible_ or n_steps == 0:
            self.last_n_added_ = 0
            return np.zeros((n_steps, 1, 1), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        assert self.mu_r_ is not None and self.w_sqrt_ is not None and self.bank_init_ is not None
        xw = np.ascontiguousarray(
            (self._extract_active(wins) - self.mu_r_[None, :]) @ self.w_sqrt_,
            dtype=np.float64,
        )
        brake_mask = np.zeros(n_steps, dtype=np.int8)
        if self.use_lif_brake and self.consolidate and self.lif_brake_ is not None:
            _, s_lif = self.lif_brake_.transform_block(wins, step=step)
            brake_mask = (s_lif > self.lif_brake_thr_).astype(np.int8)

        max_on = self.max_online if self.consolidate else 0
        l_eff = max(1, int(round(float(self.l_conf) / float(max(step, 1)))))
        sc, n_add = _episodic_escape_scan_numba(
            xw,
            self.bank_init_,
            max_on,
            self.settle_thr_,
            l_eff,
            brake_mask,
            self.q_thresh,
            self.ring_buffer,
            self.rel_settle_frac,
        )
        self.last_n_added_ = int(n_add)
        sc_f32 = sc.astype(np.float32)
        return sc_f32[:, None, None], sc_f32


__all__ = [
    "BTSPEpisodicEscapeMemory",
]
