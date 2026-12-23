"""ANOVA Slow-Energy Gate, Bounded-Cone Monosemantic Sparse Dictionary, and Static Dual Ridge.

Implements Option 1 and Option 2 follow-up architectures over frozen LJEPA_Base:
  - `compute_anova_slow_gate`: Separates true slow-drift plant channels from fast
    intra-window telemetry strictly on X_fit using ANOVA intra-class correlation
    ICC_slow = Var_w(mu) / (E_w[Var(x)] + Var_w(mu)).
  - `BTSPMonoDictMemory` (Option 2, Alien Idea C [41, 92, 112]): Overcomplete
    Top-k sparse monosemantic dictionary fit on X_fit with nominal atom bounds
    [a_lo, a_hi] consolidated over (X_fit, X_sel, X_q) and resolvent-whitened
    off-cone residual scoring.
  - `BTSPStaticDualMemory` (Option 1): Static dual-lag cross-window level-increment
    Ridge (zero test-time plasticity) gated by `compute_anova_slow_gate`, R2_q,
    and cross-block stability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.models.btsp_dual_crosswin import (
    compute_level_lags_and_eligibility,
    compute_stationarity_gate,
)
from src.scoring.btsp_delta_fwp import _build_lag_keys


def compute_stream_slow_icc(tr_wins: np.ndarray, context_len: int = 256) -> float:
    """Compute stream-level ANOVA slow-energy fraction strictly on X_fit."""
    tr_recent = tr_wins[:, context_len:, :].astype(np.float64, copy=False)
    v_fast = float(tr_recent.var(axis=1).mean(axis=0).sum())
    v_slow = float(tr_recent.mean(axis=1).var(axis=0).sum())
    return float(v_slow / (v_fast + v_slow + 1e-8))


def compute_macro_drift_ratio(
    tr_wins: np.ndarray,
    g_slow: np.ndarray,
    context_len: int = 256,
    n_blocks: int = 4,
) -> float:
    """Compute third-scale macro-block mean drift vs. intra-block dispersion strictly on X_fit."""
    act = g_slow > 0.05
    if not np.any(act) or len(tr_wins) < max(8, n_blocks * 2):
        return 0.0
    tr_mu = tr_wins[:, context_len:, :].astype(np.float64, copy=False).mean(axis=1)[:, act]
    blocks = np.array_split(tr_mu, n_blocks, axis=0)
    b_means = np.stack([b.mean(axis=0) for b in blocks], axis=0)
    b_stds = np.mean([b.std(axis=0) for b in blocks], axis=0) + 1e-4
    return float(np.median(b_means.std(axis=0) / b_stds))


def compute_anova_slow_gate(
    tr_wins: np.ndarray,
    sel_wins: np.ndarray,
    q_wins: np.ndarray,
    context_len: int = 256,
    icc_lo: float = 0.15,
    icc_hi: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nominal stationarity and slow-energy ICC gate strictly from (X_fit, X_sel, X_q)."""
    tr_recent = tr_wins[:, context_len:, :].astype(np.float64, copy=False)
    tr_mu = tr_recent.mean(axis=1)
    sel_mu = sel_wins[:, context_len:, :].astype(np.float64, copy=False).mean(axis=1)
    q_mu = q_wins[:, context_len:, :].astype(np.float64, copy=False).mean(axis=1)

    g_stat = compute_stationarity_gate(tr_mu, sel_mu, q_mu).astype(np.float64)
    v_fast = tr_recent.var(axis=1).mean(axis=0)
    v_slow = tr_mu.var(axis=0)
    icc_c = (v_slow / (v_fast + v_slow + 1e-8)).astype(np.float32)

    denom = max(float(icc_hi - icc_lo), 1e-6)
    g_icc = np.clip((icc_c.astype(np.float64) - float(icc_lo)) / denom, 0.0, 1.0)
    g_slow = (g_stat * g_icc).astype(np.float32)
    return g_slow, icc_c


def _fit_resolvent_whitener(
    residuals: np.ndarray, active_mask: np.ndarray, gain_floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Fit centered resolvent covariance inverse square root strictly on X_fit.

    The gain ``sqrt(lam) / (lam + u)`` vanishes as ``lam -> 0``, so faults confined to a
    sensor that was constant in training are nearly invisible. ``gain_floor`` in ``[0, 1]``
    lifts damped directions (``lam < u``) to that fraction of the peak gain ``1 / (2 sqrt(u))``.
    """
    if not 0.0 <= gain_floor <= 1.0:
        raise ValueError(f"gain_floor must lie in [0, 1], got {gain_floor}.")
    mu_r = residuals.mean(axis=0).astype(np.float64)
    xc = residuals.astype(np.float64, copy=False) - mu_r[None, :]
    cov = np.atleast_2d((xc.T @ xc) / float(max(len(xc) - 1, 1)))
    ev, evec = np.linalg.eigh(cov)
    ev = np.maximum(ev, 0.0)
    u_reg = max(2e-2, 0.05 * float(np.median(ev) + 1e-4))
    gain = np.sqrt(ev) / (ev + u_reg)
    if gain_floor > 0.0:
        gain = np.where(ev < u_reg, np.maximum(gain, 0.5 * gain_floor / np.sqrt(u_reg)), gain)
    w_sqrt = evec @ np.diag(gain) @ evec.T
    act_f = active_mask.astype(np.float64)
    w_sqrt = w_sqrt * act_f[:, None] * act_f[None, :]
    return mu_r.astype(np.float32), w_sqrt.astype(np.float32)


def _cross_block_drift_gate(s_sel: np.ndarray, s_q: np.ndarray, warmup: int = 0) -> float:
    """Suppress unstable slow cues when p90 shifts sharply between sel and q."""
    a = s_sel[warmup:] if len(s_sel) > warmup else s_sel
    b = s_q[warmup:] if len(s_q) > warmup else s_q
    if len(a) == 0 or len(b) == 0:
        return 0.0
    p90_a = float(np.percentile(a, 90))
    p90_b = float(np.percentile(b, 90))
    r_drift = max((p90_b + 0.10) / (p90_a + 0.10), (p90_a + 0.10) / (p90_b + 0.10))
    return float(np.clip(1.0 - max(0.0, r_drift - 1.35) / 0.90, 0.0, 1.0))


def _sparse_encode_iht(
    x: np.ndarray,
    atoms: np.ndarray,
    k_sparse: int,
    n_steps: int = 4,
    a_lo: np.ndarray | None = None,
    a_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window Top-k projected gradient sparse coding with optional cone bounds."""
    n_win = x.shape[0]
    m_atoms = atoms.shape[0]
    dots = x @ atoms.T
    k_eff = min(k_sparse, m_atoms)
    if k_eff == m_atoms:
        top_idx = np.broadcast_to(np.arange(m_atoms)[None, :], (n_win, m_atoms))
    else:
        top_idx = np.argpartition(np.abs(dots), m_atoms - k_eff, axis=1)[:, -k_eff:]

    codes = np.zeros((n_win, m_atoms), dtype=np.float64)
    rows = np.arange(n_win)[:, None]
    codes[rows, top_idx] = dots[rows, top_idx]
    gram = atoms @ atoms.T
    for _ in range(n_steps):
        grad = codes @ gram - dots
        codes[rows, top_idx] -= 0.45 * grad[rows, top_idx]

    bounded = (
        np.clip(codes, a_lo[None, :], a_hi[None, :])
        if (a_lo is not None and a_hi is not None)
        else codes
    )
    residual = (x - bounded @ atoms).astype(np.float32)
    return residual, codes


class BTSPMonoDictMemory:
    """Bounded-Cone Monosemantic Sparse Dictionary for compositional level AD."""

    def __init__(
        self,
        context_len: int = 256,
        n_atoms: int = 64,
        k_sparse: int = 4,
        n_iter: int = 20,
        seed: int = 42,
    ) -> None:
        self.context_len = int(context_len)
        self.n_atoms = int(n_atoms)
        self.k_sparse = int(k_sparse)
        self.n_iter = int(n_iter)
        self.seed = int(seed)

        self.eligible_: bool = False
        self.g_slow_: np.ndarray | None = None
        self.icc_c_: np.ndarray | None = None
        self.mu0_: np.ndarray | None = None
        self.atoms_: np.ndarray | None = None
        self.k_eff_: int = 1
        self.a_lo_: np.ndarray | None = None
        self.a_hi_: np.ndarray | None = None
        self.mu_r_: np.ndarray | None = None
        self.w_sqrt_: np.ndarray | None = None
        self.w_dict_: float = 0.0

    def _set_ineligible(self, k_ch: int) -> "BTSPMonoDictMemory":
        self.eligible_ = False
        self.w_dict_ = 0.0
        self.mu0_ = np.zeros(k_ch, dtype=np.float32)
        self.atoms_ = np.zeros((1, k_ch), dtype=np.float64)
        self.k_eff_ = 1
        self.a_lo_ = np.zeros(1, dtype=np.float64)
        self.a_hi_ = np.zeros(1, dtype=np.float64)
        self.mu_r_ = np.zeros(k_ch, dtype=np.float32)
        self.w_sqrt_ = np.eye(k_ch, dtype=np.float32)
        return self

    def _featurize(self, wins: np.ndarray) -> np.ndarray:
        mu = wins[:, self.context_len :, :].astype(np.float64, copy=False).mean(axis=1)
        return (mu - self.mu0_[None, :]) * self.g_slow_[None, :]

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
    ) -> "BTSPMonoDictMemory":
        """Learn unit-norm sparse atoms on X_fit; consolidate atom bounds on (X_fit, X_sel, X_q)."""
        self.g_slow_, self.icc_c_ = compute_anova_slow_gate(
            tr_wins, sel_wins, q_wins, context_len=self.context_len
        )
        k_ch = len(self.g_slow_)
        n_act = int(np.sum(self.g_slow_ > 0.05))
        icc_tot = compute_stream_slow_icc(tr_wins, context_len=self.context_len)
        min_act = 2 if k_ch >= 4 else 1
        if icc_tot < 0.25 or n_act < min_act or self.g_slow_.max() < 0.05 or len(tr_wins) < 8:
            return self._set_ineligible(k_ch)

        tr_mu = tr_wins[:, self.context_len :, :].astype(np.float64, copy=False).mean(axis=1)
        self.mu0_ = tr_mu.mean(axis=0).astype(np.float32)
        x_tr = self._featurize(tr_wins)

        n_tr = len(x_tr)
        m_atoms = min(self.n_atoms, max(k_ch, n_tr // 2))
        k_eff = min(self.k_sparse, max(1, k_ch - 1), m_atoms)

        rng = np.random.default_rng(self.seed)
        init_idx = rng.choice(n_tr, size=m_atoms, replace=(n_tr < m_atoms))
        atoms = x_tr[init_idx].copy()
        atoms /= np.linalg.norm(atoms, axis=1, keepdims=True) + 1e-8

        eye_m = 1e-2 * np.eye(m_atoms, dtype=np.float64)
        for _ in range(self.n_iter):
            _, codes = _sparse_encode_iht(x_tr, atoms, k_eff, n_steps=3)
            ata = codes.T @ codes + eye_m
            atoms_new = np.linalg.solve(ata, codes.T @ x_tr)
            norms = np.linalg.norm(atoms_new, axis=1, keepdims=True)
            dead = norms[:, 0] < 1e-6
            if np.any(dead):
                res = x_tr - codes @ atoms
                err = np.linalg.norm(res, axis=1)
                atoms_new[dead] = x_tr[np.argsort(err)[-int(dead.sum()) :]]
                norms = np.linalg.norm(atoms_new, axis=1, keepdims=True)
            atoms = atoms_new / (norms + 1e-8)

        _, a_tr = _sparse_encode_iht(x_tr, atoms, k_eff, n_steps=4)
        _, a_sel = _sparse_encode_iht(self._featurize(sel_wins), atoms, k_eff, n_steps=4)
        _, a_q = _sparse_encode_iht(self._featurize(q_wins), atoms, k_eff, n_steps=4)
        a_nom = np.concatenate([a_tr, a_sel, a_q], axis=0)
        a_lo = np.percentile(a_nom, 0.5, axis=0)
        a_hi = np.percentile(a_nom, 99.5, axis=0)
        span = np.maximum(a_hi - a_lo, 1e-3)

        self.eligible_ = True
        self.atoms_ = atoms
        self.k_eff_ = int(k_eff)
        self.a_lo_ = (a_lo - 0.15 * span).astype(np.float64)
        self.a_hi_ = (a_hi + 0.15 * span).astype(np.float64)

        e_tr, _ = _sparse_encode_iht(x_tr, atoms, k_eff, n_steps=4, a_lo=self.a_lo_, a_hi=self.a_hi_)
        self.mu_r_, self.w_sqrt_ = _fit_resolvent_whitener(e_tr, self.g_slow_ > 0.05)

        self.w_dict_ = 1.0
        _, s_sel = self.transform_block(sel_wins)
        _, s_q = self.transform_block(q_wins)
        self.w_dict_ = _cross_block_drift_gate(s_sel, s_q, warmup=0)
        return self

    def transform_block(self, wins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strictly per-window causal dictionary scoring returning ((N, 1, K), (N,))."""
        if self.mu0_ is None:
            raise RuntimeError("BTSPMonoDictMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        k_ch = len(self.g_slow_)
        if not self.eligible_ or n_steps == 0:
            return np.zeros((n_steps, 1, k_ch), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        x = self._featurize(wins)
        err, _ = _sparse_encode_iht(
            x, self.atoms_, self.k_eff_, n_steps=4, a_lo=self.a_lo_, a_hi=self.a_hi_
        )
        ew = ((err.astype(np.float64) - self.mu_r_[None, :]) @ self.w_sqrt_.astype(np.float64))
        ew_gated = (self.w_dict_ * ew).astype(np.float32)[:, None, :]
        s_peak = np.max(np.abs(ew_gated[:, 0, :]), axis=1).astype(np.float32)
        return ew_gated, s_peak


@dataclass
class _StaticLagHead:
    lag: int
    w0: np.ndarray
    mu_r: np.ndarray
    w_sqrt: np.ndarray


class BTSPStaticDualMemory:
    """ANOVA-gated static dual-lag cross-window level Ridge memory."""

    def __init__(
        self,
        context_len: int = 256,
        lags: tuple[int, int] | None = None,
        max_macro_drift: float | None = None,
    ) -> None:
        self.context_len = int(context_len)
        self.explicit_lags = lags
        self.max_macro_drift = float(max_macro_drift) if max_macro_drift is not None else None

        self.eligible_: bool = False
        self.lags_: tuple[int, int] | None = None
        self.g_slow_: np.ndarray | None = None
        self.icc_c_: np.ndarray | None = None
        self.heads_: list[_StaticLagHead] = []
        self.r2_q_: float = 0.0
        self.w_dual_: float = 0.0
        self.macro_drift_: float = 0.0

    def _gated_levels(self, wins: np.ndarray) -> np.ndarray:
        mu = wins[:, self.context_len :, :].astype(np.float64, copy=False).mean(axis=1)
        return mu * self.g_slow_[None, :]

    def _idx_lag(self, lag: int, step: int) -> int:
        return max(1, int(round(float(lag) / float(step))))

    def _set_ineligible(self) -> "BTSPStaticDualMemory":
        self.eligible_ = False
        self.heads_ = []
        self.r2_q_ = 0.0
        self.w_dual_ = 0.0
        return self

    def fit(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
        min_blk_len: int | None = None,
    ) -> "BTSPStaticDualMemory":
        """Fit per-lag static Ridge predictors and resolvent whiteners strictly on X_fit."""
        eff_min = int(min_blk_len if min_blk_len is not None else min(len(sel_wins), len(q_wins)))
        self.lags_ = (
            (int(self.explicit_lags[0]), int(self.explicit_lags[1]))
            if self.explicit_lags is not None
            else compute_level_lags_and_eligibility(
                len(tr_wins), eff_min, context_len=self.context_len, tr_step=tr_step
            )
        )
        self.g_slow_, self.icc_c_ = compute_anova_slow_gate(
            tr_wins, sel_wins, q_wins, context_len=self.context_len
        )
        k_ch = len(self.g_slow_)
        n_act = int(np.sum(self.g_slow_ > 0.05))
        icc_tot = compute_stream_slow_icc(tr_wins, context_len=self.context_len)
        min_act = 2 if k_ch >= 4 else 1
        self.macro_drift_ = (
            compute_macro_drift_ratio(tr_wins, self.g_slow_, context_len=self.context_len)
            if n_act >= min_act
            else 0.0
        )
        if (
            self.lags_ is None
            or icc_tot < 0.25
            or n_act < min_act
            or self.g_slow_.max() < 0.05
            or (self.max_macro_drift is not None and self.macro_drift_ > self.max_macro_drift)
        ):
            return self._set_ineligible()

        f_tr = self._gated_levels(tr_wins)
        d_k = 2 * k_ch + 1
        reg = max(0.1, 0.05 * d_k * max(1.0, d_k / max(len(f_tr), 1)))
        heads: list[_StaticLagHead] = []

        for lag in self.lags_:
            s_tr = self._idx_lag(lag, tr_step)
            if len(f_tr) <= s_tr + 4:
                return self._set_ineligible()
            idx_tr = np.arange(s_tr, len(f_tr))
            k_tr = _build_lag_keys(f_tr, idx_tr, s_tr)
            y_delta = f_tr[idx_tr] - f_tr[idx_tr - s_tr]
            w0 = np.linalg.solve(k_tr.T @ k_tr + reg * np.eye(d_k), k_tr.T @ y_delta)
            e_tr = y_delta - k_tr @ w0
            mu_r, w_sqrt = _fit_resolvent_whitener(e_tr, self.g_slow_ > 0.05)
            heads.append(_StaticLagHead(lag=int(lag), w0=w0, mu_r=mu_r.astype(np.float64), w_sqrt=w_sqrt.astype(np.float64)))

        self.eligible_ = True
        self.heads_ = heads
        max_s = max(self._idx_lag(h.lag, 1) for h in heads)
        if min(len(sel_wins), len(q_wins)) <= max_s + 8:
            return self._set_ineligible()

        f_q = self._gated_levels(q_wins)
        r2_list: list[float] = []
        for h in heads:
            s_q = self._idx_lag(h.lag, 1)
            idx_q = np.arange(s_q, len(f_q))
            k_q = _build_lag_keys(f_q, idx_q, s_q)
            raw_q = (f_q[idx_q] - f_q[idx_q - s_q]) - k_q @ h.w0
            mse_q = float(np.mean(raw_q ** 2))
            var_q = float(np.mean((f_q[idx_q] - f_q[idx_q - s_q]) ** 2)) + 1e-6
            r2_list.append(1.0 - mse_q / var_q)

        self.r2_q_ = float(np.mean(r2_list)) if r2_list else 0.0
        self.w_dual_ = 1.0
        _, s_sel = self.transform_block(sel_wins, step=1)
        _, s_q = self.transform_block(q_wins, step=1)
        gate_drift = _cross_block_drift_gate(s_sel, s_q, warmup=max_s)
        self.w_dual_ = float(np.clip(self.r2_q_ / 0.20, 0.0, 1.0) * gate_drift)
        return self

    def transform_block(self, wins: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal static dual-lag residuals returning ((N, 2, K), (N,))."""
        if self.g_slow_ is None:
            raise RuntimeError("BTSPStaticDualMemory must be fit before calling transform_block.")
        n_steps = wins.shape[0]
        k_ch = len(self.g_slow_)
        n_lags = len(self.heads_) if self.heads_ else 2
        if not self.eligible_ or n_steps == 0:
            return np.zeros((n_steps, n_lags, k_ch), dtype=np.float32), np.zeros(n_steps, dtype=np.float32)

        f_blk = self._gated_levels(wins)
        idx_all = np.arange(n_steps)
        ew_lags: list[np.ndarray] = []
        for h in self.heads_:
            s = self._idx_lag(h.lag, step)
            i1 = np.maximum(0, idx_all - s)
            valid = (idx_all >= s)[:, None]
            k_blk = _build_lag_keys(f_blk, idx_all, s)
            raw = (f_blk - f_blk[i1]) - k_blk @ h.w0
            ew = ((raw - h.mu_r[None, :]) @ h.w_sqrt) * valid
            ew_lags.append((self.w_dual_ * ew).astype(np.float32))

        ew_stack = np.stack(ew_lags, axis=1).astype(np.float32)
        s_peak = np.max(np.abs(ew_stack), axis=(1, 2)).astype(np.float32)
        return ew_stack, s_peak
