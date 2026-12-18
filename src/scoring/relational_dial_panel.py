"""Relational & Transition 128-Monitor Panel for Laminar-JEPA (L-JEPA, Zero Neural Retraining).

Upgrades static binary quorum voting over `(M + 1) * D` Position+Drift (P+D)
dials (`build_position_drift_dials`) with two strictly causal, zero-leakage modules:
  1. Per-dial causal baseline transition tracking (`causal_clamped_baseline_shift`
     or Mamba-style `selective_ssm_baseline_shift`), preventing anomalies from
     dragging baselines upward while adapting cleanly to sub-threshold drift.
  2. Closed-form cross-dial positive co-movement attention (`fit_cross_dial_attention`),
     suppressing benign coupled shifts so peer-breaking faults stand out cleanly.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from src.scoring.laminar_panel import build_position_drift_dials


def scale_normalized_saliency_rms(
    e: np.ndarray,
    tau_s: float = 0.5,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Degree-1 homogeneous peak-weighted softmax saliency over `(N, D)` residuals."""
    e64 = np.asarray(e, dtype=np.float64)
    e2 = e64 ** 2
    d_dim = e64.shape[-1]
    l2 = np.sqrt(np.maximum(np.sum(e2, axis=-1), eps))
    if alpha <= 0.0:
        return l2.astype(np.float32)
    coord_rms = (l2 / math.sqrt(float(max(d_dim, 1))))[..., None] + eps
    mag_norm = np.abs(e64) / coord_rms
    z = mag_norm / max(float(tau_s), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    w = np.exp(z)
    w = w / np.sum(w, axis=-1, keepdims=True)
    d_sal = np.sqrt(np.maximum(d_dim * np.sum(w * e2, axis=-1), eps))
    return ((1.0 - alpha) * l2 + alpha * d_sal).astype(np.float32)


def group_floored_quantile(d_ref: np.ndarray, pct: float, num_groups: int = 4) -> np.ndarray:
    """Asymmetric horizon-group floored quantile preventing hair-trigger quiet dials."""
    q = np.percentile(d_ref, pct, axis=0)
    n_dials = q.shape[0]
    if num_groups <= 1 or n_dials % num_groups != 0:
        return np.maximum(q, float(np.median(q)))
    out = np.empty_like(q)
    g_size = n_dials // num_groups
    for g in range(num_groups):
        s_i, e_i = g * g_size, (g + 1) * g_size
        out[s_i:e_i] = np.maximum(q[s_i:e_i], float(np.median(q[s_i:e_i])))
    return out


def fit_cross_dial_attention(
    d_ref: np.ndarray,
    mask_same_coord: bool = False,
    num_groups: int = 4,
) -> np.ndarray:
    """Fit positive magnitude correlation attention weights `W` (`D x D`) on nominal dials."""
    d64 = np.asarray(d_ref, dtype=np.float64)
    xc = d64 - d64.mean(axis=0, keepdims=True)
    sd = np.std(xc, axis=0)
    valid = sd > 1e-8
    xc_norm = np.zeros_like(xc)
    xc_norm[:, valid] = xc[:, valid] / sd[None, valid]
    corr = (xc_norm.T @ xc_norm) / max(1, len(d64))
    c_pos = np.clip(corr, 0.0, 1.0)
    np.fill_diagonal(c_pos, 0.0)
    if mask_same_coord and num_groups > 1 and c_pos.shape[0] % num_groups == 0:
        latent_dim = c_pos.shape[0] // num_groups
        idx = np.arange(c_pos.shape[0]) % latent_dim
        c_pos[idx[:, None] == idx[None, :]] = 0.0
    w_raw = c_pos ** 2
    row_sum = w_raw.sum(axis=1, keepdims=True)
    return np.divide(w_raw, np.maximum(row_sum, 1e-8), where=row_sum > 1e-6, out=np.zeros_like(w_raw))


def causal_clamped_baseline_shift(
    d: np.ndarray,
    init_mean: np.ndarray,
    clamp_tau: np.ndarray,
    beta: float = 0.985,
) -> np.ndarray:
    """Track slow sub-threshold dial drift causally via vectorized IIR filtering, clamping at `clamp_tau`."""
    d64 = np.asarray(d, dtype=np.float64)
    if len(d64) == 0:
        return np.empty_like(d64, dtype=np.float32)
    tau = np.asarray(clamp_tau, dtype=np.float64)
    b0 = np.minimum(np.asarray(init_mean, dtype=np.float64), tau)
    c = np.minimum(d64, tau[None, :])
    b_f = float(beta)
    one_m = 1.0 - b_f
    # b_after[t] = beta * b_t + (1 - beta) * c_t, where b_t is the state used at step t.
    b_after, _ = lfilter([one_m], [1.0, -b_f], c, axis=0, zi=b0[None, :] * b_f)
    base_hist = np.empty_like(d64)
    base_hist[0] = b0
    if len(d64) > 1:
        base_hist[1:] = b_after[:-1]
    out = np.maximum(0.0, d64 - (base_hist - b0[None, :]))
    return out.astype(np.float32)


def selective_ssm_baseline_shift(
    d: np.ndarray,
    init_mu: np.ndarray,
    gate_thr: np.ndarray,
    betas: tuple[float, ...] = (0.992, 0.999),
    gamma: float = 2.0,
) -> np.ndarray:
    """Strictly causal Mamba-style diagonal selective-freeze multi-timescale SSM per dial."""
    d64 = np.asarray(d, dtype=np.float64)
    n_steps = len(d64)
    if n_steps == 0:
        return np.empty_like(d64, dtype=np.float32)
    mu0 = np.asarray(init_mu, dtype=np.float64)
    thr = np.asarray(gate_thr, dtype=np.float64)
    one_m_betas = np.array([1.0 - float(b) for b in betas], dtype=np.float64)

    # Precompute per-step affine scan coefficients (a_t, u_t) across all steps in vectorized form:
    # h_{t+1} = (1 - delta_t) * h_t + delta_t * x_t  = a_t * h_t + u_t
    excess = np.maximum(0.0, d64 - thr[None, :])
    decay_gate = np.exp(np.clip(-float(gamma) * (excess ** 2), -50.0, 0.0))  # (T, D)
    delta = one_m_betas[:, None, None] * decay_gate[None, :, :]  # (B_s, T, D)
    a_seq = 1.0 - delta
    u_seq = delta * d64[None, :, :]

    h_states = np.repeat(mu0[None, :], len(betas), axis=0)  # (B_s, D)
    if n_steps <= 4096:
        h_mean = np.empty_like(d64)
        for t in range(n_steps):
            h_mean[t] = h_states.mean(axis=0)
            h_states = a_seq[:, t, :] * h_states + u_seq[:, t, :]
    else:
        # Chunked exact associative affine scan for long streams (e.g. 520k MITDB steps)
        chunk = 256
        h_mean = np.empty_like(d64)
        for s0 in range(0, n_steps, chunk):
            s1 = min(s0 + chunk, n_steps)
            a_blk = a_seq[:, s0:s1, :]
            u_blk = u_seq[:, s0:s1, :]
            m_len = s1 - s0
            # Build cumulative products within chunk via short inner recurrence over chunk endpoints
            # Precompute prefix states relative to block entry state h_states
            a_cum = np.ones((len(betas), m_len + 1, d64.shape[1]), dtype=np.float64)
            u_cum = np.zeros((len(betas), m_len + 1, d64.shape[1]), dtype=np.float64)
            for k in range(m_len):
                a_cum[:, k + 1, :] = a_blk[:, k, :] * a_cum[:, k, :]
                u_cum[:, k + 1, :] = a_blk[:, k, :] * u_cum[:, k, :] + u_blk[:, k, :]
            blk_states = a_cum[:, :-1, :] * h_states[:, None, :] + u_cum[:, :-1, :]
            h_mean[s0:s1] = blk_states.mean(axis=0)
            h_states = a_cum[:, -1, :] * h_states + u_cum[:, -1, :]

    out = np.maximum(0.0, d64 - (h_mean - mu0[None, :]))
    return out.astype(np.float32)


class RelationalTransitionDialPanel:
    """Primary 128-dial panel combining clamped transition memory and peer-breaking attention."""

    def __init__(
        self,
        beta: float = 0.985,
        drift_pct: float = 95.0,
        peer_pct: float = 95.0,
        tau_s: float = 0.5,
        alpha: float = 0.5,
        mask_same_coord: bool = False,
        drift_ratio_tol: float = 1.15,
        drift_damp_weight: float = 2.0,
        use_transition: bool = True,
        use_peer: bool = True,
        use_drift_damp: bool = True,
        include_mean_drift: bool | None = None,
    ):
        self.beta = float(beta)
        self.drift_pct = float(drift_pct)
        self.peer_pct = float(peer_pct)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.mask_same_coord = bool(mask_same_coord)
        self.drift_ratio_tol = float(drift_ratio_tol)
        self.drift_damp_weight = float(drift_damp_weight)
        self.use_transition = bool(use_transition)
        self.use_peer = bool(use_peer)
        self.use_drift_damp = bool(use_drift_damp)
        self.include_mean_drift = include_mean_drift
        self.init_mu_: np.ndarray | None = None
        self.tau_drift_: np.ndarray | None = None
        self.r_drift_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None
        self.tau_peer_: np.ndarray | None = None

    def _expand_dials(self, ew: np.ndarray) -> tuple[np.ndarray, int]:
        """Expand `(N_win, M, D)` residuals into nonnegative monitors and group count."""
        if ew.ndim != 3:
            raise ValueError(f"Expected 3D residual array (N_win, M, D), got shape {ew.shape}.")
        n_win, m_cnt, dim = ew.shape
        add_drift = (m_cnt >= 2) if self.include_mean_drift is None else bool(self.include_mean_drift)
        if add_drift and m_cnt >= 2:
            return build_position_drift_dials(ew).astype(np.float64), m_cnt + 1
        return np.abs(ew).reshape(n_win, m_cnt * dim).astype(np.float64), m_cnt

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "RelationalTransitionDialPanel":
        """Fit per-dial clamped drift guards and peer attention on two pre-calibration blocks `(X_sel, X_q)`.

        Keeping both reference blocks strictly disjoint from `X_cal` guarantees zero in-sample
        coupling when the operating quantile threshold is subsequently calibrated on `X_cal`.
        """
        a_d, n_groups = self._expand_dials(ref_a_ew)
        b_d, _ = self._expand_dials(ref_b_ew)

        a_floor = group_floored_quantile(a_d, self.drift_pct, num_groups=n_groups)
        b_floor = group_floored_quantile(b_d, self.drift_pct, num_groups=n_groups)
        tau_drift = np.maximum(a_floor, b_floor) + 1e-4

        if self.use_drift_damp:
            rms_a = np.sqrt(np.mean(a_d ** 2, axis=0)) + 1e-4
            rms_b = np.sqrt(np.mean(b_d ** 2, axis=0)) + 1e-4
            tol = self.drift_ratio_tol
            r_drift = 1.0 / (
                1.0
                + self.drift_damp_weight
                * (np.maximum(0.0, rms_b / rms_a - tol) ** 2 + np.maximum(0.0, rms_a / rms_b - tol) ** 2)
            )
        else:
            r_drift = np.ones(a_d.shape[1], dtype=np.float64)

        init_mu = np.mean(b_d, axis=0)

        if self.use_transition:
            d_a_adj = causal_clamped_baseline_shift(a_d, init_mu, tau_drift, beta=self.beta).astype(np.float64)
            d_b_adj = causal_clamped_baseline_shift(b_d, init_mu, tau_drift, beta=self.beta).astype(np.float64)
        else:
            d_a_adj, d_b_adj = a_d, b_d
        ref_adj = np.concatenate([d_a_adj, d_b_adj], axis=0)

        if self.use_peer:
            w_peer = fit_cross_dial_attention(
                ref_adj, mask_same_coord=self.mask_same_coord, num_groups=n_groups
            )
            peer_res = np.maximum(0.0, ref_adj - (ref_adj @ w_peer.T))
        else:
            w_peer = np.zeros((ref_adj.shape[1], ref_adj.shape[1]), dtype=np.float64)
            peer_res = ref_adj
        tau_peer = group_floored_quantile(peer_res, self.peer_pct, num_groups=n_groups) + 1e-4

        self.init_mu_ = init_mu
        self.tau_drift_ = tau_drift
        self.r_drift_ = r_drift
        self.w_peer_ = w_peer
        self.tau_peer_ = tau_peer
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        """Score a contiguous window stream `(N_win, M, D)` strictly causally."""
        if self.init_mu_ is None or self.tau_drift_ is None or self.r_drift_ is None or self.w_peer_ is None or self.tau_peer_ is None:
            raise RuntimeError("RelationalTransitionDialPanel must be fitted before scoring.")
        d, _ = self._expand_dials(ew)
        if self.use_transition:
            d_adj = causal_clamped_baseline_shift(d, self.init_mu_, self.tau_drift_, beta=self.beta).astype(np.float64)
        else:
            d_adj = d
        if self.use_peer:
            peer_diff = d_adj - (d_adj @ self.w_peer_.T)
        else:
            peer_diff = d_adj
        surprise = np.maximum(0.0, peer_diff - self.tau_peer_) * self.r_drift_[None, :]
        return scale_normalized_saliency_rms(surprise, tau_s=self.tau_s, alpha=self.alpha)


class SelectiveSSMRelDialPanel:
    """Mamba-style selective-freeze multi-timescale diagonal SSM 128-dial panel."""

    def __init__(
        self,
        betas: tuple[float, ...] = (0.992, 0.999),
        gamma: float = 2.0,
        gate_pct: float = 80.0,
        peer_weight: float = 0.5,
        mask_same_coord: bool = True,
        tau_s: float = 0.5,
        alpha: float = 0.5,
    ):
        self.betas = tuple(float(b) for b in betas)
        self.gamma = float(gamma)
        self.gate_pct = float(gate_pct)
        self.peer_weight = float(peer_weight)
        self.mask_same_coord = bool(mask_same_coord)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.init_mu_: np.ndarray | None = None
        self.gate_thr_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "SelectiveSSMRelDialPanel":
        """Fit selective gate thresholds and peer attention strictly on pre-calibration `(X_sel, X_q)`."""
        a_d = build_position_drift_dials(ref_a_ew).astype(np.float64)
        b_d = build_position_drift_dials(ref_b_ew).astype(np.float64)
        init_mu = np.mean(b_d, axis=0)
        gate_thr = np.percentile(b_d, self.gate_pct, axis=0)

        w_peer = None
        if self.peer_weight > 0.0:
            ms_a = selective_ssm_baseline_shift(a_d, init_mu, gate_thr, betas=self.betas, gamma=self.gamma).astype(np.float64)
            ms_b = selective_ssm_baseline_shift(b_d, init_mu, gate_thr, betas=self.betas, gamma=self.gamma).astype(np.float64)
            w_peer = fit_cross_dial_attention(np.concatenate([ms_a, ms_b], axis=0), mask_same_coord=self.mask_same_coord)

        self.init_mu_ = init_mu
        self.gate_thr_ = gate_thr
        self.w_peer_ = w_peer
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        """Score a contiguous window stream `(N_win, M, D)` strictly causally."""
        if self.init_mu_ is None or self.gate_thr_ is None:
            raise RuntimeError("SelectiveSSMRelDialPanel must be fitted before scoring.")
        d = build_position_drift_dials(ew).astype(np.float64)
        d_adj = selective_ssm_baseline_shift(d, self.init_mu_, self.gate_thr_, betas=self.betas, gamma=self.gamma).astype(np.float64)
        if self.peer_weight > 0.0 and self.w_peer_ is not None:
            d_adj = np.maximum(0.0, d_adj - self.peer_weight * (d_adj @ self.w_peer_.T))
        return scale_normalized_saliency_rms(d_adj, tau_s=self.tau_s, alpha=self.alpha)


class DualTimescaleRelTransPanel:
    """Dual-timescale RelTrans combining adapting fast dials with non-adapting slow dials.

    Fast local residuals retain clamped baseline transition (`beta = 0.985`) and cross-dial
    peer filtering, while slow cross-window residuals disable adaptation and peer cancellation
    so sustained progressive ramps are never erased. Each branch is scaled by its 99th
    percentile on pre-calibration `(X_sel, X_q)` before single-threshold `X_cal` calibration.
    """

    def __init__(
        self,
        tau_s: float = 0.5,
        alpha: float = 0.5,
        drift_pct: float = 95.0,
        peer_pct: float = 95.0,
        beta: float = 0.985,
    ):
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.drift_pct = float(drift_pct)
        self.peer_pct = float(peer_pct)
        self.beta = float(beta)
        self.fast_panel_: RelationalTransitionDialPanel | None = None
        self.slow_panel_: RelationalTransitionDialPanel | None = None
        self.scale_fast_: float = 1.0
        self.scale_slow_: float = 1.0
        self.slow_weight_: float = 0.0

    def fit(
        self,
        sel_fast: np.ndarray,
        q_fast: np.ndarray,
        sel_slow: np.ndarray | None = None,
        q_slow: np.ndarray | None = None,
        slow_weight: float = 1.0,
    ) -> "DualTimescaleRelTransPanel":
        """Fit fast and optional slow branches strictly on pre-calibration `(X_sel, X_q)`."""
        self.fast_panel_ = RelationalTransitionDialPanel(
            beta=self.beta,
            drift_pct=self.drift_pct,
            peer_pct=self.peer_pct,
            tau_s=self.tau_s,
            alpha=self.alpha,
            use_transition=True,
            use_peer=True,
            use_drift_damp=True,
        ).fit(sel_fast, q_fast)

        ref_fast = np.concatenate(
            [self.fast_panel_.score_windows(sel_fast), self.fast_panel_.score_windows(q_fast)], axis=0
        )
        self.scale_fast_ = max(float(np.percentile(ref_fast, 99.0)), 1e-4)

        w_slow = float(np.clip(slow_weight, 0.0, 1.0))
        if sel_slow is not None and q_slow is not None and w_slow > 0.0:
            self.slow_panel_ = RelationalTransitionDialPanel(
                drift_pct=self.drift_pct,
                peer_pct=self.peer_pct,
                tau_s=self.tau_s,
                alpha=self.alpha,
                use_transition=False,
                use_peer=False,
                use_drift_damp=True,
                include_mean_drift=False,
            ).fit(sel_slow, q_slow)
            ref_slow_all = np.concatenate(
                [self.slow_panel_.score_windows(sel_slow), self.slow_panel_.score_windows(q_slow)], axis=0
            )
            valid_sel = np.any(np.abs(sel_slow) > 0.0, axis=(1, 2))
            valid_q = np.any(np.abs(q_slow) > 0.0, axis=(1, 2))
            valid_ref = np.concatenate([valid_sel, valid_q], axis=0)
            ref_slow = ref_slow_all[valid_ref] if np.any(valid_ref) else ref_slow_all
            self.scale_slow_ = max(float(np.percentile(ref_slow, 99.0)), 1e-4)
            self.slow_weight_ = w_slow
        else:
            self.slow_panel_ = None
            self.scale_slow_ = 1.0
            self.slow_weight_ = 0.0
        return self

    def score_windows(
        self,
        ew_fast: np.ndarray,
        ew_slow: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score contiguous window stream `(N_win, ...)` combining normalized fast & slow branches."""
        if self.fast_panel_ is None:
            raise RuntimeError("DualTimescaleRelTransPanel must be fitted before scoring.")
        sf = self.fast_panel_.score_windows(ew_fast).astype(np.float64) / self.scale_fast_
        if self.slow_panel_ is None or ew_slow is None or self.slow_weight_ <= 0.0:
            return sf.astype(np.float32)
        ss = self.slow_panel_.score_windows(ew_slow).astype(np.float64) / self.scale_slow_
        return np.maximum(sf, self.slow_weight_ * ss).astype(np.float32)


__all__ = [
    "DualTimescaleRelTransPanel",
    "RelationalTransitionDialPanel",
    "SelectiveSSMRelDialPanel",
    "causal_clamped_baseline_shift",
    "fit_cross_dial_attention",
    "group_floored_quantile",
    "scale_normalized_saliency_rms",
    "selective_ssm_baseline_shift",
]
