"""Behavioral-Timescale Synaptic Plasticity (BTSP) Stage-4 Dial Panel.

Zero-retraining extension of the 128-monitor Relational-Transition Panel featuring:
  1. OLM population-coherence brake (`olm_localization_brake`) freezing baseline and
     peer adaptation during sparse, peer-breaking faults while permitting broad regime
     adaptation.
  2. Bidirectional, self-bounding eligibility-trace plasticity over cross-dial peer
     weights (`A_curr` bounded in `[0, 1]` with simultaneous potentiation/depression).
  3. Sparse stabilized residual-anchor memory enabling one-shot re-instantiation of
     recurring operating regimes and leaky calm consolidation of novel steady states.
"""

from __future__ import annotations

import math

import numpy as np

from src.scoring.laminar_panel import build_position_drift_dials
from src.scoring.relational_dial_panel import (
    causal_clamped_baseline_shift,
    group_floored_quantile,
    scale_normalized_saliency_rms,
)

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    njit = None
    _HAS_NUMBA = False


def olm_localization_brake(
    u_vec: np.ndarray,
    score_val: float,
    s_ref: float,
    gamma_olm: float = 1.5,
) -> float:
    """Compute causal OLM population-coherence plasticity brake in `(0, 1]`.

    Approaches `0` when peer-breaking surprise exceeds `s_ref` and concentrates on a
    sparse subset of monitors; remains near `1` during quiet or broad shifts.
    """
    xi = max(0.0, float(score_val) / max(float(s_ref), 1e-6) - 1.0)
    if xi <= 0.0:
        return 1.0
    u = np.asarray(u_vec, dtype=np.float64)
    sum_u2 = float(np.dot(u, u))
    if sum_u2 <= 1e-12:
        f_act = 1.0
    else:
        sum_u = float(np.sum(u))
        f_act = (sum_u * sum_u) / (float(max(u.shape[0], 1)) * sum_u2 + 1e-12)
    c_loc = max(0.0, 1.0 - f_act)
    return float(math.exp(-float(gamma_olm) * c_loc * xi * xi))


def _compute_peer_affinity_and_weights(
    d_ref: np.ndarray,
    mask_same_coord: bool = False,
    num_groups: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw squared positive correlation affinity `A_0` and row-normalized `W_0`."""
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
    a_raw = c_pos ** 2
    row_sum = a_raw.sum(axis=1, keepdims=True)
    w_norm = np.divide(a_raw, np.maximum(row_sum, 1e-8), where=row_sum > 1e-6, out=np.zeros_like(a_raw))
    return a_raw, w_norm


def _btsp_causal_scan_impl(
    d: np.ndarray,
    b0: np.ndarray,
    tau_drift: np.ndarray,
    r_drift: np.ndarray,
    a_0: np.ndarray,
    w_0: np.ndarray,
    tau_peer: np.ndarray,
    s_ref: float,
    stat_mean_0: np.ndarray,
    stat_var_0: np.ndarray,
    init_anchors: np.ndarray,
    theta_match: float,
    use_olm_brake: bool,
    use_peer_plasticity: bool,
    use_anchor_memory: bool,
    beta: float,
    tau_s: float,
    alpha: float,
    gamma_olm: float,
    eta_peer: float,
    kappa_depress: float,
    eta_anchor: float,
    et_decay: float,
    stat_decay: float,
    peer_block: int,
    theta_pos: float,
    theta_neg: float,
    max_anchors: int,
    beta_fast: float,
    gamma_reinst: float,
    stab_steps: int,
    anchor_lr: float,
    anchor_cap_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Strictly causal single-pass scan over `(N_win, D)` monitor magnitudes."""
    n_win, d_dim = d.shape
    scores = np.empty(n_win, dtype=np.float64)
    base = b0.copy()
    a_curr = a_0.copy()
    w_curr = w_0.copy()

    anchors = np.zeros((max_anchors, d_dim), dtype=np.float64)
    n_init = min(init_anchors.shape[0], max_anchors)
    for r in range(n_init):
        for j in range(d_dim):
            anchors[r, j] = init_anchors[r, j]
    anchor_stab = np.zeros(max_anchors, dtype=np.float64)
    for r in range(n_init):
        anchor_stab[r] = 1.0
    n_act = n_init

    tau_norm_sq = 0.0
    for j in range(d_dim):
        tau_norm_sq += tau_drift[j] * tau_drift[j]
    norm_tau = math.sqrt(tau_norm_sq) + 1e-6

    d_fast = b0.copy()
    calm_cnt = 0
    one_m_beta = 1.0 - beta
    one_m_fast = 1.0 - beta_fast
    one_m_stat = 1.0 - stat_decay
    one_m_et = 1.0 - et_decay
    inv_sqrt_d = 1.0 / math.sqrt(float(max(d_dim, 1)))
    inv_tau_s = 1.0 / max(tau_s, 1e-4)
    eps = 1e-6

    stat_mean = stat_mean_0.copy()
    stat_var = stat_var_0.copy()
    e_trace = np.zeros(d_dim, dtype=np.float64)
    e_buf = np.zeros((peer_block, d_dim), dtype=np.float64)
    p_buf = np.zeros(peer_block, dtype=np.float64)
    blk_pos = 0

    d_adj_t = np.empty(d_dim, dtype=np.float64)
    u_t = np.empty(d_dim, dtype=np.float64)
    z_sal = np.empty(d_dim, dtype=np.float64)
    d_adj_c = np.empty(d_dim, dtype=np.float64)
    u_c = np.empty(d_dim, dtype=np.float64)

    for t in range(n_win):
        # 1. Causal readout using prior state (base, w_curr)
        sum_u2 = 0.0
        sum_u = 0.0
        for j in range(d_dim):
            val = d[t, j] - (base[j] - b0[j])
            d_adj_t[j] = val if val > 0.0 else 0.0

        for j in range(d_dim):
            pred_j = 0.0
            for k in range(d_dim):
                pred_j += w_curr[j, k] * d_adj_t[k]
            diff_j = d_adj_t[j] - pred_j - tau_peer[j]
            uj = (diff_j * r_drift[j]) if diff_j > 0.0 else 0.0
            u_t[j] = uj
            sum_u += uj
            sum_u2 += uj * uj

        l2 = math.sqrt(sum_u2 if sum_u2 > eps else eps)
        if alpha <= 0.0:
            s_t = l2
        else:
            coord_rms = l2 * inv_sqrt_d + eps
            z_max = -1e300
            for j in range(d_dim):
                zj = (u_t[j] / coord_rms) * inv_tau_s
                z_sal[j] = zj
                if zj > z_max:
                    z_max = zj
            w_sum = 0.0
            we2_sum = 0.0
            for j in range(d_dim):
                wj = math.exp(z_sal[j] - z_max)
                w_sum += wj
                we2_sum += wj * u_t[j] * u_t[j]
            d_sal_val = float(d_dim) * (we2_sum / w_sum)
            d_sal = math.sqrt(d_sal_val if d_sal_val > eps else eps)
            s_t = (1.0 - alpha) * l2 + alpha * d_sal
        scores[t] = s_t

        # 2. OLM population-coherence brake
        p_olm = 1.0
        if use_olm_brake:
            xi = s_t / (s_ref if s_ref > eps else eps) - 1.0
            if xi > 0.0:
                if sum_u2 <= 1e-12:
                    f_act = 1.0
                else:
                    f_act = (sum_u * sum_u) / (float(max(d_dim, 1)) * sum_u2 + 1e-12)
                c_loc = 1.0 - f_act
                if c_loc > 0.0:
                    p_olm = math.exp(-gamma_olm * c_loc * xi * xi)

        # 3. Gated clamped baseline update
        eff_rate = one_m_beta * p_olm
        one_m_eff = 1.0 - eff_rate
        for j in range(d_dim):
            dj = d[t, j]
            tj = tau_drift[j]
            base[j] = one_m_eff * base[j] + eff_rate * (dj if dj < tj else tj)

        # 4. Sparse stabilized residual-anchor memory
        if use_anchor_memory:
            step_sq = 0.0
            for j in range(d_dim):
                new_f = beta_fast * d_fast[j] + one_m_fast * d[t, j]
                df = new_f - d_fast[j]
                step_sq += df * df
                d_fast[j] = new_f
            fast_step_norm = math.sqrt(step_sq) / norm_tau

            r_star = 0
            d_star = 1e300
            for r in range(n_act):
                dsq = 0.0
                for j in range(d_dim):
                    dv = anchors[r, j] - d_fast[j]
                    dsq += dv * dv
                dn = math.sqrt(dsq) / norm_tau
                if dn < d_star:
                    d_star = dn
                    r_star = r

            cur_sq = 0.0
            for j in range(d_dim):
                dv = d_fast[j] - base[j]
                cur_sq += dv * dv
            d_cur = math.sqrt(cur_sq) / norm_tau

            # One-shot re-instantiation
            if d_star < theta_match and (d_star + 0.05) < d_cur:
                sum_uc2 = 0.0
                sum_uc = 0.0
                for j in range(d_dim):
                    val_c = d[t, j] - (anchors[r_star, j] - b0[j])
                    d_adj_c[j] = val_c if val_c > 0.0 else 0.0
                for j in range(d_dim):
                    pred_c = 0.0
                    for k in range(d_dim):
                        pred_c += w_curr[j, k] * d_adj_c[k]
                    diff_c = d_adj_c[j] - pred_c - tau_peer[j]
                    ucj = (diff_c * r_drift[j]) if diff_c > 0.0 else 0.0
                    u_c[j] = ucj
                    sum_uc += ucj
                    sum_uc2 += ucj * ucj
                l2_c = math.sqrt(sum_uc2 if sum_uc2 > eps else eps)
                if alpha <= 0.0:
                    s_c = l2_c
                else:
                    c_rms_c = l2_c * inv_sqrt_d + eps
                    zc_max = -1e300
                    for j in range(d_dim):
                        zcj = (u_c[j] / c_rms_c) * inv_tau_s
                        z_sal[j] = zcj
                        if zcj > zc_max:
                            zc_max = zcj
                    wc_sum = 0.0
                    wce2_sum = 0.0
                    for j in range(d_dim):
                        wcj = math.exp(z_sal[j] - zc_max)
                        wc_sum += wcj
                        wce2_sum += wcj * u_c[j] * u_c[j]
                    d_sal_c = float(d_dim) * (wce2_sum / wc_sum)
                    s_c = (1.0 - alpha) * l2_c + alpha * math.sqrt(d_sal_c if d_sal_c > eps else eps)

                p_cand = 1.0
                xi_c = s_c / (s_ref if s_ref > eps else eps) - 1.0
                if xi_c > 0.0:
                    if sum_uc2 <= 1e-12:
                        f_act_c = 1.0
                    else:
                        f_act_c = (sum_uc * sum_uc) / (float(max(d_dim, 1)) * sum_uc2 + 1e-12)
                    c_loc_c = 1.0 - f_act_c
                    if c_loc_c > 0.0:
                        p_cand = math.exp(-gamma_olm * c_loc_c * xi_c * xi_c)

                if p_cand > 0.5:
                    g = gamma_reinst * anchor_stab[r_star]
                    one_m_g = 1.0 - g
                    for j in range(d_dim):
                        cap_j = anchor_cap_mult * tau_drift[j]
                        anc_j = anchors[r_star, j]
                        base[j] = one_m_g * base[j] + g * (anc_j if anc_j < cap_j else cap_j)

            # Leaky calm integrator for consolidation
            if p_olm > 0.5 and fast_step_norm < 0.08:
                calm_cnt += 1
            elif p_olm <= 0.3:
                calm_cnt = max(0, calm_cnt - 8)
            else:
                calm_cnt = max(0, calm_cnt - 2)

            if calm_cnt >= stab_steps:
                if d_star < theta_match:
                    one_m_lr = 1.0 - anchor_lr
                    for j in range(d_dim):
                        cap_j = anchor_cap_mult * tau_drift[j]
                        fj = d_fast[j]
                        anchors[r_star, j] = one_m_lr * anchors[r_star, j] + anchor_lr * (fj if fj < cap_j else cap_j)
                    anchor_stab[r_star] = min(1.0, anchor_stab[r_star] + 0.01)
                elif n_act < max_anchors:
                    for j in range(d_dim):
                        cap_j = anchor_cap_mult * tau_drift[j]
                        fj = d_fast[j]
                        anchors[n_act, j] = fj if fj < cap_j else cap_j
                    anchor_stab[n_act] = 0.35
                    n_act += 1
                    calm_cnt = 0

        # 5. Bidirectional self-bounding peer plasticity over eligibility trace blocks
        if use_peer_plasticity:
            stat_rate = one_m_stat * p_olm
            one_m_sr = 1.0 - stat_rate
            for j in range(d_dim):
                aj = d_adj_t[j]
                sm_j = one_m_sr * stat_mean[j] + stat_rate * aj
                stat_mean[j] = sm_j
                diff_j = aj - sm_j
                sv_j = one_m_sr * stat_var[j] + stat_rate * (diff_j * diff_j)
                stat_var[j] = sv_j
                zj = diff_j / math.sqrt(sv_j + 1e-4)
                if zj > 4.0:
                    zj = 4.0
                elif zj < -4.0:
                    zj = -4.0
                et_j = et_decay * e_trace[j] + one_m_et * zj
                e_trace[j] = et_j
                e_buf[blk_pos, j] = et_j
            p_buf[blk_pos] = p_olm
            blk_pos += 1

            if blk_pos == peer_block:
                p_blk = 0.0
                for b in range(peer_block):
                    p_blk += p_buf[b]
                p_blk /= float(peer_block)

                if p_blk > 0.05:
                    inv_blk = 1.0 / float(peer_block)
                    inv_tpos = 1.0 / theta_pos
                    inv_tneg = 1.0 / theta_neg
                    step_p = eta_peer * p_blk
                    step_a = eta_anchor * p_blk
                    for j in range(d_dim):
                        r_sum = 0.0
                        for k in range(d_dim):
                            if j == k:
                                a_curr[j, k] = 0.0
                                continue
                            dot_jk = 0.0
                            for b in range(peer_block):
                                dot_jk += e_buf[b, j] * e_buf[b, k]
                            o_jk = dot_jk * inv_blk
                            if o_jk < 0.0:
                                o_jk = 0.0
                            f_pos = o_jk * inv_tpos
                            if f_pos > 1.0:
                                f_pos = 1.0
                            f_neg = 1.0 - o_jk * inv_tneg
                            if f_neg < 0.0:
                                f_neg = 0.0
                            cur_a = a_curr[j, k]
                            upd = cur_a + step_p * (f_pos * (1.0 - cur_a) - kappa_depress * f_neg * cur_a) + step_a * (
                                a_0[j, k] - cur_a
                            )
                            if upd < 0.0:
                                upd = 0.0
                            elif upd > 1.0:
                                upd = 1.0
                            a_curr[j, k] = upd
                            r_sum += upd
                        if r_sum > 1e-6:
                            inv_rs = 1.0 / r_sum
                            for k in range(d_dim):
                                w_curr[j, k] = a_curr[j, k] * inv_rs
                        else:
                            for k in range(d_dim):
                                w_curr[j, k] = 0.0
                blk_pos = 0

    return scores, a_curr, w_curr, n_act


_btsp_causal_scan = njit(cache=True)(_btsp_causal_scan_impl) if _HAS_NUMBA else _btsp_causal_scan_impl


class BTSPDialPanel:
    """Zero-retraining BTSP-inspired 128-dial panel with OLM gating, peer plasticity, and anchor memory."""

    def __init__(
        self,
        use_olm_brake: bool = True,
        use_peer_plasticity: bool = True,
        use_anchor_memory: bool = True,
        beta: float = 0.985,
        drift_pct: float = 95.0,
        peer_pct: float = 95.0,
        tau_s: float = 0.5,
        alpha: float = 0.5,
        mask_same_coord: bool = False,
        drift_ratio_tol: float = 1.15,
        drift_damp_weight: float = 2.0,
        include_mean_drift: bool | None = None,
        gamma_olm: float = 1.5,
        eta_peer: float = 0.04,
        kappa_depress: float = 0.5,
        eta_anchor: float = 0.01,
        et_decay: float = 0.85,
        stat_decay: float = 0.99,
        peer_block: int = 16,
        theta_pos: float = 1.0,
        theta_neg: float = 0.25,
        max_anchors: int = 6,
        beta_fast: float = 0.80,
        gamma_reinst: float = 0.50,
        stab_steps: int = 80,
        anchor_lr: float = 0.02,
        anchor_cap_mult: float = 1.5,
    ):
        self.use_olm_brake = bool(use_olm_brake)
        self.use_peer_plasticity = bool(use_peer_plasticity)
        self.use_anchor_memory = bool(use_anchor_memory)
        self.beta = float(beta)
        self.drift_pct = float(drift_pct)
        self.peer_pct = float(peer_pct)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.mask_same_coord = bool(mask_same_coord)
        self.drift_ratio_tol = float(drift_ratio_tol)
        self.drift_damp_weight = float(drift_damp_weight)
        self.include_mean_drift = include_mean_drift
        self.gamma_olm = float(gamma_olm)
        self.eta_peer = float(eta_peer)
        self.kappa_depress = float(kappa_depress)
        self.eta_anchor = float(eta_anchor)
        self.et_decay = float(et_decay)
        self.stat_decay = float(stat_decay)
        self.peer_block = max(1, int(peer_block))
        self.theta_pos = float(theta_pos)
        self.theta_neg = float(theta_neg)
        self.max_anchors = max(1, int(max_anchors))
        self.beta_fast = float(beta_fast)
        self.gamma_reinst = float(gamma_reinst)
        self.stab_steps = max(1, int(stab_steps))
        self.anchor_lr = float(anchor_lr)
        self.anchor_cap_mult = float(anchor_cap_mult)

        self.init_mu_: np.ndarray | None = None
        self.tau_drift_: np.ndarray | None = None
        self.r_drift_: np.ndarray | None = None
        self.a_peer_0_: np.ndarray | None = None
        self.w_peer_0_: np.ndarray | None = None
        self.tau_peer_: np.ndarray | None = None
        self.s_ref_: float = 1.0
        self.stat_mean_: np.ndarray | None = None
        self.stat_var_: np.ndarray | None = None
        self.init_anchors_: np.ndarray | None = None
        self.theta_match_: float = 0.25
        self.last_a_peer_: np.ndarray | None = None
        self.last_w_peer_: np.ndarray | None = None
        self.last_n_anchors_: int = 0

    def _expand_dials(self, ew: np.ndarray) -> tuple[np.ndarray, int]:
        """Expand `(N_win, M, D)` residuals into nonnegative monitors and group count."""
        if ew.ndim != 3:
            raise ValueError(f"Expected 3D residual array (N_win, M, D), got shape {ew.shape}.")
        n_win, m_cnt, dim = ew.shape
        add_drift = (m_cnt >= 2) if self.include_mean_drift is None else bool(self.include_mean_drift)
        if add_drift and m_cnt >= 2:
            return build_position_drift_dials(ew).astype(np.float64), m_cnt + 1
        return np.abs(ew).reshape(n_win, m_cnt * dim).astype(np.float64), m_cnt

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "BTSPDialPanel":
        """Fit baseline guards, initial peer matrix, OLM scale, and initial anchors on `(X_sel, X_q)`."""
        a_d, n_groups = self._expand_dials(ref_a_ew)
        b_d, _ = self._expand_dials(ref_b_ew)

        a_floor = group_floored_quantile(a_d, self.drift_pct, num_groups=n_groups)
        b_floor = group_floored_quantile(b_d, self.drift_pct, num_groups=n_groups)
        tau_drift = np.maximum(a_floor, b_floor) + 1e-4

        rms_a = np.sqrt(np.mean(a_d ** 2, axis=0)) + 1e-4
        rms_b = np.sqrt(np.mean(b_d ** 2, axis=0)) + 1e-4
        tol = self.drift_ratio_tol
        r_drift = 1.0 / (
            1.0
            + self.drift_damp_weight
            * (np.maximum(0.0, rms_b / rms_a - tol) ** 2 + np.maximum(0.0, rms_a / rms_b - tol) ** 2)
        )
        init_mu = np.mean(b_d, axis=0)

        d_a_adj = causal_clamped_baseline_shift(a_d, init_mu, tau_drift, beta=self.beta).astype(np.float64)
        d_b_adj = causal_clamped_baseline_shift(b_d, init_mu, tau_drift, beta=self.beta).astype(np.float64)
        ref_adj = np.concatenate([d_a_adj, d_b_adj], axis=0)

        a_peer_0, w_peer_0 = _compute_peer_affinity_and_weights(
            ref_adj, mask_same_coord=self.mask_same_coord, num_groups=n_groups
        )
        peer_res = np.maximum(0.0, ref_adj - (ref_adj @ w_peer_0.T))
        tau_peer = group_floored_quantile(peer_res, self.peer_pct, num_groups=n_groups) + 1e-4

        ref_surprise = np.maximum(0.0, peer_res - tau_peer) * r_drift[None, :]
        ref_scores = scale_normalized_saliency_rms(ref_surprise, tau_s=self.tau_s, alpha=self.alpha)
        s_ref = float(np.percentile(ref_scores, 95.0)) + 1e-4

        stat_mean = np.mean(ref_adj, axis=0)
        stat_var = np.var(ref_adj, axis=0) + 1e-4

        norm_tau = float(np.linalg.norm(tau_drift)) + 1e-6
        anchors = [init_mu.copy()]
        mean_a = np.mean(a_d, axis=0)
        if float(np.linalg.norm(mean_a - init_mu)) / norm_tau > 0.25:
            anchors.append(mean_a.copy())
        init_anchors = np.stack(anchors, axis=0)

        ref_raw = np.concatenate([a_d, b_d], axis=0)
        d_fast = np.minimum(init_mu, tau_drift).copy()
        fast_dists = np.empty(len(ref_raw), dtype=np.float64)
        one_m_fast = 1.0 - self.beta_fast
        for t in range(len(ref_raw)):
            d_fast = self.beta_fast * d_fast + one_m_fast * ref_raw[t]
            fast_dists[t] = float(np.min(np.linalg.norm(init_anchors - d_fast[None, :], axis=1))) / norm_tau
        theta_match = float(np.clip(np.percentile(fast_dists, 90.0), 0.15, 0.60))

        self.init_mu_ = init_mu
        self.tau_drift_ = tau_drift
        self.r_drift_ = r_drift
        self.a_peer_0_ = a_peer_0
        self.w_peer_0_ = w_peer_0
        self.tau_peer_ = tau_peer
        self.s_ref_ = s_ref
        self.stat_mean_ = stat_mean
        self.stat_var_ = stat_var
        self.init_anchors_ = init_anchors
        self.theta_match_ = theta_match
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        """Score a contiguous window stream `(N_win, M, D)` strictly causally."""
        if (
            self.init_mu_ is None
            or self.tau_drift_ is None
            or self.r_drift_ is None
            or self.a_peer_0_ is None
            or self.w_peer_0_ is None
            or self.tau_peer_ is None
            or self.stat_mean_ is None
            or self.stat_var_ is None
            or self.init_anchors_ is None
        ):
            raise RuntimeError("BTSPDialPanel must be fitted before scoring.")

        d, _ = self._expand_dials(ew)
        if len(d) == 0:
            return np.empty(0, dtype=np.float32)

        if not (self.use_olm_brake or self.use_peer_plasticity or self.use_anchor_memory):
            d_adj = causal_clamped_baseline_shift(d, self.init_mu_, self.tau_drift_, beta=self.beta).astype(np.float64)
            peer_diff = d_adj - (d_adj @ self.w_peer_0_.T)
            surprise = np.maximum(0.0, peer_diff - self.tau_peer_) * self.r_drift_[None, :]
            self.last_a_peer_ = self.a_peer_0_.copy()
            self.last_w_peer_ = self.w_peer_0_.copy()
            self.last_n_anchors_ = len(self.init_anchors_)
            return scale_normalized_saliency_rms(surprise, tau_s=self.tau_s, alpha=self.alpha)

        b0 = np.ascontiguousarray(np.minimum(self.init_mu_, self.tau_drift_), dtype=np.float64)
        scores, a_last, w_last, n_act = _btsp_causal_scan(
            np.ascontiguousarray(d, dtype=np.float64),
            b0,
            np.ascontiguousarray(self.tau_drift_, dtype=np.float64),
            np.ascontiguousarray(self.r_drift_, dtype=np.float64),
            np.ascontiguousarray(self.a_peer_0_, dtype=np.float64),
            np.ascontiguousarray(self.w_peer_0_, dtype=np.float64),
            np.ascontiguousarray(self.tau_peer_, dtype=np.float64),
            float(self.s_ref_),
            np.ascontiguousarray(self.stat_mean_, dtype=np.float64),
            np.ascontiguousarray(self.stat_var_, dtype=np.float64),
            np.ascontiguousarray(self.init_anchors_, dtype=np.float64),
            float(self.theta_match_),
            self.use_olm_brake,
            self.use_peer_plasticity,
            self.use_anchor_memory,
            self.beta,
            self.tau_s,
            self.alpha,
            self.gamma_olm,
            self.eta_peer,
            self.kappa_depress,
            self.eta_anchor,
            self.et_decay,
            self.stat_decay,
            self.peer_block,
            self.theta_pos,
            self.theta_neg,
            self.max_anchors,
            self.beta_fast,
            self.gamma_reinst,
            self.stab_steps,
            self.anchor_lr,
            self.anchor_cap_mult,
        )
        self.last_a_peer_ = a_last
        self.last_w_peer_ = w_last
        self.last_n_anchors_ = int(n_act)
        return scores.astype(np.float32)


__all__ = [
    "BTSPDialPanel",
    "olm_localization_brake",
]
