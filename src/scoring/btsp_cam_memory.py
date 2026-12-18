"""BTSP Content-Addressable Memory (Idea A) for cross-window regime discrimination.

Grounded in Wu & Maass (Nat. Commun. 2025) and BTSP-CAM (ICML 2026):
1. Computes a strictly causal behavioral eligibility trace over latent context
   representations and stationarity-gated raw window levels/spreads.
2. Projects the standardized trace via a fixed random Gaussian matrix and applies
   sparse k-Winner-Take-All (k-WTA) activation to form binary codes.
3. Recruits prototypes in one shot whenever top-r prototype distance exceeds
   theta_nov, enforcing Wu & Maass bidirectional synaptic repulsion on colliding
   existing prototypes (overlap >= 0.5 * k_active) to separate regime attractors.
4. Outputs normalized CAM novelty distance d_cam and familiarity gate pi_fam
   in (0, 1] for gating fast-weight plastic updates.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.models.btsp_dual_crosswin import compute_stationarity_gate


@njit(cache=True)
def _causal_ema_trace_numba(x: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal EMA smoothing reset at t=0 of a single block."""
    n_steps, n_dims = x.shape
    out = np.empty((n_steps, n_dims), dtype=np.float32)
    if n_steps == 0:
        return out
    for j in range(n_dims):
        out[0, j] = x[0, j]
    one_minus_a = 1.0 - alpha
    for t in range(1, n_steps):
        for j in range(n_dims):
            out[t, j] = one_minus_a * out[t - 1, j] + alpha * x[t, j]
    return out


@njit(cache=True)
def _btsp_cam_build_and_query_numba(
    codes: np.ndarray,
    w_cam: np.ndarray,
    row_weights: np.ndarray,
    n_proto_init: int,
    k_active: int,
    theta_nov: float,
    top_r: int,
    update: bool,
    max_protos: int = -1,
) -> tuple[np.ndarray, int]:
    """Causal CAM scoring and optional one-shot Wu-Maass prototype recruitment.

    For each step t, distance d_cam[t] is strictly computed against w_cam BEFORE
    deciding whether to recruit codes[t] as a new prototype row.
    """
    n_steps, d_in = codes.shape
    m_mem = w_cam.shape[0]
    m_cap = m_mem if max_protos <= 0 or max_protos > m_mem else max_protos
    d_cam = np.empty(n_steps, dtype=np.float32)
    n_proto = n_proto_init
    repel_thresh = max(1, k_active // 2)
    dists_buf = np.empty(m_mem, dtype=np.float32)
    colliding_cols = np.empty(d_in, dtype=np.int32)

    for t in range(n_steps):
        if n_proto == 0:
            dist_val = np.float32(1.0)
        else:
            for m in range(n_proto):
                overlap = 0
                for j in range(d_in):
                    if codes[t, j] > 0 and w_cam[m, j] > 0:
                        overlap += 1
                denom = float(k_active + row_weights[m])
                sq_dist = float(k_active + row_weights[m] - 2 * overlap) / denom
                if sq_dist < 0.0:
                    sq_dist = 0.0
                dists_buf[m] = np.float32(np.sqrt(sq_dist))

            r_eff = top_r if n_proto >= top_r else n_proto
            # Partial selection sort for top-r smallest squared distances.
            for idx in range(r_eff):
                best = idx
                best_val = dists_buf[idx]
                for m in range(idx + 1, n_proto):
                    if dists_buf[m] < best_val:
                        best = m
                        best_val = dists_buf[m]
                if best != idx:
                    tmp = dists_buf[idx]
                    dists_buf[idx] = dists_buf[best]
                    dists_buf[best] = tmp
            sq_sum = 0.0
            for idx in range(r_eff):
                sq_sum += float(dists_buf[idx]) * float(dists_buf[idx])
            dist_val = np.float32(np.sqrt(sq_sum / float(r_eff)))

        d_cam[t] = dist_val

        if update and dist_val > theta_nov and n_proto < m_cap:
            # Wu & Maass bidirectional repulsion on existing colliding prototypes.
            for m in range(n_proto):
                n_col = 0
                for j in range(d_in):
                    if codes[t, j] > 0 and w_cam[m, j] > 0:
                        colliding_cols[n_col] = j
                        n_col += 1
                if n_col >= repel_thresh:
                    # Clear half of the colliding bits on the older prototype.
                    for c_idx in range(0, n_col, 2):
                        col = colliding_cols[c_idx]
                        if w_cam[m, col] > 0:
                            w_cam[m, col] = 0
                            row_weights[m] -= 1

            w_sum = 0
            for j in range(d_in):
                val = codes[t, j]
                w_cam[n_proto, j] = val
                if val > 0:
                    w_sum += 1
            row_weights[n_proto] = w_sum
            n_proto += 1

    return d_cam, n_proto


def _kwta_binary_codes(proj: np.ndarray, k_active: int) -> np.ndarray:
    """Convert dense projected vectors (N, d_in) into exact k-hot uint8 codes."""
    n_steps, d_in = proj.shape
    k_eff = min(k_active, d_in)
    codes = np.zeros((n_steps, d_in), dtype=np.uint8)
    if n_steps == 0 or k_eff == 0:
        return codes
    if k_eff == d_in:
        codes[:] = 1
        return codes
    top_idx = np.argpartition(proj, d_in - k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(n_steps)[:, None]
    codes[rows, top_idx] = 1
    return codes


def _extract_level_features(wins: np.ndarray, context_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-window recent level means and log-std from wins[:, C:, :]."""
    recent = wins[:, context_len:, :].astype(np.float32, copy=False)
    mu = recent.mean(axis=1)
    sd = np.log1p(recent.std(axis=1))
    return mu.astype(np.float32, copy=False), sd.astype(np.float32, copy=False)


class BTSPContentAddressableMemory:
    """Sparse binary k-WTA Content-Addressable Memory with Wu-Maass repulsion."""

    def __init__(
        self,
        context_len: int = 256,
        d_in: int = 256,
        k_active: int = 26,
        m_mem: int = 512,
        theta_nov: float = 0.60,
        top_r: int = 3,
        tau_et: float = 64.0,
        rff_omega: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.context_len = int(context_len)
        self.d_in = int(d_in)
        self.k_active = int(k_active)
        self.m_mem = int(m_mem)
        self.theta_nov = float(theta_nov)
        self.top_r = int(top_r)
        self.tau_et = float(tau_et)
        self.rff_omega = float(rff_omega)
        self.seed = int(seed)

        self.g_: np.ndarray | None = None
        self.v_mean_: np.ndarray | None = None
        self.v_std_: np.ndarray | None = None
        self.proj_: np.ndarray | None = None
        self.phi_: np.ndarray | None = None
        self.w_cam_: np.ndarray | None = None
        self.row_weights_: np.ndarray | None = None
        self.n_proto_: int = 0
        self.w_cam_gate_: float = 1.0
        self.tau_fam_: float = 1.0
        self.base_cam_: float = 0.0
        self.scale_cam_: float = 0.1
        self.spread_cam_: float = 0.05

    def _raw_behavioral_features(
        self, z_ctx: np.ndarray, wins: np.ndarray, step: int
    ) -> np.ndarray:
        """Build causal behavioral trace over stationarity-gated window level means."""
        _ = z_ctx  # Kept in signature for API parity; RFF operates on slow level cues.
        if not np.any(self.g_ > 0.0):
            return np.zeros((len(wins), 1), dtype=np.float32)
        mu, _ = _extract_level_features(wins, self.context_len)
        g = self.g_[None, :]
        raw = (g * (6.0 * np.tanh(mu / 6.0))).astype(np.float32, copy=False)
        alpha = float(1.0 - np.exp(-float(step) / self.tau_et))
        return _causal_ema_trace_numba(raw, alpha)

    def _encode_trace(self, trace: np.ndarray) -> np.ndarray:
        """Project behavioral trace through Random Fourier Features and k-WTA."""
        normed = (trace - self.v_mean_[None, :]) / self.v_std_[None, :]
        proj = np.cos(self.rff_omega * (normed @ self.proj_) + self.phi_).astype(
            np.float32, copy=False
        )
        return _kwta_binary_codes(proj, self.k_active)

    def _encode(self, z_ctx: np.ndarray, wins: np.ndarray, step: int) -> np.ndarray:
        """Compute k-WTA binary CAM addresses strictly causally for one block."""
        trace = self._raw_behavioral_features(z_ctx, wins, step=step)
        return self._encode_trace(trace)

    def fit(
        self,
        z_tr: np.ndarray,
        tr_wins: np.ndarray,
        z_sel: np.ndarray,
        sel_wins: np.ndarray,
        z_q: np.ndarray,
        q_wins: np.ndarray,
        tr_step: int = 16,
    ) -> "BTSPContentAddressableMemory":
        """Fit feature standardization on X_fit, gate on drift, consolidate on sel/q."""
        tr_mu, _ = _extract_level_features(tr_wins, self.context_len)
        sel_mu, _ = _extract_level_features(sel_wins, self.context_len)
        q_mu, _ = _extract_level_features(q_wins, self.context_len)
        self.g_ = compute_stationarity_gate(tr_mu, sel_mu, q_mu).astype(np.float32)

        tr_trace = self._raw_behavioral_features(z_tr, tr_wins, step=tr_step)
        self.v_mean_ = tr_trace.mean(axis=0).astype(np.float32)
        v_std = tr_trace.std(axis=0).astype(np.float32)
        self.v_std_ = np.maximum(v_std, 1e-4).astype(np.float32)

        d_raw = tr_trace.shape[1]
        rng = np.random.default_rng(self.seed)
        proj = rng.normal(0.0, 1.0 / np.sqrt(float(max(1, d_raw))), size=(d_raw, self.d_in))
        self.proj_ = proj.astype(np.float32)
        self.phi_ = rng.uniform(0.0, 2.0 * np.pi, size=(1, self.d_in)).astype(np.float32)

        if not np.any(self.g_ > 0.0):
            self.w_cam_ = np.zeros((self.m_mem, self.d_in), dtype=np.uint8)
            self.row_weights_ = np.zeros(self.m_mem, dtype=np.int32)
            self.n_proto_ = 0
            self.w_cam_gate_ = 0.0
            self.base_cam_ = 1.0
            self.tau_fam_ = 1.0
            self.scale_cam_ = 0.05
            self.spread_cam_ = 0.05
            return self

        tr_codes = self._encode_trace(tr_trace)
        sel_codes = self._encode(z_sel, sel_wins, step=1)
        q_codes = self._encode(z_q, q_wins, step=1)

        # Stage 1: fit-only CAM capped at m_mem // 2 so sel/q consolidation retains headroom.
        fit_cap = max(1, self.m_mem // 2)
        w_fit = np.zeros((self.m_mem, self.d_in), dtype=np.uint8)
        rw_fit = np.zeros(self.m_mem, dtype=np.int32)
        _, n_fit = _btsp_cam_build_and_query_numba(
            tr_codes, w_fit, rw_fit, 0, self.k_active, self.theta_nov, self.top_r, True, fit_cap
        )
        d_sel_fit, _ = _btsp_cam_build_and_query_numba(
            sel_codes, w_fit, rw_fit, n_fit, self.k_active, self.theta_nov, self.top_r, False
        )
        d_q_fit, _ = _btsp_cam_build_and_query_numba(
            q_codes, w_fit, rw_fit, n_fit, self.k_active, self.theta_nov, self.top_r, False
        )
        p90_sel = float(np.percentile(d_sel_fit, 90))
        p90_q = float(np.percentile(d_q_fit, 90))
        r_drift = max((p90_q + 0.20) / (p90_sel + 0.20), (p90_sel + 0.20) / (p90_q + 0.20))
        sat_gate = 0.0 if n_fit >= int(0.95 * fit_cap) else 1.0
        self.w_cam_gate_ = float(
            sat_gate * np.clip(1.0 - max(0.0, r_drift - 1.25) / 0.75, 0.0, 1.0)
        )

        # Stage 2: one-shot consolidation over nominal (X_sel, X_q), strictly never cal/test.
        _, n_after_sel = _btsp_cam_build_and_query_numba(
            sel_codes, w_fit, rw_fit, n_fit, self.k_active, self.theta_nov, self.top_r, True, self.m_mem
        )
        _, n_total = _btsp_cam_build_and_query_numba(
            q_codes, w_fit, rw_fit, n_after_sel, self.k_active, self.theta_nov, self.top_r, True, self.m_mem
        )
        self.w_cam_ = w_fit
        self.row_weights_ = rw_fit
        self.n_proto_ = int(n_total)

        # Stage 3: calibrate familiarity threshold and p95 tail-excess baseline on sel/q.
        d_sel_cons, _ = _btsp_cam_build_and_query_numba(
            sel_codes, self.w_cam_, self.row_weights_, self.n_proto_,
            self.k_active, self.theta_nov, self.top_r, False,
        )
        d_q_cons, _ = _btsp_cam_build_and_query_numba(
            q_codes, self.w_cam_, self.row_weights_, self.n_proto_,
            self.k_active, self.theta_nov, self.top_r, False,
        )
        d_ref = np.concatenate([d_sel_cons, d_q_cons], axis=0)
        p50 = float(np.percentile(d_ref, 50))
        p95 = float(np.percentile(d_ref, 95))
        p99 = float(np.percentile(d_ref, 99))
        self.base_cam_ = p95
        self.tau_fam_ = max(p95, p50 + 0.05)
        self.scale_cam_ = max(p99 - p50, 0.05)
        self.spread_cam_ = max(self.tau_fam_ - p50, 0.05)
        return self

    def score_block(
        self, z_ctx: np.ndarray, wins: np.ndarray, step: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal scoring of a single block.

        Returns (d_cam_norm, pi_fam) where d_cam_norm is (N,) gated normalized
        CAM novelty distance and pi_fam is (N,) familiarity gate in (0, 1].
        """
        if self.w_cam_ is None:
            raise RuntimeError("BTSPContentAddressableMemory must be fit before calling score_block.")
        n_steps = z_ctx.shape[0]
        if n_steps == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty

        codes = self._encode(z_ctx, wins, step=step)
        d_raw, _ = _btsp_cam_build_and_query_numba(
            codes, self.w_cam_, self.row_weights_, self.n_proto_,
            self.k_active, self.theta_nov, self.top_r, False,
        )
        d_norm = (
            self.w_cam_gate_
            * np.maximum(0.0, d_raw - self.base_cam_)
            / self.scale_cam_
        ).astype(np.float32)
        excess = np.maximum(0.0, d_raw - self.tau_fam_) / self.spread_cam_
        pi_fam = np.exp(-4.0 * (excess * excess)).astype(np.float32)
        return d_norm, pi_fam
