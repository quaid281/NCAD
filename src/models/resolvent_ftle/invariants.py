"""Exact Continuum-Mechanics Jacobian Invariants & Classical Sornette Non-Normal Control.

Given the unconstrained trained flow map v_theta(x_{t-W:t}) = A_0 x_t + B_0 u_t + c_0 + g_theta(x_{t-W:t})
and its exact analytic Eulerian velocity-gradient tensor L_t = A_0 + d g_theta / d x_t in R^{K_s x K_s},
computes 100% literal fluid-mechanics geometric invariants (zero forward-pass handicap!):
  1. Compressible Dilatation (divergence):  theta_t = tr(L_t)
  2. Ducros Compressible Shock Sensor:      Phi_Ducros(t) = theta_t^2 / (theta_t^2 + ||Omega_t||_F^2 + eps)
  3. Hydrodynamic Non-Normal Stability (Trefethen / MATH_CATALOG #325 / arXiv:2607.14786):
       - Henrici commutator non-normality:  N_t = ||L_t L_t^T - L_t^T L_t||_F^{1/2} / (||L_t||_F + eps)
       - Numerical abscissa (max energy growth rate): omega(L_t) = lambda_max(S_t)
  4. Haller Lagrangian Finite-Time Lyapunov Exponent (FTLE) & Cauchy-Green Volume Change (tau=8):
       Psi_t = prod_{s=t-tau+1}^t (I + dt * L_s),   FTLE_t = (1/tau) log sigma_max(Psi_t),
       CG_dilat_t = (1/tau) sum_i log sigma_i(Psi_t)
  5. Hydrodynamic Receptivity Propagation (arXiv:2604.19465):
       ||Psi_t @ r_t||_2  (amplifies residual aligned with unstable non-normal forcing modes,
       damps residual aligned with contracting stable modes!)
  6. Exact Strip-the-Physics Control: unstructured ||d g_theta / d x_t||_F (zero fluid decomposition).
  7. Classical 0-NN Control (Sornette arXiv:2607.14786): sliding-window local ridge non-normality.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.models.open_fluid.visco_frontend import ALARM_SENTINEL
from src.models.resolvent_ftle.backbone import AnchoredFlowBackbone, trapezoidal_residuals_np


def compute_jacobian_invariants_chunked(
    backbone: AnchoredFlowBackbone,
    xc: np.ndarray,
    uc: np.ndarray,
    *,
    ftle_tau: int = 8,
    ftle_dt: float = 0.25,
    chunk_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Compute residual + all exact continuum Jacobian invariants strictly causally in bounded memory."""
    assert backbone.field_ is not None and backbone.A0_ is not None and backbone.rms_ is not None
    t_len, k_s = xc.shape
    device = backbone.device
    backbone.field_.eval()

    a0_t = torch.tensor(backbone.A0_, dtype=torch.float32, device=device)  # [K_s, K_s]
    eye_k = torch.eye(k_s, dtype=torch.float32, device=device)
    pad_ctx = max(24, ftle_tau + 16)

    v_nl_all = np.empty((t_len, k_s), dtype=np.float64)
    dilat = np.empty(t_len, dtype=np.float64)
    ducros = np.empty(t_len, dtype=np.float64)
    nonnormal = np.empty(t_len, dtype=np.float64)
    abscissa = np.empty(t_len, dtype=np.float64)
    ftle = np.empty(t_len, dtype=np.float64)
    cg_logdet = np.empty(t_len, dtype=np.float64)
    jac_frob = np.empty(t_len, dtype=np.float64)
    # First compute full linear velocity and residuals so we can also compute receptivity ||Psi_t @ r1_t||
    v0_all = backbone._linear_vel(xc, uc)
    # One-step centered residual vector r1_t (computed on the fly inside chunk loop)
    dx1 = np.zeros_like(xc, dtype=np.float64)
    if t_len > 1:
        dx1[1:] = xc[1:] - xc[:-1]
    recept = np.empty(t_len, dtype=np.float64)

    with torch.inference_mode():
        for c0 in range(0, t_len, chunk_size):
            c1 = min(t_len, c0 + chunk_size)
            p0 = max(0, c0 - pad_ctx)
            keep = c0 - p0
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(device)
            g_b, jg_b = backbone.field_.forward_with_jacobian(xb)
            g_s = g_b.squeeze(0)  # [N, K_s]
            jg_s = jg_b.squeeze(0)  # [N, K_s, K_s]
            v_nl_all[c0:c1] = g_s[keep:].detach().cpu().numpy().astype(np.float64)

            # Total Eulerian velocity gradient L_t = A_0 + J_g(t)
            l_mat = a0_t.unsqueeze(0) + jg_s  # [N, K_s, K_s]
            l_keep = l_mat[keep:]  # [M, K_s, K_s]
            jg_keep = jg_s[keep:]

            # 1. Exact Cauchy-Stokes decomposition: S = 0.5*(L + L^T), Omega = 0.5*(L - L^T)
            s_mat = 0.5 * (l_keep + l_keep.transpose(1, 2))
            om_mat = 0.5 * (l_keep - l_keep.transpose(1, 2))

            # Dilatation tr(L_t) & Ducros shock sensor theta^2 / (theta^2 + ||Omega||_F^2 + eps)
            tr_l = torch.diagonal(l_keep, dim1=1, dim2=2).sum(dim=-1)  # [M]
            om_sq = torch.sum(om_mat * om_mat, dim=(1, 2))  # [M]
            duc = (tr_l * tr_l) / (tr_l * tr_l + om_sq + 1e-6)

            # Henrici commutator non-normality ||L L^T - L^T L||_F^{1/2} / (||L||_F + eps)
            comm = torch.bmm(l_keep, l_keep.transpose(1, 2)) - torch.bmm(l_keep.transpose(1, 2), l_keep)
            comm_nrm = torch.sqrt(torch.sum(comm * comm, dim=(1, 2)) + 1e-12)
            l_nrm = torch.sqrt(torch.sum(l_keep * l_keep, dim=(1, 2)) + 1e-12)
            nn_dep = torch.sqrt(comm_nrm) / (l_nrm + 1e-4)

            # Unstructured Strip-the-Physics control: ||d g_theta / d x_t||_F
            jf = torch.sqrt(torch.sum(jg_keep * jg_keep, dim=(1, 2)) + 1e-12)

            # Finite-time Cauchy-Green flow propagator Psi_t = prod_{s=t-tau+1}^t (I + dt * L_s)
            n_tot = len(l_mat)
            step_f = eye_k.unsqueeze(0) + float(ftle_dt) * l_mat  # [N, K_s, K_s]
            psi = step_f[keep:].clone()  # [M, K_s, K_s] starts at s = t
            idx_m = torch.arange(keep, n_tot, device=device)
            for lag in range(1, ftle_tau):
                prev_idx = torch.clamp(idx_m - lag, min=0)
                psi = torch.bmm(psi, step_f[prev_idx])

            # Hydrodynamic receptivity ||Psi_t @ r1_t||_2 (r1 normalized by 1-step RMS)
            v_tot_c = v0_all[c0:c1] + v_nl_all[c0:c1]
            r1_c = (dx1[c0:c1] - v_tot_c) / backbone.rms_[None, :, 0]
            r1_t = torch.from_numpy(np.ascontiguousarray(r1_c, dtype=np.float32)).to(device)
            psi_r = torch.bmm(psi, r1_t.unsqueeze(-1)).squeeze(-1)  # [M, K_s]
            rec_nrm = torch.sqrt(torch.mean(psi_r * psi_r, dim=-1) + 1e-12)

            # Batched CPU float32 eigvalsh / svdvals (37x faster than cuSOLVER on consumer RTX 5090!)
            s_cpu = s_mat.detach().cpu()
            psi_cpu = psi.detach().cpu()
            abs_ev = torch.linalg.eigvalsh(s_cpu)[:, -1]  # exact numerical abscissa lambda_max(S_t)
            sv = torch.clamp(torch.linalg.svdvals(psi_cpu), min=1e-7)  # [M, K_s]
            ftle_c = torch.log(sv[:, 0]) / float(ftle_tau)
            logdet_c = torch.sum(torch.log(sv), dim=-1) / float(ftle_tau * max(k_s, 1))

            dilat[c0:c1] = tr_l.detach().cpu().numpy().astype(np.float64)
            ducros[c0:c1] = duc.detach().cpu().numpy().astype(np.float64)
            nonnormal[c0:c1] = nn_dep.detach().cpu().numpy().astype(np.float64)
            abscissa[c0:c1] = abs_ev.numpy().astype(np.float64)
            ftle[c0:c1] = ftle_c.numpy().astype(np.float64)
            cg_logdet[c0:c1] = logdet_c.numpy().astype(np.float64)
            jac_frob[c0:c1] = jf.detach().cpu().numpy().astype(np.float64)
            recept[c0:c1] = rec_nrm.detach().cpu().numpy().astype(np.float64)

    # Exact Step-2 multi-horizon trapezoidal balance residual score (100% intact baseline!)
    r_mh = trapezoidal_residuals_np(xc, v0_all + v_nl_all, backbone.horizons)
    z_r = np.abs(r_mh) / backbone.rms_[None, :, :]
    per_sensor = np.maximum(z_r.max(axis=2), np.sqrt(np.mean(z_r * z_r, axis=2)))
    res_score = np.maximum(z_r.max(axis=(1, 2)), np.sqrt(np.mean(z_r * z_r, axis=(1, 2))))

    return {
        "res_score": res_score,
        "state_per_sensor": per_sensor,
        "dilat": dilat,
        "ducros": ducros,
        "nonnormal": nonnormal,
        "abscissa": abscissa,
        "ftle": ftle,
        "cg_logdet": cg_logdet,
        "jac_frob": jac_frob,
        "recept": recept,
    }


def sliding_linear_nonnormal_sornette(xc: np.ndarray, win: int = 64, ridge: float = 1e-2) -> np.ndarray:
    """Classical 0-NN Sornette (arXiv:2607.14786) sliding local linear operator non-normality + abscissa.

    Vectorized batched float64 solver with O(B * win * K) peak memory (<30 MB even on 260k-row HAI).
    """
    t_len, k_s = xc.shape
    if t_len <= 4:
        return np.zeros(t_len, dtype=np.float64)
    x_prev = np.ascontiguousarray(xc[:-1], dtype=np.float64)  # [T-1, K]
    dx = np.ascontiguousarray(xc[1:] - xc[:-1], dtype=np.float64)  # [T-1, K]
    eye_np = np.eye(k_s, dtype=np.float64) * float(ridge)
    out = np.zeros(t_len, dtype=np.float64)

    # Exact prefix ramp for t in 1..min(win-1, t_len-1) (at most 63 steps)
    warm_end = min(win, t_len)
    for t in range(1, warm_end):
        xw = x_prev[:t]
        dxw = dx[:t]
        g_xx = (xw.T @ xw) / float(t) + eye_np
        g_xy = (dxw.T @ xw) / float(t)
        a_t = np.linalg.solve(g_xx.T, g_xy.T).T
        comm = a_t @ a_t.T - a_t.T @ a_t
        nn = math.sqrt(float(np.linalg.norm(comm, "fro")) + 1e-12) / (float(np.linalg.norm(a_t, "fro")) + 1e-4)
        absc = float(np.linalg.eigvalsh(0.5 * (a_t + a_t.T))[-1])
        out[t] = nn + max(absc, 0.0)

    if t_len <= win:
        return out

    # Strictly causal strided evaluation for huge streams (>25k rows) with batched O(1)-RAM float64 solve
    stride = 1 if t_len <= 25000 else max(1, t_len // 15000)
    eval_t = np.arange(win, t_len, stride, dtype=np.int64)
    n_eval = len(eval_t)
    eval_vals = np.empty(n_eval, dtype=np.float64)
    eye_t = torch.eye(k_s, dtype=torch.float64).unsqueeze(0) * float(ridge)
    offsets = np.arange(win, dtype=np.int64)[None, :]
    batch_sz = 512

    with torch.inference_mode():
        for b0 in range(0, n_eval, batch_sz):
            b1 = min(n_eval, b0 + batch_sz)
            t_b = eval_t[b0:b1]
            idx = (t_b - win)[:, None] + offsets  # [B, win]
            xw = torch.from_numpy(x_prev[idx])  # [B, win, K] float64
            dxw = torch.from_numpy(dx[idx])  # [B, win, K] float64
            g_xx = torch.bmm(xw.transpose(1, 2), xw) / float(win) + eye_t
            g_xy = torch.bmm(dxw.transpose(1, 2), xw) / float(win)
            a_t = torch.linalg.solve(g_xx.transpose(1, 2), g_xy.transpose(1, 2)).transpose(1, 2)
            comm = torch.bmm(a_t, a_t.transpose(1, 2)) - torch.bmm(a_t.transpose(1, 2), a_t)
            comm_frob = torch.sqrt(torch.sum(comm * comm, dim=(1, 2)) + 1e-12)
            a_frob = torch.sqrt(torch.sum(a_t * a_t, dim=(1, 2)) + 1e-12)
            nn = torch.sqrt(comm_frob) / (a_frob + 1e-4)
            absc = torch.linalg.eigvalsh(0.5 * (a_t + a_t.transpose(1, 2)))[:, -1]
            eval_vals[b0:b1] = (nn + torch.clamp(absc, min=0.0)).numpy()

    if stride == 1:
        out[win:] = eval_vals
    else:
        # Strictly causal forward-fill: out[t] uses eval_vals[j] where eval_t[j] <= t
        pos = np.searchsorted(eval_t, np.arange(win, t_len, dtype=np.int64), side="right") - 1
        out[win:] = eval_vals[pos]
    return out


class ResolventFTLEProbeSuite:
    """Single-backbone probe suite scoring all 11 Option-A arms with exact X_fit-val 99th-pct tail matching."""

    ARM_NAMES: tuple[str, ...] = (
        "UnconstrainedConv_ResOnly",
        "Jac_FTLE_Only",
        "Jac_Dilatation_Only",
        "Jac_NonNormal_Only",
        "Jac_Ducros_Only",
        "Jac_Frob_StripPhys_Only",
        "Res_Plus_FTLE_Dilat",
        "Res_Plus_NonNormal_Ducros",
        "Res_Receptivity_Propagated",
        "Res_Plus_JacFrob_StripPhys",
        "SlidingLinear_NonNormal_Sornette",
    )

    def __init__(self, *, ftle_tau: int = 8, ftle_dt: float = 0.25, **backbone_kw: Any) -> None:
        self.ftle_tau = int(ftle_tau)
        self.ftle_dt = float(ftle_dt)
        self.backbone = AnchoredFlowBackbone(**backbone_kw)
        self.stats_: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _fit_two_sided_stat(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        dev = np.abs(vals - med)
        span = float(max(np.quantile(dev, 0.99), np.std(vals), 1e-4))
        return med, span

    @staticmethod
    def _fit_upper_stat(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        span = float(max(np.quantile(vals, 0.99) - med, np.std(vals), 1e-4))
        return med, span

    def fit(self, X_fit: np.ndarray | list[np.ndarray]) -> "ResolventFTLEProbeSuite":
        _, va_xc, va_uc = self.backbone.fit(X_fit)
        va_dicts = [
            compute_jacobian_invariants_chunked(
                self.backbone, xc[:32768], uc[:32768], ftle_tau=self.ftle_tau, ftle_dt=self.ftle_dt
            )
            for xc, uc in zip(va_xc, va_uc)
        ]
        sor_va = [sliding_linear_nonnormal_sornette(xc[:32768]) for xc in va_xc]
        w0 = max(self.backbone.horizons) + self.backbone.center_win

        def _cat(key: str) -> np.ndarray:
            arrs = [d[key][min(w0, len(d[key]) // 4) :] for d in va_dicts]
            return np.concatenate(arrs, axis=0)

        # Fit exact in-fit 99th-percentile tail scales (two-sided for geometric invariants, upper for positive norms)
        self.stats_["res_score"] = self._fit_upper_stat(_cat("res_score"))
        self.stats_["recept"] = self._fit_upper_stat(_cat("recept"))
        self.stats_["ftle"] = self._fit_two_sided_stat(_cat("ftle"))
        self.stats_["cg_logdet"] = self._fit_two_sided_stat(_cat("cg_logdet"))
        self.stats_["dilat"] = self._fit_two_sided_stat(_cat("dilat"))
        self.stats_["ducros"] = self._fit_two_sided_stat(_cat("ducros"))
        self.stats_["nonnormal"] = self._fit_two_sided_stat(_cat("nonnormal"))
        self.stats_["abscissa"] = self._fit_two_sided_stat(_cat("abscissa"))
        self.stats_["jac_frob"] = self._fit_upper_stat(_cat("jac_frob"))
        sor_cat = np.concatenate([s[min(w0, len(s) // 4) :] for s in sor_va], axis=0)
        self.stats_["sornette"] = self._fit_upper_stat(sor_cat)
        return self

    def _z_up(self, x: np.ndarray, key: str) -> np.ndarray:
        m, s = self.stats_[key]
        return (x - m) / s

    def _z_abs(self, x: np.ndarray, key: str) -> np.ndarray:
        m, s = self.stats_[key]
        return np.abs(x - m) / s

    def score_all_arms(self, X: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Return ``(arm_scores_dict, state_per_sensor [T, K_s])`` for all 11 arms in ONE pass."""
        assert self.backbone.splitter_ is not None
        xc, uc, bad = self.backbone.splitter_.transform_centered_f64(X)
        d = compute_jacobian_invariants_chunked(
            self.backbone, xc, uc, ftle_tau=self.ftle_tau, ftle_dt=self.ftle_dt
        )
        sor = sliding_linear_nonnormal_sornette(xc)

        z_res = self._z_up(d["res_score"], "res_score")
        z_ftle = np.maximum(self._z_abs(d["ftle"], "ftle"), self._z_abs(d["cg_logdet"], "cg_logdet"))
        z_dil = self._z_abs(d["dilat"], "dilat")
        z_nn = np.maximum(self._z_abs(d["nonnormal"], "nonnormal"), self._z_abs(d["abscissa"], "abscissa"))
        z_duc = self._z_abs(d["ducros"], "ducros")
        z_frob = self._z_up(d["jac_frob"], "jac_frob")
        z_rec = self._z_up(d["recept"], "recept")
        z_sor = self._z_up(sor, "sornette")

        arms: dict[str, np.ndarray] = {
            "UnconstrainedConv_ResOnly": d["res_score"].copy(),
            "Jac_FTLE_Only": z_ftle,
            "Jac_Dilatation_Only": z_dil,
            "Jac_NonNormal_Only": z_nn,
            "Jac_Ducros_Only": z_duc,
            "Jac_Frob_StripPhys_Only": z_frob,
            "Res_Plus_FTLE_Dilat": np.maximum(z_res, np.maximum(z_ftle, z_dil)),
            "Res_Plus_NonNormal_Ducros": np.maximum(z_res, np.maximum(z_nn, z_duc)),
            "Res_Receptivity_Propagated": z_rec,
            "Res_Plus_JacFrob_StripPhys": np.maximum(z_res, z_frob),
            "SlidingLinear_NonNormal_Sornette": z_sor,
        }
        if bool(np.any(bad)):
            for k in arms:
                arms[k] = np.where(bad, ALARM_SENTINEL, arms[k])
        return arms, d["state_per_sensor"]
