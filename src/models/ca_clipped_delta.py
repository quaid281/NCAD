"""Clipped delta-rule fast-weight update inside the full Cell-Autonomous NeuralBTSP circuit.

Provides both a pure PyTorch float64-capable reference rollout (for exact autograd gradient
verification) and a fast Numba forward + reverse-mode BPTT engine matching ``CA_Full`` in
``scripts/run_tnnls_r2_ca_isolation.py`` in every detail except replacing the Milstein-Magee
convex update ``((1-rho)*v + w_max*drv) / (1 + |drv|)`` with the clipped linear delta rule:

    v_new = clip((1 - rho) * v_old + drive_scale * drv, -w_max, w_max)

Setting ``drive_scale = w_max`` matches the small-update gain of the Milstein-Magee rule
(main control); setting ``drive_scale = 1.0`` tests the unscaled clipped delta rule.
"""

from __future__ import annotations

import time
from typing import Any

from numba import njit, prange
import numpy as np
import torch
import torch.nn.functional as F

from src.models.neural_btsp import TwoPopNeuralBTSPModel


@njit(cache=True)
def _sig_clamp(z: float) -> float:
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


@njit(cache=True)
def _clip_val(u: float, w_max: float) -> float:
    return w_max if u > w_max else (-w_max if u < -w_max else u)


@njit(cache=True)
def _clip_adj(
    adj_out: float, u_raw: float, v_old: float, w_max: float, one_m_rho: float, drive_scale: float
) -> tuple[float, float, float]:
    """Exact reverse-mode adjoint of ``clip(one_m_rho * v_old + drive_scale * drv, -w_max, w_max)``.

    Matches PyTorch ``torch.clamp`` subgradient convention: derivative is 1 on ``[-w_max, w_max]``
    and 0 strictly outside.
    """
    if u_raw > w_max or u_raw < -w_max:
        return 0.0, 0.0, 0.0
    return adj_out * one_m_rho, adj_out * drive_scale, -adj_out * v_old


def ca_clipped_delta_rollout_torch(
    y_ec3: torch.Tensor,
    y_base: torch.Tensor,
    phi_all: torch.Tensor,
    lam_d: torch.Tensor,
    lam_p: torch.Tensor,
    lam_e: torch.Tensor,
    eta: torch.Tensor,
    theta: torch.Tensor,
    rho: torch.Tensor,
    w_max: float,
    drive_scale: float,
    warm: int = 0,
    per_ch_theta: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference rollout for exact autograd verification and unit tests."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[3]
    dev, dtp = y_ec3.device, y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    w_pl = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    b_pl = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)

    d_eff_list, vd_list, d_pl_list = [], [], []
    loss_terms = []
    lam_d_b, lam_e_b = lam_d.view(1, k_ch), lam_e.view(1, 1, d_ca3)
    eta_b = eta.view(1, k_ch) if eta.ndim == 1 and eta.numel() == k_ch else eta.view(1, 1).expand(1, k_ch)
    theta_b = theta.view(1, k_ch) if per_ch_theta else theta.view(1, 1)
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_st = y_ec3[:, t, :] - y_base[:, t, :]
        d_pl = d_st - (torch.sum(w_pl * phi_t, dim=-1) + b_pl)
        if t >= warm:
            loss_terms.append(torch.mean(d_pl * d_pl))

        mg = torch.sigmoid(torch.clamp(6.0 * (d_st * d_st - d_pl * d_pl), -40.0, 40.0))
        d_eff = (1.0 - mg) * d_st + mg * d_pl
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff
        d_eff_list.append(d_eff)
        vd_list.append(vd)
        d_pl_list.append(d_pl)

        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t
        if t > 4:
            if per_ch_theta:
                vm = torch.sqrt(vd * vd + 1e-6)
                gp = torch.sigmoid(torch.clamp(4.0 * (vm - theta_b), -40.0, 40.0))
            else:
                vm = torch.sqrt(torch.mean(vd * vd, dim=-1, keepdim=True) + 1e-6)
                gp = torch.sigmoid(torch.clamp(4.0 * (vm - theta_b), -40.0, 40.0))
            q = lam_p * q + one_m_p * (gp * d_pl)
            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drv_w = eta_b.unsqueeze(-1) * (q.unsqueeze(-1) * e) / e_sq
            w_pl = torch.clamp(one_m_rho * w_pl + drive_scale * drv_w, -w_max, w_max)
            drv_b = eta_b * q / e_sq.squeeze(-1)
            b_pl = torch.clamp(one_m_rho * b_pl + drive_scale * drv_b, -w_max, w_max)

    loss = torch.stack(loss_terms).mean() if loss_terms else y_ec3.new_zeros(())
    max_w = torch.maximum(w_pl.abs().max(), b_pl.abs().max())
    return loss, torch.stack(d_eff_list, dim=1), torch.stack(vd_list, dim=1), torch.stack(d_pl_list, dim=1), max_w


@njit(parallel=True, cache=True)
def ca_clipped_delta_bptt_numba(
    y_ec3: np.ndarray,
    y_base: np.ndarray,
    phi_all: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: np.ndarray,
    theta: np.ndarray,
    rho: float,
    w_max: float,
    drive_scale: float,
    warm: int,
    per_ch_theta: bool = True,
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact forward + reverse-mode BPTT adjoint for the clipped delta rule in the CA / Hsig-Clip circuit."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[3]
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho
    inv_norm = 1.0 / float(bsz * max(n_steps - warm, 1) * k_ch)

    losses = np.zeros(bsz, dtype=np.float64)
    g_ld_b, g_lp_b, g_le_b = np.zeros((bsz, k_ch)), np.zeros(bsz), np.zeros((bsz, d_ca3))
    g_et_b, g_th_b, g_rh_b = np.zeros((bsz, k_ch)), np.zeros((bsz, k_ch)), np.zeros(bsz)

    for b in prange(bsz):
        eh = np.empty((n_steps + 1, k_ch, d_ca3))
        wh = np.empty((n_steps + 1, k_ch, d_ca3))
        uwh = np.empty((n_steps, k_ch, d_ca3))
        bh = np.empty((n_steps + 1, k_ch))
        ubh = np.empty((n_steps, k_ch))
        vdh = np.empty((n_steps + 1, k_ch))
        qh = np.empty((n_steps + 1, k_ch))
        dplh = np.empty((n_steps, k_ch))
        dsth = np.empty((n_steps, k_ch))
        deffh = np.empty((n_steps, k_ch))
        mgh = np.empty((n_steps, k_ch))
        gph = np.empty((n_steps, k_ch))
        esqh = np.empty((n_steps, k_ch))
        eh[0], wh[0], bh[0], vdh[0], qh[0] = 0.0, 0.0, 0.0, 0.0, 0.0

        ep_loss = 0.0
        for t in range(n_steps):
            vd_sq = 0.0
            for k in range(k_ch):
                dst = float(y_ec3[b, t, k]) - float(y_base[b, t, k])
                dot_w = bh[t, k]
                for d in range(d_ca3):
                    dot_w += wh[t, k, d] * float(phi_all[b, t, k, d])
                dpl = dst - dot_w
                dsth[t, k], dplh[t, k] = dst, dpl
                if t >= warm:
                    ep_loss += dpl * dpl
                mg = _sig_clamp(6.0 * (dst * dst - dpl * dpl))
                deff = (1.0 - mg) * dst + mg * dpl
                v = lam_d[k] * vdh[t, k] + (1.0 - lam_d[k]) * deff
                mgh[t, k], deffh[t, k], vdh[t + 1, k] = mg, deff, v
                vd_sq += v * v
                for d in range(d_ca3):
                    eh[t + 1, k, d] = lam_e[d] * eh[t, k, d] + (1.0 - lam_e[d]) * float(phi_all[b, t, k, d])
            if t > 4:
                gp_glob = 0.0 if per_ch_theta else _sig_clamp(4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta[0]))
                for k in range(k_ch):
                    vm = np.sqrt(vdh[t + 1, k] * vdh[t + 1, k] + 1e-6)
                    gp = _sig_clamp(4.0 * (vm - theta[k])) if per_ch_theta else gp_glob
                    qk = lam_p * qh[t, k] + one_m_p * (gp * dplh[t, k])
                    gph[t, k], qh[t + 1, k] = gp, qk
                    esq = 1.0
                    for d in range(d_ca3):
                        esq += eh[t + 1, k, d] * eh[t + 1, k, d]
                    esqh[t, k] = esq
                    inv_esq = eta[k] / esq
                    ub = one_m_rho * bh[t, k] + drive_scale * (qk * inv_esq)
                    ubh[t, k] = ub
                    bh[t + 1, k] = _clip_val(ub, w_max)
                    for d in range(d_ca3):
                        uw = one_m_rho * wh[t, k, d] + drive_scale * (qk * eh[t + 1, k, d] * inv_esq)
                        uwh[t, k, d] = uw
                        wh[t + 1, k, d] = _clip_val(uw, w_max)
            else:
                gph[t] = 0.0
                esqh[t] = 1.0
                ubh[t] = 0.0
                uwh[t] = 0.0
                qh[t + 1] = qh[t]
                bh[t + 1] = bh[t]
                wh[t + 1] = wh[t]
        losses[b] = ep_loss * inv_norm

        adj_w, adj_e = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
        adj_b, adj_vd, adj_q = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
        gl_d, gl_e, g_et, g_th = np.zeros(k_ch), np.zeros(d_ca3), np.zeros(k_ch), np.zeros(k_ch)
        gl_p, g_rh = 0.0, 0.0

        for t in range(n_steps - 1, -1, -1):
            adj_dpl = (2.0 * inv_norm) * dplh[t] if t >= warm else np.zeros(k_ch)
            if t > 4:
                vrms = 1.0 if per_ch_theta else np.sqrt(float(np.sum(vdh[t + 1] * vdh[t + 1])) / float(k_ch) + 1e-6)
                adj_gp_glob = 0.0
                for k in range(k_ch):
                    qk, esq = qh[t + 1, k], esqh[t, k]
                    inv_esq = eta[k] / esq
                    drvb = qk * inv_esq
                    ab_n, adj_drvb, grb = _clip_adj(adj_b[k], ubh[t, k], bh[t, k], w_max, one_m_rho, drive_scale)
                    adj_b[k] = ab_n
                    g_rh += grb
                    adj_qk = adj_q[k] + adj_drvb * inv_esq
                    adj_eta_k = adj_drvb * (qk / esq)
                    adj_esq = -adj_drvb * (drvb / esq)
                    for d in range(d_ca3):
                        ekd = eh[t + 1, k, d]
                        drv = qk * ekd * inv_esq
                        aw_n, adj_drv, grw = _clip_adj(
                            adj_w[k, d], uwh[t, k, d], wh[t, k, d], w_max, one_m_rho, drive_scale
                        )
                        adj_w[k, d] = aw_n
                        g_rh += grw
                        adj_qk += adj_drv * (ekd * inv_esq)
                        adj_e[k, d] += adj_drv * (qk * inv_esq)
                        adj_eta_k += adj_drv * (qk * ekd / esq)
                        adj_esq -= adj_drv * (drv / esq)
                    g_et[k] += adj_eta_k
                    for d in range(d_ca3):
                        adj_e[k, d] += 2.0 * adj_esq * eh[t + 1, k, d]
                    gp, dpl = gph[t, k], dplh[t, k]
                    gl_p += adj_qk * (qh[t, k] - gp * dpl)
                    adj_q[k] = adj_qk * lam_p
                    aprod = adj_qk * one_m_p
                    adj_dpl[k] += aprod * gp
                    adj_gp = aprod * dpl
                    if per_ch_theta:
                        dz = adj_gp * gp * (1.0 - gp) * 4.0
                        g_th[k] -= dz
                        vm = np.sqrt(vdh[t + 1, k] * vdh[t + 1, k] + 1e-6)
                        adj_vd[k] += dz * (vdh[t + 1, k] / vm)
                    else:
                        adj_gp_glob += adj_gp
                if not per_ch_theta:
                    gp = gph[t, 0]
                    dz = adj_gp_glob * gp * (1.0 - gp) * 4.0
                    g_th[0] -= dz
                    cvd = dz / (float(k_ch) * vrms)
                    for k in range(k_ch):
                        adj_vd[k] += cvd * vdh[t + 1, k]

            for k in range(k_ch):
                for d in range(d_ca3):
                    ae = adj_e[k, d]
                    gl_e[d] += ae * (eh[t, k, d] - float(phi_all[b, t, k, d]))
                    adj_e[k, d] = ae * lam_e[d]
                av = adj_vd[k]
                gl_d[k] += av * (vdh[t, k] - deffh[t, k])
                adj_vd[k] = av * lam_d[k]
                mg, dst, dpl = mgh[t, k], dsth[t, k], dplh[t, k]
                adeff = av * (1.0 - lam_d[k])
                adj_dpl[k] += adeff * mg
                amgk = adeff * (dpl - dst)
                adj_dpl[k] += amgk * mg * (1.0 - mg) * (-12.0 * dpl)
            for k in range(k_ch):
                ad = adj_dpl[k]
                adj_b[k] -= ad
                for d in range(d_ca3):
                    adj_w[k, d] -= ad * float(phi_all[b, t, k, d])
        g_ld_b[b], g_lp_b[b], g_le_b[b], g_et_b[b], g_th_b[b], g_rh_b[b] = gl_d, gl_p, gl_e, g_et, g_th, g_rh

    return (
        float(np.sum(losses)),
        np.sum(g_ld_b, axis=0),
        float(np.sum(g_lp_b)),
        np.sum(g_le_b, axis=0),
        np.sum(g_et_b, axis=0),
        np.sum(g_th_b, axis=0),
        float(np.sum(g_rh_b)),
    )


class _CAClippedDeltaBPTTFn(torch.autograd.Function):
    """Exact PyTorch autograd bridge over ``ca_clipped_delta_bptt_numba``."""

    @staticmethod
    def forward(
        ctx: Any,
        lam_d: torch.Tensor,
        lam_p: torch.Tensor,
        lam_e: torch.Tensor,
        eta: torch.Tensor,
        theta: torch.Tensor,
        rho: torch.Tensor,
        y_np: np.ndarray,
        yb_np: np.ndarray,
        ph_np: np.ndarray,
        w_max: float,
        drive_scale: float,
        warm: int,
        per_ch_theta: bool = True,
    ) -> torch.Tensor:
        loss, gld, glp, gle, get, gth, grh = ca_clipped_delta_bptt_numba(
            y_np,
            yb_np,
            ph_np,
            lam_d.detach().cpu().numpy().astype(np.float64),
            float(lam_p.detach().item()),
            lam_e.detach().cpu().numpy().astype(np.float64),
            eta.detach().cpu().numpy().astype(np.float64),
            theta.detach().cpu().numpy().astype(np.float64),
            float(rho.detach().item()),
            w_max,
            drive_scale,
            warm,
            per_ch_theta,
        )
        ctx.grads_np = (gld, glp, gle, get, gth, grh)
        ctx.dev, ctx.dtp = lam_d.device, lam_d.dtype
        return torch.tensor(loss, device=lam_d.device, dtype=lam_d.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        s = float(grad_out.detach().item())
        gld, glp, gle, get, gth, grh = ctx.grads_np
        t = lambda a: torch.tensor(a * s, device=ctx.dev, dtype=ctx.dtp)
        return (t(gld), t(glp), t(gle), t(get), t(gth), t(grh), None, None, None, None, None, None, None)


@njit(cache=True)
def ca_clipped_delta_rollout_numba(
    y_ec3: np.ndarray,
    y_base: np.ndarray,
    phi_all: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: np.ndarray,
    theta: np.ndarray,
    rho: float,
    w_max: float,
    drive_scale: float,
    per_ch_theta: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Full-resolution causal Numba rollout for clipped delta inside the CA / Hsig-Clip circuit."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]
    e, w_pl = np.zeros((k_ch, d_ca3)), np.zeros((k_ch, d_ca3))
    vd, q, b_pl = np.zeros(k_ch), np.zeros(k_ch), np.zeros(k_ch)
    d_eff_out, vd_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    d_pl_out, mix_g_out = np.empty((n_steps, k_ch)), np.empty((n_steps, k_ch))
    max_w, plat_sum, plat_cnt = 0.0, 0.0, 0
    clip_hits, clip_total = 0, 0
    one_m_p, one_m_rho = 1.0 - lam_p, 1.0 - rho
    any_eta = bool(np.any(eta > 0.0))

    for t in range(n_steps):
        vd_sq = 0.0
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_pl[k]
            for d in range(d_ca3):
                dot_w += w_pl[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            mg = _sig_clamp(6.0 * (dst * dst - dpl * dpl))
            deff = (1.0 - mg) * dst + mg * dpl
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k], vd_out[t, k], d_pl_out[t, k], mix_g_out[t, k] = deff, v, dpl, mg
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]
        if any_eta and t > 4:
            gp_glob = 0.0 if per_ch_theta else _sig_clamp(4.0 * (np.sqrt(vd_sq / float(k_ch) + 1e-6) - theta[0]))
            step_g = 0.0
            for k in range(k_ch):
                vm = np.sqrt(vd[k] * vd[k] + 1e-6)
                gp = _sig_clamp(4.0 * (vm - theta[k])) if per_ch_theta else gp_glob
                step_g += gp
                qk = lam_p * q[k] + one_m_p * (gp * d_pl_out[t, k])
                q[k] = qk
                if eta[k] <= 0.0:
                    continue
                esq = 1.0
                for d in range(d_ca3):
                    esq += e[k, d] * e[k, d]
                inv_esq = eta[k] / esq
                ub = one_m_rho * b_pl[k] + drive_scale * (qk * inv_esq)
                if ub > w_max or ub < -w_max:
                    clip_hits += 1
                clip_total += 1
                bn = _clip_val(ub, w_max)
                b_pl[k] = bn
                if abs(bn) > max_w:
                    max_w = abs(bn)
                for d in range(d_ca3):
                    uw = one_m_rho * w_pl[k, d] + drive_scale * (qk * e[k, d] * inv_esq)
                    if uw > w_max or uw < -w_max:
                        clip_hits += 1
                    clip_total += 1
                    wn = _clip_val(uw, w_max)
                    w_pl[k, d] = wn
                    if abs(wn) > max_w:
                        max_w = abs(wn)
            plat_sum += step_g / float(k_ch)
            plat_cnt += 1
    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    clip_frac = float(clip_hits) / float(clip_total) if clip_total > 0 else 0.0
    return d_eff_out, vd_out, d_pl_out, mix_g_out, max_w, mean_g, clip_frac


def fit_ca_clipped_delta_phase2(
    p1_cpu: TwoPopNeuralBTSPModel,
    k_ch: int,
    d_ca3: int,
    sig_nom_np: np.ndarray,
    enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    p1_val_mse: float,
    p2_dev: torch.device,
    seed: int,
    *,
    drive_scale: float,
    p2_epochs: int = 45,
    per_ch_eta: bool = True,
    per_ch_theta: bool = True,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train Phase-2 clipped-delta CA or Hsig-Clip parameters under the revised Phase-2 schedule."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    logit_lam_d = torch.nn.Parameter(torch.full((k_ch,), 0.4, device=p2_dev))
    logit_lam_p = torch.nn.Parameter(torch.tensor(0.0, device=p2_dev))
    logit_lam_e = torch.nn.Parameter(torch.full((d_ca3,), 0.0, device=p2_dev))
    raw_eta = torch.nn.Parameter(torch.full((k_ch,), -1.2, device=p2_dev) if per_ch_eta else torch.tensor(-1.2, device=p2_dev))
    raw_theta = torch.nn.Parameter(torch.full((k_ch,), -0.5, device=p2_dev) if per_ch_theta else torch.tensor(-0.5, device=p2_dev))
    raw_rho = torch.nn.Parameter(torch.tensor(-4.5, device=p2_dev))
    sig_nom_t = torch.from_numpy(sig_nom_np.astype(np.float32)).to(p2_dev)
    sig_nom_f64 = np.ascontiguousarray(sig_nom_np, dtype=np.float64)

    # Identical cap_32_eps episode construction as CA_Full (stride=1, l_ep_max=192)
    ep_y, ep_yb, ep_phi = [], [], []
    pairs = [enc_full[bk] for bk in ("sel", "q") if len(enc_full[bk][0]) >= 16]
    n_eps, l_ep = 0, 0
    y_np = yb_np = ph_np = None
    if pairs:
        l_ep = min(192, min(len(b[0]) for b in pairs))
        for b_y, b_yb, b_ph in pairs:
            hop = max(32, (len(b_y) - l_ep) // 31 + 1) if len(b_y) > l_ep else 1
            for s in range(0, len(b_y) - l_ep + 1, hop):
                ep_y.append(b_y[s : s + l_ep].astype(np.float32).astype(np.float64))
                ep_yb.append(b_yb[s : s + l_ep].astype(np.float32).astype(np.float64))
                ep_phi.append(b_ph[s : s + l_ep].astype(np.float32).astype(np.float64))
        if ep_y:
            y_np = np.ascontiguousarray(np.stack(ep_y, 0))
            yb_np = np.ascontiguousarray(np.stack(ep_yb, 0))
            ph_np = np.ascontiguousarray(np.stack(ep_phi, 0))
            n_eps = len(ep_y)

    p2_params = [logit_lam_d, logit_lam_p, logit_lam_e, raw_eta, raw_theta, raw_rho]
    p2_meta_mse, grad_steps = float(p1_val_mse), 0
    if y_np is not None and yb_np is not None and ph_np is not None and p2_epochs > 0:
        opt2 = torch.optim.AdamW(p2_params, lr=3e-2)
        warm = min(12, y_np.shape[1] // 4)
        mse_st = float(np.mean((y_np[:, warm:] - yb_np[:, warm:]) ** 2)) + 1e-4
        mse_pl = torch.tensor(mse_st, device=p2_dev)
        for _ in range(p2_epochs):
            opt2.zero_grad(set_to_none=True)
            eta_raw_t = 0.95 * torch.sigmoid(raw_eta)
            eta_vec = eta_raw_t if per_ch_eta else eta_raw_t.expand(k_ch)
            th_vec = (F.softplus(raw_theta) * sig_nom_t) if per_ch_theta else F.softplus(raw_theta).expand(k_ch)
            mse_pl = _CAClippedDeltaBPTTFn.apply(
                torch.sigmoid(logit_lam_d),
                torch.sigmoid(logit_lam_p),
                torch.sigmoid(logit_lam_e),
                eta_vec,
                th_vec,
                0.02 * torch.sigmoid(raw_rho),
                y_np,
                yb_np,
                ph_np,
                float(p1_cpu.w_max),
                float(drive_scale),
                warm,
                per_ch_theta,
            )
            loss2 = (mse_pl / mse_st) + 0.01 * torch.mean(eta_vec)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
            opt2.step()
            grad_steps += 1
        p2_meta_mse = float(mse_pl.detach().item())

    p2_sec = time.perf_counter() - t_start
    with torch.no_grad():
        eta_base = 0.95 * torch.sigmoid(raw_eta)
        eta_np = (eta_base if per_ch_eta else eta_base.expand(k_ch)).cpu().numpy().astype(np.float64)
        alpha_th_base = F.softplus(raw_theta)
        alpha_th_np = (alpha_th_base if per_ch_theta else alpha_th_base.expand(k_ch)).cpu().numpy().astype(np.float64)
        th_np = (alpha_th_np * sig_nom_f64) if per_ch_theta else alpha_th_np.copy()
        params = {
            "lam_d": torch.sigmoid(logit_lam_d).cpu().numpy().astype(np.float64),
            "lam_p": float(torch.sigmoid(logit_lam_p).item()),
            "lam_e": torch.sigmoid(logit_lam_e).cpu().numpy().astype(np.float64),
            "eta": eta_np,
            "theta": th_np,
            "alpha_theta": alpha_th_np,
            "sig_nom": sig_nom_f64,
            "rho": float(0.02 * torch.sigmoid(raw_rho).item()),
            "w_max": float(p1_cpu.w_max),
            "drive_scale": float(drive_scale),
            "per_ch_theta": bool(per_ch_theta),
            "per_ch_eta": bool(per_ch_eta),
        }
        p2_param_cnt = int(sum(p.numel() for p in p2_params))
    tel = {
        "learned_eta": float(np.mean(eta_np)),
        "min_eta": float(np.min(eta_np)),
        "max_eta": float(np.max(eta_np)),
        "pct_eta_zero": 100.0 if float(np.max(eta_np)) <= 1e-12 else 0.0,
        "frac_ch_eta_zero": float(np.mean(eta_np <= 1e-12)),
        "learned_theta": float(np.mean(th_np)),
        "p1_val_mse": float(p1_val_mse),
        "p2_meta_mse": p2_meta_mse,
        "p2_grad_steps": float(grad_steps),
        "p2_n_episodes": float(n_eps),
        "p2_ep_len": float(l_ep),
        "p2_total_ep_steps": float(grad_steps * n_eps * l_ep),
        "p2_sec": float(p2_sec),
        "p2_param_cnt": float(p2_param_cnt),
    }
    return params, tel


def rollout_ca_clipped_delta_blocks(
    params: dict[str, Any],
    enc_full: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[dict[str, dict[str, np.ndarray]], float, float, float, float, float]:
    """Run causal clipped-delta rollout on (sel, q, cal, hold, te) with timing and clip-rate telemetry."""
    ro: dict[str, dict[str, np.ndarray]] = {}
    max_w_eval, te_plat_g, te_clip_frac, score_sec, te_score_sec = 0.0, 0.0, 0.0, 0.0, 0.0
    for bk in ("sel", "q", "cal", "hold", "te"):
        ye, yb, ph = enc_full[bk]
        if len(ye) == 0:
            ro[bk] = {"d_st": ye, "d_eff": ye, "vd": ye, "d_pl": ye, "mix_g": ye, "mean_g": np.array([0.0])}
            continue
        tb = time.perf_counter()
        de, vd, dp, mg, mw, gm, cf = ca_clipped_delta_rollout_numba(
            np.ascontiguousarray(ye, np.float64),
            np.ascontiguousarray(yb, np.float64),
            np.ascontiguousarray(ph, np.float64),
            params["lam_d"],
            params["lam_p"],
            params["lam_e"],
            params["eta"],
            params["theta"],
            params["rho"],
            params["w_max"],
            params["drive_scale"],
            bool(params.get("per_ch_theta", True)),
        )
        dt = time.perf_counter() - tb
        ro[bk] = {"d_st": ye - yb, "d_eff": de, "vd": vd, "d_pl": dp, "mix_g": mg, "mean_g": np.array([gm])}
        if bk in ("cal", "hold", "te"):
            score_sec += dt
            max_w_eval = max(max_w_eval, float(mw))
            if bk == "te":
                te_score_sec, te_plat_g, te_clip_frac = dt, float(gm), float(cf)
    return ro, max_w_eval, te_plat_g, score_sec, te_score_sec, te_clip_frac


def warmup_clipped_delta_kernels() -> None:
    """Compile Numba clipped-delta forward and BPTT kernels on tiny synthetic buffers."""
    rng = np.random.default_rng(0)
    ye, yb, ph = rng.normal(size=(24, 4)), np.zeros((24, 4)), rng.normal(scale=0.3, size=(24, 4, 8))
    ld, le, et, th = np.full(4, 0.7), np.full(8, 0.6), np.full(4, 0.2), np.full(4, 0.3)
    ca_clipped_delta_rollout_numba(ye, yb, ph, ld, 0.7, le, et, th, 0.001, 2.5, 2.5)
    ca_clipped_delta_bptt_numba(ye[None], yb[None], ph[None], ld, 0.7, le, et, th, 0.001, 2.5, 2.5, 4)


__all__ = [
    "ca_clipped_delta_bptt_numba",
    "ca_clipped_delta_rollout_numba",
    "ca_clipped_delta_rollout_torch",
    "fit_ca_clipped_delta_phase2",
    "rollout_ca_clipped_delta_blocks",
    "warmup_clipped_delta_kernels",
]
