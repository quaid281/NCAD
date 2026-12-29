"""Two-Compartment, Two-Population Differentiable Neural BTSP Architecture.

Inspired by Magee (2026, Nature Neuroscience) and Milstein et al. (2021). The update is a
gated, bounded delta rule, not a biophysical BTSP model: the sign of the prediction-error
trace ``q`` picks potentiation or depression, and the current weight only scales the step.
In Milstein et al. the current weight itself sets the direction.
  1. Leave-One-Out CA3 encoder (exact zero self-leakage for K >= 2; causal
     multi-scale traces for K = 1) operating on scale-preserving ``asinh(x)``.
  2. EC3 distal sensory target ``y_ec3 = asinh(x)`` across all K channels,
     preventing representation collapse without multi-term regularizer soup.
  3. Coexisting stabilized (``w_base``) and plastic (``W_btsp(t), b_btsp(t)``)
     CA1 populations with leaky apical dendritic voltage ``V_d``,
     presynaptic eligibility trace ``e``, regenerative plateau gate ``g_plat``,
     and error-signed saturating updates bounded structurally inside
     ``[-w_max, +w_max]``.
  4. Two-phase training + meta-learning of biophysical plasticity parameters via
     exact TorchScript BPTT on disjoint nominal ``(X_sel, X_q)`` episodes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._jepa_utils import carry_forward_missing
from src.scoring.btsp_monodict import _fit_resolvent_whitener


@torch.jit.script
def _btsp_rollout_jit(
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
    enable_plasticity: bool,
    single_pop: bool = False,
    ungated_plateau: bool = False,
    unbounded_hebbian: bool = False,
    unbounded_clamp: float = 1e4,
    unbounded_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly causal Two-Population Milstein-Magee BTSP rollout in PyTorch."""
    bsz, n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[3]
    dev = y_ec3.device
    dtp = y_ec3.dtype

    e = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    vd = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    q = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)
    w_pl_mat = torch.zeros((bsz, k_ch, d_ca3), device=dev, dtype=dtp)
    b_btsp = torch.zeros((bsz, k_ch), device=dev, dtype=dtp)

    d_eff_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    vd_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)
    d_pl_out = torch.empty((bsz, n_steps, k_ch), device=dev, dtype=dtp)

    lam_d_b = lam_d.view(1, k_ch)
    lam_e_b = lam_e.view(1, 1, d_ca3)
    max_w = torch.zeros((), device=dev, dtype=dtp)
    plat_sum = torch.zeros((), device=dev, dtype=dtp)
    plat_cnt = 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_st = y_ec3[:, t, :] - y_base[:, t, :]
        d_pl = d_st - (torch.sum(w_pl_mat * phi_t, dim=-1) + b_btsp)

        n_st = torch.sum(d_st * d_st, dim=-1, keepdim=True)
        n_pl = torch.sum(d_pl * d_pl, dim=-1, keepdim=True)
        if single_pop:
            d_eff = d_pl
        else:
            mix_g = torch.sigmoid(6.0 * (n_st - n_pl))
            d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff

        d_eff_out[:, t, :] = d_eff
        vd_out[:, t, :] = vd
        d_pl_out[:, t, :] = d_pl

        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t
        if enable_plasticity and t > 4:
            vd_rms = torch.sqrt(torch.mean(vd * vd, dim=-1, keepdim=True) + 1e-6)
            g_plat = torch.ones_like(vd_rms) if ungated_plateau else torch.sigmoid(4.0 * (vd_rms - theta))
            plat_sum = plat_sum + torch.mean(g_plat)
            plat_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)

            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drive_w = eta * (q.unsqueeze(-1) * e) / e_sq
            w_dec = (1.0 - rho) * w_pl_mat
            if unbounded_hebbian:
                w_pl_mat = torch.clamp(w_dec + unbounded_scale * drive_w, -unbounded_clamp, unbounded_clamp)
            else:
                ap = F.relu(drive_w)
                ap = ap / (1.0 + ap)
                am = F.relu(-drive_w)
                am = am / (1.0 + am)
                w_pl_mat = w_dec + (w_max - w_dec) * ap - (w_max + w_dec) * am

            e_sq_s = e_sq.squeeze(-1)
            drive_b = eta * q / e_sq_s
            b_dec = (1.0 - rho) * b_btsp
            if unbounded_hebbian:
                b_btsp = torch.clamp(b_dec + unbounded_scale * drive_b, -unbounded_clamp, unbounded_clamp)
            else:
                apb = F.relu(drive_b)
                apb = apb / (1.0 + apb)
                amb = F.relu(-drive_b)
                amb = amb / (1.0 + amb)
                b_btsp = b_dec + (w_max - b_dec) * apb - (w_max + b_dec) * amb

            step_max = torch.maximum(torch.max(w_pl_mat.abs()), torch.max(b_btsp.abs()))
            max_w = torch.maximum(max_w, step_max)

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


@njit(cache=True)
def _btsp_rollout_numba(
    y_ec3: np.ndarray,
    y_base: np.ndarray,
    phi_all: np.ndarray,
    lam_d: np.ndarray,
    lam_p: float,
    lam_e: np.ndarray,
    eta: float,
    theta: float,
    rho: float,
    w_max: float,
    enable_plasticity: bool,
    single_pop: bool = False,
    ungated_plateau: bool = False,
    unbounded_hebbian: bool = False,
    unbounded_clamp: float = 1e4,
    unbounded_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Numba mirror of ``_btsp_rollout_jit`` for fast full-resolution sequence inference."""
    n_steps, k_ch = y_ec3.shape
    d_ca3 = phi_all.shape[2]

    e = np.zeros((k_ch, d_ca3), dtype=np.float64)
    vd = np.zeros(k_ch, dtype=np.float64)
    q = np.zeros(k_ch, dtype=np.float64)
    w_pl_mat = np.zeros((k_ch, d_ca3), dtype=np.float64)
    b_btsp = np.zeros(k_ch, dtype=np.float64)

    d_eff_out = np.empty((n_steps, k_ch), dtype=np.float64)
    vd_out = np.empty((n_steps, k_ch), dtype=np.float64)
    d_pl_out = np.empty((n_steps, k_ch), dtype=np.float64)

    max_w = 0.0
    plat_sum = 0.0
    plat_cnt = 0
    one_m_p = 1.0 - lam_p
    one_m_rho = 1.0 - rho

    for t in range(n_steps):
        n_st = 0.0
        n_pl = 0.0
        d_st_row = np.empty(k_ch, dtype=np.float64)
        d_pl_row = np.empty(k_ch, dtype=np.float64)
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl_mat[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w
            d_st_row[k] = dst
            d_pl_row[k] = dpl
            n_st += dst * dst
            n_pl += dpl * dpl

        if single_pop:
            mix_g = 1.0
        else:
            z_mix = 6.0 * (n_st - n_pl)
            if z_mix > 40.0:
                mix_g = 1.0
            elif z_mix < -40.0:
                mix_g = 0.0
            else:
                mix_g = 1.0 / (1.0 + np.exp(-z_mix))

        vd_sq = 0.0
        for k in range(k_ch):
            deff = (1.0 - mix_g) * d_st_row[k] + mix_g * d_pl_row[k]
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            vd_sq += v * v
            d_eff_out[t, k] = deff
            vd_out[t, k] = v
            d_pl_out[t, k] = d_pl_row[k]
            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if enable_plasticity and eta > 0.0 and t > 4:
            if ungated_plateau:
                g_plat = 1.0
            else:
                vd_rms = np.sqrt(vd_sq / float(k_ch) + 1e-6)
                z_plat = 4.0 * (vd_rms - theta)
                if z_plat > 40.0:
                    g_plat = 1.0
                elif z_plat < -40.0:
                    g_plat = 0.0
                else:
                    g_plat = 1.0 / (1.0 + np.exp(-z_plat))
            plat_sum += g_plat
            plat_cnt += 1

            for k in range(k_ch):
                qk = lam_p * q[k] + one_m_p * (g_plat * d_pl_row[k])
                q[k] = qk
                esq = 1.0
                for d in range(d_ca3):
                    ekd = e[k, d]
                    esq += ekd * ekd

                inv_esq = eta / esq
                for d in range(d_ca3):
                    drv = qk * e[k, d] * inv_esq
                    wdec = one_m_rho * w_pl_mat[k, d]
                    if unbounded_hebbian:
                        wn = wdec + unbounded_scale * drv
                        if wn > unbounded_clamp:
                            wn = unbounded_clamp
                        elif wn < -unbounded_clamp:
                            wn = -unbounded_clamp
                    else:
                        ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
                        am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
                        wn = wdec + (w_max - wdec) * ap - (w_max + wdec) * am
                    w_pl_mat[k, d] = wn
                    aw = -wn if wn < 0.0 else wn
                    if aw > max_w:
                        max_w = aw

                drvb = qk * inv_esq
                bdec = one_m_rho * b_btsp[k]
                if unbounded_hebbian:
                    bn = bdec + unbounded_scale * drvb
                    if bn > unbounded_clamp:
                        bn = unbounded_clamp
                    elif bn < -unbounded_clamp:
                        bn = -unbounded_clamp
                else:
                    apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
                    amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
                    bn = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb
                b_btsp[k] = bn
                ab = -bn if bn < 0.0 else bn
                if ab > max_w:
                    max_w = ab

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


@torch.jit.script
def _uni_ema_traces_jit(y_ec3: torch.Tensor, lams: torch.Tensor) -> torch.Tensor:
    """Strictly causal two-timescale presynaptic EMA traces for univariate (K=1) streams."""
    bsz, n_steps, _ = y_ec3.shape
    h0 = torch.zeros((bsz,), device=y_ec3.device, dtype=y_ec3.dtype)
    h1 = torch.zeros((bsz,), device=y_ec3.device, dtype=y_ec3.dtype)
    tr_buf = torch.empty((bsz, n_steps, 2), device=y_ec3.device, dtype=y_ec3.dtype)
    l0 = lams[0]
    l1 = lams[1]
    one_m0 = 1.0 - l0
    one_m1 = 1.0 - l1
    for t in range(n_steps):
        tr_buf[:, t, 0] = h0
        tr_buf[:, t, 1] = h1
        yt = y_ec3[:, t, 0]
        h0 = l0 * h0 + one_m0 * yt
        h1 = l1 * h1 + one_m1 * yt
    return tr_buf


@njit(cache=True)
def _uni_ema_traces_numba(y_ec3: np.ndarray, l0: float, l1: float) -> np.ndarray:
    """Numba mirror of ``_uni_ema_traces_jit`` for fast univariate inference."""
    y_flat = y_ec3.reshape(-1)
    n_steps = len(y_flat)
    tr_buf = np.empty((n_steps, 2), dtype=np.float64)
    h0 = 0.0
    h1 = 0.0
    one_m0 = 1.0 - l0
    one_m1 = 1.0 - l1
    for t in range(n_steps):
        tr_buf[t, 0] = h0
        tr_buf[t, 1] = h1
        yt = float(y_flat[t])
        h0 = l0 * h0 + one_m0 * yt
        h1 = l1 * h1 + one_m1 * yt
    return tr_buf


def _build_whitener_from_residuals(
    d_blocks: list[np.ndarray],
    v_blocks: Optional[list[np.ndarray]] = None,
    min_warm: int = 16,
    gain_floor: float = 0.0,
) -> dict[str, Any]:
    """Fit centered somatic ``d_eff`` (and optional ``V_d``) resolvent whitener on nominal blocks."""
    d_cat = np.concatenate([b[min(min_warm, max(0, len(b) // 4)) :] for b in d_blocks if len(b) > 0], axis=0)
    k_ch = d_cat.shape[1]
    ones_mask = np.ones(k_ch, dtype=bool)
    mu_d, w_d = _fit_resolvent_whitener(d_cat.astype(np.float64), ones_mask, gain_floor)
    out: dict[str, Any] = {
        "mu_d": mu_d.astype(np.float64),
        "w_d": w_d.astype(np.float64),
    }
    if v_blocks is not None:
        v_cat = np.concatenate([b[min(min_warm, max(0, len(b) // 4)) :] for b in v_blocks if len(b) > 0], axis=0)
        mu_v, w_v = _fit_resolvent_whitener(v_cat.astype(np.float64), ones_mask, gain_floor)
        sc_d_nom = np.linalg.norm((d_cat - mu_d[None, :]) @ w_d, axis=1)
        sc_v_nom = np.linalg.norm((v_cat - mu_v[None, :]) @ w_v, axis=1)
        out["mu_v"] = mu_v.astype(np.float64)
        out["w_v"] = w_v.astype(np.float64)
        out["q_d"] = float(max(np.quantile(sc_d_nom, 0.995), 1e-6))
        out["q_v"] = float(max(np.quantile(sc_v_nom, 0.995), 1e-6))
    return out


def _fit_standardizer(x_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sensor training mean and floored standard deviation."""
    if not np.isfinite(x_tr).all():
        raise ValueError("Training readings contain NaN or Inf; impute or drop them before fitting.")
    return x_tr.mean(axis=0).astype(np.float32), np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)


def _training_tail(tr_wins: np.ndarray) -> np.ndarray:
    """Flatten the last 16 steps of each training window, which tile the block at stride 16."""
    return tr_wins[:, -min(16, tr_wins.shape[1]) :, :].reshape(-1, tr_wins.shape[2]).astype(np.float32, copy=False)


@torch.inference_mode()
def _phase1_selection_mse(model: nn.Module, x_sel: np.ndarray, device: torch.device) -> float:
    """Frozen-readout error on ``X_sel``, kept in time order for the K=1 traces."""
    model.eval()
    sel_t = torch.from_numpy(np.ascontiguousarray(model._standardize(x_sel))).to(device)
    y_e, y_b, _ = model.encode_ca3(sel_t.unsqueeze(0) if model.input_dim == 1 else sel_t.unsqueeze(1))
    return float(F.mse_loss(y_b, y_e).item())


def fit_phase1_backbone(
    model: nn.Module, tr_wins: np.ndarray, sel_wins: np.ndarray, device: torch.device, p1_epochs: int = 30, seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, float]:
    """Train the CA3->CA1 backbone strictly on ``tr_wins`` and keep the best ``sel_wins`` checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    x_tr, x_sel = _training_tail(tr_wins), sel_wins[:, -1, :].astype(np.float32, copy=False)
    model.x_mu_, model.x_sd_ = _fit_standardizer(x_tr)
    if model.input_dim == 1:
        # EMA traces need consecutive samples, so each window stays one stride-1 sequence.
        seqs, warm = tr_wins, min(16, tr_wins.shape[1] // 4)
    else:
        seqs, warm = (x_tr[np.linspace(0, len(x_tr) - 1, 6000, dtype=int)] if len(x_tr) > 6000 else x_tr)[:, None, :], 0
    tr_t = torch.from_numpy(np.ascontiguousarray(model._standardize(seqs))).to(device)
    params = model.phase1_parameters()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-3)
    best_val, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bs = min(256, max(16, len(tr_t) // 8))
    for _ in range(p1_epochs):
        model.train()
        perm = torch.randperm(len(tr_t), device=device)
        for i in range(0, len(perm), bs):
            opt.zero_grad(set_to_none=True)
            y_e, y_b, _ = model.encode_ca3(tr_t[perm[i : i + bs]])
            F.mse_loss(y_b[:, warm:], y_e[:, warm:]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val = _phase1_selection_mse(model, x_sel, device)
        if val < best_val:
            best_val, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    for p in params:
        p.requires_grad_(False)
    return best_state, model.x_mu_, model.x_sd_, best_val


@torch.no_grad()
def _phase2_episodes(
    model: nn.Module, x_sel: np.ndarray, x_q: np.ndarray, device: torch.device
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Slice frozen ``(y, y_base, phi)`` into Phase-2 episodes, or return None if both blocks are too short."""
    stride = 1 if model.input_dim == 1 else model.meta_stride
    blocks = [b for b in (x_sel[::stride], x_q[::stride]) if len(b) >= 16]
    if not blocks:
        return None
    l_ep, episodes = min(128, min(len(b) for b in blocks)), []
    for blk in blocks:
        enc = model.encode_ca3(torch.from_numpy(np.ascontiguousarray(model._standardize(blk))).unsqueeze(0).to(device))
        episodes.extend(tuple(a[0, s : s + l_ep] for a in enc) for s in range(0, len(blk) - l_ep + 1, 32))
    y, y_base, phi = (torch.stack(parts, dim=0) for parts in zip(*episodes))
    return y, y_base, phi


def _fit_score_filters(
    model: nn.Module, enc_sel: Tuple[np.ndarray, np.ndarray, np.ndarray], enc_q: Tuple[np.ndarray, np.ndarray, np.ndarray]
) -> float:
    """Fit the frozen and plastic score filters on ``(X_sel, X_q)`` and return the clipped nominal R^2."""
    for attr, plastic in (("_whiten_nopl", False), ("_whiten_pl", True)):
        runs = [model._rollout_np(*enc, enable_plasticity=plastic) for enc in (enc_sel, enc_q)]
        v_blocks = [r[1] for r in runs] if getattr(model, "score_vd", False) else None
        setattr(model, attr, _build_whitener_from_residuals(
            [r[0] for r in runs], v_blocks, gain_floor=getattr(model, "gain_floor", 0.0)))
    y_ref = np.concatenate([e[0][min(16, len(e[0]) // 4) :] for e in (enc_sel, enc_q)], axis=0)
    p_ref = np.concatenate([r[2][min(16, len(r[2]) // 4) :] for r in runs], axis=0)
    r2 = 1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6)
    return float(np.clip(r2, 0.0, 1.0))


class TwoPopNeuralBTSPModel(nn.Module):
    """Two-Compartment Leave-One-Out CA3 + EC3-Target + Two-Population Neural BTSP."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.05,
        meta_stride: int = 4,
        single_pop: bool = False,
        ungated_plateau: bool = False,
        unbounded_hebbian: bool = False,
        score_vd: bool = False,
        skip_meta_bptt: bool = False,
        gain_floor: float = 0.0,
        allow_self: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_node = int(d_node)
        self.d_ca3 = int(d_ca3)
        self.w_max = float(w_max)
        self.eta_l1 = float(eta_l1)
        self.meta_stride = int(meta_stride)
        self.single_pop = bool(single_pop)
        self.ungated_plateau = bool(ungated_plateau)
        self.unbounded_hebbian = bool(unbounded_hebbian)
        self.score_vd = bool(score_vd)
        self.skip_meta_bptt = bool(skip_meta_bptt)
        self.gain_floor = float(gain_floor)
        self.allow_self = bool(allow_self)

        self.ch_emb = nn.Parameter(torch.randn(self.input_dim, self.d_node) * 0.2)
        self.node_mlp = nn.Sequential(
            nn.Linear(1 + self.d_node, self.d_node),
            nn.GELU(),
            nn.Linear(self.d_node, self.d_node),
        )
        self.mix_w = nn.Parameter(torch.randn(self.input_dim, self.input_dim) * (1.0 / max(self.input_dim, 1)))
        self.register_buffer(
            "off_diag",
            torch.ones(self.input_dim, self.input_dim) if self.allow_self else (1.0 - torch.eye(self.input_dim)),
        )
        self.uni_proj: Optional[nn.Linear] = (
            nn.Linear(2, self.d_node) if self.input_dim == 1 else None
        )
        self.logit_lam_uni: Optional[nn.Parameter] = (
            nn.Parameter(torch.tensor([0.5, 2.6])) if self.input_dim == 1 else None
        )

        self.ca3_mlp = nn.Sequential(
            nn.Linear(2 * self.d_node, 2 * self.d_ca3),
            nn.GELU(),
            nn.Linear(2 * self.d_ca3, self.d_ca3),
        )
        self.w_base = nn.Parameter(torch.randn(self.input_dim, self.d_ca3) * (1.0 / np.sqrt(self.d_ca3)))
        self.b_base = nn.Parameter(torch.zeros(self.input_dim))

        # Biophysical BTSP parameters trained via Phase-2 BPTT
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 2.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(2.6))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 1.6))
        self.raw_eta = nn.Parameter(torch.tensor(-2.3865))  # 0.95 * sigmoid(-2.3865) ~= 0.08
        self.raw_theta = nn.Parameter(torch.tensor(-0.3))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))

        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self._whiten_pl: Optional[dict[str, Any]] = None
        self._whiten_nopl: Optional[dict[str, Any]] = None
        self.w_skill_: float = 0.0
        self.telemetry_: dict[str, float] = {}

    def phase1_parameters(self) -> list[nn.Parameter]:
        """Backbone parameters trained in Phase 1 and frozen afterwards."""
        params = [self.ch_emb, self.mix_w, self.w_base, self.b_base, *self.node_mlp.parameters(), *self.ca3_mlp.parameters()]
        if self.uni_proj is not None and self.logit_lam_uni is not None:
            params += [self.logit_lam_uni, *self.uni_proj.parameters()]
        return params

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets ``y_ec3``, stable CA1 baseline ``y_base``, and CA3 features ``phi``."""
        bsz, n_steps, k_ch = x_seq.shape
        y_ec3 = torch.asinh(x_seq)
        emb = self.ch_emb.view(1, 1, k_ch, self.d_node).expand(bsz, n_steps, k_ch, self.d_node)
        if k_ch > 1:
            node_in = torch.cat([y_ec3.unsqueeze(-1), emb], dim=-1)
            h_node = self.node_mlp(node_in)
            m_off = self.mix_w * self.off_diag
            peer_ctx = torch.einsum("kj,btjd->btkd", m_off, h_node)
        else:
            assert self.uni_proj is not None and self.logit_lam_uni is not None
            tr_buf = _uni_ema_traces_jit(y_ec3, torch.sigmoid(self.logit_lam_uni))
            peer_ctx = self.uni_proj(tr_buf).unsqueeze(2)

        phi_raw = self.ca3_mlp(torch.cat([peer_ctx, emb], dim=-1))
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = (
            torch.sum(self.w_base.view(1, 1, k_ch, self.d_ca3) * phi, dim=-1)
            + self.b_base.view(1, 1, k_ch)
        )
        return y_ec3, y_base, phi

    def _standardize(self, x_raw: np.ndarray) -> np.ndarray:
        """Standardize ``(..., T, K)`` readings and carry the last finite value over any gap.

        The online traces never forget a NaN, so gaps must be closed before the rollout.
        """
        assert self.x_mu_ is not None and self.x_sd_ is not None
        x_norm = ((x_raw.astype(np.float32, copy=False) - self.x_mu_) / self.x_sd_).astype(np.float32)
        return carry_forward_missing(torch.from_numpy(x_norm), dim=-2).numpy()

    @torch.inference_mode()
    def _encode_ca3_batched(
        self, x_raw: np.ndarray, batch_size: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode arbitrarily long trajectories chunked on device without OOM."""
        self.eval()
        x_norm = self._standardize(x_raw)
        dev = next(self.parameters()).device
        if self.input_dim == 1:
            assert self.uni_proj is not None and self.logit_lam_uni is not None
            y_e = np.arcsinh(x_norm.astype(np.float64)).reshape(-1, 1)
            lams = torch.sigmoid(self.logit_lam_uni).detach().cpu().numpy().astype(np.float64)
            tr_np = _uni_ema_traces_numba(y_e, float(lams[0]), float(lams[1]))
            ybs, phis = [], []
            for i in range(0, len(tr_np), batch_size):
                tr_chunk = (
                    torch.from_numpy(np.ascontiguousarray(tr_np[i : i + batch_size], dtype=np.float32))
                    .unsqueeze(0)
                    .to(dev)
                )
                c_len = tr_chunk.shape[1]
                emb = self.ch_emb.view(1, 1, 1, self.d_node).expand(1, c_len, 1, self.d_node)
                peer_ctx = self.uni_proj(tr_chunk).unsqueeze(2)
                phi_raw = self.ca3_mlp(torch.cat([peer_ctx, emb], dim=-1))
                phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
                yb = (
                    torch.sum(self.w_base.view(1, 1, 1, self.d_ca3) * phi, dim=-1)
                    + self.b_base.view(1, 1, 1)
                )
                ybs.append(yb[0].cpu().numpy().astype(np.float64))
                phis.append(phi[0].cpu().numpy().astype(np.float64))
            return y_e, np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)
        ys, ybs, phis = [], [], []
        for i in range(0, len(x_norm), batch_size):
            chunk = torch.from_numpy(np.ascontiguousarray(x_norm[i : i + batch_size])).unsqueeze(0).to(dev)
            y_e, y_b, ph = self.encode_ca3(chunk)
            ys.append(y_e[0].cpu().numpy().astype(np.float64))
            ybs.append(y_b[0].cpu().numpy().astype(np.float64))
            phis.append(ph[0].cpu().numpy().astype(np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)

    def _btsp_params_numpy(self) -> tuple[np.ndarray, float, np.ndarray, float, float, float]:
        with torch.no_grad():
            lam_d = torch.sigmoid(self.logit_lam_d).cpu().numpy().astype(np.float64)
            lam_p = float(torch.sigmoid(self.logit_lam_p).item())
            lam_e = torch.sigmoid(self.logit_lam_e).cpu().numpy().astype(np.float64)
            eta = float((0.95 * torch.sigmoid(self.raw_eta)).item())
            theta = float(F.softplus(self.raw_theta).item())
            rho = float(0.02 * torch.sigmoid(self.raw_rho).item())
        return lam_d, lam_p, lam_e, eta, theta, rho

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        return _btsp_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64),
            np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64),
            lam_d,
            lam_p,
            lam_e,
            eta if enable_plasticity else 0.0,
            theta,
            rho,
            self.w_max,
            bool(enable_plasticity and eta > 0.0),
            bool(getattr(self, "single_pop", False)),
            bool(getattr(self, "ungated_plateau", False)),
            bool(getattr(self, "unbounded_hebbian", False)),
        )

    def fit_two_phase(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        q_wins: np.ndarray,
        device: torch.device,
        p1_epochs: int = 30,
        p2_epochs: int = 45,
        seed: int = 42,
        run_phase1: bool = True,
    ) -> Dict[str, float]:
        """Train stable CA3->CA1 backbone on ``tr_wins``, then meta-learn BTSP on ``(sel_wins, q_wins)``."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)

        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        x_q = q_wins[:, -1, :].astype(np.float32, copy=False)
        if run_phase1:
            best_val = fit_phase1_backbone(self, tr_wins, sel_wins, device, p1_epochs=p1_epochs, seed=seed)[3]
        else:
            self.x_mu_, self.x_sd_ = _fit_standardizer(_training_tail(tr_wins))
            best_val = _phase1_selection_mse(self, x_sel, device)
        for p in self.phase1_parameters():
            p.requires_grad_(False)

        # Phase 2: Freeze backbone; meta-learn (or fix) BTSP parameters on disjoint nominal (x_sel, x_q)
        p2_meta_mse = best_val
        if self.skip_meta_bptt:
            with torch.no_grad():
                self.logit_lam_d.fill_(2.44)   # sigmoid ~ 0.92
                self.logit_lam_p.fill_(2.59)   # sigmoid ~ 0.93
                self.logit_lam_e.fill_(1.59)   # sigmoid ~ 0.83
                self.raw_eta.fill_(-2.1401)    # 0.95 * sigmoid(-2.1401) ~= 0.10
                self.raw_theta.fill_(-0.31)    # softplus ~ 0.55
                self.raw_rho.fill_(-2.20)      # 0.02 * sigmoid ~ 0.002
        else:
            self.eval()
            episodes = _phase2_episodes(self, x_sel, x_q, device)
            if episodes is not None:
                bat_y, bat_yb, bat_phi = episodes
                p2_other = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_theta, self.raw_rho]
                p2_params = p2_other + [self.raw_eta]
                opt2 = torch.optim.AdamW(
                    [{"params": p2_other, "lr": 2e-2}, {"params": [self.raw_eta], "lr": 1e-1}],
                    weight_decay=1e-2,
                )
                warm = min(8, bat_y.shape[1] // 4)
                mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
                for _ in range(p2_epochs):
                    opt2.zero_grad(set_to_none=True)
                    eta_t = 0.95 * torch.sigmoid(self.raw_eta)
                    _, _, d_pl, _, _ = _btsp_rollout_jit(
                        bat_y,
                        bat_yb,
                        bat_phi,
                        torch.sigmoid(self.logit_lam_d),
                        torch.sigmoid(self.logit_lam_p),
                        torch.sigmoid(self.logit_lam_e),
                        eta_t,
                        F.softplus(self.raw_theta),
                        0.02 * torch.sigmoid(self.raw_rho),
                        self.w_max,
                        True,
                        self.single_pop,
                        self.ungated_plateau,
                        self.unbounded_hebbian,
                    )
                    mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                    loss2 = (mse_pl / mse_st) + self.eta_l1 * eta_t
                    loss2.backward()
                    torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                    opt2.step()
                p2_meta_mse = float(mse_pl.detach().item())

        # Fit score filters and the nominal skill R^2 on the same disjoint blocks
        self.w_skill_ = _fit_score_filters(self, self._encode_ca3_batched(x_sel), self._encode_ca3_batched(x_q))

        eta_v = float((0.95 * torch.sigmoid(self.raw_eta)).item())
        theta_v = float(F.softplus(self.raw_theta).item())
        self.telemetry_ = {
            "learned_eta": eta_v,
            "learned_theta": theta_v,
            "w_skill_r2": self.w_skill_,
            "p1_val_mse": best_val,
            "p2_meta_mse": p2_meta_mse,
        }
        return dict(self.telemetry_)

    def score_block(
        self, wins: np.ndarray, enable_plasticity: bool = True
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Score a block strictly causally via resolvent-whitened somatic ``d_eff`` norms."""
        if self._whiten_pl is None or self._whiten_nopl is None:
            raise RuntimeError("TwoPopNeuralBTSPModel must be fit via fit_two_phase before scoring.")
        n_steps = len(wins)
        if n_steps == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0, "mean_plat_gate": 0.0, "missing_rate": 0.0}

        x_raw = wins[:, -1, :].astype(np.float32, copy=False)
        info = {"missing_rate": float(np.mean(~np.isfinite(x_raw)))}
        ye, yb, ph = self._encode_ca3_batched(x_raw)
        d_eff, vd, _, max_w, mean_g = self._rollout_np(ye, yb, ph, enable_plasticity=enable_plasticity)
        info.update(max_abs_w=float(max_w), mean_plat_gate=float(mean_g))
        wh = self._whiten_pl if enable_plasticity else self._whiten_nopl
        sc_d = np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
        if bool(getattr(self, "score_vd", False)) and "w_v" in wh:
            sc_v = np.linalg.norm((vd - wh["mu_v"][None, :]) @ wh["w_v"], axis=1).astype(np.float32)
            sc_out = np.maximum(sc_d / float(wh["q_d"]), sc_v / float(wh["q_v"])).astype(np.float32)
            return sc_out, info
        return sc_d, info


__all__ = [
    "TwoPopNeuralBTSPModel",
    "_btsp_rollout_jit",
    "_btsp_rollout_numba",
    "_uni_ema_traces_jit",
    "_uni_ema_traces_numba",
    "fit_phase1_backbone",
]
