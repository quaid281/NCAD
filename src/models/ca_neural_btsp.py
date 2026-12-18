"""Cell-Autonomous Scale-Free Two-Population Neural BTSP Architecture (V2).

Upgrades ``TwoPopNeuralBTSPModel`` strictly inside the biological fast-weight
plasticity layer while reusing the exact zero-self-leakage LOO CA3 encoder and
preserving Propositions 1-3 identically:
  1. Cell-autonomous per-channel stabilized vs. plastic competition (``mix_g_k``)
     eliminating cross-channel crosstalk when a subset of sensors shifts regime.
  2. Scale-free neuron-autonomous apical dendritic plateau gating
     ``g_plat_k(t) = sigmoid(4 * (sqrt(V_{d,k}(t)^2 + 1e-6) - theta_k * sigma_{nom,k}))``,
     where ``sigma_{nom,k}`` is channel k's nominal stabilized residual RMS on
     ``X_sel``, resolving the raw-unit threshold starvation on low-MSE streams.
  3. Smooth strictly positive per-channel plasticity rate
     ``eta_k = 0.95 * sigmoid(raw_eta_k)`` (eliminating dead-ReLU collapse)
     with fast learnable trace initialization and exact Milstein-Magee
     convex-combination bounded updates (``|W|, |b| < w_max``).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import TwoPopNeuralBTSPModel, _build_whitener_from_residuals


@torch.jit.script
def _ca_btsp_rollout_jit(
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly causal cell-autonomous Two-Population Milstein-Magee BTSP rollout."""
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
    eta_b = eta.view(1, k_ch)
    theta_b = theta.view(1, k_ch)

    max_w = torch.zeros((), device=dev, dtype=dtp)
    plat_sum = torch.zeros((), device=dev, dtype=dtp)
    plat_cnt = 0

    for t in range(n_steps):
        phi_t = phi_all[:, t, :, :]
        d_st = y_ec3[:, t, :] - y_base[:, t, :]
        d_pl = d_st - (torch.sum(w_pl_mat * phi_t, dim=-1) + b_btsp)

        mix_g = torch.sigmoid(6.0 * (d_st * d_st - d_pl * d_pl))
        d_eff = (1.0 - mix_g) * d_st + mix_g * d_pl
        vd = lam_d_b * vd + (1.0 - lam_d_b) * d_eff

        d_eff_out[:, t, :] = d_eff
        vd_out[:, t, :] = vd
        d_pl_out[:, t, :] = d_pl

        e = lam_e_b * e + (1.0 - lam_e_b) * phi_t
        if enable_plasticity and t > 4:
            vd_mag = torch.sqrt(vd * vd + 1e-6)
            g_plat = torch.sigmoid(4.0 * (vd_mag - theta_b))
            plat_sum = plat_sum + torch.mean(g_plat)
            plat_cnt += 1
            q = lam_p * q + (1.0 - lam_p) * (g_plat * d_pl)

            e_sq = torch.sum(e * e, dim=-1, keepdim=True) + 1.0
            drive_w = eta_b.unsqueeze(-1) * (q.unsqueeze(-1) * e) / e_sq
            ap = F.relu(drive_w)
            ap = ap / (1.0 + ap)
            am = F.relu(-drive_w)
            am = am / (1.0 + am)
            w_dec = (1.0 - rho) * w_pl_mat
            w_pl_mat = w_dec + (w_max - w_dec) * ap - (w_max + w_dec) * am

            e_sq_s = e_sq.squeeze(-1)
            drive_b = eta_b * q / e_sq_s
            apb = F.relu(drive_b)
            apb = apb / (1.0 + apb)
            amb = F.relu(-drive_b)
            amb = amb / (1.0 + amb)
            b_dec = (1.0 - rho) * b_btsp
            b_btsp = b_dec + (w_max - b_dec) * apb - (w_max + b_dec) * amb

            step_max = torch.maximum(torch.max(w_pl_mat.abs()), torch.max(b_btsp.abs()))
            max_w = torch.maximum(max_w, step_max)

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else torch.zeros((), device=dev, dtype=dtp)
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


@njit(cache=True)
def _ca_btsp_rollout_numba(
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
    enable_plasticity: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Numba mirror of ``_ca_btsp_rollout_jit`` for fast full-resolution inference."""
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
    any_eta = False
    for k in range(k_ch):
        if eta[k] > 0.0:
            any_eta = True
            break

    for t in range(n_steps):
        for k in range(k_ch):
            dst = y_ec3[t, k] - y_base[t, k]
            dot_w = b_btsp[k]
            for d in range(d_ca3):
                dot_w += w_pl_mat[k, d] * phi_all[t, k, d]
            dpl = dst - dot_w

            z_mix = 6.0 * (dst * dst - dpl * dpl)
            if z_mix > 40.0:
                mix_g = 1.0
            elif z_mix < -40.0:
                mix_g = 0.0
            else:
                mix_g = 1.0 / (1.0 + np.exp(-z_mix))

            deff = (1.0 - mix_g) * dst + mix_g * dpl
            v = lam_d[k] * vd[k] + (1.0 - lam_d[k]) * deff
            vd[k] = v
            d_eff_out[t, k] = deff
            vd_out[t, k] = v
            d_pl_out[t, k] = dpl

            for d in range(d_ca3):
                e[k, d] = lam_e[d] * e[k, d] + (1.0 - lam_e[d]) * phi_all[t, k, d]

        if enable_plasticity and any_eta and t > 4:
            step_g_sum = 0.0
            for k in range(k_ch):
                vd_mag = np.sqrt(vd[k] * vd[k] + 1e-6)
                z_plat = 4.0 * (vd_mag - theta[k])
                if z_plat > 40.0:
                    g_plat = 1.0
                elif z_plat < -40.0:
                    g_plat = 0.0
                else:
                    g_plat = 1.0 / (1.0 + np.exp(-z_plat))
                step_g_sum += g_plat

                qk = lam_p * q[k] + one_m_p * (g_plat * d_pl_out[t, k])
                q[k] = qk
                etak = eta[k]
                if etak <= 0.0:
                    continue

                esq = 1.0
                for d in range(d_ca3):
                    ekd = e[k, d]
                    esq += ekd * ekd

                inv_esq = etak / esq
                for d in range(d_ca3):
                    drv = qk * e[k, d] * inv_esq
                    ap = drv / (1.0 + drv) if drv > 0.0 else 0.0
                    am = (-drv) / (1.0 - drv) if drv < 0.0 else 0.0
                    wdec = one_m_rho * w_pl_mat[k, d]
                    wn = wdec + (w_max - wdec) * ap - (w_max + wdec) * am
                    w_pl_mat[k, d] = wn
                    aw = -wn if wn < 0.0 else wn
                    if aw > max_w:
                        max_w = aw

                drvb = qk * inv_esq
                apb = drvb / (1.0 + drvb) if drvb > 0.0 else 0.0
                amb = (-drvb) / (1.0 - drvb) if drvb < 0.0 else 0.0
                bdec = one_m_rho * b_btsp[k]
                bn = bdec + (w_max - bdec) * apb - (w_max + bdec) * amb
                b_btsp[k] = bn
                ab = -bn if bn < 0.0 else bn
                if ab > max_w:
                    max_w = ab

            plat_sum += step_g_sum / float(k_ch)
            plat_cnt += 1

    mean_g = plat_sum / float(plat_cnt) if plat_cnt > 0 else 0.0
    return d_eff_out, vd_out, d_pl_out, max_w, mean_g


class CellAutonomousNeuralBTSPModel(nn.Module):
    """Cell-Autonomous Scale-Free Two-Population Neural BTSP (V2)."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.01,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_node = int(d_node)
        self.d_ca3 = int(d_ca3)
        self.w_max = float(w_max)
        self.eta_l1 = float(eta_l1)

        # Canonical zero-self-leakage LOO CA3 encoder (reused without duplication)
        self.backbone = TwoPopNeuralBTSPModel(
            input_dim=self.input_dim, d_node=self.d_node, d_ca3=self.d_ca3, w_max=self.w_max
        )

        # Cell-autonomous biophysical BTSP parameters trained via Phase-2 BPTT
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 0.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(0.0))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 0.0))
        self.raw_eta = nn.Parameter(torch.full((self.input_dim,), -1.2))
        self.raw_theta = nn.Parameter(torch.full((self.input_dim,), -0.5))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.register_buffer("sig_nom", torch.ones(self.input_dim))

        self._whiten_pl: Optional[dict[str, np.ndarray]] = None
        self._whiten_nopl: Optional[dict[str, np.ndarray]] = None
        self.w_skill_: float = 0.0
        self.telemetry_: dict[str, float] = {}

    def param_count(self) -> int:
        p1 = [
            self.backbone.ch_emb, self.backbone.mix_w, self.backbone.w_base, self.backbone.b_base,
            *self.backbone.node_mlp.parameters(), *self.backbone.ca3_mlp.parameters(),
        ]
        if self.backbone.uni_proj is not None and self.backbone.logit_lam_uni is not None:
            p1.extend([self.backbone.logit_lam_uni, *self.backbone.uni_proj.parameters()])
        p2 = [self.logit_lam_d, self.logit_lam_p, self.logit_lam_e, self.raw_eta, self.raw_theta, self.raw_rho]
        return int(sum(p.numel() for p in p1) + sum(p.numel() for p in p2))

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone.encode_ca3(x_seq)

    def _btsp_params_numpy(self) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
        with torch.no_grad():
            lam_d = torch.sigmoid(self.logit_lam_d).cpu().numpy().astype(np.float64)
            lam_p = float(torch.sigmoid(self.logit_lam_p).item())
            lam_e = torch.sigmoid(self.logit_lam_e).cpu().numpy().astype(np.float64)
            eta = (0.95 * torch.sigmoid(self.raw_eta)).cpu().numpy().astype(np.float64)
            theta = (F.softplus(self.raw_theta) * self.sig_nom).cpu().numpy().astype(np.float64)
            rho = float(0.02 * torch.sigmoid(self.raw_rho).item())
        return lam_d, lam_p, lam_e, eta, theta, rho

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        eta_eff = eta if enable_plasticity else np.zeros_like(eta)
        return _ca_btsp_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64),
            np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64),
            lam_d,
            lam_p,
            lam_e,
            eta_eff,
            theta,
            rho,
            self.w_max,
            bool(enable_plasticity and np.any(eta_eff > 0.0)),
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
        phase1_source: Optional[TwoPopNeuralBTSPModel] = None,
    ) -> Dict[str, float]:
        """Train (or reuse frozen) LOO CA3 backbone, then meta-learn cell-autonomous BTSP on (sel, q)."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)

        if phase1_source is not None:
            assert phase1_source.x_mu_ is not None and phase1_source.x_sd_ is not None
            snap = {k: v.detach().cpu().clone() for k, v in phase1_source.state_dict().items()}
            self.backbone.load_state_dict({k: v.to(device) for k, v in snap.items()})
            self.backbone.x_mu_ = phase1_source.x_mu_.copy()
            self.backbone.x_sd_ = phase1_source.x_sd_.copy()
            p1_val_mse = float(phase1_source.telemetry_.get("p1_val_mse", 0.0))
        else:
            tel1 = self.backbone.fit_two_phase(
                tr_wins, sel_wins, q_wins, device, p1_epochs=p1_epochs, p2_epochs=1, seed=seed
            )
            p1_val_mse = float(tel1["p1_val_mse"])

        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        x_q = q_wins[:, -1, :].astype(np.float32, copy=False)
        ys, ybs, phs = self.backbone._encode_ca3_batched(x_sel)
        yq, ybq, phq = self.backbone._encode_ca3_batched(x_q)

        # Per-channel nominal residual RMS strictly on X_sel for scale-free plateau gating
        warm_s = min(16, max(0, len(ys) // 4))
        sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
        with torch.no_grad():
            self.sig_nom.copy_(torch.from_numpy(sig_np).to(device))

        # Phase 2: Exact stride-1 BPTT on disjoint nominal (X_sel, X_q) episodes
        ep_y, ep_yb, ep_phi = [], [], []
        blk_pairs = [(by, byb, bph) for by, byb, bph in ((ys, ybs, phs), (yq, ybq, phq)) if len(by) >= 16]
        if blk_pairs:
            l_ep = min(192, min(len(b[0]) for b in blk_pairs))
            for b_y, b_yb, b_ph in blk_pairs:
                n_b = len(b_y)
                hop = max(32, (n_b - l_ep) // 31 + 1) if n_b > l_ep else 1
                for s in range(0, n_b - l_ep + 1, hop):
                    ep_y.append(torch.from_numpy(b_y[s : s + l_ep].astype(np.float32)))
                    ep_yb.append(torch.from_numpy(b_yb[s : s + l_ep].astype(np.float32)))
                    ep_phi.append(torch.from_numpy(b_ph[s : s + l_ep].astype(np.float32)))

        p2_meta_mse = p1_val_mse
        if ep_y and p2_epochs > 0:
            bat_y = torch.stack(ep_y, dim=0).to(device)
            bat_yb = torch.stack(ep_yb, dim=0).to(device)
            bat_phi = torch.stack(ep_phi, dim=0).to(device)
            p2_params = [
                self.logit_lam_d, self.logit_lam_p, self.logit_lam_e,
                self.raw_eta, self.raw_theta, self.raw_rho,
            ]
            opt2 = torch.optim.AdamW(p2_params, lr=3e-2)
            warm = min(12, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta_t = 0.95 * torch.sigmoid(self.raw_eta)
                theta_t = F.softplus(self.raw_theta) * self.sig_nom
                _, _, d_pl, _, _ = _ca_btsp_rollout_jit(
                    bat_y,
                    bat_yb,
                    bat_phi,
                    torch.sigmoid(self.logit_lam_d),
                    torch.sigmoid(self.logit_lam_p),
                    torch.sigmoid(self.logit_lam_e),
                    eta_t,
                    theta_t,
                    0.02 * torch.sigmoid(self.raw_rho),
                    self.w_max,
                    True,
                )
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + self.eta_l1 * torch.mean(eta_t)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        ds_p, _, ps_p, _, _ = self._rollout_np(ys, ybs, phs, enable_plasticity=True)
        dq_p, _, pq_p, _, _ = self._rollout_np(yq, ybq, phq, enable_plasticity=True)
        self._whiten_pl = _build_whitener_from_residuals([ds_p, dq_p])

        ds_n, _, _, _, _ = self._rollout_np(ys, ybs, phs, enable_plasticity=False)
        dq_n, _, _, _, _ = self._rollout_np(yq, ybq, phq, enable_plasticity=False)
        self._whiten_nopl = _build_whitener_from_residuals([ds_n, dq_n])

        y_ref = np.concatenate([ys[min(16, len(ys) // 4) :], yq[min(16, len(yq) // 4) :]], axis=0)
        p_ref = np.concatenate([ps_p[min(16, len(ps_p) // 4) :], pq_p[min(16, len(pq_p) // 4) :]], axis=0)
        r2_meta = float(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6))
        self.w_skill_ = float(np.clip(r2_meta, 0.0, 1.0))

        with torch.no_grad():
            eta_mean = float((0.95 * torch.sigmoid(self.raw_eta)).mean().item())
            theta_mean = float((F.softplus(self.raw_theta) * self.sig_nom).mean().item())
        self.telemetry_ = {
            "learned_eta": eta_mean,
            "learned_theta": theta_mean,
            "w_skill_r2": self.w_skill_,
            "p1_val_mse": p1_val_mse,
            "p2_meta_mse": p2_meta_mse,
            "n_params": float(self.param_count()),
        }
        return dict(self.telemetry_)

    def score_block(
        self, wins: np.ndarray, enable_plasticity: bool = True
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Score a block strictly causally via resolvent-whitened cell-autonomous ``d_eff``."""
        if self._whiten_pl is None or self._whiten_nopl is None:
            raise RuntimeError("CellAutonomousNeuralBTSPModel must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            return np.zeros(0, dtype=np.float32), {"max_abs_w": 0.0, "mean_plat_gate": 0.0}

        x_raw = wins[:, -1, :].astype(np.float32, copy=False)
        ye, yb, ph = self.backbone._encode_ca3_batched(x_raw)
        d_eff, _, _, max_w, mean_g = self._rollout_np(ye, yb, ph, enable_plasticity=enable_plasticity)
        wh = self._whiten_pl if enable_plasticity else self._whiten_nopl
        sc_d = np.linalg.norm((d_eff - wh["mu_d"][None, :]) @ wh["w_d"], axis=1).astype(np.float32)
        return sc_d, {"max_abs_w": float(max_w), "mean_plat_gate": float(mean_g)}


__all__ = [
    "CellAutonomousNeuralBTSPModel",
    "_ca_btsp_rollout_jit",
    "_ca_btsp_rollout_numba",
]
