"""Spatiotemporal CA3 encoder ablations over the frozen TwoPopNeuralBTSPModel head.

Tests two principled causal temporal extensions without duplicating the BTSP rollout:
  - ``peer_tcn``: Strict zero-self-leakage dilated causal TCN operating strictly
    on the zero-diagonal peer context ``p_{1:t, k}`` (preserves Proposition 2
    identically: ``d phi_{t,k} / d x_{tau,k} == 0`` for all ``t, tau``).
  - ``self_lag_tcn``: Strictly lagged (``tau >= 1``) causal TCN on each channel's
    own past ``y_{<t, k}`` concatenated with zero-diagonal peers ``p_{t, k}``
    (preserves ``d phi_{t,k} / d x_{tau,k} == 0`` for all ``tau >= t`` while
    testing temporal rhythm/phase visibility vs. persistence shortcut risk).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _build_whitener_from_residuals,
    _btsp_rollout_jit,
    _uni_ema_traces_jit,
)


class _CausalDilatedBlock(nn.Module):
    """Compact 2-layer depthwise causal dilated convolution (receptive field = 11)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=1, groups=channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=4, groups=channels)
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Apply strictly causal depthwise convolutions to ``[N, T, C]``."""
        x_t = x_seq.transpose(1, 2)
        h = F.gelu(self.conv1(F.pad(x_t, (2, 0))))
        h = F.gelu(self.conv2(F.pad(h, (8, 0))))
        return self.proj(h.transpose(1, 2))


class SpatioTemporalNeuralBTSPModel(TwoPopNeuralBTSPModel):
    """Spatiotemporal CA3 encoder sharing the canonical TwoPopNeuralBTSP rollout."""

    RECEPTIVE_HALO = 12

    def __init__(
        self,
        input_dim: int,
        temporal_mode: str = "peer_tcn",
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.05,
        meta_stride: int = 4,
    ) -> None:
        if temporal_mode not in {"peer_tcn", "self_lag_tcn"}:
            raise ValueError(f"Unsupported temporal_mode={temporal_mode!r}")
        super().__init__(
            input_dim=input_dim,
            d_node=d_node,
            d_ca3=d_ca3,
            w_max=w_max,
            eta_l1=eta_l1,
            meta_stride=meta_stride,
        )
        self.temporal_mode = str(temporal_mode)
        self.peer_tcn = _CausalDilatedBlock(d_node)
        self.self_tcn: nn.Module | None = None
        if self.temporal_mode == "self_lag_tcn":
            self.self_tcn = nn.Sequential(
                nn.Conv1d(1, d_node, kernel_size=3, dilation=1),
                nn.GELU(),
                nn.Conv1d(d_node, d_node, kernel_size=3, dilation=4, groups=d_node),
                nn.GELU(),
            )
            self.self_proj = nn.Linear(d_node, d_node)
            nn.init.zeros_(self.self_proj.weight)
            nn.init.zeros_(self.self_proj.bias)

    def _causal_self_features(self, y_ec3: torch.Tensor) -> torch.Tensor:
        """Compute strictly lagged (``tau >= 1``) causal temporal features from ``y_{<t, k}``."""
        assert self.self_tcn is not None
        bsz, n_steps, k_ch = y_ec3.shape
        # Shift strictly right by 1 step so y_{t, k} has exact zero gradient into features at t
        y_lag = F.pad(y_ec3[:, :-1, :], (0, 0, 1, 0))
        x_in = y_lag.permute(0, 2, 1).reshape(bsz * k_ch, 1, n_steps)
        c1, g1, c2, g2 = self.self_tcn[0], self.self_tcn[1], self.self_tcn[2], self.self_tcn[3]
        h = g1(c1(F.pad(x_in, (2, 0))))
        h = g2(c2(F.pad(h, (8, 0))))
        h_out = self.self_proj(h.transpose(1, 2))
        return h_out.view(bsz, k_ch, n_steps, self.d_node).permute(0, 2, 1, 3)

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets, static baseline, and spatiotemporal CA3 features."""
        bsz, n_steps, k_ch = x_seq.shape
        y_ec3 = torch.asinh(x_seq)
        emb = self.ch_emb.view(1, 1, k_ch, self.d_node).expand(bsz, n_steps, k_ch, self.d_node)
        if k_ch > 1:
            node_in = torch.cat([y_ec3.unsqueeze(-1), emb], dim=-1)
            h_node = self.node_mlp(node_in)
            m_off = self.mix_w * self.off_diag
            peer_inst = torch.einsum("kj,btjd->btkd", m_off, h_node)
            p_flat = peer_inst.permute(0, 2, 1, 3).reshape(bsz * k_ch, n_steps, self.d_node)
            peer_dyn = self.peer_tcn(p_flat).view(bsz, k_ch, n_steps, self.d_node).permute(0, 2, 1, 3)
            peer_ctx = peer_inst + peer_dyn
        else:
            assert self.uni_proj is not None and self.logit_lam_uni is not None
            tr_buf = _uni_ema_traces_jit(y_ec3, torch.sigmoid(self.logit_lam_uni))
            peer_ctx = self.uni_proj(tr_buf).unsqueeze(2)

        if self.temporal_mode == "self_lag_tcn":
            peer_ctx = peer_ctx + self._causal_self_features(y_ec3)

        phi_raw = self.ca3_mlp(torch.cat([peer_ctx, emb], dim=-1))
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = (
            torch.sum(self.w_base.view(1, 1, k_ch, self.d_ca3) * phi, dim=-1)
            + self.b_base.view(1, 1, k_ch)
        )
        return y_ec3, y_base, phi

    @torch.inference_mode()
    def _encode_ca3_batched(
        self, x_raw: np.ndarray, batch_size: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chunked encoding with causal left halo so dilated convolutions have zero seam error."""
        self.eval()
        x_norm = self._standardize(x_raw)
        dev = next(self.parameters()).device
        n_total = len(x_norm)
        halo = self.RECEPTIVE_HALO
        ys, ybs, phis = [], [], []
        for start in range(0, n_total, batch_size):
            end = min(n_total, start + batch_size)
            h_start = max(0, start - halo)
            trim = start - h_start
            chunk = torch.from_numpy(np.ascontiguousarray(x_norm[h_start:end])).unsqueeze(0).to(dev)
            y_e, y_b, ph = self.encode_ca3(chunk)
            ys.append(y_e[0, trim:].cpu().numpy().astype(np.float64))
            ybs.append(y_b[0, trim:].cpu().numpy().astype(np.float64))
            phis.append(ph[0, trim:].cpu().numpy().astype(np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)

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
        """Train spatiotemporal CA3 on contiguous temporal subsequences, then run Phase-2 BPTT."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(device)

        x_tr_seq = tr_wins[:, -1, :].astype(np.float32, copy=False)
        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        x_q = q_wins[:, -1, :].astype(np.float32, copy=False)
        self.x_mu_ = x_tr_seq.mean(axis=0).astype(np.float32)
        self.x_sd_ = np.maximum(x_tr_seq.std(axis=0), 1e-4).astype(np.float32)

        p1_params = (
            [self.ch_emb, self.mix_w, self.w_base, self.b_base]
            + list(self.node_mlp.parameters())
            + list(self.ca3_mlp.parameters())
            + list(self.peer_tcn.parameters())
        )
        if self.uni_proj is not None and self.logit_lam_uni is not None:
            p1_params = p1_params + [self.logit_lam_uni] + list(self.uni_proj.parameters())
        if self.self_tcn is not None:
            p1_params = p1_params + list(self.self_tcn.parameters()) + list(self.self_proj.parameters())

        sel_t = torch.from_numpy(np.ascontiguousarray(self._standardize(x_sel))).to(device)
        best_val = float("inf")
        if run_phase1:
            # Build contiguous 32-step training slices from tr_wins to exercise causal convolutions
            seg_len = min(32, tr_wins.shape[1]) if tr_wins.shape[1] >= 16 else 1
            if seg_len >= 16:
                n_w = len(tr_wins)
                idx = np.linspace(0, n_w - 1, min(n_w, 512), dtype=int)
                tr_blocks = self._standardize(tr_wins[idx, -seg_len:, :].reshape(-1, self.input_dim)).reshape(
                    len(idx), seg_len, self.input_dim
                )
            else:
                tr_n = self._standardize(x_tr_seq)
                tr_blocks = tr_n[None, :, :]
            tr_t = torch.from_numpy(np.ascontiguousarray(tr_blocks)).to(device)

            opt1 = torch.optim.AdamW(p1_params, lr=5e-3, weight_decay=1e-3)
            best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            bs = min(64, max(4, len(tr_t) // 4))
            warm_p1 = min(self.RECEPTIVE_HALO, max(0, tr_t.shape[1] // 3))
            for _ in range(p1_epochs):
                self.train()
                perm = torch.randperm(len(tr_t), device=device)
                for i in range(0, len(perm), bs):
                    b = tr_t[perm[i : i + bs]]
                    opt1.zero_grad(set_to_none=True)
                    y_e, y_b, _ = self.encode_ca3(b)
                    loss = F.mse_loss(y_b[:, warm_p1:], y_e[:, warm_p1:])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(p1_params, 1.0)
                    opt1.step()

                self.eval()
                with torch.inference_mode():
                    ye_s, yb_s, _ = self.encode_ca3(sel_t.unsqueeze(0))
                    w_s = min(self.RECEPTIVE_HALO, max(0, sel_t.shape[0] // 4))
                    v_mse = float(F.mse_loss(yb_s[:, w_s:], ye_s[:, w_s:]).item())
                    if v_mse < best_val:
                        best_val = v_mse
                        best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            self.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        for p in p1_params:
            p.requires_grad_(False)

        # Phase 2: identical scale-free BPTT on frozen full-rate spatiotemporal CA3 features
        self.eval()
        ys_np, ybs_np, phs_np = self._encode_ca3_batched(x_sel)
        yq_np, ybq_np, phq_np = self._encode_ca3_batched(x_q)
        ep_y_list, ep_yb_list, ep_ph_list = [], [], []
        strided = [
            (a[:: self.meta_stride], b[:: self.meta_stride], c[:: self.meta_stride])
            for a, b, c in ((ys_np, ybs_np, phs_np), (yq_np, ybq_np, phq_np))
            if len(a[:: self.meta_stride]) >= 16
        ]
        if strided:
            l_ep = min(128, min(len(t[0]) for t in strided))
            for a, b, c in strided:
                for s in range(0, len(a) - l_ep + 1, 32):
                    ep_y_list.append(torch.from_numpy(a[s : s + l_ep].astype(np.float32)).to(device))
                    ep_yb_list.append(torch.from_numpy(b[s : s + l_ep].astype(np.float32)).to(device))
                    ep_ph_list.append(torch.from_numpy(c[s : s + l_ep].astype(np.float32)).to(device))

        p2_params = [
            self.logit_lam_d,
            self.logit_lam_p,
            self.logit_lam_e,
            self.raw_eta,
            self.raw_theta,
            self.raw_rho,
        ]
        for p in p2_params:
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(p2_params, lr=2e-2)
        p2_meta_mse = best_val
        if ep_y_list:
            ep_y = torch.stack(ep_y_list, dim=0)
            ep_yb = torch.stack(ep_yb_list, dim=0)
            ep_ph = torch.stack(ep_ph_list, dim=0)
            warm = min(8, ep_y.shape[1] // 4)
            mse_st = torch.mean((ep_y[:, warm:] - ep_yb[:, warm:]) ** 2).detach() + 1e-4
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                _, _, d_pl, _, _ = _btsp_rollout_jit(
                    ep_y,
                    ep_yb,
                    ep_ph,
                    torch.sigmoid(self.logit_lam_d),
                    torch.sigmoid(self.logit_lam_p),
                    torch.sigmoid(self.logit_lam_e),
                    F.relu(self.raw_eta),
                    F.softplus(self.raw_theta),
                    0.02 * torch.sigmoid(self.raw_rho),
                    self.w_max,
                    True,
                    False,
                    False,
                    False,
                )
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + self.eta_l1 * F.relu(self.raw_eta)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

        ds_p, _, ps_p, _, _ = self._rollout_np(ys_np, ybs_np, phs_np, enable_plasticity=True)
        dq_p, _, pq_p, _, _ = self._rollout_np(yq_np, ybq_np, phq_np, enable_plasticity=True)
        self._whiten_pl = _build_whitener_from_residuals([ds_p, dq_p])

        ds_n, _, _, _, _ = self._rollout_np(ys_np, ybs_np, phs_np, enable_plasticity=False)
        dq_n, _, _, _, _ = self._rollout_np(yq_np, ybq_np, phq_np, enable_plasticity=False)
        self._whiten_nopl = _build_whitener_from_residuals([ds_n, dq_n])

        y_ref = np.concatenate([ys_np[min(16, len(ys_np) // 4) :], yq_np[min(16, len(yq_np) // 4) :]], axis=0)
        p_ref = np.concatenate([ps_p[min(16, len(ps_p) // 4) :], pq_p[min(16, len(pq_p) // 4) :]], axis=0)
        self.w_skill_ = float(np.clip(1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6), 0.0, 1.0))

        self.telemetry_ = {
            "learned_eta": float(F.relu(self.raw_eta).item()),
            "learned_theta": float(F.softplus(self.raw_theta).item()),
            "w_skill_r2": self.w_skill_,
            "p1_val_mse": best_val,
            "p2_meta_mse": p2_meta_mse,
        }
        return dict(self.telemetry_)


__all__ = ["SpatioTemporalNeuralBTSPModel"]
