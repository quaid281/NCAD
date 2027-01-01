"""Directed Command-Modulated FiLM Neural BTSP and Input-Matched Classical Control.

Implements Concept 3 (strictly causal mixed discrete-command / continuous-telemetry
dynamics) as a minimal subclass of ``CellAutonomousNeuralBTSPModel`` with zero
self-leakage (``M_kk == 0`` identically) and bounded Phase-2 plasticity
(``|W_btsp(t)| <= w_max``):
  - Strictly on ``X_tr`` (zero labels, zero val/cal/test peeking), partitions
    channels into discrete/atomic command channels ``B`` (``|supp(x_tr[:, k])| <= 2``)
    and continuous telemetry channels ``F = B^c``.
  - Maintains a strictly causal O(1)-state EMA of discrete commands:
    ``u_bar_t = (1 - alpha_u) * u_bar_{t-1} + alpha_u * u_t`` (``alpha_u = 0.25``).
  - Arm 3a (``FiLMCmdCABTSP``, ``directed_mask=False``): Identity-initialized
    multiplicative FiLM gate on continuous channels' CA3 features ``Phi_{t,k}``
    (``k in F``): ``Phi_tilde_{t,k} = Phi_{t,k} * (1 + tanh(W_film @ u_bar_t + b_film))``
    with ``W_film = 0, b_film = 0`` init. When ``|B| == 0`` or ``|F| == 0``,
    ``Phi_tilde == Phi`` identically with zero extra parameters.
  - Arm 3b (``DirectedFiLMCABTSP``, ``directed_mask=True``): Same FiLM gate plus a
    directed LOO mixing mask where ``F`` receives from ``(F \\ {k}) U B`` while
    ``B`` receives strictly from ``B \\ {k}`` (zero ``F -> B`` drift leakage).
  - Input-matched classical control (``DirectedCmdEMA_NLMS``): Online LOO NLMS
    with the identical ``X_tr`` partition, directed LOO mask, and causal ``u_bar_t``
    command EMA features.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ca_neural_btsp import CellAutonomousNeuralBTSPModel, _ca_btsp_rollout_jit
from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _build_whitener_from_residuals,
    _fit_standardizer,
    _training_tail,
)
from src.models.online_adaptive_baselines import OnlineLOO_NLMS, _to_asinh


def detect_binary_channels(x_tr: np.ndarray) -> np.ndarray:
    """Identify discrete/atomic command channels B (``|supp(x_tr[:, k])| <= 2``) strictly on ``X_tr``."""
    x = np.asarray(x_tr, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array (T, K), got shape {x.shape}.")
    k_ch = x.shape[1]
    bin_mask = np.zeros(k_ch, dtype=bool)
    for k in range(k_ch):
        col = x[:, k]
        fin = col[np.isfinite(col)]
        if len(fin) == 0:
            bin_mask[k] = True
        else:
            bin_mask[k] = len(np.unique(np.round(fin, 6))) <= 2
    return bin_mask


@torch.jit.script
def _causal_ema_jit(u_seq: torch.Tensor, alpha_u: float) -> torch.Tensor:
    """Strictly causal O(1)-state EMA ``u_bar_t = (1 - a) * u_bar_{t-1} + a * u_t`` over ``[B, T, M]``."""
    bsz, n_steps, n_bin = u_seq.shape
    out = torch.empty((bsz, n_steps, n_bin), device=u_seq.device, dtype=u_seq.dtype)
    state = torch.zeros((bsz, n_bin), device=u_seq.device, dtype=u_seq.dtype)
    one_m = 1.0 - alpha_u
    for t in range(n_steps):
        state = one_m * state + alpha_u * u_seq[:, t, :]
        out[:, t, :] = state
    return out


@njit(cache=True)
def _causal_ema_numba(u_seq: np.ndarray, alpha_u: float) -> np.ndarray:
    """Numba mirror of ``_causal_ema_jit`` for contiguous ``[T, M]`` command trajectories."""
    n_steps, n_bin = u_seq.shape
    out = np.empty((n_steps, n_bin), dtype=np.float64)
    state = np.zeros(n_bin, dtype=np.float64)
    one_m = 1.0 - alpha_u
    for t in range(n_steps):
        for j in range(n_bin):
            s = one_m * state[j] + alpha_u * u_seq[t, j]
            state[j] = s
            out[t, j] = s
    return out


def causal_command_ema(u_seq: np.ndarray, alpha_u: float = 0.25) -> np.ndarray:
    """Compute strictly causal command EMA ``u_bar_t`` on a ``[T, M]`` array."""
    u_arr = np.ascontiguousarray(u_seq, dtype=np.float64)
    if u_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (T, M), got shape {u_arr.shape}.")
    if u_arr.shape[1] == 0 or u_arr.shape[0] == 0:
        return np.zeros_like(u_arr, dtype=np.float64)
    return _causal_ema_numba(u_arr, float(alpha_u))


def fit_dual_scoring_heads(
    res_sel: np.ndarray,
    res_q: np.ndarray,
    gain_floor: float = 0.0,
) -> Dict[str, Any]:
    """Fit canonical Resolvent (F=0) and Coord. Cauchy NLL (nu=1) heads strictly on ``(X_sel, X_q)``."""
    wh = _build_whitener_from_residuals([res_sel, res_q], gain_floor=gain_floor)
    parts = [r[min(16, max(0, len(r) // 4)) :] for r in (res_sel, res_q) if len(r) > 0]
    cat = np.concatenate(parts, axis=0).astype(np.float64)
    mu_d = wh["mu_d"].astype(np.float64)
    centered = cat - mu_d[None, :]
    var_ch = np.mean(centered * centered, axis=0)
    pos_v = var_ch[var_ch > 1e-12]
    med_v = float(np.median(pos_v)) if len(pos_v) else 0.0
    delta_ch = float(max(0.02, 0.05 * med_v))
    w_coord = var_ch / ((var_ch + delta_ch) ** 2)
    return {
        "mu_d": mu_d,
        "w_d": wh["w_d"].astype(np.float64),
        "w_coord": w_coord.astype(np.float64),
        "var_ch": var_ch.astype(np.float64),
        "delta_ch": delta_ch,
    }


def apply_scoring_head(res: np.ndarray, head_state: Dict[str, Any], head: str) -> np.ndarray:
    """Apply ``Resolvent`` or ``CauchyNLL`` scoring head to a ``[T, K]`` residual block."""
    if len(res) == 0:
        return np.zeros(0, dtype=np.float32)
    c = res.astype(np.float64, copy=False) - head_state["mu_d"][None, :]
    if head in ("resolvent", "Resolvent", "Resolvent_L2"):
        return np.linalg.norm(c @ head_state["w_d"], axis=1).astype(np.float32)
    if head in ("cauchy_nll", "CauchyNLL", "CoordDamp_CauchyNLL"):
        return np.sum(np.log1p((c * c) * head_state["w_coord"][None, :]), axis=1).astype(np.float32)
    raise ValueError(f"Unknown scoring head: {head}")


class DirectedFiLMNeuralBTSP(CellAutonomousNeuralBTSPModel):
    """Cell-Autonomous Neural BTSP with causal command-EMA FiLM modulation and optional directed LOO mask."""

    def __init__(
        self,
        input_dim: int,
        d_node: int = 16,
        d_ca3: int = 24,
        w_max: float = 2.5,
        eta_l1: float = 0.01,
        gain_floor: float = 0.0,
        directed_mask: bool = False,
        alpha_u: float = 0.25,
        bin_mask: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            d_node=d_node,
            d_ca3=d_ca3,
            w_max=w_max,
            eta_l1=eta_l1,
            gain_floor=gain_floor,
            allow_self=False,
        )
        if not 0.0 < float(alpha_u) <= 1.0:
            raise ValueError(f"alpha_u must lie in (0, 1], got {alpha_u}.")
        self.directed_mask = bool(directed_mask)
        self.alpha_u = float(alpha_u)

        self.register_buffer("bin_mask", torch.zeros(self.input_dim, dtype=torch.bool))
        self.register_buffer("cont_mask", torch.ones(self.input_dim, dtype=torch.bool))
        self.bin_idx_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.cont_idx_: np.ndarray = np.arange(self.input_dim, dtype=np.int64)
        self.n_bin_: int = 0
        self.n_cont_: int = self.input_dim
        self.film_proj: Optional[nn.Linear] = None
        self._dual_pl: Optional[Dict[str, Any]] = None
        self._dual_nopl: Optional[Dict[str, Any]] = None

        if bin_mask is not None:
            self.set_channel_partition(bin_mask)

    @property
    def is_film_active(self) -> bool:
        """True iff both discrete command channels B and continuous channels F are non-empty."""
        return self.film_proj is not None and self.n_bin_ > 0 and self.n_cont_ > 0

    def set_channel_partition(self, bin_mask: np.ndarray) -> None:
        """Freeze the ``X_tr`` binary/continuous partition, directed LOO mask, and identity-init FiLM gate."""
        bm = np.asarray(bin_mask, dtype=bool)
        if bm.shape != (self.input_dim,):
            raise ValueError(f"bin_mask must have shape ({self.input_dim},), got {bm.shape}.")
        cm = ~bm
        dev = self.backbone.off_diag.device

        self.bin_mask.copy_(torch.from_numpy(bm).to(dev))
        self.cont_mask.copy_(torch.from_numpy(cm).to(dev))
        self.bin_idx_ = np.flatnonzero(bm).astype(np.int64)
        self.cont_idx_ = np.flatnonzero(cm).astype(np.int64)
        self.n_bin_ = int(len(self.bin_idx_))
        self.n_cont_ = int(len(self.cont_idx_))

        # Strictly zero diagonal (M_kk == 0); in Arm 3b also block F -> B edges
        mask = 1.0 - torch.eye(self.input_dim, dtype=torch.float32, device=dev)
        if self.directed_mask and self.n_bin_ > 0 and self.n_cont_ > 0:
            mask[self.bin_mask.unsqueeze(1) & self.cont_mask.unsqueeze(0)] = 0.0
        self.backbone.off_diag.copy_(mask)

        if self.n_bin_ > 0 and self.n_cont_ > 0:
            proj = nn.Linear(self.n_bin_, self.d_ca3).to(dev)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.film_proj = proj
        else:
            self.film_proj = None

    def phase1_parameters(self) -> list[nn.Parameter]:
        """All Phase-1 parameters (LOO CA3 backbone plus identity-init FiLM gate when active)."""
        params = list(self.backbone.phase1_parameters())
        if self.film_proj is not None:
            params.extend(self.film_proj.parameters())
        return params

    def param_overhead(self) -> int:
        """Exact count of additional parameters relative to ``CellAutonomousNeuralBTSPModel``."""
        return int(sum(p.numel() for p in self.film_proj.parameters())) if self.film_proj is not None else 0

    def param_count(self) -> int:
        return int(super().param_count() + self.param_overhead())

    def encode_ca3(
        self,
        x_seq: torch.Tensor,
        u_bar_precomp: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets, command-modulated CA3 features ``Phi_tilde``, and CA1 readout ``y_base``."""
        y_ec3, y_base_raw, phi = self.backbone.encode_ca3(x_seq)
        if not self.is_film_active:
            return y_ec3, y_base_raw, phi

        assert self.film_proj is not None
        if u_bar_precomp is None:
            u_bin = y_ec3[:, :, self.bin_mask]
            u_bar = _causal_ema_jit(u_bin, self.alpha_u)
        else:
            u_bar = u_bar_precomp

        gate = 1.0 + torch.tanh(self.film_proj(u_bar))  # [B, T, d_ca3], identity at init
        cm = self.cont_mask.view(1, 1, self.input_dim, 1)
        phi_tilde = torch.where(cm, phi * gate.unsqueeze(2), phi)

        y_base = (
            torch.sum(self.backbone.w_base.view(1, 1, self.input_dim, self.d_ca3) * phi_tilde, dim=-1)
            + self.backbone.b_base.view(1, 1, self.input_dim)
        )
        return y_ec3, y_base, phi_tilde

    @torch.inference_mode()
    def _encode_ca3_batched(
        self, x_raw: np.ndarray, batch_size: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode full trajectories chunked on device while preserving exact causal command EMA state."""
        if not self.is_film_active:
            return self.backbone._encode_ca3_batched(x_raw, batch_size=batch_size)

        self.eval()
        x_norm = self.backbone._standardize(x_raw)
        dev = next(self.backbone.parameters()).device
        y_bin_np = np.arcsinh(x_norm[:, self.bin_idx_].astype(np.float64))
        u_bar_full = _causal_ema_numba(np.ascontiguousarray(y_bin_np, dtype=np.float64), self.alpha_u).astype(np.float32)

        ys, ybs, phis = [], [], []
        for i in range(0, len(x_norm), batch_size):
            x_ch = torch.from_numpy(np.ascontiguousarray(x_norm[i : i + batch_size])).unsqueeze(0).to(dev)
            u_ch = torch.from_numpy(np.ascontiguousarray(u_bar_full[i : i + batch_size])).unsqueeze(0).to(dev)
            y_e, y_b, ph = self.encode_ca3(x_ch, u_bar_precomp=u_ch)
            ys.append(y_e[0].cpu().numpy().astype(np.float64))
            ybs.append(y_b[0].cpu().numpy().astype(np.float64))
            phis.append(ph[0].cpu().numpy().astype(np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(ybs, axis=0), np.concatenate(phis, axis=0)

    def _fit_phase1_film(
        self,
        tr_wins: np.ndarray,
        sel_wins: np.ndarray,
        p1_device: torch.device,
        p1_epochs: int,
        seed: int,
    ) -> float:
        """Train Phase-1 backbone + FiLM gate strictly on ``tr_wins`` with best ``sel_wins`` CPU snapshot."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(p1_device)

        x_tr = _training_tail(tr_wins)
        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        self.backbone.x_mu_, self.backbone.x_sd_ = _fit_standardizer(x_tr)

        x_tr_norm = self.backbone._standardize(x_tr)
        x_sel_norm = self.backbone._standardize(x_sel)

        # Exact chronological causal EMA on X_tr and X_sel (no chunk resets, zero leakage)
        u_tr_full = _causal_ema_numba(
            np.ascontiguousarray(np.arcsinh(x_tr_norm[:, self.bin_idx_].astype(np.float64))), self.alpha_u
        ).astype(np.float32)
        u_sel_full = _causal_ema_numba(
            np.ascontiguousarray(np.arcsinh(x_sel_norm[:, self.bin_idx_].astype(np.float64))), self.alpha_u
        ).astype(np.float32)

        idx = np.linspace(0, len(x_tr_norm) - 1, 6000, dtype=int) if len(x_tr_norm) > 6000 else np.arange(len(x_tr_norm))
        tr_x = torch.from_numpy(np.ascontiguousarray(x_tr_norm[idx][:, None, :])).to(p1_device)
        tr_u = torch.from_numpy(np.ascontiguousarray(u_tr_full[idx][:, None, :])).to(p1_device)
        sel_x = torch.from_numpy(np.ascontiguousarray(x_sel_norm[None, :, :])).to(p1_device)
        sel_u = torch.from_numpy(np.ascontiguousarray(u_sel_full[None, :, :])).to(p1_device)

        params = self.phase1_parameters()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-3)
        best_val = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        bs = min(256, max(16, len(tr_x) // 8))

        for _ in range(p1_epochs):
            self.train()
            perm = torch.randperm(len(tr_x), device=p1_device)
            for i in range(0, len(perm), bs):
                mb = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                y_e, y_b, _ = self.encode_ca3(tr_x[mb], u_bar_precomp=tr_u[mb])
                F.mse_loss(y_b, y_e).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            self.eval()
            with torch.inference_mode():
                ye_s, yb_s, _ = self.encode_ca3(sel_x, u_bar_precomp=sel_u)
                val = float(F.mse_loss(yb_s, ye_s).item())
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

        self.load_state_dict({k: v.to(p1_device) for k, v in best_state.items()})
        for p in params:
            p.requires_grad_(False)
        self.eval()
        return best_val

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
        p1_device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Identify B/F strictly on ``tr_wins``, fit Phase-1 FiLM backbone, then meta-learn Phase-2 CA-BTSP."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        p1_dev = p1_device if p1_device is not None else device
        self.to(p1_dev)

        # Strictly X_tr channel partition (zero labels, zero val/cal/test peeking)
        x_tr = _training_tail(tr_wins)
        bin_mask = detect_binary_channels(x_tr)
        self.set_channel_partition(bin_mask)

        if not self.is_film_active:
            if phase1_source is not None:
                assert phase1_source.x_mu_ is not None and phase1_source.x_sd_ is not None
                snap = {k: v.detach().cpu().clone() for k, v in phase1_source.state_dict().items()}
                self.backbone.load_state_dict({k: v.to(p1_dev) for k, v in snap.items()})
                self.backbone.x_mu_ = phase1_source.x_mu_.copy()
                self.backbone.x_sd_ = phase1_source.x_sd_.copy()
                p1_val_mse = float(phase1_source.telemetry_.get("p1_val_mse", 0.0))
            else:
                tel1 = self.backbone.fit_two_phase(
                    tr_wins, sel_wins, q_wins, p1_dev, p1_epochs=p1_epochs, p2_epochs=1, seed=seed
                )
                p1_val_mse = float(tel1["p1_val_mse"])
        else:
            p1_val_mse = self._fit_phase1_film(tr_wins, sel_wins, p1_dev, p1_epochs=p1_epochs, seed=seed)

        for p in self.phase1_parameters():
            p.requires_grad_(False)
        self.eval()

        x_sel = sel_wins[:, -1, :].astype(np.float32, copy=False)
        x_q = q_wins[:, -1, :].astype(np.float32, copy=False)
        enc_sel = self._encode_ca3_batched(x_sel)
        enc_q = self._encode_ca3_batched(x_q)

        # Move to Phase-2 device (typically CPU for fast stride-1 TorchScript BPTT)
        self.to(device)
        ys, ybs, _ = enc_sel
        warm_s = min(16, max(0, len(ys) // 4))
        sig_np = np.sqrt(np.mean((ys[warm_s:] - ybs[warm_s:]) ** 2, axis=0) + 1e-4).astype(np.float32)
        with torch.no_grad():
            self.sig_nom.copy_(torch.from_numpy(sig_np).to(device))

        # Phase 2: Exact CA-NeuralBTSP stride-1 BPTT on disjoint nominal (X_sel, X_q)
        ep_y, ep_yb, ep_phi = [], [], []
        blk_pairs = [(by, byb, bph) for by, byb, bph in (enc_sel, enc_q) if len(by) >= 16]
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
            opt2 = torch.optim.AdamW(p2_params, lr=3e-2, weight_decay=1e-2)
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

        # Fit both Resolvent (F=0) and Coord. Cauchy NLL heads strictly on (X_sel, X_q)
        runs_nopl = [self._rollout_np(*enc, enable_plasticity=False) for enc in (enc_sel, enc_q)]
        runs_pl = [self._rollout_np(*enc, enable_plasticity=True) for enc in (enc_sel, enc_q)]
        self._dual_nopl = fit_dual_scoring_heads(runs_nopl[0][0], runs_nopl[1][0], gain_floor=self.gain_floor)
        self._dual_pl = fit_dual_scoring_heads(runs_pl[0][0], runs_pl[1][0], gain_floor=self.gain_floor)
        self._whiten_nopl = {"mu_d": self._dual_nopl["mu_d"], "w_d": self._dual_nopl["w_d"]}
        self._whiten_pl = {"mu_d": self._dual_pl["mu_d"], "w_d": self._dual_pl["w_d"]}

        y_ref = np.concatenate([e[0][min(16, len(e[0]) // 4) :] for e in (enc_sel, enc_q)], axis=0)
        p_ref = np.concatenate([r[2][min(16, len(r[2]) // 4) :] for r in runs_pl], axis=0)
        r2 = 1.0 - float(np.mean(p_ref * p_ref)) / (float(np.var(y_ref, axis=0).mean()) + 1e-6)
        self.w_skill_ = float(np.clip(r2, 0.0, 1.0))

        with torch.no_grad():
            eta_mean = float((0.95 * torch.sigmoid(self.raw_eta)).mean().item())
            theta_mean = float((F.softplus(self.raw_theta) * self.sig_nom).mean().item())
        self.telemetry_ = {
            "learned_eta": eta_mean,
            "learned_theta": theta_mean,
            "w_skill_r2": self.w_skill_,
            "p1_val_mse": float(p1_val_mse),
            "p2_meta_mse": float(p2_meta_mse),
            "n_params": float(self.param_count()),
            "param_overhead": float(self.param_overhead()),
            "n_bin_channels": float(self.n_bin_),
            "n_cont_channels": float(self.n_cont_),
        }
        return dict(self.telemetry_)

    def score_block_both(
        self, wins: np.ndarray, enable_plasticity: bool = True
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Score a block causally under BOTH Resolvent and Coord. Cauchy NLL on the exact same rollout."""
        if self._dual_pl is None or self._dual_nopl is None:
            raise RuntimeError("DirectedFiLMNeuralBTSP must be fit via fit_two_phase before scoring.")
        if len(wins) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"Resolvent": empty, "CauchyNLL": empty}, {
                "max_abs_w": 0.0, "mean_plat_gate": 0.0, "missing_rate": 0.0,
            }

        x_raw = wins[:, -1, :].astype(np.float32, copy=False)
        ye, yb, ph = self._encode_ca3_batched(x_raw)
        d_eff, _, _, max_w, mean_g = self._rollout_np(ye, yb, ph, enable_plasticity=enable_plasticity)
        st = self._dual_pl if enable_plasticity else self._dual_nopl
        scores = {
            "Resolvent": apply_scoring_head(d_eff, st, "Resolvent"),
            "CauchyNLL": apply_scoring_head(d_eff, st, "CauchyNLL"),
        }
        info = {
            "max_abs_w": float(max_w),
            "mean_plat_gate": float(mean_g),
            "missing_rate": float(np.mean(~np.isfinite(x_raw))),
        }
        return scores, info

    def score_block(
        self,
        wins: np.ndarray,
        enable_plasticity: bool = True,
        head: str = "Resolvent",
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Score a block strictly causally using the requested scoring head (default ``Resolvent``)."""
        scores, info = self.score_block_both(wins, enable_plasticity=enable_plasticity)
        key = "CauchyNLL" if head in ("cauchy_nll", "CauchyNLL", "CoordDamp_CauchyNLL") else "Resolvent"
        return scores[key], info


class FiLMCmdCABTSP(DirectedFiLMNeuralBTSP):
    """Arm 3a: Causal command-EMA FiLM modulation on continuous CA3 features with standard LOO mask."""

    def __init__(self, input_dim: int, **kwargs: Any) -> None:
        kwargs["directed_mask"] = False
        super().__init__(input_dim=input_dim, **kwargs)


class DirectedFiLMCABTSP(DirectedFiLMNeuralBTSP):
    """Arm 3b: Causal command-EMA FiLM modulation plus directed LOO mask (``F <- (F\\{k}) U B, B <- B\\{k}``)."""

    def __init__(self, input_dim: int, **kwargs: Any) -> None:
        kwargs["directed_mask"] = True
        super().__init__(input_dim=input_dim, **kwargs)


@njit(cache=True)
def _directed_masked_nlms_numba(
    y_seq: np.ndarray,
    z_seq: np.ndarray,
    feat_mask: np.ndarray,
    w0: np.ndarray,
    b0: np.ndarray,
    mu: float,
) -> Tuple[np.ndarray, float]:
    """Strictly causal masked LOO NLMS predicting ``y_seq[t, k]`` from ``z_seq[t] * feat_mask[k]``."""
    n_steps, k_ch = y_seq.shape
    d_feat = z_seq.shape[1]
    w = w0.copy()
    b = b0.copy()
    res_out = np.empty((n_steps, k_ch), dtype=np.float64)
    max_w = 0.0
    for t in range(n_steps):
        zt = z_seq[t]
        for k in range(k_ch):
            pred = b[k]
            nrm = 1.0
            for j in range(d_feat):
                if feat_mask[k, j] > 0.5:
                    zj = zt[j]
                    pred += w[k, j] * zj
                    nrm += zj * zj
            err = y_seq[t, k] - pred
            res_out[t, k] = err
            step = mu * err / nrm
            b[k] += step
            ab = abs(b[k])
            if ab > max_w:
                max_w = ab
            for j in range(d_feat):
                if feat_mask[k, j] > 0.5:
                    wn = w[k, j] + step * zt[j]
                    w[k, j] = wn
                    aw = abs(wn)
                    if aw > max_w:
                        max_w = aw
    return res_out, max_w


class DirectedCmdEMA_NLMS:
    """Fair input-matched classical control: directed LOO NLMS with causal command EMA ``u_bar_t``."""

    grid: Tuple[float, ...] = OnlineLOO_NLMS.grid

    def __init__(self, input_dim: int, alpha_u: float = 0.25, gain_floor: float = 0.0) -> None:
        self.input_dim = int(input_dim)
        self.alpha_u = float(alpha_u)
        self.gain_floor = float(gain_floor)
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.bin_mask_: np.ndarray = np.zeros(self.input_dim, dtype=bool)
        self.bin_idx_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.n_bin_: int = 0
        self.n_cont_: int = self.input_dim
        self._feat_mask: Optional[np.ndarray] = None
        self._w0: Optional[np.ndarray] = None
        self._b0: Optional[np.ndarray] = None
        self._fallback_nlms: Optional[OnlineLOO_NLMS] = None
        self._dual: Optional[Dict[str, Any]] = None
        self.selected_mu_: float = 0.05
        self.telemetry_: Dict[str, float] = {}

    def _build_features(self, y_seq: np.ndarray) -> np.ndarray:
        u_bar = _causal_ema_numba(np.ascontiguousarray(y_seq[:, self.bin_idx_], dtype=np.float64), self.alpha_u)
        return np.ascontiguousarray(np.concatenate([y_seq, u_bar], axis=1), dtype=np.float64)

    def _fit_masked_ridge(self, y_tr: np.ndarray, z_tr: np.ndarray, alpha: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
        n_obs, k_ch = y_tr.shape
        d_feat = z_tr.shape[1]
        assert self._feat_mask is not None
        z_aug = np.concatenate([z_tr, np.ones((n_obs, 1), dtype=np.float64)], axis=1)
        gram = (z_aug.T @ z_aug) / float(max(n_obs, 1)) + np.diag(np.r_[np.full(d_feat, alpha), 1e-4])
        rhs_all = (z_aug.T @ y_tr) / float(max(n_obs, 1))
        w0 = np.zeros((k_ch, d_feat), dtype=np.float64)
        b0 = np.zeros(k_ch, dtype=np.float64)
        for k in range(k_ch):
            act = np.flatnonzero(self._feat_mask[k] > 0.5)
            idx = np.concatenate([act, np.array([d_feat], dtype=np.int64)])
            coef = np.linalg.solve(gram[np.ix_(idx, idx)], rhs_all[idx, k])
            if len(act) > 0:
                w0[k, act] = coef[:-1]
            b0[k] = float(coef[-1])
        return w0, b0

    def _run_residuals(self, y_seq: np.ndarray, mu: float) -> Tuple[np.ndarray, float]:
        if self._fallback_nlms is not None:
            return self._fallback_nlms._run_residuals(y_seq, mu)
        assert self._feat_mask is not None and self._w0 is not None and self._b0 is not None
        z_seq = self._build_features(y_seq)
        return _directed_masked_nlms_numba(y_seq, z_seq, self._feat_mask, self._w0, self._b0, float(mu))

    def fit(self, tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray) -> Dict[str, float]:
        """Fit strictly on ``tr_wins``, select ``mu`` and dual scoring heads on ``(sel_wins, q_wins)``."""
        x_tr = _training_tail(tr_wins)
        self.bin_mask_ = detect_binary_channels(x_tr)
        self.bin_idx_ = np.flatnonzero(self.bin_mask_).astype(np.int64)
        self.n_bin_ = int(len(self.bin_idx_))
        self.n_cont_ = int(self.input_dim - self.n_bin_)
        self.x_mu_, self.x_sd_ = _fit_standardizer(x_tr)

        if self.n_bin_ == 0 or self.n_cont_ == 0:
            self._fallback_nlms = OnlineLOO_NLMS(input_dim=self.input_dim, gain_floor=self.gain_floor)
            tel = self._fallback_nlms.fit(tr_wins, sel_wins, q_wins)
            self.selected_mu_ = float(self._fallback_nlms.selected_hp_)
            y_sel = _to_asinh(sel_wins[:, -1, :], self.x_mu_, self.x_sd_)
            y_q = _to_asinh(q_wins[:, -1, :], self.x_mu_, self.x_sd_)
            rs, _ = self._fallback_nlms._run_residuals(y_sel, self.selected_mu_)
            rq, _ = self._fallback_nlms._run_residuals(y_q, self.selected_mu_)
            self._dual = fit_dual_scoring_heads(rs, rq, gain_floor=self.gain_floor)
            self.telemetry_ = {
                "selected_mu": self.selected_mu_,
                "sel_q_mse": float(tel["sel_q_mse"]),
                "n_bin_channels": float(self.n_bin_),
                "n_cont_channels": float(self.n_cont_),
            }
            return dict(self.telemetry_)

        self._fallback_nlms = None
        y_tr = _to_asinh(x_tr, self.x_mu_, self.x_sd_)
        y_sel = _to_asinh(sel_wins[:, -1, :], self.x_mu_, self.x_sd_)
        y_q = _to_asinh(q_wins[:, -1, :], self.x_mu_, self.x_sd_)

        d_feat = self.input_dim + self.n_bin_
        mask = np.zeros((self.input_dim, d_feat), dtype=np.float64)
        for k in range(self.input_dim):
            if self.bin_mask_[k]:
                for j in self.bin_idx_:
                    if j != k:
                        mask[k, j] = 1.0
            else:
                for j in range(self.input_dim):
                    if j != k:
                        mask[k, j] = 1.0
                mask[k, self.input_dim :] = 1.0
        self._feat_mask = mask
        self._w0, self._b0 = self._fit_masked_ridge(y_tr, self._build_features(y_tr))

        best_mu, best_mse, best_res = float(self.grid[0]), float("inf"), None
        w_s, w_q = min(16, max(0, len(y_sel) // 4)), min(16, max(0, len(y_q) // 4))
        for mu in self.grid:
            rs, _ = self._run_residuals(y_sel, float(mu))
            rq, _ = self._run_residuals(y_q, float(mu))
            mse = 0.5 * (float(np.mean(rs[w_s:] ** 2)) + float(np.mean(rq[w_q:] ** 2)))
            if np.isfinite(mse) and (mse < best_mse or best_res is None):
                best_mse, best_mu, best_res = mse, float(mu), (rs, rq)
        assert best_res is not None
        self.selected_mu_ = best_mu
        self._dual = fit_dual_scoring_heads(best_res[0], best_res[1], gain_floor=self.gain_floor)
        self.telemetry_ = {
            "selected_mu": best_mu,
            "sel_q_mse": float(best_mse),
            "n_bin_channels": float(self.n_bin_),
            "n_cont_channels": float(self.n_cont_),
        }
        return dict(self.telemetry_)

    def score_block_both(self, wins: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Score a block causally under BOTH Resolvent and Coord. Cauchy NLL."""
        if self._dual is None or self.x_mu_ is None or self.x_sd_ is None:
            raise RuntimeError("DirectedCmdEMA_NLMS must be fit before scoring.")
        if len(wins) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"Resolvent": empty, "CauchyNLL": empty}, {"max_abs_w": 0.0}
        y_seq = _to_asinh(wins[:, -1, :], self.x_mu_, self.x_sd_)
        res, max_w = self._run_residuals(y_seq, self.selected_mu_)
        scores = {
            "Resolvent": apply_scoring_head(res, self._dual, "Resolvent"),
            "CauchyNLL": apply_scoring_head(res, self._dual, "CauchyNLL"),
        }
        return scores, {"max_abs_w": float(max_w), "selected_mu": float(self.selected_mu_)}

    def score_block(self, wins: np.ndarray, head: str = "Resolvent") -> Tuple[np.ndarray, Dict[str, float]]:
        scores, info = self.score_block_both(wins)
        key = "CauchyNLL" if head in ("cauchy_nll", "CauchyNLL", "CoordDamp_CauchyNLL") else "Resolvent"
        return scores[key], info


__all__ = [
    "DirectedCmdEMA_NLMS",
    "DirectedFiLMCABTSP",
    "DirectedFiLMNeuralBTSP",
    "FiLMCmdCABTSP",
    "_causal_ema_jit",
    "_causal_ema_numba",
    "apply_scoring_head",
    "causal_command_ema",
    "detect_binary_channels",
    "fit_dual_scoring_heads",
]
