"""Standalone Architectural Component Ablations for TwoPopNeuralBTSPModel.

Implements 7 zero-confound standalone ablations reusing ``TwoPopNeuralBTSPModel``
primitives (shared Phase-1 checkpoint per stream and seed for variants 1-5 and 7):
  1. Full           : TwoPopNeuralBTSPModel standalone (enable_plasticity=True).
  2. NoPlasticity   : Same model with plasticity disabled (eta == 0).
  3. PlasticOnly    : Forces mix_g = 1.0 (d_eff == d_pl; single plastic pop).
  4. NoPlateauGate  : Forces g_plat = 1.0 (always-on plasticity, no gate).
  5. UnboundedLMS   : Linear Hebbian/LMS update w_dec + drive_w (1e6 overflow cap).
  6. LinearLOO      : Pure linear off-diagonal LOO CA3 encoder (no node/ca3 MLPs).
  7. FixedBiophys   : Skips Phase-2 BPTT meta-learning (initial biophys params).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.neural_btsp import (
    TwoPopNeuralBTSPModel,
    _btsp_rollout_jit,
    _btsp_rollout_numba,
    _fit_score_filters,
    _phase2_episodes,
    _uni_ema_traces_jit,
    _uni_ema_traces_numba,
    fit_phase1_backbone,
)

ABLATION_VARIANTS: tuple[str, ...] = (
    "Full", "NoPlasticity", "PlasticOnly", "NoPlateauGate", "UnboundedLMS", "LinearLOO", "FixedBiophys"
)
_SHARED_P1_VARIANTS: tuple[str, ...] = (
    "Full", "NoPlasticity", "PlasticOnly", "NoPlateauGate", "UnboundedLMS", "FixedBiophys"
)


def _btsp_ablation_rollout_jit(
    y_ec3: torch.Tensor, y_base: torch.Tensor, phi_all: torch.Tensor,
    lam_d: torch.Tensor, lam_p: torch.Tensor, lam_e: torch.Tensor,
    eta: torch.Tensor, theta: torch.Tensor, rho: torch.Tensor, w_max: float,
    enable_plasticity: bool, plastic_only: bool, no_plateau_gate: bool, unbounded_lms: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Delegate ablation rollout to ``_btsp_rollout_jit`` with matched small-drive LMS gain."""
    return _btsp_rollout_jit(
        y_ec3, y_base, phi_all, lam_d, lam_p, lam_e, eta, theta, rho, w_max,
        enable_plasticity, plastic_only, no_plateau_gate, unbounded_lms,
        unbounded_clamp=1.0e6, unbounded_scale=w_max,
    )


def _btsp_ablation_rollout_numba(
    y_ec3: np.ndarray, y_base: np.ndarray, phi_all: np.ndarray,
    lam_d: np.ndarray, lam_p: float, lam_e: np.ndarray,
    eta: float, theta: float, rho: float, w_max: float,
    enable_plasticity: bool, plastic_only: bool, no_plateau_gate: bool, unbounded_lms: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Delegate ablation rollout to ``_btsp_rollout_numba`` with matched small-drive LMS gain."""
    return _btsp_rollout_numba(
        y_ec3, y_base, phi_all, lam_d, lam_p, lam_e, eta, theta, rho, w_max,
        enable_plasticity, plastic_only, no_plateau_gate, unbounded_lms,
        unbounded_clamp=1.0e6, unbounded_scale=w_max,
    )


def _p1_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return Phase-1 CA3->CA1 backbone parameters for either nonlinear or LinearLOO model."""
    return model.phase1_parameters()


class AblationNeuralBTSPModel(TwoPopNeuralBTSPModel):
    """TwoPopNeuralBTSPModel configured for a specific standalone component ablation."""

    def __init__(
        self, input_dim: int, variant: str = "Full", d_node: int = 16, d_ca3: int = 24,
        w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4,
    ) -> None:
        if variant not in _SHARED_P1_VARIANTS:
            raise ValueError(f"Unsupported AblationNeuralBTSPModel variant: {variant}")
        super().__init__(input_dim=input_dim, d_node=d_node, d_ca3=d_ca3, w_max=w_max, eta_l1=eta_l1, meta_stride=meta_stride)
        self.variant = variant
        self.enable_plasticity_default = variant != "NoPlasticity"
        self.plastic_only = variant == "PlasticOnly"
        self.no_plateau_gate = variant == "NoPlateauGate"
        self.unbounded_lms = variant == "UnboundedLMS"

    def _rollout_np(
        self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        use_pl = bool(enable_plasticity and self.enable_plasticity_default)
        if not (self.plastic_only or self.no_plateau_gate or self.unbounded_lms):
            return super()._rollout_np(y_ec3, y_base, phi, enable_plasticity=use_pl)
        lam_d, lam_p, lam_e, eta, theta, rho = self._btsp_params_numpy()
        return _btsp_ablation_rollout_numba(
            np.ascontiguousarray(y_ec3, dtype=np.float64), np.ascontiguousarray(y_base, dtype=np.float64),
            np.ascontiguousarray(phi, dtype=np.float64), lam_d, lam_p, lam_e, eta if use_pl else 0.0,
            theta, rho, self.w_max, bool(use_pl and eta > 0.0),
            self.plastic_only, self.no_plateau_gate, self.unbounded_lms,
        )

    def score_block(self, wins: np.ndarray, enable_plasticity: Optional[bool] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        use_pl = self.enable_plasticity_default if enable_plasticity is None else bool(enable_plasticity)
        return super().score_block(wins, enable_plasticity=use_pl)


class LinearLOONeuralBTSPModel(nn.Module):
    """Pure linear off-diagonal Leave-One-Out CA3 encoder + Milstein-Magee BTSP head."""

    def __init__(
        self, input_dim: int, d_ca3: int = 24, w_max: float = 2.5, eta_l1: float = 0.05, meta_stride: int = 4
    ) -> None:
        super().__init__()
        self.input_dim, self.d_ca3 = int(input_dim), int(d_ca3)
        self.w_max, self.eta_l1, self.meta_stride, self.variant = float(w_max), float(eta_l1), int(meta_stride), "LinearLOO"
        if self.input_dim > 1:
            scale = 1.0 / np.sqrt(max(self.input_dim - 1, 1) * self.d_ca3)
            self.w_loo: Optional[nn.Parameter] = nn.Parameter(torch.randn(self.input_dim, self.input_dim, self.d_ca3) * scale)
            self.b_loo: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.input_dim, self.d_ca3))
            self.register_buffer("off_diag", 1.0 - torch.eye(self.input_dim))
            self.uni_ca3_proj: Optional[nn.Linear] = None
            self.logit_lam_uni: Optional[nn.Parameter] = None
        else:
            self.w_loo, self.b_loo, self.off_diag = None, None, None
            self.uni_ca3_proj = nn.Linear(2, self.d_ca3)
            self.logit_lam_uni = nn.Parameter(torch.tensor([0.5, 2.6]))

        self.w_base = nn.Parameter(torch.randn(self.input_dim, self.d_ca3) * (1.0 / np.sqrt(self.d_ca3)))
        self.b_base = nn.Parameter(torch.zeros(self.input_dim))
        self.logit_lam_d = nn.Parameter(torch.full((self.input_dim,), 2.4))
        self.logit_lam_p = nn.Parameter(torch.tensor(2.6))
        self.logit_lam_e = nn.Parameter(torch.full((self.d_ca3,), 1.6))
        self.raw_eta = nn.Parameter(torch.tensor(-2.3865))  # 0.95 * sigmoid(-2.3865) ~= 0.08
        self.raw_theta = nn.Parameter(torch.tensor(-0.3))
        self.raw_rho = nn.Parameter(torch.tensor(-4.5))
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self._whiten_pl: Optional[dict[str, np.ndarray]] = None
        self._whiten_nopl: Optional[dict[str, np.ndarray]] = None
        self.w_skill_, self.telemetry_ = 0.0, {}

    def phase1_parameters(self) -> List[nn.Parameter]:
        """Backbone parameters trained in Phase 1 and frozen afterwards."""
        params: List[nn.Parameter] = [self.w_base, self.b_base]
        if self.input_dim > 1:
            assert self.w_loo is not None and self.b_loo is not None
            return params + [self.w_loo, self.b_loo]
        assert self.uni_ca3_proj is not None and self.logit_lam_uni is not None
        return params + [self.logit_lam_uni, *self.uni_ca3_proj.parameters()]

    def _phi_and_base(self, phi_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        phi = phi_raw / torch.sqrt(1.0 + torch.mean(phi_raw * phi_raw, dim=-1, keepdim=True))
        y_base = torch.sum(self.w_base.view(1, 1, self.input_dim, self.d_ca3) * phi, dim=-1) + self.b_base.view(1, 1, self.input_dim)
        return y_base, phi

    def encode_ca3(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute EC3 targets, stable CA1 baseline, and pure linear LOO CA3 features."""
        y_ec3 = torch.asinh(x_seq)
        if self.input_dim > 1:
            assert self.w_loo is not None and self.b_loo is not None and self.off_diag is not None
            phi_raw = torch.einsum("btj,kjd->btkd", y_ec3, self.w_loo * self.off_diag.unsqueeze(-1)) + self.b_loo.view(1, 1, self.input_dim, self.d_ca3)
        else:
            assert self.uni_ca3_proj is not None and self.logit_lam_uni is not None
            phi_raw = self.uni_ca3_proj(_uni_ema_traces_jit(y_ec3, torch.sigmoid(self.logit_lam_uni))).unsqueeze(2)
        y_base, phi = self._phi_and_base(phi_raw)
        return y_ec3, y_base, phi

    def _standardize(self, x_raw: np.ndarray) -> np.ndarray:
        return TwoPopNeuralBTSPModel._standardize(self, x_raw)  # type: ignore[arg-type]

    @torch.inference_mode()
    def _encode_ca3_batched(self, x_raw: np.ndarray, batch_size: int = 2048) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        x_norm, dev = self._standardize(x_raw), next(self.parameters()).device
        if self.input_dim == 1:
            assert self.uni_ca3_proj is not None and self.logit_lam_uni is not None
            y_e = np.arcsinh(x_norm.astype(np.float64)).reshape(-1, 1)
            lams = torch.sigmoid(self.logit_lam_uni).detach().cpu().numpy().astype(np.float64)
            tr_np = _uni_ema_traces_numba(y_e, float(lams[0]), float(lams[1]))
            ybs, phis = [], []
            for i in range(0, len(tr_np), batch_size):
                tr_c = torch.from_numpy(np.ascontiguousarray(tr_np[i : i + batch_size], dtype=np.float32)).unsqueeze(0).to(dev)
                yb, phi = self._phi_and_base(self.uni_ca3_proj(tr_c).unsqueeze(2))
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
        return TwoPopNeuralBTSPModel._btsp_params_numpy(self)  # type: ignore[arg-type]

    def _rollout_np(self, y_ec3: np.ndarray, y_base: np.ndarray, phi: np.ndarray, enable_plasticity: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        return TwoPopNeuralBTSPModel._rollout_np(self, y_ec3, y_base, phi, enable_plasticity)  # type: ignore[arg-type]

    def score_block(self, wins: np.ndarray, enable_plasticity: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
        return TwoPopNeuralBTSPModel.score_block(self, wins, enable_plasticity=enable_plasticity)  # type: ignore[arg-type]


def run_phase2_and_whiteners(
    model: nn.Module, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
    p2_epochs: int = 45, p1_val_mse: float = 0.0, skip_phase2: bool = False,
) -> Dict[str, float]:
    """Run matched Phase-2 BPTT on ``(sel_wins, q_wins)`` and fit somatic whiteners."""
    model.to(device)
    model.eval()
    x_sel, x_q = sel_wins[:, -1, :].astype(np.float32, copy=False), q_wins[:, -1, :].astype(np.float32, copy=False)
    plastic_only = bool(getattr(model, "plastic_only", False))
    no_plateau_gate = bool(getattr(model, "no_plateau_gate", False))
    unbounded_lms = bool(getattr(model, "unbounded_lms", False))
    use_custom_jit = plastic_only or no_plateau_gate or unbounded_lms

    p2_meta_mse = float(p1_val_mse)
    if not skip_phase2 and p2_epochs > 0:
        episodes = _phase2_episodes(model, x_sel, x_q, device)
        if episodes is not None:
            bat_y, bat_yb, bat_phi = episodes
            p2_other = [model.logit_lam_d, model.logit_lam_p, model.logit_lam_e, model.raw_theta, model.raw_rho]
            p2_params = p2_other + [model.raw_eta]
            opt2 = torch.optim.AdamW(
                [{"params": p2_other, "lr": 2e-2}, {"params": [model.raw_eta], "lr": 1e-1}]
            )
            warm = min(8, bat_y.shape[1] // 4)
            mse_st = torch.mean((bat_y[:, warm:] - bat_yb[:, warm:]) ** 2).detach() + 1e-4
            mse_pl = mse_st
            for _ in range(p2_epochs):
                opt2.zero_grad(set_to_none=True)
                eta_t = 0.95 * torch.sigmoid(model.raw_eta)
                args_jit = (
                    bat_y, bat_yb, bat_phi, torch.sigmoid(model.logit_lam_d), torch.sigmoid(model.logit_lam_p),
                    torch.sigmoid(model.logit_lam_e), eta_t, F.softplus(model.raw_theta),
                    0.02 * torch.sigmoid(model.raw_rho), model.w_max, True,
                )
                _, _, d_pl, _, _ = (_btsp_ablation_rollout_jit(*args_jit, plastic_only, no_plateau_gate, unbounded_lms)
                                    if use_custom_jit else _btsp_rollout_jit(*args_jit))
                mse_pl = torch.mean(d_pl[:, warm:] ** 2)
                loss2 = (mse_pl / mse_st) + model.eta_l1 * eta_t
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(p2_params, 1.0)
                opt2.step()
            p2_meta_mse = float(mse_pl.detach().item())

    model.w_skill_ = _fit_score_filters(model, model._encode_ca3_batched(x_sel), model._encode_ca3_batched(x_q))

    use_pl_default = getattr(model, "enable_plasticity_default", True)
    model.telemetry_ = {
        "learned_eta": float((0.95 * torch.sigmoid(model.raw_eta)).item()) if use_pl_default else 0.0,
        "learned_theta": float(F.softplus(model.raw_theta).item()),
        "w_skill_r2": model.w_skill_,
        "p1_val_mse": float(p1_val_mse),
        "p2_meta_mse": p2_meta_mse,
    }
    return dict(model.telemetry_)


def fit_all_ablation_variants(
    tr_wins: np.ndarray, sel_wins: np.ndarray, q_wins: np.ndarray, device: torch.device,
    d_node: int = 16, d_ca3: int = 24, p1_epochs: int = 30, p2_epochs: int = 45, seed: int = 42,
) -> Dict[str, nn.Module]:
    """Fit all 7 standalone ablations sharing one exact Phase-1 checkpoint for 1-5 & 7."""
    k_ch = int(tr_wins.shape[2])
    torch.manual_seed(seed)
    np.random.seed(seed)
    full_m = AblationNeuralBTSPModel(input_dim=k_ch, variant="Full", d_node=d_node, d_ca3=d_ca3)
    p1_state, x_mu, x_sd, p1_val_mse = fit_phase1_backbone(full_m, tr_wins, sel_wins, device, p1_epochs=p1_epochs, seed=seed)

    models: Dict[str, nn.Module] = {}
    for variant in _SHARED_P1_VARIANTS:
        m = full_m if variant == "Full" else AblationNeuralBTSPModel(input_dim=k_ch, variant=variant, d_node=d_node, d_ca3=d_ca3)
        m.load_state_dict({k: v.to(device) for k, v in p1_state.items()})
        m.x_mu_, m.x_sd_ = x_mu.copy(), x_sd.copy()
        for p in _p1_parameters(m):
            p.requires_grad_(False)
        run_phase2_and_whiteners(
            m, sel_wins, q_wins, device, p2_epochs=p2_epochs, p1_val_mse=p1_val_mse,
            skip_phase2=(variant in ("NoPlasticity", "FixedBiophys")),
        )
        models[variant] = m

    torch.manual_seed(seed)
    np.random.seed(seed)
    lin_m = LinearLOONeuralBTSPModel(input_dim=k_ch, d_ca3=d_ca3)
    p1_lin, x_mu_l, x_sd_l, p1_val_l = fit_phase1_backbone(lin_m, tr_wins, sel_wins, device, p1_epochs=p1_epochs, seed=seed)
    lin_m.load_state_dict({k: v.to(device) for k, v in p1_lin.items()})
    lin_m.x_mu_, lin_m.x_sd_ = x_mu_l.copy(), x_sd_l.copy()
    run_phase2_and_whiteners(lin_m, sel_wins, q_wins, device, p2_epochs=p2_epochs, p1_val_mse=p1_val_l)
    models["LinearLOO"] = lin_m
    return models


__all__ = [
    "ABLATION_VARIANTS", "AblationNeuralBTSPModel", "LinearLOONeuralBTSPModel",
    "_btsp_ablation_rollout_jit", "_btsp_ablation_rollout_numba",
    "fit_all_ablation_variants", "fit_phase1_backbone", "run_phase2_and_whiteners",
]
