"""Dissipative Flow-Field Predictor and FluidFlowLaminarJEPAModel (Idea 1).

Replaces the unstructured 2-layer MLP predictor in `LaminarJEPAModel` with an
IMEX-integrated dissipative continuous-time latent ODE evolving across nested
prediction horizons `t -> t + S_1 -> t + S_2 -> t + S_3`:

    dz / dtau = S z + alpha_adv * v_nl(z, tau) - nu * D z

where `S = -S^T` is conservative skew-symmetric circulation, `v_nl` is nonlinear
advection, `nu > 0` is scalar viscosity, and `D` is a structurally SPD viscous
damping matrix (`lambda_min(D) >= nu_min > 0`). Implicit Euler on `-nu * D`
guarantees unconditional spectral contractivity `||(I + dt * nu * D)^{-1}||_2 < 1`
without any auxiliary loss penalties (`compute_objective` remains the exact
two-term `LaminarJEPAModel` objective).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models._jepa_utils import whiten_residuals
from src.models.laminar_jepa import LaminarEncoder, LaminarJEPAModel

FLUID_ARCH_VARIANTS = ("LJEPA_Base", "FluidFlow_JEPA")


class DissipativeFlowPredictor(nn.Module):
    """IMEX continuous-time dissipative latent flow predictor across nested horizons."""

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        num_horizons: int = 3,
        damping_rank: int = 4,
        substeps_per_horizon: int = 2,
        nu_min: float = 0.05,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_horizons = int(num_horizons)
        self.damping_rank = int(damping_rank)
        self.substeps_per_horizon = max(1, int(substeps_per_horizon))
        self.nu_min = float(nu_min)

        prefixes = LaminarJEPAModel.prefix_lengths(64, self.num_horizons)
        taus = [p / float(prefixes[-1]) for p in prefixes]
        prev = 0.0
        deltas: list[float] = []
        for t in taus:
            deltas.append(max(t - prev, 1e-4))
            prev = t
        self.delta_taus: tuple[float, ...] = tuple(deltas)

        self.raw_nu = nn.Parameter(torch.tensor(-1.0))
        self.raw_d_diag = nn.Parameter(torch.full((self.latent_dim,), -1.5))
        self.d_factor = nn.Parameter(0.05 * torch.randn(self.latent_dim, self.damping_rank))
        self.skew_A = nn.Parameter(0.02 * torch.randn(self.latent_dim, self.latent_dim))

        self.fc1 = nn.Linear(self.latent_dim, self.hidden_dim)
        self.tau_proj = nn.Linear(1, self.hidden_dim, bias=False)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.latent_dim)
        self.adv_scale = nn.Parameter(torch.tensor(0.5))

    @property
    def nu(self) -> torch.Tensor:
        return F.softplus(self.raw_nu)

    def viscous_matrix(self) -> torch.Tensor:
        """Return strictly SPD viscous damping matrix `D >= nu_min * I`."""
        diag_part = F.softplus(self.raw_d_diag) + self.nu_min
        return torch.diag(diag_part) + self.d_factor @ self.d_factor.T

    def circulation_matrix(self) -> torch.Tensor:
        """Return strictly skew-symmetric circulation matrix `S = -S^T`."""
        return 0.5 * (self.skew_A - self.skew_A.T)

    def advection_velocity(
        self,
        z: torch.Tensor,
        tau_scalar: float,
        skew_mat: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(v_total, v_nl)` at state `z [B, D]` and dimensionless time `tau_scalar`."""
        s_mat = self.circulation_matrix() if skew_mat is None else skew_mat
        tau_t = z.new_full((1, 1), float(tau_scalar))
        h = self.norm1(F.gelu(self.fc1(z) + self.tau_proj(tau_t)))
        v_nl = self.fc2(h)
        v_total = z @ s_mat.T + self.adv_scale * v_nl
        return v_total, v_nl

    def forward_with_diagnostics(
        self, z_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate flow across horizons, returning `(z_sub_pred [B, M, D], visc_energy, adv_energy)`."""
        z = z_ctx
        tau = 0.0
        d_mat = self.viscous_matrix()
        s_mat = self.circulation_matrix()
        nu_val = self.nu
        eye = torch.eye(self.latent_dim, device=z.device, dtype=z.dtype)

        preds: list[torch.Tensor] = []
        visc_terms: list[torch.Tensor] = []
        adv_terms: list[torch.Tensor] = []

        for delta_tau in self.delta_taus:
            dt = delta_tau / float(self.substeps_per_horizon)
            lhs = eye + (dt * nu_val) * d_mat
            sub_visc: list[torch.Tensor] = []
            sub_adv: list[torch.Tensor] = []

            for _ in range(self.substeps_per_horizon):
                v_tot, v_nl = self.advection_velocity(z, tau + 0.5 * dt, skew_mat=s_mat)
                rhs = z + dt * v_tot
                z = torch.linalg.solve(lhs, rhs.T).T
                visc_diss = nu_val * torch.sum(z * (z @ d_mat), dim=-1) / float(self.latent_dim)
                adv_e = torch.sum(v_nl.pow(2), dim=-1) / float(self.latent_dim)
                sub_visc.append(visc_diss)
                sub_adv.append(adv_e)
                tau += dt

            z_hat_m = F.layer_norm(z, (self.latent_dim,))
            preds.append(z_hat_m)
            flow_disp = torch.sum((z_hat_m - z_ctx).pow(2), dim=-1) / float(self.latent_dim)
            visc_terms.append(flow_disp + torch.stack(sub_visc, dim=0).mean(dim=0))
            adv_terms.append(torch.stack(sub_adv, dim=0).mean(dim=0))

        z_sub_pred = torch.stack(preds, dim=1)
        visc_energy = torch.stack(visc_terms, dim=0).mean(dim=0)
        adv_energy = torch.stack(adv_terms, dim=0).mean(dim=0)
        return z_sub_pred, visc_energy, adv_energy

    def forward(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return self.forward_with_diagnostics(z_ctx)[0]

    @torch.no_grad()
    def local_jacobian_stretch(
        self, z_ctx: torch.Tensor, unit_dir: torch.Tensor, eps: float = 1e-2
    ) -> torch.Tensor:
        """Estimate finite-difference directional Jacobian stretching `||Phi(z + eps u) - Phi(z)||_2 / eps`."""
        z_cat = torch.cat([z_ctx, z_ctx + eps * unit_dir], dim=0)
        pred_cat = self.forward(z_cat)[:, -1, :]
        n_b = z_ctx.shape[0]
        diff = pred_cat[n_b:] - pred_cat[:n_b]
        return torch.linalg.norm(diff, dim=-1) / float(eps)

    @torch.no_grad()
    def spectral_diagnostics(self) -> dict[str, float]:
        """Return SPD viscous eigenvalues and max IMEX contraction factor across horizons."""
        d_mat = self.viscous_matrix()
        evals = torch.linalg.eigvalsh(0.5 * (d_mat + d_mat.T))
        nu_val = float(self.nu.detach().item())
        eye = torch.eye(self.latent_dim, device=d_mat.device, dtype=d_mat.dtype)
        c_max = 0.0
        for delta_tau in self.delta_taus:
            dt = delta_tau / float(self.substeps_per_horizon)
            lhs = eye + (dt * nu_val) * d_mat
            inv_norm = float(torch.linalg.matrix_norm(torch.linalg.inv(lhs), ord=2).item())
            c_max = max(c_max, inv_norm)
        return {
            "visc_min": float(evals.min().item()),
            "visc_max": float(evals.max().item()),
            "contraction_max": c_max,
            "nu": nu_val,
        }


class FluidFlowLaminarJEPAModel(LaminarJEPAModel):
    """Laminar-JEPA with dissipative continuous-time flow predictor and physics diagnostics."""

    def __init__(
        self,
        context_encoder: nn.Module,
        latent_dim: int = 32,
        predictor_hidden_dim: int = 64,
        ema_decay: float = 0.996,
        num_horizons: int = 3,
        damping_rank: int = 4,
        substeps_per_horizon: int = 2,
        nu_min: float = 0.05,
    ):
        super().__init__(
            context_encoder=context_encoder,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            ema_decay=ema_decay,
            num_horizons=num_horizons,
        )
        self.register_parameter("horizon_embeddings", None)
        self.predictor = DissipativeFlowPredictor(
            latent_dim=latent_dim,
            hidden_dim=predictor_hidden_dim,
            num_horizons=num_horizons,
            damping_rank=damping_rank,
            substeps_per_horizon=substeps_per_horizon,
            nu_min=nu_min,
        )

    def predict_horizons(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return self.predictor(z_ctx)

    @torch.no_grad()
    def extract_flow_diagnostics(
        self, windows: np.ndarray, context_len: int = 256, batch_size: int = 512
    ) -> dict[str, np.ndarray]:
        """Extract raw/whitened residuals plus viscous energy, advection energy, and local FTLE."""
        self.eval()
        device = next(self.parameters()).device
        m_cnt, dim = self.num_horizons, self.latent_dim
        fitted = bool(self.precision_fitted.item())
        omega_sqrt = self.get_precision_sqrt(torch.float32) if fitted else None

        raw_chunks: list[np.ndarray] = []
        white_chunks: list[np.ndarray] = []
        visc_chunks: list[np.ndarray] = []
        adv_chunks: list[np.ndarray] = []
        z_ctx_chunks: list[torch.Tensor] = []

        with torch.inference_mode():
            for i in range(0, len(windows), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
                ctx_w, tgt_w = batch[:, :context_len], batch[:, context_len:]
                z_ctx = self.context_encoder(ctx_w)
                z_sub_pred, visc_e, adv_e = self.predictor.forward_with_diagnostics(z_ctx)
                z_sub_tgt = self.encode_target_prefixes(tgt_w)
                raw = z_sub_tgt - z_sub_pred
                if omega_sqrt is not None:
                    flat = raw.reshape(len(batch), m_cnt * dim) - self.residual_mean
                    white = whiten_residuals(flat, self.precision_matrix, precision_sqrt=omega_sqrt).reshape(
                        len(batch), m_cnt, dim
                    )
                else:
                    white = raw
                raw_chunks.append(raw.detach().cpu().numpy().astype(np.float32))
                white_chunks.append(white.detach().cpu().numpy().astype(np.float32))
                visc_chunks.append(visc_e.detach().cpu().numpy().astype(np.float32))
                adv_chunks.append(adv_e.detach().cpu().numpy().astype(np.float32))
                z_ctx_chunks.append(z_ctx.detach())

            z_ctx_all = torch.cat(z_ctx_chunks, dim=0)
            dz = torch.empty_like(z_ctx_all)
            dz[0] = z_ctx_all[0]
            if len(z_ctx_all) > 1:
                dz[1:] = z_ctx_all[1:] - z_ctx_all[:-1]
            u_dir = dz / torch.linalg.norm(dz, dim=-1, keepdim=True).clamp(min=1e-6)

            ftle_chunks: list[np.ndarray] = []
            for i in range(0, len(z_ctx_all), batch_size):
                stretch = self.predictor.local_jacobian_stretch(
                    z_ctx_all[i : i + batch_size], u_dir[i : i + batch_size], eps=1e-2
                )
                ftle = torch.log(torch.clamp(stretch, min=1e-6))
                ftle_chunks.append(ftle.detach().cpu().numpy().astype(np.float32))

        return {
            "raw": np.concatenate(raw_chunks, axis=0),
            "white": np.concatenate(white_chunks, axis=0),
            "visc_energy": np.concatenate(visc_chunks, axis=0),
            "adv_energy": np.concatenate(adv_chunks, axis=0),
            "ftle": np.concatenate(ftle_chunks, axis=0),
        }


def build_fluid_laminar_model(
    input_dim: int,
    variant: str,
    device: torch.device,
    latent_dim: int = 32,
    predictor_hidden_dim: int = 64,
    num_horizons: int = 3,
) -> LaminarJEPAModel:
    """Construct `LJEPA_Base` or `FluidFlow_JEPA` with identical `LaminarEncoder` capacity."""
    if variant not in FLUID_ARCH_VARIANTS:
        raise ValueError(f"Unknown fluid variant '{variant}'. Expected one of {FLUID_ARCH_VARIANTS}.")
    enc = LaminarEncoder(input_dim=input_dim, latent_dim=latent_dim)
    if variant == "LJEPA_Base":
        model: LaminarJEPAModel = LaminarJEPAModel(
            context_encoder=enc,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            num_horizons=num_horizons,
        )
    else:
        model = FluidFlowLaminarJEPAModel(
            context_encoder=enc,
            latent_dim=latent_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            num_horizons=num_horizons,
        )
    return model.to(device)


__all__ = [
    "DissipativeFlowPredictor",
    "FLUID_ARCH_VARIANTS",
    "FluidFlowLaminarJEPAModel",
    "build_fluid_laminar_model",
]
