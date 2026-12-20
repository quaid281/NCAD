"""Fluid V3 Box 3: 5 Swappable 2024-2026 Breakthrough Macrostate Predictors.

Every predictor shares the unified forward signature:
    (z_ctx, z_tgt, *, z_sub=None) -> (loss_pred, z_hat_mean, aux_dict)
where `aux_dict` carries optional `native_score (B,)` (0-post-hoc) and `prec_scale (B, M, 1)`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fluid_v3.backbone import D_LAT, HORIZONS

PRED_HIDDEN = 64
SPONT_M_ENS = 8
SPONT_NOISE_DIM = 16
SPONT_SPREAD_FLOOR = 0.15
KAPPA_MIN = 1.0
KAPPA_MAX = 50.0
CROUZEIX_D_FLOOR = 0.05
CROUZEIX_N_RATIO = 0.9
LONGHORN_BETA_MAX = 0.5
LONGHORN_N_SUB = 4


def _sobol_gaussian(n_horizons: int, m_ens: int, noise_dim: int, seed: int = 20250101) -> torch.Tensor:
    """Deterministic quasi-Monte-Carlo N(0, I) noise tensor for repeatable eval() inference."""
    engine = torch.quasirandom.SobolEngine(dimension=noise_dim, scramble=True, seed=seed)
    u = engine.draw(n_horizons * m_ens).to(dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    return z.view(1, n_horizons, m_ens, noise_dim)


def power_spherical_log_z(kappa: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact closed-form log-normalizer of Power-Spherical distribution on S^{dim-1}.

    For p(z | mu, kappa) = (1 + mu^T z)^kappa / Z_d(kappa) on S^{d-1}:
        Z_d(kappa) = pi^((d-1)/2) * 2^(kappa + d - 1) * Gamma((d-1)/2 + kappa) / Gamma(d - 1 + kappa).
    """
    d_m1 = float(dim - 1)
    half_dm1 = 0.5 * d_m1
    const = half_dm1 * math.log(math.pi) + d_m1 * math.log(2.0)
    return const + kappa * math.log(2.0) + torch.lgamma(half_dm1 + kappa) - torch.lgamma(d_m1 + kappa)


def power_spherical_nll(
    mu_hat: torch.Tensor,
    z_tgt: torch.Tensor,
    kappa: torch.Tensor,
    kappa_max: float = KAPPA_MAX,
) -> torch.Tensor:
    """Exact, Bessel-free, strictly non-negative shifted Power-Spherical NLL on S^{d-1}."""
    d_lat = int(mu_hat.shape[-1])
    u_mu = F.normalize(mu_hat, dim=-1, eps=1e-6)
    u_tgt = F.normalize(z_tgt, dim=-1, eps=1e-6)
    cos_sim = (u_mu * u_tgt).sum(dim=-1, keepdim=True)
    half_one_plus_cos = (0.5 * (1.0 + cos_sim)).clamp(min=1e-5, max=1.0)
    # Subtract exact analytical minimum at (cos=1, kappa=kappa_max) so NLL >= 0 everywhere (SPOT-safe).
    d_m1 = float(d_lat - 1)
    half_dm1 = 0.5 * d_m1
    min_log_z = math.lgamma(half_dm1 + float(kappa_max)) - math.lgamma(d_m1 + float(kappa_max))
    log_z_diff = torch.lgamma(half_dm1 + kappa) - torch.lgamma(d_m1 + kappa) - min_log_z
    return (log_z_diff - kappa * torch.log(half_one_plus_cos)).clamp_min(0.0).squeeze(-1)


class DeterministicMLPPredictor(nn.Module):
    """Arm 1 (`Base_MSE_MLP`): Clean 2-layer residual MLP twin trained with MSE."""

    def __init__(self, d_lat: int = D_LAT, n_horizons: int = 3, hidden: int = PRED_HIDDEN) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.horizon_emb = nn.Parameter(torch.randn(int(n_horizons), self.d_lat) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(self.d_lat, int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), self.d_lat),
        )

    def forward(
        self,
        z_ctx: torch.Tensor,
        z_tgt: torch.Tensor,
        *,
        z_sub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del z_sub
        h = z_ctx + self.horizon_emb.unsqueeze(0)
        z_hat = F.layer_norm(z_ctx + self.net(h), (self.d_lat,), eps=1e-5)
        loss_pred = F.mse_loss(z_hat, z_tgt)
        return loss_pred, z_hat, {}


class SpontaneousStochasticityPredictor(nn.Module):
    """Arm 2 (`SpontStoch_ES`): Microscopic noise ensemble trained with strictly proper Energy Score.

    Free constants (3 <= 4): `m_ens=8`, `noise_dim=16`, `spread_floor=0.15`.
    """

    eval_xi: torch.Tensor
    off_mask: torch.Tensor

    def __init__(
        self,
        d_lat: int = D_LAT,
        n_horizons: int = 3,
        hidden: int = PRED_HIDDEN,
        m_ens: int = SPONT_M_ENS,
        noise_dim: int = SPONT_NOISE_DIM,
        spread_floor: float = SPONT_SPREAD_FLOOR,
    ) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.n_horizons = int(n_horizons)
        self.m_ens = int(m_ens)
        self.noise_dim = int(noise_dim)
        self.spread_floor = float(spread_floor)

        self.horizon_emb = nn.Parameter(torch.randn(self.n_horizons, self.d_lat) * 0.02)
        self.flow = nn.Sequential(
            nn.Linear(self.d_lat + self.noise_dim, int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), self.d_lat),
        )
        self.register_buffer("eval_xi", _sobol_gaussian(self.n_horizons, self.m_ens, self.noise_dim))
        self.register_buffer("off_mask", 1.0 - torch.eye(self.m_ens, dtype=torch.float32))

    def sample_ensemble(self, z_ctx: torch.Tensor) -> torch.Tensor:
        """Generate `(B, M, M_ens, D)` conditional spherical macrostate ensemble."""
        bsz, n_h, _ = z_ctx.shape
        if self.training:
            xi = torch.randn(bsz, n_h, self.m_ens, self.noise_dim, device=z_ctx.device, dtype=z_ctx.dtype)
        else:
            xi = self.eval_xi.to(dtype=z_ctx.dtype).expand(bsz, -1, -1, -1)
        cond = (z_ctx + self.horizon_emb.unsqueeze(0)).unsqueeze(2).expand(-1, -1, self.m_ens, -1)
        delta = self.flow(torch.cat([cond, xi], dim=-1))
        return F.layer_norm(z_ctx.unsqueeze(2) + delta, (self.d_lat,), eps=1e-5)

    def forward(
        self,
        z_ctx: torch.Tensor,
        z_tgt: torch.Tensor,
        *,
        z_sub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del z_sub
        z_ens = self.sample_ensemble(z_ctx)
        d_tgt = torch.sqrt(((z_ens - z_tgt.unsqueeze(2)) ** 2).sum(dim=-1) + 1e-6)
        term_acc = d_tgt.mean(dim=-1)

        sq_pair = ((z_ens.unsqueeze(3) - z_ens.unsqueeze(2)) ** 2).sum(dim=-1)
        mask = self.off_mask.to(dtype=z_ens.dtype)
        d_pair = torch.sqrt(sq_pair * mask + 1e-6) * mask
        spread = d_pair.sum(dim=(-1, -2)) / float(self.m_ens * (self.m_ens - 1))

        es = term_acc - 0.5 * spread
        z_hat_mean = z_ens.mean(dim=2)
        aux = {
            "native_score": es.mean(dim=-1),
            "prec_scale": (1.0 / spread.clamp(min=self.spread_floor)).unsqueeze(-1),
            "spread": spread,
        }
        return es.mean(), z_hat_mean, aux


class HeteroscedasticSphericalPredictor(nn.Module):
    """Arm 3 (`HeteroSpherical_vMF`): Exact Power-Spherical directional predictor with concentration kappa.

    Free constants (2 <= 4): `kappa_min=1.0`, `kappa_max=50.0`.
    """

    def __init__(
        self,
        d_lat: int = D_LAT,
        n_horizons: int = 3,
        hidden: int = PRED_HIDDEN,
        kappa_min: float = KAPPA_MIN,
        kappa_max: float = KAPPA_MAX,
    ) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.kappa_span = float(kappa_max - kappa_min)
        self.horizon_emb = nn.Parameter(torch.randn(int(n_horizons), self.d_lat) * 0.02)
        self.fc1 = nn.Linear(self.d_lat, int(hidden))
        self.norm = nn.LayerNorm(int(hidden))
        self.fc2 = nn.Linear(int(hidden), self.d_lat)
        self.kappa_head = nn.Linear(int(hidden), 1)

    def forward(
        self,
        z_ctx: torch.Tensor,
        z_tgt: torch.Tensor,
        *,
        z_sub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del z_sub
        h_mid = F.gelu(self.norm(self.fc1(z_ctx + self.horizon_emb.unsqueeze(0))))
        mu_hat = F.layer_norm(z_ctx + self.fc2(h_mid), (self.d_lat,), eps=1e-5)
        kappa = self.kappa_min + self.kappa_span * torch.sigmoid(self.kappa_head(h_mid))
        nll = power_spherical_nll(mu_hat, z_tgt, kappa, kappa_max=self.kappa_max)
        aux = {
            "native_score": nll.mean(dim=-1),
            "prec_scale": torch.sqrt(kappa),
            "kappa": kappa,
        }
        return nll.mean(), mu_hat, aux


class CrouzeixNonNormalPredictor(nn.Module):
    """Arm 4 (`Crouzeix_NonNormal` / `Crouzeix_NormalOnly`): Structurally contractive Schur generator.

    Parameterizes `A = J - D + N` with `J = 0.5*(W - W^T)`, `D = diag(softplus(d_raw) + d_floor)`,
    and strictly upper-triangular `N` structurally scaled so `||(N + N^T)/2||_F <= 0.9 * min(D)`.
    This guarantees `A + A^T <= -0.2 * min(D) * I < 0` (numerical range W(A) strictly in left half-plane)
    and Complete Crouzeix contractivity `||expm(tau * A)||_2 <= 2` across all `tau >= 0` with 0 penalties.
    """

    taus: torch.Tensor

    def __init__(
        self,
        d_lat: int = D_LAT,
        horizons: tuple[int, ...] = HORIZONS,
        normal_only: bool = False,
        d_floor: float = CROUZEIX_D_FLOOR,
        n_cap_ratio: float = CROUZEIX_N_RATIO,
    ) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.normal_only = bool(normal_only)
        self.d_floor = float(d_floor)
        self.n_cap_ratio = float(n_cap_ratio)

        self.w_skew = nn.Parameter(torch.randn(self.d_lat, self.d_lat) * 0.1)
        self.d_raw = nn.Parameter(torch.full((self.d_lat,), -1.0))
        if self.normal_only:
            self.register_parameter("u_raw", None)
        else:
            self.u_raw = nn.Parameter(torch.randn(self.d_lat, self.d_lat) * 0.1)

        taus = torch.tensor([float(h) / 64.0 for h in horizons], dtype=torch.float32)
        self.register_buffer("taus", taus)
        self._cached_expm: torch.Tensor | None = None

    def train(self, mode: bool = True) -> "CrouzeixNonNormalPredictor":
        self._cached_expm = None
        return super().train(mode)

    def _apply(self, fn):  # type: ignore[override]
        self._cached_expm = None
        return super()._apply(fn)

    def _load_from_state_dict(self, *args, **kwargs):  # type: ignore[override]
        self._cached_expm = None
        return super()._load_from_state_dict(*args, **kwargs)

    def generator(self) -> torch.Tensor:
        """Construct structurally left-half-plane Schur generator `A = J - D + N`."""
        j_skew = 0.5 * (self.w_skew - self.w_skew.T)
        d_vec = F.softplus(self.d_raw) + self.d_floor
        a_mat = j_skew - torch.diag(d_vec)
        if not self.normal_only and self.u_raw is not None:
            n_raw = torch.triu(self.u_raw, diagonal=1)
            sym_n = 0.5 * (n_raw + n_raw.T)
            sym_norm = torch.linalg.norm(sym_n, ord="fro")
            cap = self.n_cap_ratio * d_vec.min()
            scale = cap / torch.clamp(sym_norm, min=cap)
            a_mat = a_mat + n_raw * scale
        return a_mat

    def propagators(self) -> torch.Tensor:
        """Exact `torch.matrix_exp(tau_h * A)` of shape `(M, D, D)`, cached in `eval()`."""
        if not self.training and self._cached_expm is not None:
            return self._cached_expm
        a_mat = self.generator()
        expm_all = torch.matrix_exp(self.taus.to(dtype=a_mat.dtype).view(-1, 1, 1) * a_mat.unsqueeze(0))
        if not self.training:
            self._cached_expm = expm_all.detach()
        return expm_all

    def forward(
        self,
        z_ctx: torch.Tensor,
        z_tgt: torch.Tensor,
        *,
        z_sub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del z_sub
        expm_all = self.propagators().to(dtype=z_ctx.dtype)
        z_ev = torch.einsum("bmd,mnd->bmn", z_ctx, expm_all)
        z_hat = F.layer_norm(z_ev, (self.d_lat,), eps=1e-5)
        return F.mse_loss(z_hat, z_tgt), z_hat, {}


class LonghornOnlinePredictor(nn.Module):
    """Arm 5 (`Longhorn_OnlineSSM`): Exact closed-form contractive online fast-weight regression.

    Runs 3 exact proximal updates across 4 consecutive causal sub-parcels `(z_0->z_1->z_2->z_3)`:
        S_t = S_{t-1} + (beta_t / (1 + beta_t ||k_t||^2)) (v_t - S_{t-1} k_t) k_t^T
    which equals `S_{t-1}(I - a_t k_t k_t^T) + a_t v_t k_t^T` with `a_t = beta_t / (1 + beta_t ||k_t||^2)`.
    """

    def __init__(
        self,
        d_lat: int = D_LAT,
        n_horizons: int = 3,
        beta_max: float = LONGHORN_BETA_MAX,
        heteroscedastic: bool = False,
        kappa_min: float = KAPPA_MIN,
        kappa_max: float = KAPPA_MAX,
    ) -> None:
        super().__init__()
        self.d_lat, self.beta_max = int(d_lat), float(beta_max)
        self.heteroscedastic = bool(heteroscedastic)
        self.kappa_min, self.kappa_max = float(kappa_min), float(kappa_max)
        self.kappa_span = float(kappa_max - kappa_min)
        self.w0 = nn.Parameter(torch.randn(self.d_lat, self.d_lat) * 0.02)
        self.beta_head = nn.Sequential(nn.Linear(self.d_lat, 16), nn.GELU(), nn.Linear(16, 1))
        self.h_scale = nn.Parameter(torch.zeros(1, int(n_horizons), self.d_lat))
        self.h_bias = nn.Parameter(torch.zeros(1, int(n_horizons), self.d_lat))
        self.kappa_head = nn.Linear(self.d_lat, 1) if self.heteroscedastic else None

    def fast_weight_rollout(self, z_sub: torch.Tensor) -> torch.Tensor:
        """Apply exact closed-form Longhorn proximal updates across sub-parcel transitions."""
        bsz, n_h, n_sub, d_lat = z_sub.shape
        if n_sub < 2:
            raise ValueError(f"LonghornOnlinePredictor requires >= 2 sub-parcels, got {n_sub}.")
        eye = torch.eye(d_lat, device=z_sub.device, dtype=z_sub.dtype)
        s_mat = (eye + self.w0.to(dtype=z_sub.dtype)).view(1, 1, d_lat, d_lat).expand(bsz, n_h, d_lat, d_lat)
        for t in range(n_sub - 1):
            k_t, v_t = z_sub[:, :, t, :], z_sub[:, :, t + 1, :]
            beta_t = self.beta_max * torch.sigmoid(self.beta_head(k_t))
            alpha_t = beta_t / (1.0 + beta_t * (k_t * k_t).sum(dim=-1, keepdim=True))
            pred_v = torch.einsum("bmij,bmj->bmi", s_mat, k_t)
            s_mat = s_mat + (alpha_t * (v_t - pred_v)).unsqueeze(-1) * k_t.unsqueeze(-2)
        return s_mat

    def forward(
        self, z_ctx: torch.Tensor, z_tgt: torch.Tensor, *, z_sub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        del z_ctx
        if z_sub is None:
            raise ValueError("LonghornOnlinePredictor requires `z_sub` of shape `(B, M, 4, D)`.")
        s_final = self.fast_weight_rollout(z_sub)
        z_fast = torch.einsum("bmij,bmj->bmi", s_final, z_sub[:, :, -1, :])
        z_hat = F.layer_norm((1.0 + self.h_scale) * z_fast + self.h_bias, (self.d_lat,), eps=1e-5)
        if self.kappa_head is not None:
            kappa = self.kappa_min + self.kappa_span * torch.sigmoid(self.kappa_head(z_hat))
            nll = power_spherical_nll(z_hat, z_tgt, kappa, kappa_max=self.kappa_max)
            return nll.mean(), z_hat, {"native_score": nll.mean(dim=-1), "prec_scale": torch.sqrt(kappa), "kappa": kappa}
        return F.mse_loss(z_hat, z_tgt), z_hat, {}


def build_predictor(arm: str, d_lat: int = D_LAT, horizons: tuple[int, ...] = HORIZONS) -> nn.Module:
    """Instantiate the Box 3 predictor corresponding to a Fluid V3.1 arm name."""
    n_h = len(horizons)
    if arm in ("Base_MSE_MLP", "Uncentered_MSE", "Untrained_Rand"):
        return DeterministicMLPPredictor(d_lat=d_lat, n_horizons=n_h)
    if arm == "SpontStoch_ES":
        return SpontaneousStochasticityPredictor(d_lat=d_lat, n_horizons=n_h)
    if arm == "HeteroSpherical_vMF":
        return HeteroscedasticSphericalPredictor(d_lat=d_lat, n_horizons=n_h)
    if arm == "Crouzeix_NonNormal":
        return CrouzeixNonNormalPredictor(d_lat=d_lat, horizons=horizons, normal_only=False)
    if arm == "Crouzeix_NormalOnly":
        return CrouzeixNonNormalPredictor(d_lat=d_lat, horizons=horizons, normal_only=True)
    if arm == "Longhorn_OnlineSSM":
        return LonghornOnlinePredictor(d_lat=d_lat, n_horizons=n_h, heteroscedastic=False)
    if arm == "Longhorn_Hetero_vMF":
        return LonghornOnlinePredictor(d_lat=d_lat, n_horizons=n_h, heteroscedastic=True)
    raise ValueError(f"Unsupported Fluid V3 arm '{arm}'.")


__all__ = [
    "CROUZEIX_D_FLOOR", "CROUZEIX_N_RATIO", "CrouzeixNonNormalPredictor",
    "DeterministicMLPPredictor", "HeteroscedasticSphericalPredictor",
    "KAPPA_MAX", "KAPPA_MIN", "LONGHORN_BETA_MAX", "LONGHORN_N_SUB",
    "LonghornOnlinePredictor", "PRED_HIDDEN", "SPONT_M_ENS", "SPONT_NOISE_DIM",
    "SPONT_SPREAD_FLOOR", "SpontaneousStochasticityPredictor",
    "build_predictor", "power_spherical_log_z", "power_spherical_nll",
]
