"""Candidate 2: KoopmanIMEX — Translation-Invariant Multi-Timescale Koopman-IMEX Semigroup.

Genuinely dynamical-systems / fluid-mechanics anomaly detector built on four structural pillars:
  1. Exact finite-window additive translation invariance (`G_c(X) = X + 1 c^T`) and exact `0.0`
     target leakage via strictly causal prefix centering (`mu_ctx = mean(x[:, :C, :])` in float64).
  2. Dual-scale strictly causal Takens delay lift combining:
       (i) a bias-free multi-cycle depthwise Takens branch with spherical normalization
           (`F.layer_norm`) that collapses bimodal periodic amplitude shifts while preserving
           cross-channel phase geometry (works cleanly for all `K >= 1`), and
       (ii) an amplitude-preserving fast local increment branch (`t-16..t` causal differences)
           that isolates short 14-step impulses riding on slow waves without `1/0.05` division.
  3. Exact continuous-time Strang-IMEX Koopman semigroup propagator `Phi(Delta) = Phi_1^Delta`
     from one shared generator `G = J - D`:
       - Skew-symmetric reversible generator `J = 0.5 * (A - A^T)` integrated via exact Cayley /
         Crank-Nicolson unitary rotation `U(dt) = (I - 0.5*dt*J)^{-1} (I + 0.5*dt*J) in SO(d)`.
       - Diagonal SPD viscous dissipation `D = diag(softplus(a))` integrated via strictly
         contractive implicit resolvent `R(dt) = (I + dt * D)^{-1}`.
       - Symmetric Strang splitting `Phi_1 = R(1/2) U(1) R(1/2)` composed via repeated squaring
         across fast, medium, and slow horizons `Delta in (4, 16, 64)` (cached in `eval()`).
  4. Strictly 2-term parsimonious objective (`L_obs + alpha_koop * L_koop`, zero EMA, zero
     auxiliary regularizer soup) and a single post-hoc mechanism (`RidgeShrinkageWhitener` fit
     strictly on nominal `X_fit`) scoring two-sided HAVOK forcing residuals (`obs_resid` +
     `koopman_resid`) for both bursts/impulses and sustained flatlines.

Self-contained (zero scoring-module imports). Free scalar constants: `3 <= 4` (`ALPHA_KOOP`,
`SHRINKAGE`, `RIDGE_FLOOR`). Parameter budget: `<= 150_000` across `K in [1, 100]`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Structural window / training constants (standard pipeline sizes, not tuned thresholds)
DEFAULT_WIN_LEN = 256
HORIZONS_DEFAULT: tuple[int, ...] = (4, 16, 64)
TAIL_PATCH_LEN = 4
DEFAULT_D_LAT = 48
MAX_TRAIN_WINDOWS = 2048
MAX_BATCH_SIZE = 256
EXTRACT_BATCH_SIZE = 512
TRAIN_EPOCHS = 12
TRAIN_PATIENCE = 4
PARAM_LIMIT = 150_000

# Free scalar hyperparameters (3 <= 4 cap)
ALPHA_KOOP = 0.5
SHRINKAGE = 0.25
RIDGE_FLOOR = 0.02

VALID_ABLATIONS: tuple[str, ...] = ("full", "no_strang_imex", "plain_mlp", "zero_pred")


def slice_trailing(windows: np.ndarray, s_len: int = DEFAULT_WIN_LEN) -> np.ndarray:
    """Slice trailing `min(s_len, W)` steps contiguously as float32."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows `(N, W, K)`, got shape {windows.shape}.")
    s_eff = min(int(s_len), int(windows.shape[1]))
    return np.ascontiguousarray(windows[:, -s_eff:, :], dtype=np.float32)


def compute_safe_scaler(tr_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map constant-in-train channels (`sd < 1e-6`) to unit scale and floor tiny std at 0.05."""
    tr64 = np.asarray(tr_sub, dtype=np.float64)
    mean_tr = np.mean(tr64, axis=(0, 1), keepdims=True).astype(np.float32)
    sd = np.std(tr64, axis=(0, 1), keepdims=True)
    std_tr = np.where(sd < 1e-6, 1.0, np.maximum(sd, 0.05)).astype(np.float32)
    return mean_tr, std_tr


def _stride_cap(arr: np.ndarray, max_n: int = MAX_TRAIN_WINDOWS) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return arr[idx]


def resolve_window_split(w_len: int, max_len: int = DEFAULT_WIN_LEN) -> tuple[int, int, int, tuple[int, ...]]:
    """Resolve `(s_eff, ctx_len, tgt_len, active_horizons)` cleanly for any input window length."""
    s_eff = min(int(w_len), int(max_len))
    if s_eff < 8:
        raise ValueError(f"Window length {s_eff} is too short for causal Koopman-IMEX (need >= 8).")
    tgt_len = min(64, max(4, s_eff // 4))
    ctx_len = s_eff - tgt_len
    active = tuple(h for h in HORIZONS_DEFAULT if h <= tgt_len and h < ctx_len)
    if not active:
        active = (max(1, min(4, tgt_len)),)
    return s_eff, ctx_len, tgt_len, active


def _causal_diff(x: torch.Tensor, lag: int) -> torch.Tensor:
    """Strictly causal backward difference `x[t] - x[max(0, t - lag)]` (translation-invariant)."""
    t_len = x.shape[1]
    if lag >= t_len:
        return x - x[:, :1, :]
    x_prev = torch.cat([x[:, :1, :].expand(-1, lag, -1), x[:, :-lag, :]], dim=1)
    return x - x_prev


class DualScaleTakensLift(nn.Module):
    """Strictly causal dual-scale Takens delay lift mapping prefix-centered `x_c` to `z in R^d`."""

    def __init__(self, k_ch: int, d_lat: int = DEFAULT_D_LAT) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.d_lat = int(d_lat)
        self.d_sph = self.d_lat // 2
        self.d_fast = self.d_lat - self.d_sph

        # Branch (i): bias-free multi-cycle causal depthwise Takens delays + spherical LayerNorm
        self.dw1 = nn.Conv1d(self.k_ch, self.k_ch, kernel_size=5, dilation=1, groups=self.k_ch, bias=False)
        self.dw4 = nn.Conv1d(self.k_ch, self.k_ch, kernel_size=5, dilation=4, groups=self.k_ch, bias=False)
        self.dw16 = nn.Conv1d(self.k_ch, self.k_ch, kernel_size=5, dilation=16, groups=self.k_ch, bias=False)
        self.proj_sph = nn.Linear(4 * self.k_ch, self.d_sph, bias=False)

        # Branch (ii): amplitude-preserving fast local increment branch (`t-16..t` causal diffs)
        self.dw_fast = nn.Conv1d(3 * self.k_ch, 3 * self.k_ch, kernel_size=5, groups=3 * self.k_ch, bias=False)
        self.proj_fast = nn.Linear(4 * self.k_ch, self.d_fast)

        # Linear projection into Koopman observable space
        self.obs_lift = nn.Linear(self.d_lat, self.d_lat)

    def forward(self, x_c: torch.Tensor) -> torch.Tensor:
        xt = x_c.transpose(1, 2)
        c1 = self.dw1(F.pad(xt, (4, 0)))
        c4 = self.dw4(F.pad(xt, (16, 0)))
        c16 = self.dw16(F.pad(xt, (64, 0)))
        takens = torch.cat([xt, c1, c4, c16], dim=1).transpose(1, 2)
        u_sph = self.proj_sph(takens)
        h_sph = F.silu(F.layer_norm(u_sph, (self.d_sph,), eps=1e-3))

        dx = torch.cat([_causal_diff(x_c, 1), _causal_diff(x_c, 4), _causal_diff(x_c, 16)], dim=-1)
        dx_f = dx + self.dw_fast(F.pad(dx.transpose(1, 2), (4, 0))).transpose(1, 2)
        h_fast = F.silu(self.proj_fast(torch.cat([x_c, dx_f], dim=-1)))

        return self.obs_lift(torch.cat([h_sph, h_fast], dim=-1))


class StrangIMEXSemigroup(nn.Module):
    """Exact continuous-time Koopman-IMEX semigroup from one shared generator `G = J - D`.

    - Skew-symmetric reversible part `J = 0.5 * (A - A^T)` via exact Cayley/Crank-Nicolson
      unitary rotation `U(dt) = (I - 0.5*dt*J)^{-1}(I + 0.5*dt*J) in SO(d)`.
    - Diagonal SPD viscous dissipation `D = diag(softplus(a))` via implicit resolvent
      `R(dt) = (I + dt * D)^{-1}`.
    - Symmetric Strang step `Phi_1 = R(1/2) U(1) R(1/2)` composed via exact repeated squaring
      `Phi(Delta) = Phi_1^Delta` (cached during `eval()` for ultra-fast inference).
    """

    eye: torch.Tensor

    def __init__(self, d_lat: int = DEFAULT_D_LAT) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.register_buffer("eye", torch.eye(self.d_lat, dtype=torch.float32), persistent=False)
        scale = 0.4 / math.sqrt(float(self.d_lat))
        self.a_skew = nn.Parameter(scale * torch.randn(self.d_lat, self.d_lat))
        self.diss_raw = nn.Parameter(torch.linspace(-6.0, -2.0, self.d_lat))
        self._phi_cache: dict[int, torch.Tensor] | None = None
        self._cache_horizons: tuple[int, ...] | None = None

    def invalidate_cache(self) -> None:
        self._phi_cache = None
        self._cache_horizons = None

    def train(self, mode: bool = True) -> "StrangIMEXSemigroup":
        self.invalidate_cache()
        return super().train(mode)

    def _apply(self, fn: Any) -> "StrangIMEXSemigroup":
        self.invalidate_cache()
        return super()._apply(fn)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def skew_generator(self) -> torch.Tensor:
        """Strictly skew-symmetric reversible generator `J = -J^T`."""
        return 0.5 * (self.a_skew - self.a_skew.T)

    def dissipation_diag(self) -> torch.Tensor:
        """Strictly positive diagonal viscous dissipation `D = softplus(a) > 0`."""
        return F.softplus(self.diss_raw)

    def cayley_rotation(self, dt: float = 1.0) -> torch.Tensor:
        """Exact Cayley / Crank-Nicolson unitary rotation `U(dt) in SO(d)`."""
        half_dt_j = (0.5 * float(dt)) * self.skew_generator()
        return torch.linalg.solve(self.eye - half_dt_j, self.eye + half_dt_j)

    def dissipation_resolvent(self, dt: float = 1.0) -> torch.Tensor:
        """Strictly contractive diagonal implicit resolvent `(I + dt * D)^{-1}`."""
        return 1.0 / (1.0 + float(dt) * self.dissipation_diag())

    def strang_step(self, dt: float = 1.0) -> torch.Tensor:
        """Symmetric Strang-IMEX step `Phi(dt) = R(dt/2) @ U(dt) @ R(dt/2)`."""
        r_half = self.dissipation_resolvent(0.5 * float(dt))
        u_mat = self.cayley_rotation(dt)
        return (r_half.unsqueeze(1) * u_mat) * r_half.unsqueeze(0)

    def compute_propagators_uncached(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        """Compute exact semigroup powers `Phi(Delta) = Phi_1^Delta` via binary exponentiation."""
        phi1 = self.strang_step(1.0)
        max_h = max(int(h) for h in horizons)
        pow2: dict[int, torch.Tensor] = {1: phi1}
        p = 1
        cur = phi1
        while p * 2 <= max_h:
            cur = cur @ cur
            p *= 2
            pow2[p] = cur

        out: dict[int, torch.Tensor] = {}
        for h in horizons:
            h_int = int(h)
            if h_int in pow2:
                out[h_int] = pow2[h_int]
            else:
                acc = self.eye
                rem = h_int
                bit = 1
                while rem > 0:
                    if rem & 1:
                        acc = acc @ pow2[bit]
                    rem >>= 1
                    bit <<= 1
                out[h_int] = acc
        return out

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        """Return cached propagators in `eval()` or freshly differentiated ones in `train()`."""
        if not self.training and self._phi_cache is not None and self._cache_horizons == horizons:
            return self._phi_cache
        props = self.compute_propagators_uncached(horizons)
        if not self.training:
            self._phi_cache = {h: m.detach() for h, m in props.items()}
            self._cache_horizons = horizons
            return self._phi_cache
        return props

    def propagate(self, z: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        return z @ props[int(horizon)].T


class UnconstrainedLinearPropagators(nn.Module):
    """Ablation `no_strang_imex`: unconstrained per-horizon dense matrices (no `SO(d)`/semigroup)."""

    def __init__(self, d_lat: int, horizons: tuple[int, ...]) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.horizons = tuple(int(h) for h in horizons)
        eye = torch.eye(self.d_lat, dtype=torch.float32)
        self.mats = nn.ParameterDict(
            {str(h): nn.Parameter(eye + 0.05 * torch.randn(self.d_lat, self.d_lat)) for h in self.horizons}
        )

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        return {int(h): self.mats[str(int(h))] for h in horizons}

    def propagate(self, z: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        return z @ props[int(horizon)].T


class PlainMLPPropagators(nn.Module):
    """Ablation `plain_mlp`: per-horizon residual MLP predictors with matched capacity."""

    def __init__(self, d_lat: int, horizons: tuple[int, ...]) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.horizons = tuple(int(h) for h in horizons)
        self.nets = nn.ModuleDict(
            {
                str(h): nn.Sequential(
                    nn.Linear(self.d_lat, self.d_lat),
                    nn.SiLU(),
                    nn.Linear(self.d_lat, self.d_lat),
                )
                for h in self.horizons
            }
        )

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        return {}

    def propagate(self, z: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        return z + self.nets[str(int(horizon))](z)


class KoopmanIMEXModel(nn.Module):
    """Translation-invariant multi-timescale Koopman-IMEX semigroup anomaly detector."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        ctx_len: int = 192,
        tgt_len: int = 64,
        horizons: tuple[int, ...] = HORIZONS_DEFAULT,
        d_lat: int = DEFAULT_D_LAT,
        ablation: str = "full",
        alpha_koop: float = ALPHA_KOOP,
    ) -> None:
        super().__init__()
        if ablation not in ("full", "no_strang_imex", "plain_mlp"):
            raise ValueError(f"Unsupported neural ablation '{ablation}'.")
        self.k_ch = int(k_ch)
        self.ctx_len = int(ctx_len)
        self.tgt_len = int(tgt_len)
        self.s_len = self.ctx_len + self.tgt_len
        self.horizons = tuple(int(h) for h in horizons)
        self.d_lat = int(d_lat)
        self.ablation = ablation
        self.alpha_koop = float(alpha_koop)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)

        self.encoder = DualScaleTakensLift(self.k_ch, self.d_lat)
        if ablation == "full":
            self.propagator: nn.Module = StrangIMEXSemigroup(self.d_lat)
        elif ablation == "no_strang_imex":
            self.propagator = UnconstrainedLinearPropagators(self.d_lat, self.horizons)
        else:
            self.propagator = PlainMLPPropagators(self.d_lat, self.horizons)

        # Shallow residual Koopman observation readout: linear mode map + 1-hidden-layer closure
        self.dec_lin = nn.Linear(self.d_lat, self.k_ch, bias=False)
        self.dec_h1 = nn.Linear(self.d_lat, self.d_lat)
        self.dec_h2 = nn.Linear(self.d_lat, self.k_ch)
        with torch.no_grad():
            self.dec_h2.weight.mul_(0.1)
            self.dec_h2.bias.zero_()

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def center_causal(self, x_win: torch.Tensor) -> torch.Tensor:
        """Strictly causal prefix centering in float64: exact `G_c(X)=X+1 c^T` invariance, 0 target leakage."""
        x64 = x_win.to(torch.float64)
        mu_ctx = x64[:, : self.ctx_len, :].mean(dim=1, keepdim=True)
        return ((x64 - mu_ctx) / self.std.to(torch.float64)).to(x_win.dtype)

    def encode_causal(self, x_c: torch.Tensor) -> torch.Tensor:
        """Strictly causal dual-scale Takens delay lift."""
        return self.encoder(x_c)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Shallow linear + residual SiLU Koopman observation readout."""
        return self.dec_lin(z) + self.dec_h2(F.silu(self.dec_h1(z)))

    def _loss_core(self, x_win: torch.Tensor) -> torch.Tensor:
        """Strictly 2-term parsimonious objective: observation predictive closure + Koopman invariance."""
        x_c = self.center_causal(x_win)
        z = self.encode_causal(x_c)
        props = self.propagator.get_propagators(self.horizons)

        t_len = x_c.shape[1]
        max_h = max(self.horizons)
        warmup = min(64, max(0, self.ctx_len // 2), max(0, t_len - max_h - 1))

        obs_losses: list[torch.Tensor] = []
        koop_losses: list[torch.Tensor] = []
        for h in self.horizons:
            z_anc = z[:, warmup : t_len - h, :]
            z_tgt = z[:, warmup + h : t_len, :].detach()
            x_tgt = x_c[:, warmup + h : t_len, :]

            z_hat = self.propagator.propagate(z_anc, h, props)
            x_hat = self.decode(z_hat)

            obs_losses.append(F.mse_loss(x_hat, x_tgt))
            denom = torch.mean(z_tgt.square()) + 1e-4
            koop_losses.append(F.mse_loss(z_hat, z_tgt) / denom)

        n_h = float(len(self.horizons))
        l_obs = sum(obs_losses) / n_h
        l_koop = sum(koop_losses) / n_h
        return l_obs + self.alpha_koop * l_koop

    def compute_loss(self, x_win: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        del rng
        return self._loss_core(x_win)

    def val_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        return self._loss_core(x_win)

    def extract_havok_features(self, x_win: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        """Single causal pass returning per-horizon trailing `obs` `(B, K)` and `koop` `(B, d)` RMS."""
        x_c = self.center_causal(x_win)
        z = self.encode_causal(x_c)
        props = self.propagator.get_propagators(self.horizons)

        t_len = x_c.shape[1]
        p_len = min(TAIL_PATCH_LEN, self.tgt_len, max(1, t_len - max(self.horizons)))
        x_tgt = x_c[:, t_len - p_len : t_len, :]
        z_tgt = z[:, t_len - p_len : t_len, :]

        obs_list: list[torch.Tensor] = []
        koop_list: list[torch.Tensor] = []
        for h in self.horizons:
            z_anc = z[:, t_len - p_len - h : t_len - h, :]
            z_hat = self.propagator.propagate(z_anc, h, props)
            x_hat = self.decode(z_hat)

            r_obs = x_tgt - x_hat
            r_koop = z_tgt - z_hat
            obs_list.append(torch.sqrt(torch.mean(r_obs.square(), dim=1) + 1e-8))
            koop_list.append(torch.sqrt(torch.mean(r_koop.square(), dim=1) + 1e-8))

        return {"obs": obs_list, "koop": koop_list}


class RidgeShrinkageWhitener:
    """Single post-hoc mechanism: block-wise Ledoit-Wolf ridge-shrinkage covariance whitening.

    Fit strictly on nominal `X_fit`. Computes two-sided whitened L4 innovation norms per block,
    preventing `1/0.05` dormant-channel blowup while firing symmetrically on positive shocks and
    sustained flatline variance collapses.
    """

    def __init__(self, shrinkage: float = SHRINKAGE, ridge_floor: float = RIDGE_FLOOR) -> None:
        self.shrinkage = float(shrinkage)
        self.ridge_floor = float(ridge_floor)
        self._blocks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _fit_one(self, x: np.ndarray, abs_floor: float) -> tuple[np.ndarray, np.ndarray]:
        x64 = np.asarray(x, dtype=np.float64)
        n_obs, dim = x64.shape
        mu = np.mean(x64, axis=0)
        xc = x64 - mu[None, :]
        cov = (xc.T @ xc) / float(max(n_obs - 1, 1)) if n_obs > 1 else np.zeros((dim, dim), dtype=np.float64)
        diag_v = np.diag(cov)
        mean_v = float(np.mean(diag_v)) if dim > 0 else 0.0
        max_v = float(np.max(diag_v)) if dim > 0 else 0.0
        ridge_ref = max(mean_v, 0.25 * max_v, float(abs_floor))
        lam = self.shrinkage
        cov_reg = (1.0 - lam) * cov + lam * ridge_ref * np.eye(dim, dtype=np.float64)
        cov_reg = 0.5 * (cov_reg + cov_reg.T)

        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        floor_ev = max(lam * float(abs_floor), 1e-6)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor_ev))
        w_mat = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        return mu, w_mat

    def fit(self, feats_fit: dict[str, list[np.ndarray]]) -> "RidgeShrinkageWhitener":
        self._blocks = {}
        for group, mats in feats_fit.items():
            if not mats:
                continue
            abs_floor = self.ridge_floor if group == "obs" else 1e-4
            self._blocks[group] = [self._fit_one(m, abs_floor=abs_floor) for m in mats]
        if not self._blocks:
            raise ValueError("Cannot fit RidgeShrinkageWhitener on empty feature dictionary.")
        return self

    def score(self, feats: dict[str, list[np.ndarray]]) -> np.ndarray:
        if not self._blocks:
            raise RuntimeError("RidgeShrinkageWhitener must be fitted before scoring.")
        first_group = next(iter(self._blocks.keys()))
        n_samples = len(feats[first_group][0]) if feats.get(first_group) else 0
        if n_samples == 0:
            return np.empty(0, dtype=np.float32)

        group_scores: list[np.ndarray] = []
        for group, params in self._blocks.items():
            mats = feats[group]
            h_scores: list[np.ndarray] = []
            for m_arr, (mu, w_mat) in zip(mats, params):
                z = (np.asarray(m_arr, dtype=np.float64) - mu[None, :]) @ w_mat
                # Degree-1 homogeneous two-sided L4 norm: symmetric on bursts & flatlines, resists sqrt(K) dilution
                z2 = z * z
                h_scores.append(np.power(np.mean(z2 * z2, axis=1) + 1e-12, 0.25))
            group_scores.append(np.mean(np.stack(h_scores, axis=0), axis=0))
        return np.mean(np.stack(group_scores, axis=0), axis=0).astype(np.float32)


def _train_koopman_model(
    model: KoopmanIMEXModel,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    """AdamW + cosine annealing loop with host-CPU best-checkpoint snapshot."""
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub)).float().to(device)
    bs = min(MAX_BATCH_SIZE, max(16, len(tr_t) // 4)) if len(tr_t) >= 32 else max(1, len(tr_t))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    np_rng = np.random.default_rng(int(seed))

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(np_rng.permutation(len(tr_t))).to(device)
        for i in range(0, len(perm), bs):
            xb = tr_t[perm[i : i + bs]]
            loss = model.compute_loss(xb)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

        model.eval()
        tot_loss, n_val = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(val_t), MAX_BATCH_SIZE):
                vb = val_t[i : i + MAX_BATCH_SIZE]
                vl = model.val_loss(vb)
                tot_loss += float(vl.detach().cpu().item()) * len(vb)
                n_val += len(vb)
        v_metric = tot_loss / max(n_val, 1)
        if ep == 1 or v_metric < best_val - 1e-4:
            best_val = v_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if patience > 0 and ep >= 6 and no_imp >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def _extract_neural_havok(
    model: KoopmanIMEXModel,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, list[np.ndarray]]:
    n_h = len(model.horizons)
    if len(windows) == 0:
        return {
            "obs": [np.empty((0, model.k_ch), dtype=np.float32) for _ in range(n_h)],
            "koop": [np.empty((0, model.d_lat), dtype=np.float32) for _ in range(n_h)],
        }
    model.eval()
    obs_buf: list[list[np.ndarray]] = [[] for _ in range(n_h)]
    koop_buf: list[list[np.ndarray]] = [[] for _ in range(n_h)]
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            feats = model.extract_havok_features(xb)
            for hi in range(n_h):
                obs_buf[hi].append(feats["obs"][hi].detach().cpu().numpy().astype(np.float32))
                koop_buf[hi].append(feats["koop"][hi].detach().cpu().numpy().astype(np.float32))
    return {
        "obs": [np.concatenate(b, axis=0) for b in obs_buf],
        "koop": [np.concatenate(b, axis=0) for b in koop_buf],
    }


def _extract_zero_pred_havok(
    windows: np.ndarray,
    std_tr: np.ndarray,
    ctx_len: int,
    tgt_len: int,
    horizons: tuple[int, ...],
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> dict[str, list[np.ndarray]]:
    """Zero-parameter control (`Phi(Delta) = I` persistence) on identical causal inputs & horizons."""
    n_h = len(horizons)
    k_ch = int(std_tr.shape[-1])
    if len(windows) == 0:
        return {"obs": [np.empty((0, k_ch), dtype=np.float32) for _ in range(n_h)]}
    std64 = np.asarray(std_tr, dtype=np.float64).reshape(1, 1, k_ch)
    t_len = int(windows.shape[1])
    p_len = min(TAIL_PATCH_LEN, tgt_len, max(1, t_len - max(horizons)))
    obs_buf: list[list[np.ndarray]] = [[] for _ in range(n_h)]
    for i in range(0, len(windows), batch_size):
        xb64 = np.asarray(windows[i : i + batch_size], dtype=np.float64)
        mu_ctx = np.mean(xb64[:, :ctx_len, :], axis=1, keepdims=True)
        xc = (xb64 - mu_ctx) / std64
        x_tgt = xc[:, t_len - p_len : t_len, :]
        for hi, h in enumerate(horizons):
            x_anc = xc[:, t_len - p_len - h : t_len - h, :]
            diff = x_tgt - x_anc
            obs_buf[hi].append(np.sqrt(np.mean(diff * diff, axis=1) + 1e-8).astype(np.float32))
    return {"obs": [np.concatenate(b, axis=0) for b in obs_buf]}


def fit_and_score_stream(
    tr_w: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    te_w: np.ndarray,
    sp: dict[str, Any],
    k_ch: int,
    seed: int,
    device: torch.device,
    ablation: str = "full",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Unified Fluid-V2 contract returning `(scores_dict, meta_dict)`.

    Supports `ablation in ("full", "no_strang_imex", "plain_mlp", "zero_pred")`.
    For `ablation == "full"`, returns `{"KoopmanIMEX": (va_scores, te_scores)}`.
    """
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    s_eff, ctx_len, tgt_len, horizons = resolve_window_split(int(tr_w.shape[1]), DEFAULT_WIN_LEN)
    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), s_eff)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), s_eff)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    offset_va = int(sp["offset_va"])
    va_w = slice_trailing(post_w[offset_va:], s_eff)
    te_s = slice_trailing(te_w, s_eff) if len(te_w) > 0 else np.empty((0, s_eff, int(k_ch)), dtype=np.float32)
    out_key = "KoopmanIMEX" if ablation == "full" else f"KoopmanIMEX_{ablation}"

    if ablation == "zero_pred":
        f_fit = _extract_zero_pred_havok(tr_sub, std_tr, ctx_len, tgt_len, horizons)
        f_va = _extract_zero_pred_havok(va_w, std_tr, ctx_len, tgt_len, horizons)
        f_te = _extract_zero_pred_havok(te_s, std_tr, ctx_len, tgt_len, horizons)
        whitener = RidgeShrinkageWhitener().fit(f_fit)
        return {out_key: (whitener.score(f_va), whitener.score(f_te))}, {"n_params": 0.0}

    torch.manual_seed(int(seed))
    model = KoopmanIMEXModel(
        k_ch=int(k_ch),
        ctx_len=ctx_len,
        tgt_len=tgt_len,
        horizons=horizons,
        d_lat=DEFAULT_D_LAT,
        ablation=ablation,
    ).to(device)
    model.set_scaler(mean_tr, std_tr)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params > PARAM_LIMIT:
        raise RuntimeError(f"KoopmanIMEX parameter count {n_params} exceeds {PARAM_LIMIT} limit.")

    _train_koopman_model(model, tr_sub, val_sub, seed=int(seed), device=device)

    f_fit = _extract_neural_havok(model, tr_sub, device)
    f_va = _extract_neural_havok(model, va_w, device)
    f_te = _extract_neural_havok(model, te_s, device)
    del model

    whitener = RidgeShrinkageWhitener().fit(f_fit)
    return {out_key: (whitener.score(f_va), whitener.score(f_te))}, {"n_params": float(n_params)}


__all__ = [
    "ALPHA_KOOP",
    "DEFAULT_D_LAT",
    "DEFAULT_WIN_LEN",
    "HORIZONS_DEFAULT",
    "PARAM_LIMIT",
    "RIDGE_FLOOR",
    "SHRINKAGE",
    "TAIL_PATCH_LEN",
    "VALID_ABLATIONS",
    "DualScaleTakensLift",
    "KoopmanIMEXModel",
    "PlainMLPPropagators",
    "RidgeShrinkageWhitener",
    "StrangIMEXSemigroup",
    "UnconstrainedLinearPropagators",
    "compute_safe_scaler",
    "fit_and_score_stream",
    "resolve_window_split",
    "slice_trailing",
]
