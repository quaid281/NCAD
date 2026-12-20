"""Candidate 2B: GalileanVAMPKoopman — Galilean-Invariant Variational Koopman Semigroup.

Unifies Variational Koopman Operator Theory (VAMPNet) with exact Galilean prefix centering
and zero-delay trailing continuous-time Strang-IMEX semigroup evolution:
  1. Exact Galilean translation invariance (`G_c(X) = X + 1 c^T`) and exact `0.0` target
     leakage via float64 strictly causal prefix centering (`mu_h = mean(ctx_h)`) across
     three zero-delay trailing horizons `HORIZONS = (8, 24, 64)` ending at the current step.
  2. One single shared compact `GalileanFluidParcelEncoder` (`d_lat=32`, `filters=32`,
     `< 45k` params, zero EMA teacher) combining a depthwise causal channel stem, three
     horizon-adaptive dilated causal TCN blocks (`dilations=(1, 2, 4)` capped at
     `max(1, L // 8)`), continuum parcel summary readouts, multi-depth centered tap stats,
     and a 32-float running nominal centroid updated strictly on `z_ctx` during `train()`.
  3. One shared continuous-time `StrangIMEXSemigroup` (`G = J - D`) with skew-symmetric
     circulation `J = 0.5*(A - A^T)` via exact `SO(d)` Cayley rotation and positive diagonal
     viscosity `D = softplus(d_raw) + 0.02` via contractive implicit resolvent, satisfying
     `Phi(24) = Phi(8)^3` and `Phi(64) = Phi(8)^8` in pure FP32.
  4. Strictly 2-term parsimonious VAMP objective `L = L_koop + gamma * L_orth` (stop-grad on
     `z_tgt`, exact whitening defect `||Cov(Z) - I_d||_F^2 / d`, zero EMA, zero soup).
  5. Single post-hoc mechanism (`SignedRidgeZCAWhitener` on signed `(N, 96)` residuals fit
     on disjoint nominal `X_sel`, read out via degree-1 homogeneous `saliency_rms`).

Self-contained with zero external scoring imports. Free scalar constants: `4 <= 4`
(`GAMMA_ORTH`, `DISS_FLOOR`, `ZCA_SHRINKAGE`, `SALIENCY_TAU`). Parameter budget: `< 100k`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Structural window, architecture, and training constants (not tuned decision thresholds)
DEFAULT_WIN_LEN = 320
HORIZONS_DEFAULT: tuple[int, ...] = (8, 24, 64)
BASE_LAG = 8
DEFAULT_D_LAT = 32
DEFAULT_FILTERS = 32
TCN_DILATIONS: tuple[int, ...] = (1, 2, 4)
MAX_TRAIN_WINDOWS = 2048
TRAIN_BATCH_SIZE = 128
INFER_BATCH_SIZE = 2048
TRAIN_EPOCHS = 12
TRAIN_PATIENCE = 4
PARAM_LIMIT = 100_000

# Free scalar hyperparameters (4 <= 4 cap)
GAMMA_ORTH = 0.75
DISS_FLOOR = 0.02
ZCA_SHRINKAGE = 0.05
SALIENCY_TAU = 0.5

VALID_ABLATIONS: tuple[str, ...] = ("full", "identity_flow", "plain_mlp", "untrained_rand", "uncentered")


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
    return arr[np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)]


def resolve_window_config(w_len: int, max_len: int = DEFAULT_WIN_LEN) -> tuple[int, int, tuple[int, ...]]:
    """Resolve `(s_eff, c_eff, horizons)` dynamically for any causal window length `>= 16`."""
    s_eff = min(int(w_len), int(max_len))
    if s_eff < 16:
        raise ValueError(f"Window length {s_eff} is too short for GalileanVAMPKoopman (need >= 16).")
    if s_eff >= 96:
        horizons = HORIZONS_DEFAULT
    else:
        horizons = tuple(h for h in HORIZONS_DEFAULT if h <= s_eff // 2) or (max(2, s_eff // 4),)
    c_eff = s_eff - max(horizons)
    if c_eff < 8:
        raise ValueError(f"Resolved context length {c_eff} too short for s_eff={s_eff}, horizons={horizons}.")
    return s_eff, c_eff, horizons


def whitening_defect_loss(z: torch.Tensor) -> torch.Tensor:
    """Exact VAMP eigenfunction orthonormality defect `||Cov(Z) - I_d||_F^2 / d`."""
    n_obs, d_lat = z.shape
    if n_obs < 2:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(n_obs - 1)
    diff = cov - torch.eye(d_lat, device=z.device, dtype=z.dtype)
    return (diff * diff).sum() / float(d_lat)


def saliency_rms(e: np.ndarray, tau_s: float = SALIENCY_TAU, eps: float = 1e-6) -> np.ndarray:
    """Degree-1 homogeneous `0.5 * L2_RMS + 0.5 * softmax-weighted peak-RMS` over `(N, D)` modes."""
    e64 = np.asarray(e, dtype=np.float64)
    if e64.ndim != 2 or len(e64) == 0:
        return np.empty(0, dtype=np.float32)
    e2 = e64 * e64
    rms = np.sqrt(np.maximum(np.mean(e2, axis=-1), eps))
    mag_norm = np.abs(e64) / (rms[:, None] + eps)
    logits = mag_norm / max(float(tau_s), 1e-4)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)
    sal = np.sqrt(np.maximum(np.sum(weights * e2, axis=-1), eps))
    return (0.5 * rms + 0.5 * sal).astype(np.float32)


class AdaptiveCausalTCNBlock(nn.Module):
    """Horizon-adaptive two-layer causal dilated residual TCN block (zero dropout leaves)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.conv1 = nn.Conv1d(self.channels, self.channels, self.kernel_size)
        self.conv2 = nn.Conv1d(self.channels, self.channels, self.kernel_size)
        self.norm1 = nn.LayerNorm(self.channels)
        self.norm2 = nn.LayerNorm(self.channels)

    def effective_dilation(self, seq_len: int) -> int:
        return min(self.dilation, max(1, int(seq_len) // 8))

    def _norm_time(self, norm: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        eff_d = self.effective_dilation(int(inputs.shape[-1]))
        pad = (self.kernel_size - 1) * eff_d
        h = F.conv1d(F.pad(inputs, (pad, 0)), self.conv1.weight, self.conv1.bias, dilation=eff_d)
        h = self._norm_time(self.norm1, F.gelu(h))
        h = F.conv1d(F.pad(h, (pad, 0)), self.conv2.weight, self.conv2.bias, dilation=eff_d)
        h = self._norm_time(self.norm2, F.gelu(h))
        return F.gelu(h + inputs)


class GalileanFluidParcelEncoder(nn.Module):
    """Single shared compact causal fluid-parcel encoder `R^{L x K} -> S^{d-1}` (zero EMA)."""

    running_centroid: torch.Tensor
    has_centroid: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        d_lat: int = DEFAULT_D_LAT,
        filters: int = DEFAULT_FILTERS,
        dilations: tuple[int, ...] = TCN_DILATIONS,
    ) -> None:
        super().__init__()
        self.k_ch = int(k_ch)
        self.d_lat = int(d_lat)
        self.filters = int(filters)
        self.stem_kernel = 3

        if self.k_ch > 1:
            self.channel_stem: nn.Conv1d | None = nn.Conv1d(
                self.k_ch, self.k_ch, kernel_size=self.stem_kernel, groups=self.k_ch
            )
            self.stem_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.05))
        else:
            self.channel_stem = None
            self.stem_gate = None

        self.input_projection = nn.Conv1d(self.k_ch, self.filters, kernel_size=1)
        self.blocks = nn.ModuleList([AdaptiveCausalTCNBlock(self.filters, 3, d) for d in dilations])

        self.temporal_dense = nn.Sequential(nn.Linear(self.filters * 3, self.d_lat), nn.GELU(), nn.LayerNorm(self.d_lat))
        self.stat_dense = nn.Sequential(nn.Linear(self.filters * 3, self.d_lat), nn.GELU(), nn.LayerNorm(self.d_lat))
        self.bottleneck = nn.Linear(2 * self.d_lat, self.d_lat)
        self.tap_net = nn.Sequential(
            nn.Linear(self.filters * 6, self.d_lat, bias=False),
            nn.GELU(),
            nn.LayerNorm(self.d_lat, elementwise_affine=False),
            nn.Linear(self.d_lat, self.d_lat, bias=False),
        )
        self.tap_gate = nn.Parameter(torch.tensor(0.35))

        self.register_buffer("running_centroid", torch.zeros(self.d_lat, dtype=torch.float32), persistent=True)
        self.register_buffer("has_centroid", torch.tensor(False, dtype=torch.bool), persistent=True)

    @staticmethod
    def _parcel_macro_stats(x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(torch.var(x, dim=2, unbiased=False) + 1e-6)
        log_energy = torch.log1p(torch.mean(x.square(), dim=2))
        tv1 = torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1]), dim=2) if x.shape[2] > 1 else torch.zeros_like(std)
        return torch.cat([std, log_energy, tv1], dim=1)

    @staticmethod
    def _tap_stats(x: torch.Tensor) -> torch.Tensor:
        xc = x - x.mean(dim=-1, keepdim=True)
        return torch.cat([xc[:, :, -1], torch.sqrt(torch.mean(xc.square(), dim=-1) + 1e-6)], dim=1)

    def forward(self, inputs: torch.Tensor, update_centroid: bool = False) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(f"Expected 3D parcel `(B, L, K)`, got shape {tuple(inputs.shape)}.")
        x = inputs.transpose(1, 2)
        if self.channel_stem is not None and self.stem_gate is not None and x.shape[-1] >= self.stem_kernel:
            stem_out = F.gelu(self.channel_stem(F.pad(x, (self.stem_kernel - 1, 0))))
            stem_rms = torch.sqrt(torch.mean(stem_out.square(), dim=-1, keepdim=True) + 1.0)
            x = x + torch.tanh(self.stem_gate) * (stem_out / stem_rms)

        x = self.input_projection(x)
        t0, t1 = x, x
        mid_idx = len(self.blocks) // 2
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx == mid_idx:
                t1 = x
        t2 = x

        temporal = torch.cat([t2[:, :, -1], torch.max(t2, dim=2).values, torch.mean(t2, dim=2)], dim=1)
        h_deep = self.bottleneck(
            torch.cat([self.temporal_dense(temporal), self.stat_dense(self._parcel_macro_stats(t2))], dim=1)
        )
        h_tap = self.tap_net(torch.cat([self._tap_stats(t0), self._tap_stats(t1), self._tap_stats(t2)], dim=1))

        g = 0.5 * torch.sigmoid(self.tap_gate)
        fused = (1.0 - g) * h_deep + g * h_tap

        if self.training and update_centroid:
            with torch.no_grad():
                c_batch = fused.detach().mean(dim=0)
                if not bool(self.has_centroid.item()):
                    self.running_centroid.copy_(c_batch)
                    self.has_centroid.fill_(True)
                else:
                    self.running_centroid.lerp_(c_batch, 0.05)

        centered = fused - self.running_centroid.unsqueeze(0)
        return torch.nan_to_num(F.layer_norm(centered, (self.d_lat,), eps=1e-5))


class StrangIMEXSemigroup(nn.Module):
    """Exact continuous-time Lie-group Strang-IMEX Koopman semigroup from shared `G = J - D`."""

    eye: torch.Tensor

    def __init__(self, d_lat: int = DEFAULT_D_LAT, base_lag: int = BASE_LAG, diss_floor: float = DISS_FLOOR) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.base_lag = int(base_lag)
        self.diss_floor = float(diss_floor)
        self.register_buffer("eye", torch.eye(self.d_lat, dtype=torch.float32), persistent=False)
        self.a_skew = nn.Parameter((0.35 / math.sqrt(float(self.d_lat))) * torch.randn(self.d_lat, self.d_lat))
        self.diss_raw = nn.Parameter(torch.linspace(-4.0, -1.5, self.d_lat))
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
        return 0.5 * (self.a_skew - self.a_skew.T)

    def dissipation_diag(self) -> torch.Tensor:
        return F.softplus(self.diss_raw) + self.diss_floor

    def cayley_rotation(self, dt: float = 1.0) -> torch.Tensor:
        half_dt_j = (0.5 * float(dt)) * self.skew_generator()
        return torch.linalg.solve(self.eye - half_dt_j, self.eye + half_dt_j)

    def dissipation_resolvent(self, dt: float = 1.0) -> torch.Tensor:
        return 1.0 / (1.0 + float(dt) * self.dissipation_diag())

    def strang_step(self, dt: float = 1.0) -> torch.Tensor:
        r_half = self.dissipation_resolvent(0.5 * float(dt))
        return (r_half.unsqueeze(1) * self.cayley_rotation(dt)) * r_half.unsqueeze(0)

    def _matrix_power(self, exp: int, pow2: dict[int, torch.Tensor]) -> torch.Tensor:
        if exp in pow2:
            return pow2[exp]
        acc, rem, bit = self.eye, exp, 1
        while rem > 0:
            if rem & 1:
                acc = acc @ pow2[bit]
            rem >>= 1
            bit <<= 1
        return acc

    def compute_propagators_uncached(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        """Compute exact semigroup powers `Phi(k * Delta_0) = Phi_1^k` via binary exponentiation."""
        phi1 = self.strang_step(1.0)
        int_exps = [int(h) // self.base_lag for h in horizons if int(h) >= self.base_lag and int(h) % self.base_lag == 0]
        max_exp = max(int_exps) if int_exps else 1

        pow2: dict[int, torch.Tensor] = {1: phi1}
        p, cur = 1, phi1
        while p * 2 <= max_exp:
            cur = cur @ cur
            p *= 2
            pow2[p] = cur

        out: dict[int, torch.Tensor] = {}
        for h in horizons:
            h_int = int(h)
            if h_int >= self.base_lag and h_int % self.base_lag == 0:
                out[h_int] = self._matrix_power(h_int // self.base_lag, pow2)
            else:
                out[h_int] = self.strang_step(float(h_int) / float(self.base_lag))
        return out

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        key = tuple(int(h) for h in horizons)
        if not self.training and self._phi_cache is not None and self._cache_horizons == key:
            return self._phi_cache
        props = self.compute_propagators_uncached(key)
        if not self.training:
            self._phi_cache = {h: m.detach() for h, m in props.items()}
            self._cache_horizons = key
            return self._phi_cache
        return props

    def propagate(self, z_ctx: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        return F.layer_norm(z_ctx @ props[int(horizon)].T, (self.d_lat,), eps=1e-5)


class IdentityPropagator(nn.Module):
    """Static identity ablation `Phi(h) = I` (zero redundant LayerNorm)."""

    def __init__(self, d_lat: int = DEFAULT_D_LAT) -> None:
        super().__init__()
        self.d_lat = int(d_lat)

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        del horizons
        return {}

    def propagate(self, z_ctx: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        del horizon, props
        return z_ctx


class PlainMLPPropagators(nn.Module):
    """Ablation `plain_mlp`: per-horizon residual MLP predictors projecting back to `S^{d-1}`."""

    def __init__(self, d_lat: int, horizons: tuple[int, ...]) -> None:
        super().__init__()
        self.d_lat = int(d_lat)
        self.horizons = tuple(int(h) for h in horizons)
        self.nets = nn.ModuleDict(
            {
                str(h): nn.Sequential(nn.Linear(self.d_lat, self.d_lat), nn.GELU(), nn.Linear(self.d_lat, self.d_lat))
                for h in self.horizons
            }
        )

    def get_propagators(self, horizons: tuple[int, ...]) -> dict[int, torch.Tensor]:
        del horizons
        return {}

    def propagate(self, z_ctx: torch.Tensor, horizon: int, props: dict[int, torch.Tensor]) -> torch.Tensor:
        del props
        return F.layer_norm(z_ctx + self.nets[str(int(horizon))](z_ctx), (self.d_lat,), eps=1e-5)


class GalileanVAMPKoopman(nn.Module):
    """Galilean-Invariant Continuous-Time Variational Koopman Semigroup Anomaly Detector."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        s_len: int = DEFAULT_WIN_LEN,
        c_eff: int = 256,
        horizons: tuple[int, ...] = HORIZONS_DEFAULT,
        d_lat: int = DEFAULT_D_LAT,
        filters: int = DEFAULT_FILTERS,
        ablation: str = "full",
        gamma_orth: float = GAMMA_ORTH,
    ) -> None:
        super().__init__()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
        self.k_ch = int(k_ch)
        self.s_len = int(s_len)
        self.c_eff = int(c_eff)
        self.horizons = tuple(int(h) for h in horizons)
        if self.c_eff + max(self.horizons) > self.s_len:
            raise ValueError(
                f"Invalid geometry: c_eff={self.c_eff} + max(horizons)={max(self.horizons)} > s_len={self.s_len}."
            )
        self.d_lat = int(d_lat)
        self.filters = int(filters)
        self.ablation = ablation
        self.use_prefix_center = ablation != "uncentered"
        self.gamma_orth = float(gamma_orth)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch, dtype=torch.float32), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch, dtype=torch.float32), persistent=True)

        self.encoder = GalileanFluidParcelEncoder(self.k_ch, d_lat=self.d_lat, filters=self.filters)
        if ablation in ("full", "uncentered"):
            self.propagator: nn.Module = StrangIMEXSemigroup(d_lat=self.d_lat, base_lag=BASE_LAG)
        elif ablation == "plain_mlp":
            self.propagator = PlainMLPPropagators(d_lat=self.d_lat, horizons=self.horizons)
        else:
            self.propagator = IdentityPropagator(d_lat=self.d_lat)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.mean.device).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.std.device).view(1, 1, self.k_ch))

    def center_pairs(self, x_win: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Extract strictly causal `(ctx_h, tgt_h)` pairs ending at `t = s_len - 1`, centered in float64."""
        s_cur = int(x_win.shape[1])
        if s_cur < self.c_eff + max(self.horizons):
            raise ValueError(f"Input window length {s_cur} < required {self.c_eff + max(self.horizons)}.")
        x64 = x_win.to(torch.float64)
        std64 = self.std.to(torch.float64)
        mean64 = self.mean.to(torch.float64)

        ctxs: list[torch.Tensor] = []
        tgts: list[torch.Tensor] = []
        for h in self.horizons:
            tgt_raw = x64[:, s_cur - h : s_cur, :]
            ctx_raw = x64[:, s_cur - h - self.c_eff : s_cur - h, :]
            mu_h = ctx_raw.mean(dim=1, keepdim=True) if self.use_prefix_center else mean64
            ctxs.append(((ctx_raw - mu_h) / std64).to(torch.float32))
            tgts.append(((tgt_raw - mu_h) / std64).to(torch.float32))
        return ctxs, tgts

    def encode_and_predict(
        self,
        x_win: torch.Tensor,
        update_centroid: bool = False,
        detach_targets: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Encode all trailing context/target parcels with ONE shared encoder and evolve via `Phi(h)`."""
        ctxs, tgts = self.center_pairs(x_win)
        z_ctxs = list(self.encoder(torch.cat(ctxs, dim=0), update_centroid=update_centroid).chunk(len(self.horizons)))

        props = self.propagator.get_propagators(self.horizons)
        z_hats: list[torch.Tensor] = []
        z_tgts: list[torch.Tensor] = []
        for hi, h in enumerate(self.horizons):
            z_hats.append(self.propagator.propagate(z_ctxs[hi], h, props))
            if detach_targets:
                with torch.no_grad():
                    z_t = self.encoder(tgts[hi], update_centroid=False).detach()
            else:
                z_t = self.encoder(tgts[hi], update_centroid=False)
            z_tgts.append(z_t)
        return z_ctxs, z_hats, z_tgts

    def _loss_core(self, x_win: torch.Tensor, update_centroid: bool) -> torch.Tensor:
        """Strictly 2-term parsimonious VAMP objective: `L_koop + gamma * L_orth`."""
        z_ctxs, z_hats, z_tgts = self.encode_and_predict(x_win, update_centroid=update_centroid, detach_targets=True)
        n_h = float(len(self.horizons))
        l_koop = sum(F.mse_loss(z_h, z_t.detach()) for z_h, z_t in zip(z_hats, z_tgts)) / n_h
        l_orth = sum(0.5 * (whitening_defect_loss(z_c) + whitening_defect_loss(z_h)) for z_c, z_h in zip(z_ctxs, z_hats)) / n_h
        return l_koop + self.gamma_orth * l_orth

    def compute_loss(self, x_win: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        del rng
        return self._loss_core(x_win, update_centroid=True)

    def val_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        return self._loss_core(x_win, update_centroid=False)

    def extract_signed_residuals(self, x_win: torch.Tensor) -> torch.Tensor:
        """Return signed flattened `(B, len(horizons) * d_lat)` Koopman semigroup residuals `z_tgt - z_hat`."""
        _, z_hats, z_tgts = self.encode_and_predict(x_win, update_centroid=False, detach_targets=False)
        return torch.stack([z_t - z_h for z_t, z_h in zip(z_tgts, z_hats)], dim=1).reshape(x_win.shape[0], -1)


class SignedRidgeZCAWhitener:
    """Single post-hoc mechanism: uncentered second-moment signed ridge-ZCA + `saliency_rms`."""

    def __init__(self, shrinkage: float = ZCA_SHRINKAGE, saliency_tau: float = SALIENCY_TAU) -> None:
        self.shrinkage = float(shrinkage)
        self.saliency_tau = float(saliency_tau)
        self.w_mat_: np.ndarray | None = None

    def fit(self, residuals: np.ndarray) -> "SignedRidgeZCAWhitener":
        r64 = np.asarray(residuals, dtype=np.float64)
        if r64.ndim != 2 or len(r64) == 0:
            raise ValueError(f"Expected non-empty 2D residuals `(N, D)`, got shape {r64.shape}.")
        n_obs, dim = r64.shape
        # Uncentered second moment E[r r^T] avoids subtracting spurious local-phase bias on X_sel
        cov = (r64.T @ r64) / float(max(n_obs, 1))
        diag_v = np.diag(cov)
        ridge_ref = max(float(np.mean(diag_v)), 0.25 * float(np.max(diag_v)), 1e-4)

        lam = self.shrinkage
        cov_reg = (1.0 - lam) * cov + lam * ridge_ref * np.eye(dim, dtype=np.float64)
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, max(lam * 1e-4, 1e-6)))
        self.w_mat_ = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        return self

    def whiten(self, residuals: np.ndarray) -> np.ndarray:
        if self.w_mat_ is None:
            raise RuntimeError("SignedRidgeZCAWhitener must be fitted before whitening.")
        r64 = np.asarray(residuals, dtype=np.float64)
        if len(r64) == 0:
            return np.empty((0, self.w_mat_.shape[0]), dtype=np.float32)
        return (r64 @ self.w_mat_).astype(np.float32)

    def score(self, residuals: np.ndarray) -> np.ndarray:
        if len(residuals) == 0:
            return np.empty(0, dtype=np.float32)
        return saliency_rms(self.whiten(residuals), tau_s=self.saliency_tau)


def _train_vamp_model(
    model: GalileanVAMPKoopman,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    """Pure-FP32 AdamW + cosine loop with host-CPU best-checkpoint snapshot."""
    tr_t = torch.from_numpy(np.ascontiguousarray(tr_sub)).float().to(device)
    val_t = torch.from_numpy(np.ascontiguousarray(val_sub)).float().to(device)
    bs = min(TRAIN_BATCH_SIZE, max(16, len(tr_t) // 4)) if len(tr_t) >= 32 else max(1, len(tr_t))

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
            loss = model.compute_loss(tr_t[perm[i : i + bs]])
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
            for i in range(0, len(val_t), INFER_BATCH_SIZE):
                vb = val_t[i : i + INFER_BATCH_SIZE]
                tot_loss += float(model.val_loss(vb).detach().cpu().item()) * len(vb)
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


def _extract_signed_residuals(
    model: GalileanVAMPKoopman,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = INFER_BATCH_SIZE,
) -> np.ndarray:
    res_dim = len(model.horizons) * model.d_lat
    if len(windows) == 0:
        return np.empty((0, res_dim), dtype=np.float32)
    model.eval()
    buf: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
            buf.append(model.extract_signed_residuals(xb).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(buf, axis=0)


def _select_zca_reference(
    tr_sub: np.ndarray,
    val_mon_w: np.ndarray,
    post_w: np.ndarray,
    sp: dict[str, Any],
    s_eff: int,
) -> np.ndarray:
    """Select strictly disjoint nominal `X_sel` windows for ZCA whitening (fallback to `tr_sub` if `< 64`)."""
    if len(val_mon_w) >= 64:
        return slice_trailing(_stride_cap(val_mon_w, MAX_TRAIN_WINDOWS), s_eff)
    offset_va = int(sp.get("offset_va", len(post_w)))
    sel_end = min(int(sp.get("n_sel_w", 0)), offset_va, len(post_w))
    if sel_end >= 64:
        return slice_trailing(_stride_cap(post_w[:sel_end], MAX_TRAIN_WINDOWS), s_eff)
    return tr_sub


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
    """Unified Fluid-V2 contract returning `(scores_dict, meta_dict)` across all 5 ablations."""
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    s_eff, c_eff, horizons = resolve_window_config(int(tr_w.shape[1]), DEFAULT_WIN_LEN)
    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), s_eff)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), s_eff)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    offset_va = int(sp["offset_va"])
    va_w = slice_trailing(post_w[offset_va:], s_eff)
    te_s = slice_trailing(te_w, s_eff) if len(te_w) > 0 else np.empty((0, s_eff, int(k_ch)), dtype=np.float32)
    zca_ref_w = _select_zca_reference(tr_sub, val_mon_w, post_w, sp, s_eff)

    torch.manual_seed(int(seed))
    model = GalileanVAMPKoopman(
        k_ch=int(k_ch),
        s_len=s_eff,
        c_eff=c_eff,
        horizons=horizons,
        d_lat=DEFAULT_D_LAT,
        filters=DEFAULT_FILTERS,
        ablation=ablation,
    ).to(device)
    model.set_scaler(mean_tr, std_tr)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params >= PARAM_LIMIT:
        raise RuntimeError(f"GalileanVAMPKoopman parameter count {n_params} >= {PARAM_LIMIT} limit.")

    if ablation != "untrained_rand":
        _train_vamp_model(model, tr_sub, val_sub, seed=int(seed), device=device)

    r_ref = _extract_signed_residuals(model, zca_ref_w, device)
    r_va = _extract_signed_residuals(model, va_w, device)
    r_te = _extract_signed_residuals(model, te_s, device)
    del model

    whitener = SignedRidgeZCAWhitener().fit(r_ref)
    va_scores = whitener.score(r_va)
    te_scores = whitener.score(r_te)

    out_key = "GalileanVAMPKoopman" if ablation == "full" else f"GalileanVAMPKoopman_{ablation}"
    return {out_key: (va_scores, te_scores)}, {"n_params": float(n_params)}


__all__ = [
    "BASE_LAG",
    "DEFAULT_D_LAT",
    "DEFAULT_FILTERS",
    "DEFAULT_WIN_LEN",
    "DISS_FLOOR",
    "GAMMA_ORTH",
    "HORIZONS_DEFAULT",
    "INFER_BATCH_SIZE",
    "MAX_TRAIN_WINDOWS",
    "PARAM_LIMIT",
    "SALIENCY_TAU",
    "TCN_DILATIONS",
    "TRAIN_BATCH_SIZE",
    "TRAIN_EPOCHS",
    "TRAIN_PATIENCE",
    "VALID_ABLATIONS",
    "ZCA_SHRINKAGE",
    "AdaptiveCausalTCNBlock",
    "GalileanFluidParcelEncoder",
    "GalileanVAMPKoopman",
    "IdentityPropagator",
    "PlainMLPPropagators",
    "SignedRidgeZCAWhitener",
    "StrangIMEXSemigroup",
    "compute_safe_scaler",
    "fit_and_score_stream",
    "resolve_window_config",
    "saliency_rms",
    "slice_trailing",
    "whitening_defect_loss",
]
