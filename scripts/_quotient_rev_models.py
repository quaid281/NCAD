"""Models & precision operators for Galilean Quotient TNNLS Major Revision ablations.

Implements:
  - Suite 1 (`GeomPrecBundle`, `PrecisionMemory`): single frozen VICReg encoder fit
    (`dsm_epochs=0`, bitwise parity to `Control_QuotientGaussian`) scored across 7
    Geometry x Precision arms from identical pre-sphere standardized latents `u_t^s`.
  - Suite 2 (`CenteredRawPCAScorer`, `Handcrafted7StatScorer`, `RocketRandConvScorer`):
    three zero-backprop classical / non-learned representation controls on identical
    float64 `galilean_window_center(W=64)` windows with `QuotientGaussianControl(u=1e-3)`.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np
from sklearn.covariance import LedoitWolf
import torch
import torch.nn.functional as F

from src.models._jepa_utils import resolvent_precision, symmetric_sqrt_precision
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    QuotientGaussianControl,
    QuotientScoreAttractor,
    galilean_window_center,
)

ENC_BATCH: int = 2048
SCORE_CHUNK: int = 32768
DEFAULT_REG: float = 1e-3

GEOM_PREC_ARMS: tuple[str, ...] = (
    "Geom_NoSphere_Resolvent",
    "Geom_UnitSphere_Resolvent",
    "Geom_QuotientSphere_Resolvent",
    "Prec_Euclidean",
    "Prec_RidgeMahalanobis",
    "Prec_LedoitWolf",
    "Prec_TruncatedPinv",
)
CLASSICAL_ARMS: tuple[str, ...] = (
    "Ctrl_CenteredRawPCA_ZCA",
    "Ctrl_Handcrafted7Stat_ZCA",
    "Ctrl_ROCKET_RandConv_ZCA",
)
PRECISION_MODES: tuple[str, ...] = (
    "resolvent",
    "euclidean",
    "ridge",
    "ledoit_wolf",
    "truncated_pinv",
)


def lift_pre_sphere_latents(u_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map standardized pre-sphere `u_s in R^{N x d_u}` to (NoSphere, UnitSphere, QuotientSphere)."""
    d_u = int(u_s.shape[-1])
    g_no = u_s
    g_unit = F.normalize(u_s, p=2, dim=-1, eps=1e-6)
    anchor = torch.full((u_s.shape[0], 1), math.sqrt(float(d_u)), dtype=u_s.dtype, device=u_s.device)
    g_quot = F.normalize(torch.cat([u_s, anchor], dim=-1), p=2, dim=-1, eps=1e-6)
    return g_no, g_unit, g_quot


class PrecisionMemory:
    """Exact float64 quadratic Mahalanobis memory supporting 5 precision operators."""

    def __init__(self, mode: str = "resolvent", reg: float = DEFAULT_REG) -> None:
        if mode not in PRECISION_MODES:
            raise ValueError(f"Unknown precision mode '{mode}'. Valid: {PRECISION_MODES}")
        self.mode = str(mode)
        self.reg = float(reg)
        self.mean_: Optional[torch.Tensor] = None
        self.omega_sqrt_: Optional[torch.Tensor] = None
        self.lw_shrinkage_: Optional[float] = None
        self.evals_desc_: Optional[np.ndarray] = None
        self.weights_desc_: Optional[np.ndarray] = None

    def fit_latents(self, z_tr: torch.Tensor) -> "PrecisionMemory":
        if z_tr.ndim != 2 or z_tr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D latents (N, D), got shape {tuple(z_tr.shape)}.")
        z64 = z_tr.detach().to(device="cpu", dtype=torch.float64)
        d_dim = int(z64.shape[1])
        mean = z64.mean(dim=0)
        zc = z64 - mean
        cov = (zc.T @ zc) / float(max(len(zc) - 1, 1))
        sym = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(sym)
        ev_pos = torch.clamp(evals, min=0.0)
        self.mean_ = mean
        self.evals_desc_ = ev_pos.flip(0).numpy().copy()

        if self.mode == "resolvent":
            # Exact identical path to `QuotientGaussianControl.fit_latents`
            self.omega_sqrt_ = symmetric_sqrt_precision(resolvent_precision(cov, u=self.reg))
            w = ev_pos / torch.square(ev_pos + self.reg)
            self.weights_desc_ = w.flip(0).numpy().copy()
        elif self.mode == "euclidean":
            self.omega_sqrt_ = torch.eye(d_dim, dtype=torch.float64)
            self.weights_desc_ = np.ones(d_dim, dtype=np.float64)
        elif self.mode == "ridge":
            w = 1.0 / (ev_pos + self.reg)
            self.omega_sqrt_ = evecs @ torch.diag_embed(torch.sqrt(w)) @ evecs.T
            self.weights_desc_ = w.flip(0).numpy().copy()
        elif self.mode == "truncated_pinv":
            w = torch.where(ev_pos >= self.reg, 1.0 / torch.clamp(ev_pos, min=self.reg), torch.zeros_like(ev_pos))
            self.omega_sqrt_ = evecs @ torch.diag_embed(torch.sqrt(w)) @ evecs.T
            self.weights_desc_ = w.flip(0).numpy().copy()
        elif self.mode == "ledoit_wolf":
            lw = LedoitWolf(assume_centered=False).fit(z64.numpy())
            self.lw_shrinkage_ = float(lw.shrinkage_)
            cov_lw = torch.from_numpy(np.asarray(lw.covariance_, dtype=np.float64))
            ev_lw, vec_lw = torch.linalg.eigh(0.5 * (cov_lw + cov_lw.T))
            if float(ev_lw.max().item()) <= 1e-15:
                self.omega_sqrt_ = torch.zeros_like(cov_lw)
                self.weights_desc_ = np.zeros(d_dim, dtype=np.float64)
            else:
                w_lw = 1.0 / torch.clamp(ev_lw, min=1e-12)
                self.omega_sqrt_ = vec_lw @ torch.diag_embed(torch.sqrt(w_lw)) @ vec_lw.T
                self.weights_desc_ = w_lw.flip(0).numpy().copy()
        return self

    def score_latents(self, z: torch.Tensor, chunk_size: int = SCORE_CHUNK) -> np.ndarray:
        if self.mean_ is None or self.omega_sqrt_ is None:
            raise RuntimeError("PrecisionMemory must be fitted before scoring.")
        n = int(len(z))
        if n == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, chunk_size):
            zb = z[i : i + chunk_size].detach().to(device="cpu", dtype=torch.float64)
            diff = zb - self.mean_
            if self.mode == "euclidean":
                out[i : i + len(zb)] = torch.linalg.norm(diff, dim=-1).numpy().astype(np.float32)
            else:
                out[i : i + len(zb)] = torch.linalg.norm(diff @ self.omega_sqrt_, dim=-1).numpy().astype(np.float32)
        return out


class GeomPrecBundle:
    """Fits ONE VICReg QuotientMultiscaleEncoder (`dsm_epochs=0`) and 7 Geometry x Precision arms."""

    def __init__(self, tr64: np.ndarray, k_ch: int, seed: int, device: torch.device, reg: float = DEFAULT_REG) -> None:
        self.device = device
        t0 = time.perf_counter()
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.model = QuotientScoreAttractor(input_dim=int(k_ch), win_len=DEFAULT_WIN_LEN).to(device)
        self.model.fit_nominal(tr64, val_windows=None, seed=int(seed), vicreg_epochs=6, dsm_epochs=0)
        self.n_params = int(self.model.encoder_params)
        u_tr_s = self.encode_pre_sphere_std(tr64, batch_size=ENC_BATCH)
        g_no, g_unit, g_quot = lift_pre_sphere_latents(u_tr_s)

        self.mems: dict[str, PrecisionMemory] = {
            "Geom_NoSphere_Resolvent": PrecisionMemory("resolvent", reg).fit_latents(g_no),
            "Geom_UnitSphere_Resolvent": PrecisionMemory("resolvent", reg).fit_latents(g_unit),
            "Geom_QuotientSphere_Resolvent": PrecisionMemory("resolvent", reg).fit_latents(g_quot),
            "Prec_Euclidean": PrecisionMemory("euclidean", reg).fit_latents(g_quot),
            "Prec_RidgeMahalanobis": PrecisionMemory("ridge", reg).fit_latents(g_quot),
            "Prec_LedoitWolf": PrecisionMemory("ledoit_wolf", reg).fit_latents(g_quot),
            "Prec_TruncatedPinv": PrecisionMemory("truncated_pinv", reg).fit_latents(g_quot),
        }
        self.fit_time_s = float(time.perf_counter() - t0)

    @torch.inference_mode()
    def encode_pre_sphere_std(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> torch.Tensor:
        """Extract standardized pre-sphere latents `u_t^s = (u_t - u_mean) / u_rms in R^{31}`."""
        if len(windows) == 0:
            return torch.empty((0, self.model.latent_dim - 1), dtype=torch.float32)
        w64 = windows[:, -DEFAULT_WIN_LEN:, :]
        enc = self.model.encoder
        enc.eval()
        chunks: list[torch.Tensor] = []
        for i in range(0, len(w64), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(w64[i : i + batch_size], dtype=np.float32)).to(self.device)
            xt, _ = galilean_window_center(xb, win_len=DEFAULT_WIN_LEN)
            u_s = (enc.encode_raw(xt) - enc.u_mean) / enc.u_rms
            chunks.append(u_s.detach().cpu())
        return torch.cat(chunks, dim=0)

    def score_all(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> dict[str, np.ndarray]:
        u_s = self.encode_pre_sphere_std(windows, batch_size=batch_size)
        g_no, g_unit, g_quot = lift_pre_sphere_latents(u_s)
        return {
            "Geom_NoSphere_Resolvent": self.mems["Geom_NoSphere_Resolvent"].score_latents(g_no),
            "Geom_UnitSphere_Resolvent": self.mems["Geom_UnitSphere_Resolvent"].score_latents(g_unit),
            "Geom_QuotientSphere_Resolvent": self.mems["Geom_QuotientSphere_Resolvent"].score_latents(g_quot),
            "Prec_Euclidean": self.mems["Prec_Euclidean"].score_latents(g_quot),
            "Prec_RidgeMahalanobis": self.mems["Prec_RidgeMahalanobis"].score_latents(g_quot),
            "Prec_LedoitWolf": self.mems["Prec_LedoitWolf"].score_latents(g_quot),
            "Prec_TruncatedPinv": self.mems["Prec_TruncatedPinv"].score_latents(g_quot),
        }


# --------------------------------------------------------------------------------------------
# Suite 2: Zero-Backprop Classical / Non-Learned Representation Controls on Centered W=64
# --------------------------------------------------------------------------------------------
class _PCALiftGaussianHead:
    """Training-only PCA (if D_in > max_u_dim) + scalar-RMS inverse-gnomonic lift + Resolvent-ZCA."""

    def __init__(self, max_u_dim: int = 31, reg: float = DEFAULT_REG) -> None:
        self.max_u_dim = int(max_u_dim)
        self.reg = float(reg)
        self.f_mean_: Optional[torch.Tensor] = None
        self.v_proj_: Optional[torch.Tensor] = None
        self.u_mean_: Optional[torch.Tensor] = None
        self.u_rms_: float = 1.0
        self.d_u_: int = 1
        self.ctrl_: Optional[QuotientGaussianControl] = None

    def fit(self, f_tr: torch.Tensor) -> "_PCALiftGaussianHead":
        f64 = torch.nan_to_num(f_tr.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        n_tr, d_in = int(f64.shape[0]), int(f64.shape[1])
        self.f_mean_ = f64.mean(dim=0)
        fc = f64 - self.f_mean_
        if d_in > self.max_u_dim:
            k_out = min(self.max_u_dim, n_tr, d_in)
            if d_in <= n_tr:
                evals, evecs = torch.linalg.eigh(fc.T @ fc)
                self.v_proj_ = evecs[:, -k_out:].flip(1).contiguous()
            else:
                evals, uvecs = torch.linalg.eigh(fc @ fc.T)
                top_ev = evals[-k_out:].flip(0)
                top_u = uvecs[:, -k_out:].flip(1)
                v_cols = fc.T @ top_u
                scale = torch.where(top_ev > 1e-12, torch.rsqrt(torch.clamp(top_ev, min=1e-12)), torch.zeros_like(top_ev))
                self.v_proj_ = (v_cols * scale.unsqueeze(0)).contiguous()
            u_tr = fc @ self.v_proj_
            self.d_u_ = k_out
        else:
            self.v_proj_ = None
            u_tr = fc
            self.d_u_ = d_in
        self.u_mean_ = u_tr.mean(dim=0)
        rms = math.sqrt(float(torch.mean((u_tr - self.u_mean_) ** 2).item()) + 1e-4)
        self.u_rms_ = max(rms, 1e-2)
        z_tr = self._lift(u_tr)
        self.ctrl_ = QuotientGaussianControl(reg=self.reg).fit_latents(z_tr)
        return self

    def _lift(self, u64: torch.Tensor) -> torch.Tensor:
        assert self.u_mean_ is not None
        u_s = (u64 - self.u_mean_) / self.u_rms_
        anchor = torch.full((u_s.shape[0], 1), math.sqrt(float(self.d_u_)), dtype=torch.float64)
        return F.normalize(torch.cat([u_s, anchor], dim=-1), p=2, dim=-1, eps=1e-6).to(torch.float32)

    def score_features(self, f_mat: torch.Tensor) -> np.ndarray:
        assert self.f_mean_ is not None and self.ctrl_ is not None
        if len(f_mat) == 0:
            return np.empty(0, dtype=np.float32)
        f64 = torch.nan_to_num(f_mat.detach().to(device="cpu", dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        fc = f64 - self.f_mean_
        u64 = (fc @ self.v_proj_) if self.v_proj_ is not None else fc
        return self.ctrl_.score_latents(self._lift(u64))


class CenteredRawPCAScorer:
    """Flattened centered W=64 windows -> training-only 31-d SVD/PCA -> inverse-gnomonic lift + Resolvent-ZCA."""

    n_params: int = 0

    def __init__(self, tr64: np.ndarray, device: torch.device, max_u_dim: int = 31, reg: float = DEFAULT_REG) -> None:
        self.device = device
        self.head = _PCALiftGaussianHead(max_u_dim=max_u_dim, reg=reg)
        tr_t = torch.from_numpy(np.ascontiguousarray(tr64[:, -DEFAULT_WIN_LEN:, :], dtype=np.float32))
        xt, _ = galilean_window_center(tr_t, win_len=DEFAULT_WIN_LEN)
        self.head.fit(xt.reshape(len(xt), -1))
        # Cache GPU projection weights for fast large-stream scoring
        assert self.head.f_mean_ is not None and self.head.v_proj_ is not None
        self._mu_dev = self.head.f_mean_.to(device=device, dtype=torch.float32)
        self._v_dev = self.head.v_proj_.to(device=device, dtype=torch.float32)

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> np.ndarray:
        if len(windows) == 0:
            return np.empty(0, dtype=np.float32)
        assert self.head.ctrl_ is not None
        w64 = windows[:, -DEFAULT_WIN_LEN:, :]
        parts: list[np.ndarray] = []
        for i in range(0, len(w64), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(w64[i : i + batch_size], dtype=np.float32)).to(self.device)
            xt, _ = galilean_window_center(xb, win_len=DEFAULT_WIN_LEN)
            u_b = ((xt.reshape(len(xt), -1) - self._mu_dev) @ self._v_dev).detach().cpu().to(torch.float64)
            parts.append(self.head.ctrl_.score_latents(self.head._lift(u_b)))
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


class Handcrafted7StatScorer:
    """Exact 7-stat multiscale pooling on centered W=64 + 8-step causal smoothing (0 Conv1d, 0 backprop)."""

    n_params: int = 0

    def __init__(self, tr64: np.ndarray, device: torch.device, max_u_dim: int = 31, reg: float = DEFAULT_REG) -> None:
        self.device = device
        self.head = _PCALiftGaussianHead(max_u_dim=max_u_dim, reg=reg).fit(
            _extract_centered_batched(tr64, device, self._stats_tensor, ENC_BATCH)
        )

    @staticmethod
    def _stats_tensor(x_tilde: torch.Tensor) -> torch.Tensor:
        h0 = x_tilde.transpose(1, 2)  # (B, K, W)
        t_len = int(h0.shape[-1])
        k_sm = min(8, t_len)
        h_s = F.avg_pool1d(F.pad(h0, (k_sm - 1, 0), mode="replicate"), kernel_size=k_sm, stride=1)
        rms0 = torch.sqrt(torch.mean(h0 ** 2, dim=-1) + 1e-6)
        rms_s = torch.sqrt(torch.mean(h_s ** 2, dim=-1) + 1e-6)
        tail8 = torch.sqrt(torch.mean(h0[:, :, -min(8, t_len) :] ** 2, dim=-1) + 1e-6)
        tv0 = torch.mean(torch.abs(h0[:, :, 1:] - h0[:, :, :-1]), dim=-1) if t_len > 1 else torch.zeros_like(rms0)
        tv_s = torch.mean(torch.abs(h_s[:, :, 1:] - h_s[:, :, :-1]), dim=-1) if t_len > 1 else torch.zeros_like(rms_s)
        return torch.nan_to_num(torch.cat([h0[:, :, -1], tail8, rms0, tv0, h_s[:, :, -1], rms_s, tv_s], dim=-1))

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> np.ndarray:
        return _score_centered_batched(windows, self.device, self._stats_tensor, self.head, batch_size)


class RocketRandConvScorer:
    """ROCKET-style 32 random causal Conv1d kernels (PPV+Max -> 64 feats -> 31-d PCA + lift + ZCA, 0 backprop)."""

    def __init__(
        self, tr64: np.ndarray, k_ch: int, seed: int, device: torch.device,
        n_kernels: int = 32, reg: float = DEFAULT_REG,
    ) -> None:
        self.device, self.k_ch, self.n_kernels = device, int(k_ch), int(n_kernels)
        rng = np.random.default_rng(int(seed))
        valid_pairs = [(k, d) for k in (3, 5, 7, 9) for d in (1, 2, 4, 8, 16) if (k - 1) * d < DEFAULT_WIN_LEN]
        grouped: dict[tuple[int, int], list[tuple[np.ndarray, float]]] = defaultdict(list)
        total_w = 0
        for _ in range(self.n_kernels):
            k_sz, dil = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
            w = rng.normal(0.0, 1.0, size=(self.k_ch, k_sz)).astype(np.float32)
            w = (w - w.mean(axis=-1, keepdims=True)) / math.sqrt(float(self.k_ch * k_sz))
            grouped[(k_sz, dil)].append((w, float(rng.uniform(-1.0, 1.0))))
            total_w += int(w.size + 1)
        self.n_params = int(total_w)
        self.groups: list[tuple[int, int, torch.Tensor, torch.Tensor]] = [
            (k_sz, dil, torch.from_numpy(np.stack([it[0] for it in items], axis=0)).to(device),
             torch.tensor([it[1] for it in items], dtype=torch.float32, device=device))
            for (k_sz, dil), items in sorted(grouped.items())
        ]
        self.head = _PCALiftGaussianHead(max_u_dim=31, reg=reg).fit(
            _extract_centered_batched(tr64, device, self._rocket_tensor, ENC_BATCH)
        )

    def _rocket_tensor(self, x_tilde: torch.Tensor) -> torch.Tensor:
        h0 = x_tilde.transpose(1, 2)
        feats: list[torch.Tensor] = []
        for k_sz, dil, w_t, b_t in self.groups:
            x_pad = F.pad(h0, ((k_sz - 1) * dil, 0))
            x_unf = x_pad.unfold(-1, (k_sz - 1) * dil + 1, 1)[..., ::dil]
            y = torch.einsum("bktj,mkj->bmt", x_unf, w_t) + b_t[None, :, None]
            feats.extend([(y > 0.0).to(torch.float32).mean(dim=-1), y.max(dim=-1).values])
        return torch.cat(feats, dim=-1)

    @torch.inference_mode()
    def score_windows(self, windows: np.ndarray, batch_size: int = ENC_BATCH) -> np.ndarray:
        return _score_centered_batched(windows, self.device, self._rocket_tensor, self.head, batch_size)


@torch.inference_mode()
def _extract_centered_batched(windows: np.ndarray, device: torch.device, feat_fn: Any, batch_size: int) -> torch.Tensor:
    w64 = windows[:, -DEFAULT_WIN_LEN:, :]
    return torch.cat([
        feat_fn(galilean_window_center(torch.from_numpy(np.ascontiguousarray(w64[i : i + batch_size], np.float32)).to(device), DEFAULT_WIN_LEN)[0]).detach().cpu()
        for i in range(0, len(w64), batch_size)
    ], dim=0)


@torch.inference_mode()
def _score_centered_batched(windows: np.ndarray, device: torch.device, feat_fn: Any, head: _PCALiftGaussianHead, batch_size: int) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    w64 = windows[:, -DEFAULT_WIN_LEN:, :]
    parts = [
        head.score_features(
            feat_fn(galilean_window_center(torch.from_numpy(np.ascontiguousarray(w64[i : i + batch_size], np.float32)).to(device), DEFAULT_WIN_LEN)[0])
        )
        for i in range(0, len(w64), batch_size)
    ]
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)
