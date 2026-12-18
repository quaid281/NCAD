"""Fluid-Dynamics Stage-4 Monitors for Laminar-JEPA (Ideas 1, 2, and 3).

All monitors calibrate strictly on pre-calibration nominal blocks `(X_sel, X_q)`
with zero leakage from `X_cal` or held-out test streams, and score test windows
strictly causally:
  1. `LocalReynoldsMonitor` (Idea 1): Local Latent Reynolds Number `Re(t)`
     contrasting unexpected residual energy against predictable damped flow energy
     and local trajectory Jacobian stretching (FTLE).
  2. `CrossScaleCascadeMonitor` (Idea 2): Cross-scale energy cascade across
     dyadic prediction horizons `{S_1, S_2, S_3}` and rFFT dyadic frequency shells.
  3. `ReynoldsSPDMonitor` (Idea 3): Sliding fluctuation covariance tensor
     `R(t) in S_+^D` on the SPD manifold using Log-Euclidean geodesic tracking
     (with exact isotropic vs. deviatoric/shear Pythagorean decomposition) and
     Bures-Wasserstein distance.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import lfilter
import torch

from src.models.geometric_layers import LittlewoodPaleyDyadicBlock
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    causal_clamped_baseline_shift,
)

_DYADIC_FILTER_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _robust_scale(x: np.ndarray, floor: float = 1e-4) -> float:
    q75, q25 = np.percentile(x, [75.0, 25.0])
    return float(max(q75 - q25, np.std(x), floor))


def compute_dyadic_shell_energies(
    windows_tgt: np.ndarray,
    num_shells: int = 4,
    batch_size: int = 2048,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute per-window rFFT dyadic shell mean-squared energy `[N, num_shells]` on suspect targets."""
    if windows_tgt.ndim != 3:
        raise ValueError(f"Expected 3D target windows `(N, S, K)`, got shape {windows_tgt.shape}.")
    n_win, s_len, _ = windows_tgt.shape
    if n_win == 0 or s_len < 4:
        return np.zeros((n_win, num_shells), dtype=np.float32)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    f_bins = s_len // 2 + 1
    cache_key = (int(f_bins), int(num_shells), str(dev), torch.float32)
    filters = _DYADIC_FILTER_CACHE.get(cache_key)
    if filters is None:
        lp = LittlewoodPaleyDyadicBlock(channels=1, num_shells=num_shells, dropout=0.0).to(dev)
        filters = lp.compute_dyadic_filters(f_bins, device=dev, dtype=torch.float32).detach()
        _DYADIC_FILTER_CACHE[cache_key] = filters

    # Parseval energy in rFFT domain: (|X[0]|^2 + 2*sum_{k=1..F-2} |X[k]|^2 + |X[-1]|^2) / S^2
    weights = torch.full((f_bins,), 2.0, device=dev, dtype=torch.float32)
    weights[0] = 1.0
    if s_len % 2 == 0:
        weights[-1] = 1.0
    inv_s2 = 1.0 / float(s_len * s_len)

    out_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, n_win, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(windows_tgt[i : i + batch_size])).float().to(dev)
            xc = xb - xb.mean(dim=1, keepdim=True)
            x_fft = torch.fft.rfft(xc, dim=1)  # (B, F, K)
            psd = (x_fft.real.pow(2) + x_fft.imag.pow(2)).mean(dim=-1)  # (B, F)
            # filters: (J, 1, F) -> (J, F)
            psi2 = filters.squeeze(1).pow(2)
            shell_e = torch.einsum("bf,jf,f->bj", psd, psi2, weights) * inv_s2
            out_chunks.append(shell_e.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out_chunks, axis=0)


class LocalReynoldsMonitor:
    """Dimensionless Local Latent Reynolds Number `Re(t)` monitor (Idea 1)."""

    def __init__(self, causal_clamp: bool = False, beta: float = 0.985, clamp_pct: float = 95.0):
        self.causal_clamp = bool(causal_clamp)
        self.beta = float(beta)
        self.clamp_pct = float(clamp_pct)
        self.visc_floor_: float = 1e-3
        self.ftle_ref_: float = 0.0
        self.init_mu_: float = 0.0
        self.tau_clamp_: float = 1.0

    @staticmethod
    def _raw_re(ew: np.ndarray, diag: dict[str, np.ndarray], visc_floor: float, ftle_ref: float) -> np.ndarray:
        inert_e = np.mean(np.asarray(ew, dtype=np.float64) ** 2, axis=(1, 2))
        damped_e = np.maximum(np.asarray(diag["visc_energy"], dtype=np.float64), 0.0) + visc_floor
        ftle = np.asarray(diag["ftle"], dtype=np.float64)
        stretch_mult = np.exp(np.clip(ftle - ftle_ref, 0.0, 2.0))
        return (inert_e / damped_e) * stretch_mult

    def fit(
        self,
        ref_a_ew: np.ndarray,
        ref_b_ew: np.ndarray,
        ref_a_diag: dict[str, np.ndarray],
        ref_b_diag: dict[str, np.ndarray],
    ) -> "LocalReynoldsMonitor":
        visc_ref = np.concatenate([ref_a_diag["visc_energy"], ref_b_diag["visc_energy"]], axis=0)
        ftle_ref = np.concatenate([ref_a_diag["ftle"], ref_b_diag["ftle"]], axis=0)
        self.visc_floor_ = float(max(np.median(visc_ref), 1e-3))
        self.ftle_ref_ = float(np.percentile(ftle_ref, 75.0))

        re_a = np.log1p(self._raw_re(ref_a_ew, ref_a_diag, self.visc_floor_, self.ftle_ref_))
        re_b = np.log1p(self._raw_re(ref_b_ew, ref_b_diag, self.visc_floor_, self.ftle_ref_))
        self.init_mu_ = float(np.mean(re_b))
        self.tau_clamp_ = float(np.percentile(np.concatenate([re_a, re_b], axis=0), self.clamp_pct) + 1e-4)
        return self

    def score_windows(self, ew: np.ndarray, diag: dict[str, np.ndarray]) -> np.ndarray:
        re_num = self._raw_re(ew, diag, self.visc_floor_, self.ftle_ref_)
        if not self.causal_clamp:
            return re_num.astype(np.float32)
        log_re = np.log1p(re_num)[:, None]
        adj = causal_clamped_baseline_shift(
            log_re,
            np.array([self.init_mu_], dtype=np.float64),
            np.array([self.tau_clamp_], dtype=np.float64),
            beta=self.beta,
        )
        return adj[:, 0].astype(np.float32)


class LocalReynoldsPanel:
    """Coordinate-level 128-dial Relational-Transition panel over Local Reynolds tensors (Idea 1)."""

    def __init__(self) -> None:
        self.visc_floor_: float = 1e-3
        self.ftle_ref_: float = 0.0
        self.panel_: RelationalTransitionDialPanel | None = None

    def _to_reynolds_tensor(self, ew: np.ndarray, diag: dict[str, np.ndarray]) -> np.ndarray:
        e_visc_norm = (
            np.maximum(np.asarray(diag["visc_energy"], dtype=np.float64), 0.0) + self.visc_floor_
        ) / (2.0 * self.visc_floor_)
        stretch_amp = np.exp(0.5 * np.clip(np.asarray(diag["ftle"], dtype=np.float64) - self.ftle_ref_, 0.0, 2.0))
        scale = (stretch_amp / np.sqrt(e_visc_norm))[:, None, None]
        return (np.asarray(ew, dtype=np.float64) * scale).astype(np.float32)

    def fit(
        self,
        ref_a_ew: np.ndarray,
        ref_b_ew: np.ndarray,
        ref_a_diag: dict[str, np.ndarray],
        ref_b_diag: dict[str, np.ndarray],
    ) -> "LocalReynoldsPanel":
        visc_ref = np.concatenate([ref_a_diag["visc_energy"], ref_b_diag["visc_energy"]], axis=0)
        ftle_ref = np.concatenate([ref_a_diag["ftle"], ref_b_diag["ftle"]], axis=0)
        self.visc_floor_ = float(max(np.median(visc_ref), 1e-3))
        self.ftle_ref_ = float(np.percentile(ftle_ref, 75.0))

        r_a = self._to_reynolds_tensor(ref_a_ew, ref_a_diag)
        r_b = self._to_reynolds_tensor(ref_b_ew, ref_b_diag)
        self.panel_ = RelationalTransitionDialPanel().fit(r_a, r_b)
        return self

    def score_windows(self, ew: np.ndarray, diag: dict[str, np.ndarray]) -> np.ndarray:
        if self.panel_ is None:
            raise RuntimeError("LocalReynoldsPanel must be fitted before scoring.")
        r_ew = self._to_reynolds_tensor(ew, diag)
        return self.panel_.score_windows(r_ew).astype(np.float32)


class CrossScaleCascadeMonitor:
    """Cross-Scale Energy Cascade Monitor across nested horizons and rFFT shells (Idea 2)."""

    MODES = ("pure_ratio", "flux_energy", "cascade_reltrans")

    def __init__(self, mode: str = "flux_energy"):
        if mode not in self.MODES:
            raise ValueError(f"Unknown cascade mode '{mode}'. Expected one of {self.MODES}.")
        self.mode = mode
        self.eps_h_: np.ndarray | None = None
        self.mu_h_: float = 0.0
        self.scale_h_: float = 1.0
        self.a_reg_: float = 1.0
        self.b_reg_: float = 0.0
        self.scale_excess_: float = 1.0
        self.scale_shear_: float = 1.0
        self.eps_s_: tuple[float, float] = (1e-4, 1e-4)
        self.mu_s_: float = 0.0
        self.scale_s_: float = 1.0
        self.scale_sflux_: float = 1.0
        self.has_shells_: bool = False
        self.rel_panel_: RelationalTransitionDialPanel | None = None
        self.med_rel_: float = 0.0
        self.iqr_rel_: float = 1.0

    @staticmethod
    def _augment_cascade_horizons(ew: np.ndarray) -> np.ndarray:
        if ew.shape[1] < 2:
            raise ValueError(f"Expected M >= 2 horizons, got shape {ew.shape}.")
        e_mean = ew.mean(axis=1, keepdims=True)
        e_c2f = (ew[:, 0:1, :] - ew[:, -1:, :])
        e_adj = (ew[:, 0:1, :] - ew[:, 1:2, :])
        return np.concatenate([ew, e_mean, e_c2f, e_adj], axis=1)

    def _horizon_energies(self, ew: np.ndarray) -> np.ndarray:
        return np.mean(np.asarray(ew, dtype=np.float64) ** 2, axis=-1)

    def _shear_energy(self, ew: np.ndarray) -> np.ndarray:
        e64 = np.asarray(ew, dtype=np.float64)
        d02 = np.mean((e64[:, 0, :] - e64[:, -1, :]) ** 2, axis=-1)
        d01 = np.mean((e64[:, 0, :] - e64[:, 1, :]) ** 2, axis=-1) if e64.shape[1] >= 2 else 0.0
        return d02 + 0.5 * d01

    def _shell_components(self, shell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s64 = np.asarray(shell, dtype=np.float64)
        e_lo = s64[:, 0]
        e_hi = s64[:, 2] + s64[:, 3] if s64.shape[1] >= 4 else s64[:, -1]
        return e_lo, e_hi

    def _shell_scores(self, shell: Optional[np.ndarray], n_win: int) -> tuple[np.ndarray, np.ndarray]:
        if not self.has_shells_ or shell is None:
            z = np.zeros(n_win, dtype=np.float64)
            return z, z
        e_lo, e_hi = self._shell_components(shell)
        eps_lo, eps_hi = self.eps_s_
        tilt = np.log((e_hi + eps_hi) / (e_lo + eps_lo))
        pos_tilt = np.maximum(0.0, tilt - self.mu_s_)
        ratio_s = pos_tilt / self.scale_s_
        flux_s = (pos_tilt * np.sqrt(np.maximum(e_hi, 0.0))) / self.scale_sflux_
        return ratio_s, flux_s

    def fit(
        self,
        ref_a_ew: np.ndarray,
        ref_b_ew: np.ndarray,
        ref_a_shell: Optional[np.ndarray] = None,
        ref_b_shell: Optional[np.ndarray] = None,
    ) -> "CrossScaleCascadeMonitor":
        ref_ew = np.concatenate([ref_a_ew, ref_b_ew], axis=0)
        e_ref = self._horizon_energies(ref_ew)
        self.eps_h_ = np.maximum(np.median(e_ref, axis=0), 1e-4)

        e0_ref, e2_ref = e_ref[:, 0], e_ref[:, -1]
        log_r = np.log((e0_ref + self.eps_h_[0]) / (e2_ref + self.eps_h_[-1]))
        self.mu_h_ = float(np.median(log_r))
        self.scale_h_ = _robust_scale(log_r)

        var_c = float(np.var(e2_ref))
        if var_c > 1e-10:
            cov_cf = float(np.mean((e2_ref - e2_ref.mean()) * (e0_ref - e0_ref.mean())))
            self.a_reg_ = max(0.0, cov_cf / var_c)
        else:
            self.a_reg_ = 1.0
        self.b_reg_ = float(e0_ref.mean() - self.a_reg_ * e2_ref.mean())
        excess_ref = np.maximum(0.0, e0_ref - (self.a_reg_ * e2_ref + self.b_reg_))
        self.scale_excess_ = _robust_scale(excess_ref)
        self.scale_shear_ = _robust_scale(self._shear_energy(ref_ew))

        if ref_a_shell is not None and ref_b_shell is not None:
            self.has_shells_ = True
            sh_ref = np.concatenate([ref_a_shell, ref_b_shell], axis=0)
            e_lo, e_hi = self._shell_components(sh_ref)
            self.eps_s_ = (float(max(np.median(e_lo), 1e-4)), float(max(np.median(e_hi), 1e-4)))
            tilt_ref = np.log((e_hi + self.eps_s_[1]) / (e_lo + self.eps_s_[0]))
            self.mu_s_ = float(np.median(tilt_ref))
            self.scale_s_ = _robust_scale(tilt_ref)
            sflux_ref = np.maximum(0.0, tilt_ref - self.mu_s_) * np.sqrt(np.maximum(e_hi, 0.0))
            self.scale_sflux_ = _robust_scale(sflux_ref)
        else:
            self.has_shells_ = False

        if self.mode == "cascade_reltrans":
            aug_a = self._augment_cascade_horizons(ref_a_ew)
            aug_b = self._augment_cascade_horizons(ref_b_ew)
            self.rel_panel_ = RelationalTransitionDialPanel(include_mean_drift=False).fit(aug_a, aug_b)
            rel_ref = np.concatenate(
                [self.rel_panel_.score_windows(aug_a), self.rel_panel_.score_windows(aug_b)], axis=0
            ).astype(np.float64)
            self.med_rel_ = float(np.median(rel_ref))
            self.iqr_rel_ = _robust_scale(rel_ref)
        return self

    def score_windows(self, ew: np.ndarray, shell: Optional[np.ndarray] = None) -> np.ndarray:
        if self.eps_h_ is None:
            raise RuntimeError("CrossScaleCascadeMonitor must be fitted before scoring.")
        n_win = len(ew)
        e_h = self._horizon_energies(ew)
        e0, e2 = e_h[:, 0], e_h[:, -1]
        log_r = np.log((e0 + self.eps_h_[0]) / (e2 + self.eps_h_[-1]))
        ratio_h = np.maximum(0.0, log_r - self.mu_h_) / self.scale_h_
        ratio_s, flux_s = self._shell_scores(shell, n_win)

        if self.mode == "pure_ratio":
            return (ratio_h + 0.5 * ratio_s).astype(np.float32)

        if self.mode == "flux_energy":
            shear = self._shear_energy(ew) / self.scale_shear_
            excess = np.maximum(0.0, e0 - (self.a_reg_ * e2 + self.b_reg_)) / self.scale_excess_
            return (shear + 0.5 * excess + 0.5 * flux_s).astype(np.float32)

        assert self.rel_panel_ is not None
        rel_s = self.rel_panel_.score_windows(self._augment_cascade_horizons(ew)).astype(np.float64)
        z_rel = (rel_s - self.med_rel_) / self.iqr_rel_
        return (z_rel + 0.25 * flux_s).astype(np.float32)


class ReynoldsSPDMonitor:
    """Sliding Reynolds-Stress Tensor `R(t) in S_+^D` Manifold Monitor (Idea 3)."""

    MODES = ("log_euc_static", "log_euc_clamped", "log_euc_shear", "bures_wass", "spd_reltrans")

    def __init__(
        self,
        mode: str = "log_euc_clamped",
        beta_fast: float = 0.90,
        beta_base: float = 0.985,
        ridge: float = 0.10,
        clamp_pct: float = 95.0,
        device: Optional[torch.device] = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown ReynoldsSPDMonitor mode '{mode}'. Expected one of {self.MODES}.")
        self.mode = mode
        self.beta_fast = float(beta_fast)
        self.beta_base = float(beta_base)
        self.ridge = float(ridge)
        self.clamp_pct = float(clamp_pct)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

        self.dim_: int = 0
        self.mean_ref_: np.ndarray | None = None
        self.r0_: np.ndarray | None = None
        self.r0_sqrt_t_: torch.Tensor | None = None
        self.l0_vec_: np.ndarray | None = None
        self.tau_clamp_: float = 1.0
        self.triu_i_: np.ndarray | None = None
        self.triu_j_: np.ndarray | None = None
        self.sym_weights_: np.ndarray | None = None
        self.diag_mask_: np.ndarray | None = None
        self.rel_panel_: RelationalTransitionDialPanel | None = None
        self.rel_med_: float = 0.0
        self.rel_iqr_: float = 1.0
        self.spd_med_: float = 0.0
        self.spd_iqr_: float = 1.0

    def _init_sym_basis(self, dim: int) -> None:
        self.dim_ = dim
        ti, tj = np.triu_indices(dim)
        self.triu_i_ = ti
        self.triu_j_ = tj
        self.diag_mask_ = ti == tj
        self.sym_weights_ = np.where(self.diag_mask_, 1.0, np.sqrt(2.0))

    def _mats_to_vec(self, mats: np.ndarray) -> np.ndarray:
        assert self.triu_i_ is not None and self.triu_j_ is not None and self.sym_weights_ is not None
        return mats[:, self.triu_i_, self.triu_j_] * self.sym_weights_[None, :]

    def _sliding_reynolds_cov(self, ew: np.ndarray) -> np.ndarray:
        assert self.mean_ref_ is not None and self.r0_ is not None
        n_win, _, dim = ew.shape
        e_prime = np.asarray(ew, dtype=np.float64) - self.mean_ref_[None, :, :]
        inst_cov = np.einsum("nmi,nmj->nij", e_prime, e_prime) / float(ew.shape[1])
        inst_flat = inst_cov.reshape(n_win, dim * dim)
        r0_flat = self.r0_.reshape(dim * dim)
        bf = self.beta_fast
        one_m = 1.0 - bf
        r_flat, _ = lfilter([one_m], [1.0, -bf], inst_flat, axis=0, zi=r0_flat[None, :] * bf)
        r_mats = r_flat.reshape(n_win, dim, dim)
        r_mats = 0.5 * (r_mats + np.swapaxes(r_mats, -1, -2))
        idx = np.arange(dim)
        r_mats[:, idx, idx] += self.ridge
        return r_mats

    def _batched_spd_logm(self, r_mats: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        n_win = len(r_mats)
        dim = r_mats.shape[-1]
        out = np.empty((n_win, dim, dim), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, n_win, chunk_size):
                rb = torch.from_numpy(np.ascontiguousarray(r_mats[i : i + chunk_size])).float().to(self.device)
                rb = 0.5 * (rb + rb.transpose(-1, -2))
                evals, evecs = torch.linalg.eigh(rb)
                log_evals = torch.log(torch.clamp(evals, min=1e-6))
                lb = evecs @ (log_evals.unsqueeze(-1) * evecs.transpose(-1, -2))
                lb = 0.5 * (lb + lb.transpose(-1, -2))
                out[i : i + chunk_size] = lb.detach().cpu().numpy()
        return out

    def _batched_bures_wasserstein(self, r_mats: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        assert self.r0_ is not None and self.r0_sqrt_t_ is not None
        tr_r0 = float(np.trace(self.r0_))
        out = np.empty(len(r_mats), dtype=np.float32)
        with torch.inference_mode():
            r0_sqrt = self.r0_sqrt_t_
            for i in range(0, len(r_mats), chunk_size):
                rb = torch.from_numpy(np.ascontiguousarray(r_mats[i : i + chunk_size])).float().to(self.device)
                rb = 0.5 * (rb + rb.transpose(-1, -2))
                m_mat = r0_sqrt.unsqueeze(0) @ rb @ r0_sqrt.unsqueeze(0)
                m_mat = 0.5 * (m_mat + m_mat.transpose(-1, -2))
                evals = torch.clamp(torch.linalg.eigvalsh(m_mat), min=0.0)
                tr_rb = torch.diagonal(rb, dim1=-2, dim2=-1).sum(dim=-1)
                dist2 = torch.clamp(tr_rb + tr_r0 - 2.0 * torch.sqrt(evals).sum(dim=-1), min=0.0)
                out[i : i + chunk_size] = torch.sqrt(dist2).detach().cpu().numpy()
        return out

    def _causal_clamped_log_euc(self, l_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Causal clamped baseline tracking in log-SPD vector space; returns `(d_total, d_iso, d_dev)`."""
        assert self.l0_vec_ is not None and self.diag_mask_ is not None
        n_win = len(l_vecs)
        v_base = self.l0_vec_.copy()
        one_m = 1.0 - self.beta_base
        tau = max(self.tau_clamp_, 1e-6)

        deltas = np.empty_like(l_vecs, dtype=np.float64)
        for t in range(n_win):
            delta = l_vecs[t] - v_base
            deltas[t] = delta
            dist = float(np.linalg.norm(delta))
            scale = min(1.0, tau / max(dist, 1e-12))
            v_base = v_base + (one_m * scale) * delta

        d_total = np.linalg.norm(deltas, axis=1)
        tr_delta = deltas[:, self.diag_mask_].sum(axis=1)
        d_iso = np.abs(tr_delta) / np.sqrt(float(self.dim_))
        d_dev = np.sqrt(np.maximum(0.0, d_total ** 2 - d_iso ** 2))
        return d_total.astype(np.float32), d_iso.astype(np.float32), d_dev.astype(np.float32)

    def fit(
        self,
        ref_a_ew: np.ndarray,
        ref_b_ew: np.ndarray,
        rel_panel: Optional[RelationalTransitionDialPanel] = None,
    ) -> "ReynoldsSPDMonitor":
        _, _, dim = ref_b_ew.shape
        self._init_sym_basis(dim)
        self.mean_ref_ = np.mean(ref_b_ew.astype(np.float64), axis=0)

        e_b = ref_b_ew.astype(np.float64) - self.mean_ref_[None, :, :]
        r0 = np.einsum("nmi,nmj->ij", e_b, e_b) / float(len(e_b) * e_b.shape[1])
        r0 = 0.5 * (r0 + r0.T) + self.ridge * np.eye(dim, dtype=np.float64)
        self.r0_ = r0

        with torch.inference_mode():
            r0_t = torch.from_numpy(r0).float().to(self.device)
            evals, evecs = torch.linalg.eigh(0.5 * (r0_t + r0_t.T))
            evals = torch.clamp(evals, min=1e-6)
            self.r0_sqrt_t_ = evecs @ (torch.sqrt(evals).unsqueeze(-1) * evecs.transpose(-1, -2))
            l0_t = evecs @ (torch.log(evals).unsqueeze(-1) * evecs.transpose(-1, -2))
            l0_mat = 0.5 * (l0_t + l0_t.T)
            self.l0_vec_ = self._mats_to_vec(l0_mat.detach().cpu().numpy()[None, :, :])[0].astype(np.float64)

        r_a = self._sliding_reynolds_cov(ref_a_ew)
        r_b = self._sliding_reynolds_cov(ref_b_ew)
        l_a = self._mats_to_vec(self._batched_spd_logm(r_a)).astype(np.float64)
        l_b = self._mats_to_vec(self._batched_spd_logm(r_b)).astype(np.float64)
        l_ref = np.concatenate([l_a, l_b], axis=0)
        dists_ref = np.linalg.norm(l_ref - self.l0_vec_[None, :], axis=1)
        self.tau_clamp_ = float(np.percentile(dists_ref, self.clamp_pct) + 1e-4)

        if self.mode == "spd_reltrans":
            self.rel_panel_ = (
                rel_panel if rel_panel is not None else RelationalTransitionDialPanel().fit(ref_a_ew, ref_b_ew)
            )
            rel_ref = np.concatenate(
                [self.rel_panel_.score_windows(ref_a_ew), self.rel_panel_.score_windows(ref_b_ew)], axis=0
            ).astype(np.float64)
            spd_a, _, _ = self._causal_clamped_log_euc(l_a)
            spd_b, _, _ = self._causal_clamped_log_euc(l_b)
            spd_ref = np.concatenate([spd_a, spd_b], axis=0).astype(np.float64)
            self.rel_med_ = float(np.median(rel_ref))
            self.rel_iqr_ = _robust_scale(rel_ref)
            self.spd_med_ = float(np.median(spd_ref))
            self.spd_iqr_ = _robust_scale(spd_ref)
        return self

    def decompose_log_euc(
        self, ew: np.ndarray, static: bool = False, r_mats: Optional[np.ndarray] = None
    ) -> dict[str, np.ndarray]:
        """Return exact Log-Euclidean orthogonal decomposition `{'total', 'iso', 'dev'}`."""
        if self.l0_vec_ is None or self.diag_mask_ is None:
            raise RuntimeError("ReynoldsSPDMonitor must be fitted before scoring.")
        covs = self._sliding_reynolds_cov(ew) if r_mats is None else r_mats
        l_vecs = self._mats_to_vec(self._batched_spd_logm(covs)).astype(np.float64)
        return self._decompose_from_lvecs(l_vecs, static=static)

    def _decompose_from_lvecs(self, l_vecs: np.ndarray, static: bool) -> dict[str, np.ndarray]:
        assert self.l0_vec_ is not None and self.diag_mask_ is not None
        if static:
            deltas = l_vecs - self.l0_vec_[None, :]
            d_total = np.linalg.norm(deltas, axis=1)
            tr_delta = deltas[:, self.diag_mask_].sum(axis=1)
            d_iso = np.abs(tr_delta) / np.sqrt(float(self.dim_))
            d_dev = np.sqrt(np.maximum(0.0, d_total ** 2 - d_iso ** 2))
            return {
                "total": d_total.astype(np.float32),
                "iso": d_iso.astype(np.float32),
                "dev": d_dev.astype(np.float32),
            }
        d_total, d_iso, d_dev = self._causal_clamped_log_euc(l_vecs)
        return {"total": d_total, "iso": d_iso, "dev": d_dev}

    def score_all_spd_variants(self, ew: np.ndarray) -> dict[str, np.ndarray]:
        """Compute Log-Euclidean (static, clamped, shear) and Bures-Wasserstein in one covariance pass."""
        if self.l0_vec_ is None or self.r0_sqrt_t_ is None:
            raise RuntimeError("ReynoldsSPDMonitor must be fitted before scoring.")
        r_mats = self._sliding_reynolds_cov(ew)
        l_vecs = self._mats_to_vec(self._batched_spd_logm(r_mats)).astype(np.float64)
        dec_stat = self._decompose_from_lvecs(l_vecs, static=True)
        dec_dyn = self._decompose_from_lvecs(l_vecs, static=False)
        bw = self._batched_bures_wasserstein(r_mats)
        return {
            "log_euc_static": dec_stat["total"],
            "log_euc_clamped": dec_dyn["total"],
            "log_euc_shear": dec_dyn["dev"],
            "bures_wass": bw,
        }

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        if self.l0_vec_ is None:
            raise RuntimeError("ReynoldsSPDMonitor must be fitted before scoring.")
        if self.mode == "bures_wass":
            return self._batched_bures_wasserstein(self._sliding_reynolds_cov(ew))
        if self.mode == "log_euc_static":
            return self.decompose_log_euc(ew, static=True)["total"]
        if self.mode == "log_euc_clamped":
            return self.decompose_log_euc(ew, static=False)["total"]
        if self.mode == "log_euc_shear":
            return self.decompose_log_euc(ew, static=False)["dev"]

        assert self.rel_panel_ is not None
        d_spd = self.decompose_log_euc(ew, static=False)["total"].astype(np.float64)
        d_rel = self.rel_panel_.score_windows(ew).astype(np.float64)
        z_rel = (d_rel - self.rel_med_) / self.rel_iqr_
        z_spd = (d_spd - self.spd_med_) / self.spd_iqr_
        return (0.5 * z_rel + 0.5 * z_spd).astype(np.float32)


__all__ = [
    "CrossScaleCascadeMonitor",
    "LocalReynoldsMonitor",
    "LocalReynoldsPanel",
    "ReynoldsSPDMonitor",
    "compute_dyadic_shell_energies",
]
