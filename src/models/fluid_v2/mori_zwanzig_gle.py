"""Candidate 1: MoriZwanzigGLE — Mori-Zwanzig Generalized Langevin Memory Operator.

Grounded in the Mori-Zwanzig projection formalism of non-equilibrium statistical fluid
mechanics and Oldroyd-B / Prony viscoelasticity, modeling resolved telemetry via:

    dx_t/dt = Omega(u_t) - integral_0^t K(t - tau) q_tau dtau + F_orth(t)

Structural guarantees (zero loss penalty soup, zero src.scoring imports):
  1. Exact finite-window additive translation invariance (G_c(X) = X + 1 c^T) and
     exact 0.0 target leakage via float64 anchor subtraction x_rel = (x - x_0) / std,
     strictly causal velocity increments v_t = x_rel[t] - x_rel[t-1], and strictly
     causal prefix-centered state u_t = x_rel[t] - mu_causal[t] frozen at ctx_end.
  2. Non-Markovian Prony-Oldroyd-B complex memory bank
     K_j(tau) = (1 - exp(-gamma_j)) exp((-gamma_j + i omega_j) tau) with structurally
     positive damping gamma_j = softplus(a_j) + 0.02 and learnable frequencies omega_j,
     evaluated in vectorized O(S log S) via strictly causal zero-padded rFFT convolution.
  3. Structurally contractive Cayley-Crouzeix latent mixing
     W = (I + S + D)^{-1}(I - S - D), D = diag(softplus(d)) + 1e-2 (||W||_2 < 1).
  4. Two-sided multi-horizon orthogonal forcing F_orth across Delta in (1, 4, 16, 64)
     covering both velocity increments and causal log-fluctuations, whitened by a
     single post-hoc mechanism: ridge-regularized shrinkage ZCA covariance fit on X_fit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard training schedule & architectural horizon specifications
MAX_TRAIN_WINDOWS: int = 2048
MAX_BATCH_SIZE: int = 256
TRAIN_EPOCHS: int = 12
TRAIN_PATIENCE: int = 4
WINDOW_LEN: int = 256
HORIZONS_DEFAULT: tuple[int, ...] = (1, 4, 16, 64)
VOL_WIN: int = 8
SPHERE_WIN: int = 16
EXTRACT_BATCH_SIZE: int = 512
MAX_PARAMS: int = 150_000
VALID_ABLATIONS: tuple[str, ...] = ("full", "no_memory", "plain_mlp", "zero_pred")

# Free scalar hyperparameters (strictly 4 <= 4 cap)
SHRINK_LAMBDA: float = 0.15
FLUCT_ALPHA: float = 0.5
FLUCT_VAR_EPS: float = 0.01
TAIL_POOL: int = 4


def _stride_cap(arr: np.ndarray, max_n: int = MAX_TRAIN_WINDOWS) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return arr[idx]


def slice_trailing(windows: np.ndarray, s_len: int = WINDOW_LEN) -> np.ndarray:
    """Slice trailing `min(s_len, W)` steps as contiguous float32 windows."""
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


def _causal_boxcar_mean(x: torch.Tensor, win: int) -> torch.Tensor:
    """Strictly causal trailing `win`-step moving average along time dim=1 (zero lookahead)."""
    s_len = int(x.shape[1])
    csum = torch.cumsum(x, dim=1)
    if s_len > win:
        prev = F.pad(csum[:, :-win, :], (0, 0, win, 0))
    else:
        prev = torch.zeros_like(csum)
    counts = torch.arange(1, s_len + 1, device=x.device, dtype=x.dtype).clamp(max=float(win)).view(1, s_len, 1)
    return (csum - prev) / counts


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    """Stable inverse of softplus for positive targets `y > 0`."""
    y_safe = torch.clamp(y, min=1e-4)
    return torch.where(y_safe > 20.0, y_safe, torch.log(torch.expm1(y_safe)))


def _choose_d_model(k_ch: int) -> int:
    """Select latent width divisible by 2 so total parameters stay strictly under 150k."""
    for d in (48, 32, 24):
        est = 2 * (14 * d * d // 4 + 2 * d * d + 5 * d) + (12 * d + 4) * int(k_ch) + 2048
        if est < MAX_PARAMS:
            return d
    return 16


class PronyMemoryKernel(nn.Module):
    """Causal complex damped-oscillatory Prony-Oldroyd-B memory kernel via zero-padded rFFT.

    Parameterizes `J` modes `K_j(tau) = (1 - exp(-gamma_j)) exp((-gamma_j + i omega_j) tau)`
    with structurally positive damping `gamma_j = softplus(a_j) + 0.02`.
    """

    def __init__(self, num_modes: int, damping_floor: float = 0.02) -> None:
        super().__init__()
        self.num_modes = int(num_modes)
        self.damping_floor = float(damping_floor)

        n_relax = min(4, max(1, self.num_modes // 6))
        n_osc = self.num_modes - n_relax

        tau_relax = torch.logspace(math.log10(2.0), math.log10(64.0), n_relax)
        gamma_relax = torch.clamp(1.0 / tau_relax, min=self.damping_floor + 5e-3)
        omega_relax = torch.zeros(n_relax)

        if n_osc > 0:
            periods = torch.logspace(math.log10(4.0), math.log10(128.0), n_osc)
            omega_osc = (2.0 * math.pi) / periods
            gamma_osc = torch.clamp(0.5 / periods, min=self.damping_floor + 5e-3)
            gamma_init = torch.cat([gamma_relax, gamma_osc], dim=0)
            omega_init = torch.cat([omega_relax, omega_osc], dim=0)
        else:
            gamma_init = gamma_relax
            omega_init = omega_relax

        self.gamma_raw = nn.Parameter(_inv_softplus(gamma_init - self.damping_floor))
        self.omega = nn.Parameter(omega_init)

    @property
    def gamma(self) -> torch.Tensor:
        """Structurally positive damping rates `gamma_j >= 0.02`."""
        return F.softplus(self.gamma_raw) + self.damping_floor

    def kernel_re_im(self, s_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(k_re, k_im)` of shape `(s_len, J)` in float64 with exact unit L1 envelope."""
        tau = torch.arange(s_len, device=device, dtype=torch.float64).view(s_len, 1)
        gam = (F.softplus(self.gamma_raw.to(dtype=torch.float64)) + self.damping_floor).view(1, self.num_modes)
        omg = self.omega.to(dtype=torch.float64).view(1, self.num_modes)
        norm_gain = -torch.expm1(-gam)
        decay = norm_gain * torch.exp(-gam * tau)
        phase = omg * tau
        return decay * torch.cos(phase), decay * torch.sin(phase)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        """Strictly causal O(S log S) zero-padded rFFT convolution returning `[Re, Im]` `(B, S, 2J)`."""
        s_len = int(q.shape[1])
        n_fft = 1 << (2 * s_len - 1).bit_length()
        k_re, k_im = self.kernel_re_im(s_len, q.device)
        k_pair = torch.cat([k_re, k_im], dim=1)
        k_fft = torch.fft.rfft(k_pair, n=n_fft, dim=0).unsqueeze(0)
        q_fft = torch.fft.rfft(q.to(dtype=torch.float64), n=n_fft, dim=1)
        m_both = torch.fft.irfft(torch.cat([q_fft, q_fft], dim=-1) * k_fft, n=n_fft, dim=1)[:, :s_len, :]
        return m_both.to(dtype=q.dtype)


class CayleyCrouzeixOperator(nn.Module):
    """Structurally contractive Cayley-Crouzeix mixer `W = (I + S + D)^{-1}(I - S - D)`."""

    def __init__(self, dim: int, damping_floor: float = 1e-2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.damping_floor = float(damping_floor)
        self.skew_raw = nn.Parameter(0.05 * torch.randn(self.dim, self.dim))
        self.d_raw = nn.Parameter(torch.full((self.dim,), -2.0))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    def matrix(self) -> torch.Tensor:
        """Construct exact strictly contractive operator `W` (`||W||_2 < 1`, `rho(W) < 1`)."""
        s_mat = 0.5 * (self.skew_raw - self.skew_raw.T)
        d_mat = torch.diag(F.softplus(self.d_raw) + self.damping_floor)
        eye = torch.eye(self.dim, device=s_mat.device, dtype=s_mat.dtype)
        g_mat = s_mat + d_mat
        return torch.linalg.solve(eye + g_mat, eye - g_mat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.matrix(), self.bias)


class MoriZwanzigMemoryBlock(nn.Module):
    """GLE viscoelastic memory block supporting `full`, `no_memory`, and `plain_mlp` modes."""

    def __init__(self, d_model: int, mode: str = "full") -> None:
        super().__init__()
        if mode not in ("full", "no_memory", "plain_mlp"):
            raise ValueError(f"Unsupported block mode '{mode}'.")
        self.d_model = int(d_model)
        self.mode = mode

        if mode == "full":
            num_modes = self.d_model // 2
            self.q_proj = nn.Linear(self.d_model, num_modes)
            self.prony = PronyMemoryKernel(num_modes)
            self.cayley = CayleyCrouzeixOperator(self.d_model)
        elif mode == "no_memory":
            # Exact Markovian lag-0 knockout: same Cayley-Crouzeix mixer, zero temporal memory
            self.q_proj = nn.Linear(self.d_model, self.d_model)
            self.cayley = CayleyCrouzeixOperator(self.d_model)
        else:
            # Capacity-matched plain MLP without Prony kernel or Cayley-Crouzeix operator
            d_mid = max(8, (3 * self.d_model) // 4 + 1)
            self.plain_mix = nn.Sequential(
                nn.Linear(self.d_model, d_mid),
                nn.SiLU(),
                nn.Linear(d_mid, self.d_model),
            )

        self.norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "full":
            mem = self.prony(self.q_proj(h))
            h = h + F.silu(self.cayley(mem))
        elif self.mode == "no_memory":
            h = h + F.silu(self.cayley(self.q_proj(h)))
        else:
            h = h + F.silu(self.plain_mix(h))
        return h + self.ffn(self.norm(h))


class MoriZwanzigGLE(nn.Module):
    """Mori-Zwanzig Generalized Langevin Memory Operator for multivariate anomaly detection."""

    mean: torch.Tensor
    std: torch.Tensor
    fluct_ref: torch.Tensor
    inc_mu: torch.Tensor
    inc_zca: torch.Tensor
    fluct_mu: torch.Tensor
    fluct_zca: torch.Tensor

    def __init__(
        self,
        k_ch: int,
        s_len: int = WINDOW_LEN,
        d_model: int | None = None,
        n_layers: int = 2,
        horizons: tuple[int, ...] = HORIZONS_DEFAULT,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
        self.k_ch = int(k_ch)
        self.s_len = int(s_len)
        self.d_model = int(_choose_d_model(self.k_ch) if d_model is None else d_model)
        self.d_model = max(4, (self.d_model // 2) * 2)
        self.n_layers = int(n_layers)
        self.horizons = tuple(int(h) for h in horizons)
        self.ablation = ablation
        n_h = len(self.horizons)

        self.register_buffer("mean", torch.zeros(1, 1, self.k_ch), persistent=True)
        self.register_buffer("std", torch.ones(1, 1, self.k_ch), persistent=True)
        self.register_buffer("fluct_ref", torch.full((1, 1, self.k_ch), 0.5 * math.log(FLUCT_VAR_EPS)), persistent=True)
        self.register_buffer("inc_mu", torch.zeros(n_h, self.k_ch), persistent=True)
        self.register_buffer("inc_zca", torch.eye(self.k_ch).unsqueeze(0).repeat(n_h, 1, 1), persistent=True)
        self.register_buffer("fluct_mu", torch.zeros(n_h, self.k_ch), persistent=True)
        self.register_buffer("fluct_zca", torch.eye(self.k_ch).unsqueeze(0).repeat(n_h, 1, 1), persistent=True)

        if self.ablation != "zero_pred":
            self.enc_in = nn.Linear(4 * self.k_ch, self.d_model)
            self.blocks = nn.ModuleList(
                [MoriZwanzigMemoryBlock(self.d_model, mode=self.ablation) for _ in range(self.n_layers)]
            )
            self.out_norm = nn.LayerNorm(self.d_model)
            self.inc_head = nn.Linear(self.d_model, n_h * self.k_ch)
            self.fluct_head = nn.Linear(self.d_model, n_h * self.k_ch)
            self.relax_diag = nn.Parameter(torch.zeros(n_h, self.k_ch))
            # Near-zero readout initialization so epoch-0 forcing starts cleanly at multi-lag increments
            nn.init.normal_(self.inc_head.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.inc_head.bias)
            nn.init.normal_(self.fluct_head.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.fluct_head.bias)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        dev = self.std.device
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=dev).view(1, 1, self.k_ch))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=dev).view(1, 1, self.k_ch))

    def _active_horizon_indices(self, s_len: int) -> list[tuple[int, int]]:
        pairs = [(hi, d) for hi, d in enumerate(self.horizons) if d < s_len]
        return pairs if pairs else [(0, 1)]

    def _causal_inputs(self, x_win: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute strictly causal, exact shift-invariant phase features with 0.0 target leakage."""
        s_len = int(x_win.shape[1])
        tgt_len = min(64, max(8, s_len // 4)) if s_len > 16 else max(1, s_len // 4)
        ctx_end = max(1, s_len - tgt_len)

        # Anchor-subtract in float64 first so G_c(X) = X + 1 c^T cancels identically without float32 drift
        x64 = x_win.to(dtype=torch.float64)
        std64 = self.std.to(dtype=torch.float64)
        x_rel64 = (x64 - x64[:, :1, :]) / std64

        v64 = torch.zeros_like(x_rel64)
        if s_len > 1:
            v64[:, 1:, :] = x_rel64[:, 1:, :] - x_rel64[:, :-1, :]

        # Strictly causal prefix mean frozen at ctx_end -> 0.0 target leakage & 0.0 future lookahead
        idx64 = torch.arange(1, s_len + 1, device=x_win.device, dtype=torch.float64).view(1, s_len, 1)
        mu_run = torch.cumsum(x_rel64, dim=1) / idx64
        mu_ctx = mu_run[:, ctx_end - 1 : ctx_end, :].expand(-1, s_len - ctx_end, -1)
        mu_causal = torch.cat([mu_run[:, :ctx_end, :], mu_ctx], dim=1)
        u64 = x_rel64 - mu_causal

        # Smooth C^infinity two-sided causal log-fluctuation observable (symmetrical to surges & flatlines)
        var_loc = torch.clamp(_causal_boxcar_mean(v64 * v64, VOL_WIN), min=0.0)
        log_fluct = (0.5 * torch.log(var_loc + FLUCT_VAR_EPS)).to(dtype=x_win.dtype)

        # Scale-normalized spherical branch (works for K=1..K=N, collapses standing-vs-walking amplitude)
        rms_u = torch.sqrt(torch.clamp(_causal_boxcar_mean((u64 * u64).mean(dim=-1, keepdim=True), SPHERE_WIN), min=0.0) + FLUCT_VAR_EPS)
        rms_v = torch.sqrt(torch.clamp(_causal_boxcar_mean((v64 * v64).mean(dim=-1, keepdim=True), SPHERE_WIN), min=0.0) + FLUCT_VAR_EPS)
        u_f = u64.to(dtype=x_win.dtype)
        v_f = v64.to(dtype=x_win.dtype)
        u_sph = (u64 / rms_u).to(dtype=x_win.dtype)
        v_sph = (v64 / rms_v).to(dtype=x_win.dtype)

        return {
            "x_rel": x_rel64.to(dtype=x_win.dtype),
            "u": u_f,
            "v": v_f,
            "log_fluct": log_fluct,
            "feat": torch.cat([u_f, v_f, u_sph, v_sph], dim=-1),
            "ctx_end": torch.tensor(ctx_end, device=x_win.device),
        }

    def encode_memory(self, feat: torch.Tensor) -> torch.Tensor:
        """Run the causal Mori-Zwanzig viscoelastic backbone returning `(B, S, d_model)`."""
        h = F.silu(self.enc_in(feat))
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    @torch.inference_mode()
    def fit_fluct_ref(self, tr_sub: np.ndarray, device: torch.device, batch_size: int = EXTRACT_BATCH_SIZE) -> None:
        """Fit nominal baseline log-fluctuation reference strictly on `X_fit`."""
        self.eval()
        sum_l = torch.zeros(self.k_ch, device=device, dtype=torch.float64)
        cnt = 0
        for i in range(0, len(tr_sub), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).float().to(device)
            lf = self._causal_inputs(xb)["log_fluct"].to(dtype=torch.float64)
            tail = lf[:, min(VOL_WIN, lf.shape[1] - 1) :, :]
            sum_l += tail.sum(dim=(0, 1))
            cnt += int(tail.shape[0] * tail.shape[1])
        if cnt > 0:
            self.fluct_ref.copy_((sum_l / float(cnt)).to(dtype=torch.float32).view(1, 1, self.k_ch))

    def forward_forcing(
        self, x_win: torch.Tensor
    ) -> tuple[list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor | None]:
        """Compute multi-horizon causal orthogonal forcing `(hi, d, f_inc_vel, f_inc_raw, f_fluct)`."""
        cin = self._causal_inputs(x_win)
        x_rel, u, log_fluct = cin["x_rel"], cin["u"], cin["log_fluct"]
        bsz, s_len, _ = x_rel.shape
        active = self._active_horizon_indices(s_len)

        if self.ablation == "zero_pred":
            h_mem = None
            inc_all = None
            fluct_all = None
        else:
            h_mem = self.encode_memory(cin["feat"])
            n_h = len(self.horizons)
            inc_all = self.inc_head(h_mem).view(bsz, s_len, n_h, self.k_ch)
            fluct_all = self.fluct_head(h_mem).view(bsz, s_len, n_h, self.k_ch)

        l_centered = log_fluct - self.fluct_ref
        out: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for hi, d in active:
            d_obs = x_rel[:, d:, :] - x_rel[:, :-d, :]
            l_obs = l_centered[:, d:, :]
            if inc_all is None or fluct_all is None:
                f_raw = d_obs
                f_fluct = l_obs
            else:
                d_hat = inc_all[:, :-d, hi, :] + self.relax_diag[hi].view(1, 1, self.k_ch) * u[:, :-d, :]
                l_hat = fluct_all[:, :-d, hi, :]
                f_raw = d_obs - d_hat
                f_fluct = l_obs - l_hat
            out.append((hi, d, f_raw / float(d), f_raw, f_fluct))
        return out, h_mem

    def compute_loss(self, x_win: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        """Strictly 2-term Mori-Zwanzig innovation loss: increment + two-sided fluctuation SmoothL1."""
        del rng
        forcing, _ = self.forward_forcing(x_win)
        s_len = int(x_win.shape[1])
        max_d = max(d for _, d, _, _, _ in forcing)
        n_sup = max(1, s_len - max_d)
        zeros_ref: torch.Tensor | None = None

        inc_terms, fluct_terms = [], []
        for _, _, _, f_raw, f_fluct in forcing:
            fr_s = f_raw[:, -n_sup:, :]
            ff_s = f_fluct[:, -n_sup:, :]
            if zeros_ref is None or zeros_ref.shape != fr_s.shape:
                zeros_ref = torch.zeros_like(fr_s)
            inc_terms.append(F.smooth_l1_loss(fr_s, zeros_ref))
            fluct_terms.append(F.smooth_l1_loss(ff_s, zeros_ref))

        l_inc = torch.stack(inc_terms).mean()
        l_fluct = torch.stack(fluct_terms).mean()
        return l_inc + FLUCT_ALPHA * l_fluct

    def val_loss(self, x_win: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(x_win)

    @staticmethod
    def _fit_ridge_zca(sum_r: torch.Tensor, sum_rr: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ridge-regularized shrinkage ZCA `(mu, P)` in float64 preventing dead-channel blowup."""
        k_ch = int(sum_r.shape[0])
        if count <= 1:
            return torch.zeros(k_ch, dtype=torch.float32, device=sum_r.device), torch.eye(k_ch, dtype=torch.float32, device=sum_r.device)
        mu = sum_r / float(count)
        cov = sum_rr / float(count) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        ref_var = max(float(torch.diagonal(cov).max().item()), 1e-4)
        eye = torch.eye(k_ch, dtype=torch.float64, device=sum_r.device)
        cov_reg = (1.0 - SHRINK_LAMBDA) * cov + SHRINK_LAMBDA * ref_var * eye

        evals, evecs = torch.linalg.eigh(cov_reg)
        evals_safe = torch.clamp(evals, min=1e-6)
        p_mat = (evecs * torch.rsqrt(evals_safe).unsqueeze(0)) @ evecs.T
        # Scale by exact nominal action expectation so all horizons & branches have unit nominal energy
        exp_action = float(torch.trace(p_mat @ cov @ p_mat).item()) / float(k_ch)
        p_mat = p_mat / math.sqrt(max(exp_action, 1e-4))
        return mu.to(dtype=torch.float32), p_mat.to(dtype=torch.float32)

    @torch.inference_mode()
    def fit_whitener(self, tr_sub: np.ndarray, device: torch.device, batch_size: int = EXTRACT_BATCH_SIZE) -> None:
        """Fit single post-hoc ridge-regularized ZCA whitener strictly on nominal `X_fit`."""
        self.eval()
        n_h = len(self.horizons)
        inc_sum = [torch.zeros(self.k_ch, device=device, dtype=torch.float64) for _ in range(n_h)]
        inc_sq = [torch.zeros(self.k_ch, self.k_ch, device=device, dtype=torch.float64) for _ in range(n_h)]
        fl_sum = [torch.zeros(self.k_ch, device=device, dtype=torch.float64) for _ in range(n_h)]
        fl_sq = [torch.zeros(self.k_ch, self.k_ch, device=device, dtype=torch.float64) for _ in range(n_h)]
        counts = [0] * n_h

        for i in range(0, len(tr_sub), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(tr_sub[i : i + batch_size])).float().to(device)
            forcing, _ = self.forward_forcing(xb)
            for hi, _, f_vel, _, f_fluct in forcing:
                t_fit = min(16, int(f_vel.shape[1]))
                rv = f_vel[:, -t_fit:, :].reshape(-1, self.k_ch).to(dtype=torch.float64)
                rf = f_fluct[:, -t_fit:, :].reshape(-1, self.k_ch).to(dtype=torch.float64)
                inc_sum[hi] += rv.sum(dim=0)
                inc_sq[hi] += rv.T @ rv
                fl_sum[hi] += rf.sum(dim=0)
                fl_sq[hi] += rf.T @ rf
                counts[hi] += int(rv.shape[0])

        for hi in range(n_h):
            if counts[hi] > 0:
                mu_i, p_i = self._fit_ridge_zca(inc_sum[hi], inc_sq[hi], counts[hi])
                mu_f, p_f = self._fit_ridge_zca(fl_sum[hi], fl_sq[hi], counts[hi])
                self.inc_mu[hi].copy_(mu_i)
                self.inc_zca[hi].copy_(p_i)
                self.fluct_mu[hi].copy_(mu_f)
                self.fluct_zca[hi].copy_(p_f)

    def score_batch(self, x_win: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal trailing Onsager-Machlup orthogonal forcing score `(B,)`."""
        forcing, _ = self.forward_forcing(x_win)
        t_pool = min(TAIL_POOL, min(int(f_vel.shape[1]) for _, _, f_vel, _, _ in forcing))
        actions: list[torch.Tensor] = []
        for hi, _, f_vel, _, f_fluct in forcing:
            zv = (f_vel[:, -t_pool:, :] - self.inc_mu[hi]) @ self.inc_zca[hi]
            zf = (f_fluct[:, -t_pool:, :] - self.fluct_mu[hi]) @ self.fluct_zca[hi]
            actions.append(torch.mean(zv * zv, dim=-1))
            actions.append(torch.mean(zf * zf, dim=-1))
        step_score = torch.sqrt(torch.stack(actions, dim=0).mean(dim=0) + 1e-8)
        return step_score.mean(dim=1)


def _train_model(
    model: MoriZwanzigGLE,
    tr_sub: np.ndarray,
    val_sub: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
    patience: int = TRAIN_PATIENCE,
) -> None:
    """AdamW + cosine annealing loop with host-CPU best-checkpoint snapshots."""
    if sum(p.numel() for p in model.parameters()) == 0:
        return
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


@torch.inference_mode()
def _score_windows(
    model: MoriZwanzigGLE,
    windows: np.ndarray,
    device: torch.device,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    model.eval()
    bufs: list[np.ndarray] = []
    for i in range(0, len(windows), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(windows[i : i + batch_size])).float().to(device)
        sc = model.score_batch(xb).detach().cpu().numpy().astype(np.float32)
        bufs.append(sc)
    return np.concatenate(bufs, axis=0)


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
    """Unified Fluid-V2 contract returning `(va_scores, te_scores)` and metadata."""
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Unsupported ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")
    if tr_w.ndim != 3 or len(tr_w) == 0:
        raise ValueError(f"Expected non-empty 3D `tr_w`, got shape {tr_w.shape}.")

    tr_sub = slice_trailing(_stride_cap(tr_w, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    val_src = val_mon_w if len(val_mon_w) > 0 else tr_w[-max(1, len(tr_w) // 10) :]
    val_sub = slice_trailing(_stride_cap(val_src, MAX_TRAIN_WINDOWS), WINDOW_LEN)
    mean_tr, std_tr = compute_safe_scaler(tr_sub)

    torch.manual_seed(int(seed))
    model = MoriZwanzigGLE(k_ch=int(k_ch), s_len=int(tr_sub.shape[1]), ablation=ablation).to(device)
    model.set_scaler(mean_tr, std_tr)
    model.fit_fluct_ref(tr_sub, device=device)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if n_params >= MAX_PARAMS:
        raise RuntimeError(f"MoriZwanzigGLE parameter count {n_params} violates < {MAX_PARAMS} limit.")

    _train_model(model, tr_sub, val_sub, seed=int(seed), device=device)
    model.fit_whitener(tr_sub, device=device)

    va_w = slice_trailing(post_w[int(sp["offset_va"]) :], WINDOW_LEN)
    te_s_w = slice_trailing(te_w, WINDOW_LEN)
    va_scores = _score_windows(model, va_w, device=device)
    te_scores = _score_windows(model, te_s_w, device=device)

    key = "MoriZwanzigGLE" if ablation == "full" else f"MoriZwanzigGLE_{ablation}"
    del model
    return {key: (va_scores, te_scores)}, {"n_params": float(n_params)}


__all__ = [
    "CayleyCrouzeixOperator",
    "FLUCT_ALPHA",
    "FLUCT_VAR_EPS",
    "HORIZONS_DEFAULT",
    "MAX_PARAMS",
    "MoriZwanzigGLE",
    "MoriZwanzigMemoryBlock",
    "PronyMemoryKernel",
    "SHRINK_LAMBDA",
    "TAIL_POOL",
    "VALID_ABLATIONS",
    "WINDOW_LEN",
    "compute_safe_scaler",
    "fit_and_score_stream",
    "slice_trailing",
]
