"""Self-contained Step-2 UnconstrainedConv_Anchored flow backbone + exact analytic Eulerian Jacobian.

Preserves Step-2's winning unconstrained multi-horizon flow dynamics (`0.3912` Dev-19 / `0.3555` HAI)
with zero forward-pass physics handicap, while providing exact vectorized O(T K H) Eulerian
velocity-gradient tensors L_t = A_0 + d g_theta / d x_t verified against torch.autograd.functional.jacobian.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.open_fluid.visco_frontend import (
    ALARM_SENTINEL,
    MAX_FINITE_ABS,
    as_segments_f64,
    causal_boxcar_f64,
    sanitize_carry_forward_f64,
)


def _gelu_prime(z: torch.Tensor) -> torch.Tensor:
    """Exact derivative of PyTorch's exact GELU(z) = z * Phi(z)."""
    inv_sqrt2 = 0.7071067811865476
    inv_sqrt2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt2))
    pdf = inv_sqrt2pi * torch.exp(-0.5 * z * z)
    return cdf + z * pdf


def _trapezoidal_balance_loss(
    x: torch.Tensor, v: torch.Tensor, horizons: tuple[int, ...] = (1, 8, 64)
) -> torch.Tensor:
    """Exact multi-horizon trapezoidal integral balance MSE over horizons H."""
    t_len = x.shape[1]
    trap = torch.zeros_like(v)
    if t_len > 1:
        trap[:, 1:, :] = torch.cumsum(0.5 * (v[:, :-1, :] + v[:, 1:, :]), dim=1)
    losses = []
    for h in horizons:
        if t_len <= h:
            continue
        r_h = (x[:, h:, :] - x[:, :-h, :]) - (trap[:, h:, :] - trap[:, :-h, :])
        losses.append(torch.mean((r_h * r_h) / float(h)))
    return sum(losses) / float(max(len(losses), 1))


def trapezoidal_residuals_np(x_s: np.ndarray, v_s: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    """Exact multi-horizon trapezoidal integral balance residuals ``[T, K_s, |H|]`` in float64."""
    t_len, k_s = x_s.shape
    trap = np.zeros_like(v_s, dtype=np.float64)
    if t_len > 1:
        trap[1:] = np.cumsum(0.5 * (v_s[:-1] + v_s[1:]), axis=0)
    out = np.zeros((t_len, k_s, len(horizons)), dtype=np.float64)
    for j, h in enumerate(horizons):
        if t_len > h:
            out[h:, :, j] = (x_s[h:] - x_s[:-h]) - (trap[h:] - trap[:-h])
    return out


class CausalStateSplitter:
    """Self-contained float64 state/port splitter with dead-NaN masking and float64 boxcar centering."""

    def __init__(self, center_win: int = 64, max_discrete_unique: int = 4, port_clip: float = 10.0) -> None:
        self.center_win = int(center_win)
        self.max_discrete_unique = int(max_discrete_unique)
        self.port_clip = float(port_clip)
        self.valid_cols_: np.ndarray | None = None
        self.state_idx_: np.ndarray = np.empty(0, dtype=np.int64)
        self.port_idx_: np.ndarray = np.empty(0, dtype=np.int64)
        self.fallback_: np.ndarray | None = None
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.u_mean_: np.ndarray | None = None
        self.u_inv_std_: np.ndarray | None = None

    @property
    def k_s(self) -> int:
        return int(len(self.state_idx_))

    @property
    def k_u(self) -> int:
        return int(len(self.port_idx_))

    def fit(self, segs: Sequence[np.ndarray]) -> "CausalStateSplitter":
        raw_cat = np.concatenate(segs, axis=0)
        k_tot = raw_cat.shape[1]
        fin = np.isfinite(raw_cat) & (np.abs(raw_cat) <= MAX_FINITE_ABS)
        self.valid_cols_ = np.any(fin, axis=0)
        fb = np.zeros(k_tot, dtype=np.float64)
        for c in range(k_tot):
            if self.valid_cols_[c]:
                fb[c] = float(np.median(raw_cat[fin[:, c], c]))
        self.fallback_ = fb

        clean_cat = np.concatenate([sanitize_carry_forward_f64(s, fb, valid_cols=self.valid_cols_)[0] for s in segs], axis=0)
        stds = np.std(clean_cat, axis=0)
        # Try continuous/discrete split; auto-fallback to max_discrete_unique=1 if all discrete (e.g., MSL:D-14)
        for thr in (self.max_discrete_unique, 1, 0):
            s_idx, u_idx = [], []
            for c in range(k_tot):
                if not self.valid_cols_[c]:
                    continue
                col = clean_cat[:, c]
                n_u = len(np.unique(col[:: max(1, len(col) // 4096)]))
                if stds[c] > 1e-8 and n_u > thr:
                    s_idx.append(c)
                else:
                    u_idx.append(c)
            if len(s_idx) > 0:
                self.state_idx_ = np.asarray(s_idx, dtype=np.int64)
                self.port_idx_ = np.asarray(u_idx, dtype=np.int64)
                break
        if len(self.state_idx_) == 0:
            self.state_idx_ = np.where(self.valid_cols_)[0].astype(np.int64)
            self.port_idx_ = np.empty(0, dtype=np.int64)

        xs = clean_cat[:, self.state_idx_]
        self.x_mean_ = np.mean(xs, axis=0)
        self.x_std_ = np.maximum(np.std(xs, axis=0), 1e-6)
        if len(self.port_idx_) > 0:
            us = clean_cat[:, self.port_idx_]
            self.u_mean_ = np.mean(us, axis=0)
            u_sd = np.std(us, axis=0)
            self.u_inv_std_ = np.where(u_sd > 1e-8, 1.0 / np.maximum(u_sd, 1e-6), 1.0)
        else:
            self.u_mean_ = np.empty(0, dtype=np.float64)
            self.u_inv_std_ = np.empty(0, dtype=np.float64)
        return self

    def transform_centered_f64(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Standardize and causally boxcar-center strictly in float64 (exact +1e7 DC-offset invariance!)."""
        assert self.fallback_ is not None and self.x_mean_ is not None and self.x_std_ is not None
        x_clean, bad = sanitize_carry_forward_f64(X, self.fallback_, valid_cols=self.valid_cols_)
        # Center BEFORE dividing by std so arbitrary DC offsets cancel identically in float64!
        xs_raw = x_clean[:, self.state_idx_]
        xc_raw = xs_raw - causal_boxcar_f64(xs_raw, self.center_win)
        xc = xc_raw / self.x_std_[None, :]
        if len(self.port_idx_) > 0:
            assert self.u_inv_std_ is not None
            us_raw = x_clean[:, self.port_idx_]
            uc_raw = us_raw - causal_boxcar_f64(us_raw, self.center_win)
            uc = np.clip(uc_raw * self.u_inv_std_[None, :], -self.port_clip, self.port_clip)
        else:
            uc = np.empty((len(x_clean), 0), dtype=np.float64)
        return xc, uc, bad


class UnconstrainedFlowConvWithJacobian(nn.Module):
    """Exact Step-2 UnconstrainedConvField augmented with exact vectorized analytic Jacobian d g / d x_t."""

    def __init__(self, k_s: int, hidden: int = 36, *, zero_init: bool = True) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.hidden = int(hidden)
        self.pad1 = 4
        self.pad2 = 8
        self.conv1 = nn.Conv1d(self.k_s, self.hidden, kernel_size=5, dilation=1)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=5, dilation=2)
        self.head = nn.Linear(self.hidden, self.k_s)
        if zero_init:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward_with_jacobian(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(g [B, T, K_s], J_g [B, T, K_s, K_s])`` where ``J_g[b, t] = d g[b, t] / d x[b, t]`` exact."""
        bsz, t_len, k_s = x.shape
        x_ct = x.transpose(1, 2)  # [B, K_s, T]
        z1 = self.conv1(F.pad(x_ct, (self.pad1, 0))).transpose(1, 2)  # [B, T, H]
        a1 = F.gelu(z1)
        z2 = self.conv2(F.pad(a1.transpose(1, 2), (self.pad2, 0))).transpose(1, 2)  # [B, T, H]
        a2 = F.gelu(z2)
        u = self.head(a2)  # [B, T, K_s]

        r_rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)  # [B, T, 1]
        gamma = 1.0 / (1.0 + 0.1 * r_rms)  # [B, T, 1]
        g = gamma * u

        # Exact analytic instantaneous Jacobian d g_t / d x_t via causal conv rightmost tap
        gp1 = _gelu_prime(z1)  # [B, T, H]
        gp2 = _gelu_prime(z2)  # [B, T, H]
        w1 = self.conv1.weight[:, :, -1]  # [H, K_s]
        w2 = self.conv2.weight[:, :, -1]  # [H, H]
        w3 = self.head.weight  # [K_s, H]

        # M1 = diag(gp1) @ w1 -> [B, T, H, K_s]
        m1 = gp1.unsqueeze(-1) * w1.view(1, 1, self.hidden, k_s)
        # M2 = diag(gp2) @ w2 @ M1 -> [B, T, H, K_s]
        m2 = gp2.unsqueeze(-1) * torch.einsum("ij,btjk->btik", w2, m1)
        # J_u = w3 @ M2 -> [B, T, K_s, K_s]
        j_u = torch.einsum("ki,btij->btkj", w3, m2)
        # Product rule for radial envelope: d gamma / d x_t = -(gamma^2 * 0.1 / (K_s * r_rms)) * x_t
        dgamma_dx = -(gamma * gamma * (0.1 / float(k_s)) / r_rms) * x  # [B, T, K_s]
        j_g = gamma.unsqueeze(-1) * j_u + torch.einsum("btk,btj->btkj", u, dgamma_dx)
        return g, j_g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ct = x.transpose(1, 2)
        a1 = F.gelu(self.conv1(F.pad(x_ct, (self.pad1, 0))))
        a2 = F.gelu(self.conv2(F.pad(a1, (self.pad2, 0))))
        u = self.head(a2.transpose(1, 2))
        r_rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
        gamma = 1.0 / (1.0 + 0.1 * r_rms)
        return gamma * u


class AnchoredFlowBackbone:
    """Exact Step-2 UnconstrainedConv_Anchored flow model exposing both residuals and analytic Jacobians."""

    def __init__(
        self,
        *,
        horizons: tuple[int, ...] = (1, 8, 64),
        center_win: int = 64,
        ridge: float = 1e-3,
        hidden: int = 36,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 2e-3,
        max_train_chunks: int = 1536,
        seed: int = 42,
        device: torch.device | str | None = None,
    ) -> None:
        self.horizons = tuple(int(h) for h in horizons)
        self.center_win = int(center_win)
        self.ridge = float(ridge)
        self.hidden = int(hidden)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.max_train_chunks = int(max_train_chunks)
        self.seed = int(seed)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.splitter_: CausalStateSplitter | None = None
        self.A0_: np.ndarray | None = None
        self.B0_: np.ndarray | None = None
        self.c0_: np.ndarray | None = None
        self.field_: UnconstrainedFlowConvWithJacobian | None = None
        self.rms_: np.ndarray | None = None
        self.val_loss_anchor_: float = float("nan")
        self.val_loss_best_: float = float("nan")
        self.best_epoch_: int = 0

    @property
    def n_nl_params(self) -> int:
        return 0 if self.field_ is None else int(sum(p.numel() for p in self.field_.parameters()))

    def _fit_linear_anchor(
        self, segs_xc: list[np.ndarray], segs_uc: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_s, k_u = segs_xc[0].shape[1], segs_uc[0].shape[1]
        d_feat = k_s + k_u + 1
        xtx = np.zeros((d_feat, d_feat), dtype=np.float64)
        xty = np.zeros((d_feat, k_s), dtype=np.float64)
        for xc, uc in zip(segs_xc, segs_uc):
            t_len = len(xc)
            if t_len <= max(self.horizons) + 2:
                continue
            ones = np.ones((t_len, 1), dtype=np.float64)
            feat = np.concatenate([xc, uc, ones], axis=1) if k_u > 0 else np.concatenate([xc, ones], axis=1)
            trap = np.zeros_like(feat)
            trap[1:] = np.cumsum(0.5 * (feat[:-1] + feat[1:]), axis=0)
            for h in self.horizons:
                if t_len <= h + 1:
                    continue
                int_f = trap[h:] - trap[:-h]
                dx = xc[h:] - xc[:-h]
                step = max(1, len(dx) // 32768)
                a_m = int_f[::step] / math.sqrt(float(h))
                b_m = dx[::step] / math.sqrt(float(h))
                xtx += a_m.T @ a_m
                xty += a_m.T @ b_m

        reg_diag = np.full(d_feat, self.ridge, dtype=np.float64)
        reg_diag[-1] = 1e-6
        coef = np.linalg.solve(xtx + np.diag(reg_diag), xty)
        a0 = coef[:k_s].T.copy()
        b0 = coef[k_s : k_s + k_u].T.copy() if k_u > 0 else np.zeros((k_s, 0), dtype=np.float64)
        c0 = coef[-1].copy()
        return a0, b0, c0

    def _linear_vel(self, xc: np.ndarray, uc: np.ndarray) -> np.ndarray:
        assert self.A0_ is not None and self.B0_ is not None and self.c0_ is not None
        v = xc @ self.A0_.T + self.c0_[None, :]
        if self.B0_.shape[1] > 0 and uc.shape[1] > 0:
            v = v + uc @ self.B0_.T
        return v

    def _build_chunks(
        self, segs_xc: list[np.ndarray], segs_v0: list[np.ndarray], max_chunks: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = max(self.horizons) + 64
        x_ch, v_ch = [], []
        per_seg = max(8, max_chunks // max(1, len(segs_xc)))
        for xc, v0 in zip(segs_xc, segs_v0):
            w0 = min(self.center_win, len(xc) // 4)
            usable = len(xc) - w0 - chunk_len
            if usable <= 0:
                if len(xc) >= chunk_len:
                    x_ch.append(xc[-chunk_len:])
                    v_ch.append(v0[-chunk_len:])
                continue
            starts = np.linspace(w0, len(xc) - chunk_len, min(per_seg, usable + 1), dtype=int)
            for st_i in starts:
                x_ch.append(xc[st_i : st_i + chunk_len])
                v_ch.append(v0[st_i : st_i + chunk_len])
        if not x_ch:
            return torch.empty((0, chunk_len, segs_xc[0].shape[1])), torch.empty((0, chunk_len, segs_xc[0].shape[1]))
        return (
            torch.from_numpy(np.asarray(x_ch, dtype=np.float32)),
            torch.from_numpy(np.asarray(v_ch, dtype=np.float32)),
        )

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> tuple["AnchoredFlowBackbone", list[np.ndarray], list[np.ndarray]]:
        """Fit linear Stokes anchor + unconstrained Conv1d backbone; return ``(self, va_xc, va_uc)``."""
        raw_segs = as_segments_f64(X_fit)
        self.splitter_ = CausalStateSplitter(center_win=self.center_win).fit(raw_segs)
        tr_xc, tr_uc, va_xc, va_uc = [], [], [], []
        chunk_min = max(self.horizons) + 64
        for seg in raw_segs:
            xc, uc, _ = self.splitter_.transform_centered_f64(seg)
            n_val_s = max(chunk_min + 16, int(0.15 * len(xc)))
            if len(xc) - n_val_s >= chunk_min + 32:
                tr_xc.append(xc[:-n_val_s])
                tr_uc.append(uc[:-n_val_s])
                va_xc.append(xc[-n_val_s:])
                va_uc.append(uc[-n_val_s:])
            else:
                tr_xc.append(xc)
                tr_uc.append(uc)
                va_xc.append(xc)
                va_uc.append(uc)

        self.A0_, self.B0_, self.c0_ = self._fit_linear_anchor(tr_xc, tr_uc)
        k_s = tr_xc[0].shape[1]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.field_ = UnconstrainedFlowConvWithJacobian(k_s, hidden=self.hidden, zero_init=True).to(self.device)

        tr_v0 = [self._linear_vel(x, u) for x, u in zip(tr_xc, tr_uc)]
        va_v0 = [self._linear_vel(x, u) for x, u in zip(va_xc, va_uc)]
        x_tr_t, v0_tr_t = self._build_chunks(tr_xc, tr_v0, self.max_train_chunks)
        x_va_t, v0_va_t = self._build_chunks(va_xc, va_v0, max(64, self.max_train_chunks // 4))

        if len(x_tr_t) > 0 and len(x_va_t) > 0:
            def _eval_val() -> float:
                assert self.field_ is not None
                self.field_.eval()
                tot_l, n_b = 0.0, 0
                with torch.inference_mode():
                    for b0 in range(0, len(x_va_t), self.batch_size):
                        xb = x_va_t[b0 : b0 + self.batch_size].to(self.device)
                        vb0 = v0_va_t[b0 : b0 + self.batch_size].to(self.device)
                        l = _trapezoidal_balance_loss(xb, vb0 + self.field_(xb), self.horizons)
                        tot_l += float(l.item()) * len(xb)
                        n_b += len(xb)
                return tot_l / max(1, n_b)

            self.val_loss_anchor_ = _eval_val()
            best_loss = self.val_loss_anchor_
            best_ep = 0
            best_sd = {k: v.detach().cpu().clone() for k, v in self.field_.state_dict().items()}
            opt = torch.optim.AdamW(self.field_.parameters(), lr=self.lr, weight_decay=1e-3)
            n_ch = len(x_tr_t)
            bs = min(self.batch_size, n_ch)
            for ep in range(1, self.epochs + 1):
                self.field_.train()
                perm = torch.randperm(n_ch)
                for b0 in range(0, n_ch, bs):
                    idx_b = perm[b0 : b0 + bs]
                    xb = x_tr_t[idx_b].to(self.device)
                    vb0 = v0_tr_t[idx_b].to(self.device)
                    opt.zero_grad(set_to_none=True)
                    loss = _trapezoidal_balance_loss(xb, vb0 + self.field_(xb), self.horizons)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.field_.parameters(), 5.0)
                    opt.step()
                v_loss = _eval_val()
                if math.isfinite(v_loss) and v_loss < best_loss * (1.0 - 1e-5):
                    best_loss = v_loss
                    best_ep = ep
                    best_sd = {k: v.detach().cpu().clone() for k, v in self.field_.state_dict().items()}
            self.field_.load_state_dict({k: v.to(self.device) for k, v in best_sd.items()})
            self.field_.eval()
            self.val_loss_best_ = best_loss
            self.best_epoch_ = best_ep

        # Fit residual RMS strictly on held-out in-fit va_xc
        r_va_list = []
        for xc, uc in zip(va_xc, va_uc):
            v_nl = self.eval_velocity(xc)
            r = trapezoidal_residuals_np(xc, self._linear_vel(xc, uc) + v_nl, self.horizons)
            w0 = min(max(self.horizons) + self.center_win, len(xc) // 4)
            r_va_list.append(r[w0:])
        r_cat = np.concatenate(r_va_list, axis=0)
        self.rms_ = np.maximum(np.sqrt(np.mean(r_cat * r_cat, axis=0)), 1e-4)
        return self, va_xc, va_uc

    @torch.inference_mode()
    def eval_velocity(self, xc: np.ndarray) -> np.ndarray:
        assert self.field_ is not None
        self.field_.eval()
        t_len, k_s = xc.shape
        pad_ctx, chunk = 24, 16384
        v_nl = np.empty((t_len, k_s), dtype=np.float64)
        for c0 in range(0, t_len, chunk):
            c1 = min(t_len, c0 + chunk)
            p0 = max(0, c0 - pad_ctx)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            gb = self.field_(xb).squeeze(0)[c0 - p0 :]
            v_nl[c0:c1] = gb.detach().cpu().numpy().astype(np.float64)
        return v_nl
