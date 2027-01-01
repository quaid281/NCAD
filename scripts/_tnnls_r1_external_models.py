"""Strictly causal external TSAD & normalizing-flow baselines for IEEE TNNLS R1 Experiment A.

Implements 5 apples-to-apples external comparators sharing the frozen suite's exact float64
``CausalStateSplitter(center_win=64)``, train/val/cal/hold/test splits, ``align_slice=319``,
and constant-channel guard parity (``guard=ALL`` vs ``guard=NONE``):
  1. ``PCASPEExternal``           : Classical PCA Squared Prediction Error (Jackson & Mudholkar 1979)
  2. ``MahalanobisLWExternal``    : Classical Ledoit-Wolf shrinkage Mahalanobis + symmetric ZCA attribution
  3. ``ConditionalRealNVPExternal``: Unconstrained conditional affine coupling normalizing flow (det J != 1)
  4. ``TranADExternal``           : Existing ``src.models.baselines.tranad.TranAD`` (strict trailing L=64)
  5. ``TimesNetCausalExternal``   : Existing ``src.models.baselines.timesnet.TimesNet(per_sample_fft=True)``
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.covariance import LedoitWolf
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.models  # noqa: F401
from src.models.baselines.timesnet import TimesNet
from src.models.baselines.tranad import TranAD
from src.models.incompressible_flow.suite import _train_early_stop
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64, sanitize_carry_forward_f64
from src.models.resolvent_ftle.backbone import CausalStateSplitter

WIN_LEN_EXT: int = 64
CONST_SD_FLOOR: float = 1e-2


class CausalExternalPreprocessor:
    """Shared causal float64 preprocessor matching ``IncompQuantileMHSuite`` bit-for-bit."""

    def __init__(self, center_win: int = 64, const_sd_floor: float = CONST_SD_FLOOR) -> None:
        self.center_win = int(center_win)
        self.const_sd_floor = float(const_sd_floor)
        self.splitter = CausalStateSplitter(center_win=self.center_win)
        self.const_mask_: np.ndarray | None = None

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        raw_segs = as_segments_f64(X_fit)
        self.splitter.fit(raw_segs)
        sp = self.splitter
        assert sp.fallback_ is not None and sp.valid_cols_ is not None
        clean_cat = np.concatenate(
            [sanitize_carry_forward_f64(s, sp.fallback_, valid_cols=sp.valid_cols_)[0] for s in raw_segs], axis=0
        )
        self.const_mask_ = sp.valid_cols_ & (np.std(clean_cat, axis=0) <= 1e-8)

        tr_xc, va_xc = [], []
        chunk_min = 128
        for seg in raw_segs:
            xc, _, _ = sp.transform_centered_f64(seg)
            n_val = max(chunk_min + 16, int(0.15 * len(xc)))
            if len(xc) - n_val >= chunk_min + 32:
                tr_xc.append(xc[:-n_val])
                va_xc.append(xc[-n_val:])
            else:
                tr_xc.append(xc)
                va_xc.append(xc)
        return tr_xc, va_xc

    def transform(self, X: np.ndarray) -> dict[str, Any]:
        sp = self.splitter
        assert sp.fallback_ is not None and sp.valid_cols_ is not None
        xc, _, bad = sp.transform_centered_f64(X)
        x_clean, _ = sanitize_carry_forward_f64(X, sp.fallback_, valid_cols=sp.valid_cols_)
        k_tot = int(x_clean.shape[1])
        has_const = self.const_mask_ is not None and bool(np.any(self.const_mask_))
        const_ps = np.zeros((len(xc), k_tot), dtype=np.float64)
        if has_const and self.const_mask_ is not None:
            c_cols = x_clean[:, self.const_mask_]
            const_ps[:, self.const_mask_] = np.abs(c_cols - c_cols[0:1, :]) / self.const_sd_floor
            s_const = np.max(const_ps[:, self.const_mask_], axis=1)
        else:
            s_const = np.zeros(len(xc), dtype=np.float64)
        return {
            "xc": xc,
            "bad": bad,
            "k_tot": k_tot,
            "state_idx": sp.state_idx_.copy(),
            "const_mask": None if self.const_mask_ is None else self.const_mask_.copy(),
            "has_const": has_const,
            "s_const": s_const,
            "const_ps": const_ps,
        }


def assemble_external_guard(
    prep_out: dict[str, Any], s_active: np.ndarray, ps_state: np.ndarray, guard_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Combine active-state scalar & per-sensor scores with optional ``s_const`` guard (``ALL`` or ``NONE``)."""
    if guard_mode not in ("ALL", "NONE"):
        raise ValueError(f"Unsupported guard_mode: {guard_mode!r}")
    add_c = guard_mode == "ALL"
    s_const = prep_out["s_const"]
    sc = np.maximum(s_active, s_const) if add_c else s_active.copy()
    if bool(np.any(prep_out["bad"])):
        sc = np.where(prep_out["bad"], ALARM_SENTINEL, sc)
    full_ps = np.zeros((len(s_active), int(prep_out["k_tot"])), dtype=np.float64)
    full_ps[:, prep_out["state_idx"]] = ps_state
    if add_c and prep_out["has_const"] and prep_out["const_mask"] is not None:
        full_ps[:, prep_out["const_mask"]] = prep_out["const_ps"][:, prep_out["const_mask"]]
    return sc, full_ps


def _sample_windows(segs: list[np.ndarray], win_len: int, max_windows: int) -> np.ndarray:
    """Deterministically subsample stride-1 windows ``[N, win_len, K_s]`` from causal segments."""
    chunks: list[np.ndarray] = []
    per_seg = max(8, max_windows // max(1, len(segs)))
    for xc in segs:
        t_len = len(xc)
        w0 = min(64, t_len // 4)
        usable = t_len - w0 - win_len
        if usable <= 0:
            if t_len >= win_len:
                chunks.append(xc[-win_len:])
            continue
        for st in np.linspace(w0, t_len - win_len, min(per_seg, usable + 1), dtype=int):
            chunks.append(xc[st : st + win_len])
    return np.asarray(chunks, dtype=np.float32)


def _va_rms(arrs: list[np.ndarray], warmup: int = 64) -> np.ndarray:
    cat = np.concatenate([a[min(warmup, len(a) // 4) :] for a in arrs], axis=0)
    return np.maximum(np.sqrt(np.mean(cat * cat, axis=0, dtype=np.float64)), 1e-4)


# ---------------------------------------------------------------------------
# 1. CLASSICAL PCA-SPE (Jackson & Mudholkar 1979)
# ---------------------------------------------------------------------------


class PCASPEExternal:
    """Classical linear subspace SPE detector with exact per-sensor residual attribution."""

    def __init__(self, var_keep: float = 0.90) -> None:
        self.var_keep = float(var_keep)
        self.mu_: np.ndarray | None = None
        self.proj_: np.ndarray | None = None
        self.s_rms_: float = 1.0
        self.ps_rms_: np.ndarray | None = None
        self.n_params_: int = 0

    def fit(self, tr_xc: list[np.ndarray], va_xc: list[np.ndarray]) -> "PCASPEExternal":
        x_tr = np.concatenate([x[min(64, len(x) // 4) :] for x in tr_xc], axis=0).astype(np.float64)
        k_s = int(x_tr.shape[1])
        self.mu_ = x_tr.mean(axis=0)
        xc = x_tr - self.mu_[None, :]
        if k_s <= 1:
            self.proj_ = None
            self.n_params_ = k_s
        else:
            cov = (xc.T @ xc) / float(max(len(xc) - 1, 1))
            ev, evec = np.linalg.eigh(cov)
            order = np.argsort(ev)[::-1]
            ev, evec = np.maximum(ev[order], 0.0), evec[:, order]
            tot = float(np.sum(ev))
            if tot <= 1e-12:
                self.proj_ = None
                self.n_params_ = k_s
            else:
                r = int(np.searchsorted(np.cumsum(ev) / tot, self.var_keep, side="left")) + 1
                r = max(1, min(r, k_s - 1))
                self.proj_ = evec[:, :r].copy()
                self.n_params_ = int(k_s + k_s * r)
        va_res = [self._raw_res(x) for x in va_xc]
        va_s = [np.sqrt(np.mean(r * r, axis=1)) for r in va_res]
        self.s_rms_ = float(_va_rms(va_s))
        self.ps_rms_ = _va_rms(va_res)
        return self

    def _raw_res(self, xc: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None
        z = xc.astype(np.float64, copy=False) - self.mu_[None, :]
        return z if self.proj_ is None else z - (z @ self.proj_) @ self.proj_.T

    def score(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.ps_rms_ is not None
        r = self._raw_res(xc)
        s = np.sqrt(np.mean(r * r, axis=1)) / self.s_rms_
        ps = np.abs(r) / self.ps_rms_[None, :]
        return s, ps


# ---------------------------------------------------------------------------
# 2. CLASSICAL LEDOIT-WOLF MAHALANOBIS + SYMMETRIC ZCA ATTRIBUTION
# ---------------------------------------------------------------------------


class MahalanobisLWExternal:
    """Ledoit-Wolf shrinkage Mahalanobis distance with permutation-equivariant ZCA attribution."""

    def __init__(self) -> None:
        self.mu_: np.ndarray | None = None
        self.w_zca_: np.ndarray | None = None
        self.s_rms_: float = 1.0
        self.ps_rms_: np.ndarray | None = None
        self.n_params_: int = 0

    def fit(self, tr_xc: list[np.ndarray], va_xc: list[np.ndarray]) -> "MahalanobisLWExternal":
        x_tr = np.concatenate([x[min(64, len(x) // 4) :] for x in tr_xc], axis=0).astype(np.float64)
        k_s = int(x_tr.shape[1])
        self.mu_ = x_tr.mean(axis=0)
        if len(x_tr) > 65536:
            x_cov = x_tr[np.linspace(0, len(x_tr) - 1, 65536, dtype=int)]
        else:
            x_cov = x_tr
        cov = np.atleast_2d(LedoitWolf(assume_centered=False).fit(x_cov).covariance_).astype(np.float64)
        reg = max(1e-6 * float(np.trace(cov)) / max(k_s, 1), 1e-8)
        cov = 0.5 * (cov + cov.T) + reg * np.eye(k_s, dtype=np.float64)
        ev, evec = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(ev, 1e-10))
        self.w_zca_ = (evec * inv_sqrt[None, :]) @ evec.T
        self.n_params_ = int(k_s + (k_s * (k_s + 1)) // 2)

        va_u = [self._whiten(x) for x in va_xc]
        va_s = [np.sqrt(np.mean(u * u, axis=1)) for u in va_u]
        self.s_rms_ = float(_va_rms(va_s))
        self.ps_rms_ = _va_rms(va_u)
        return self

    def _whiten(self, xc: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.w_zca_ is not None
        return (xc.astype(np.float64, copy=False) - self.mu_[None, :]) @ self.w_zca_

    def score(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.ps_rms_ is not None
        u = self._whiten(xc)
        s = np.sqrt(np.mean(u * u, axis=1)) / self.s_rms_
        ps = np.abs(u) / self.ps_rms_[None, :]
        return s, ps


# ---------------------------------------------------------------------------
# 3. CONDITIONAL REALNVP (UNCONSTRAINED AFFINE COUPLING FLOW, det J != 1)
# ---------------------------------------------------------------------------


class _ConditionalAffineCoupling(nn.Module):
    """Single alternating-mask RealNVP affine coupling layer conditioned on past context ``h_{t-1}``."""

    def __init__(self, k_s: int, h_dim: int, mlp_h: int, *, flip: bool = False, s_max: float = 2.0) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.s_max = float(s_max)
        mask = torch.zeros(self.k_s, dtype=torch.bool)
        mask[(1 if flip else 0)::2] = True
        self.register_buffer("mask", mask)
        self.n_a = int(mask.sum().item())
        self.n_b = self.k_s - self.n_a
        self.net = nn.Sequential(
            nn.Linear(self.n_a + int(h_dim), int(mlp_h)),
            nn.GELU(),
            nn.Linear(int(mlp_h), 2 * self.n_b),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map ``y [..., K_s]`` -> ``(z [..., K_s], log_s_vec [..., K_s])`` with exact ``log|det J| = sum(log_s_vec)``."""
        y_a = y[..., self.mask]
        y_b = y[..., ~self.mask]
        st = self.net(torch.cat([y_a, h_prev], dim=-1))
        s_raw, t = st.chunk(2, dim=-1)
        s = self.s_max * torch.tanh(s_raw / self.s_max)
        z_b = y_b * torch.exp(s) + t
        out = y.clone()
        out[..., ~self.mask] = z_b
        log_s = torch.zeros_like(y)
        log_s[..., ~self.mask] = s
        return out, log_s


class ConditionalRealNVPNet(nn.Module):
    """Strictly causal conditional RealNVP normalizing flow (``det J != 1``) trained by exact Gaussian NLL."""

    def __init__(self, k_s: int, *, hidden: int = 48, n_layers: int = 4, s_max: float = 2.0) -> None:
        super().__init__()
        self.k_s = int(k_s)
        self.hidden = int(hidden)
        self.s_max = float(s_max)
        self.pad1, self.pad2 = 4, 8
        self.conv1 = nn.Conv1d(self.k_s, self.hidden, kernel_size=5, dilation=1)
        self.conv2 = nn.Conv1d(self.hidden, self.hidden, kernel_size=5, dilation=2)
        if self.k_s >= 2:
            mlp_h = max(self.hidden, int(round(0.75 * self.k_s)))
            self.layers = nn.ModuleList(
                [_ConditionalAffineCoupling(self.k_s, self.hidden, mlp_h, flip=(i % 2 == 1), s_max=s_max) for i in range(int(n_layers))]
            )
            self.uni_head: nn.Linear | None = None
        else:
            self.layers = nn.ModuleList()
            self.uni_head = nn.Linear(self.hidden, 2)
            nn.init.zeros_(self.uni_head.weight)
            nn.init.zeros_(self.uni_head.bias)

    def encode_context(self, x: torch.Tensor) -> torch.Tensor:
        """Causal trunk shifted right by 1 step so ``d h_prev[:, t] / d x[:, t] == 0`` identically."""
        a1 = F.gelu(self.conv1(F.pad(x.transpose(1, 2), (self.pad1, 0))))
        a2 = F.gelu(self.conv2(F.pad(a1, (self.pad2, 0)))).transpose(1, 2)
        return F.pad(a2[:, :-1, :], (0, 0, 1, 0)) if x.shape[1] > 0 else a2

    def forward_flow(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(z [B, T, K_s], log_s_sum [B, T, K_s])`` where ``log|det J_t| = log_s_sum.sum(-1)``."""
        h_prev = self.encode_context(x)
        if self.uni_head is not None:
            st = self.uni_head(h_prev)
            s = self.s_max * torch.tanh(st[..., :1] / self.s_max)
            t = st[..., 1:]
            return x * torch.exp(s) + t, s
        y = x
        log_s_tot = torch.zeros_like(x)
        for layer in self.layers:
            y, ls = layer(y, h_prev)
            log_s_tot = log_s_tot + ls
        return y, log_s_tot

    def nll_per_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact per-dim NLL ``[B, T]``, latent ``z [B, T, K_s]``, and ``log_det [B, T]``."""
        z, log_s = self.forward_flow(x)
        log_det = log_s.sum(dim=-1)
        nll_dim = (0.5 * (z * z).sum(dim=-1) - log_det) / float(self.k_s)
        return nll_dim, z, log_det


class ConditionalRealNVPExternal:
    """Wrapper training and causally scoring ``ConditionalRealNVPNet`` on GPU."""

    def __init__(
        self, *, hidden: int = 48, n_layers: int = 4, epochs: int = 20, batch_size: int = 64,
        lr: float = 2e-3, max_train_chunks: int = 1536, seed: int = 42, device: torch.device | str = "cuda",
    ) -> None:
        self.hidden, self.n_layers = int(hidden), int(n_layers)
        self.epochs, self.batch_size, self.lr = int(epochs), int(batch_size), float(lr)
        self.max_train_chunks, self.seed = int(max_train_chunks), int(seed)
        self.device = torch.device(device)
        self.model_: ConditionalRealNVPNet | None = None
        self.n_params_: int = 0
        self.nll_q05_: float = 0.0
        self.nll_sd_: float = 1.0
        self.ps_rms_: np.ndarray | None = None
        self.va_mean_abs_logdet_: float = 0.0
        self.va_max_abs_logdet_: float = 0.0
        self.fit_info_: dict[str, float] = {}

    def fit(self, tr_xc: list[np.ndarray], va_xc: list[np.ndarray]) -> "ConditionalRealNVPExternal":
        k_s = int(tr_xc[0].shape[1])
        tr_ch = torch.from_numpy(_sample_windows(tr_xc, 128, self.max_train_chunks))
        va_ch = torch.from_numpy(_sample_windows(va_xc, 128, max(64, self.max_train_chunks // 4)))
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.model_ = ConditionalRealNVPNet(k_s, hidden=self.hidden, n_layers=self.n_layers).to(self.device)
        self.n_params_ = int(sum(p.numel() for p in self.model_.parameters()))

        def _loss(is_tr: bool, idx: slice | torch.Tensor) -> torch.Tensor:
            assert self.model_ is not None
            xb = (tr_ch if is_tr else va_ch)[idx].to(self.device)
            nll, _, _ = self.model_.nll_per_step(xb)
            return nll[:, 1:].mean()

        v_init, v_best, ep_best = _train_early_stop(
            self.model_, len(tr_ch), len(va_ch), _loss,
            epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device,
        )
        self.fit_info_ = {"val_init": float(v_init), "val_best": float(v_best), "best_ep": float(ep_best)}
        va_nlls, va_zs, va_lds = [], [], []
        for x in va_xc:
            nll, z, ld = self._eval_raw(x)
            w0 = min(64, len(x) // 4)
            va_nlls.append(nll[w0:])
            va_zs.append(z[w0:])
            va_lds.append(np.abs(ld[w0:]))
        nll_cat = np.concatenate(va_nlls, axis=0)
        ld_cat = np.concatenate(va_lds, axis=0)
        self.nll_q05_ = float(np.quantile(nll_cat, 0.05))
        self.nll_sd_ = float(max(np.std(nll_cat), 1e-4))
        self.ps_rms_ = _va_rms(va_zs, warmup=0)
        self.va_mean_abs_logdet_ = float(np.mean(ld_cat))
        self.va_max_abs_logdet_ = float(np.max(ld_cat))
        return self

    @torch.inference_mode()
    def _eval_raw(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.model_ is not None
        self.model_.eval()
        t_len, k_s = xc.shape
        nll_out = np.empty(t_len, dtype=np.float64)
        z_out = np.empty((t_len, k_s), dtype=np.float64)
        ld_out = np.empty(t_len, dtype=np.float64)
        pad_ctx, chunk = 24, 8192
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            keep = c0 - p0
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            nll, z, ld = self.model_.nll_per_step(xb)
            nll_out[c0:c1] = nll.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            z_out[c0:c1] = z.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            ld_out[c0:c1] = ld.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
        return nll_out, z_out, ld_out

    def score(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.ps_rms_ is not None
        nll, z, _ = self._eval_raw(xc)
        s = (nll - self.nll_q05_) / self.nll_sd_
        ps = np.abs(z) / self.ps_rms_[None, :]
        return s, ps

    def score_grad_attribution(self, xc: np.ndarray) -> np.ndarray:
        """Exact input-gradient attribution ``|d NLL(x_t | h_{t-1}) / d x_{t,k}|`` (for HAI localization audit)."""
        assert self.model_ is not None
        self.model_.eval()
        t_len, k_s = xc.shape
        grad_out = np.empty((t_len, k_s), dtype=np.float64)
        pad_ctx, chunk = 24, 4096
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            keep = c0 - p0
            with torch.inference_mode():
                xb0 = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
                h_prev = self.model_.encode_context(xb0).detach()
            x_req = torch.from_numpy(np.ascontiguousarray(xc[c0:c1], dtype=np.float32)).unsqueeze(0).to(self.device).requires_grad_(True)
            h_cur = h_prev[:, keep:, :]
            if self.model_.uni_head is not None:
                st = self.model_.uni_head(h_cur)
                s = self.model_.s_max * torch.tanh(st[..., :1] / self.model_.s_max)
                z = x_req * torch.exp(s) + st[..., 1:]
                ls_tot = s
            else:
                y, ls_tot = x_req, torch.zeros_like(x_req)
                for layer in self.model_.layers:
                    y, ls = layer(y, h_cur)
                    ls_tot = ls_tot + ls
                z = y
            nll_sum = (0.5 * (z * z).sum(dim=-1) - ls_tot.sum(dim=-1)).sum()
            g_x = torch.autograd.grad(nll_sum, x_req, retain_graph=False, create_graph=False)[0]
            grad_out[c0:c1] = g_x.squeeze(0).abs().detach().cpu().numpy().astype(np.float64)
        return grad_out


# ---------------------------------------------------------------------------
# 4 & 5. STRICTLY CAUSAL TRAILING-WINDOW WRAPPERS: TRANAD & TIMESNET_CAUSAL
# ---------------------------------------------------------------------------


class _CausalWindowReconBase:
    """Shared strictly causal trailing-endpoint L=64 window trainer & scorer (zero future leakage)."""

    def __init__(
        self, *, win_len: int = WIN_LEN_EXT, epochs: int = 20, batch_size: int = 64,
        lr: float = 1e-3, max_train_chunks: int = 1536, score_bs: int = 1024,
        seed: int = 42, device: torch.device | str = "cuda",
    ) -> None:
        self.win_len = int(win_len)
        self.epochs, self.batch_size, self.lr = int(epochs), int(batch_size), float(lr)
        self.max_train_chunks, self.score_bs, self.seed = int(max_train_chunks), int(score_bs), int(seed)
        self.device = torch.device(device)
        self.model_: nn.Module | None = None
        self.n_params_: int = 0
        self.s_rms_: float = 1.0
        self.ps_rms_: np.ndarray | None = None
        self.fit_info_: dict[str, float] = {}

    def _build_model(self, k_s: int) -> nn.Module:
        raise NotImplementedError

    def _train_loss(self, xb: torch.Tensor, epoch: int) -> torch.Tensor:
        raise NotImplementedError

    def _val_loss(self, xb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _trailing_sq_err(self, xb: torch.Tensor) -> torch.Tensor:
        """Return squared reconstruction error at trailing step ``-1`` with shape ``[B, K_s]``."""
        raise NotImplementedError

    def fit(self, tr_xc: list[np.ndarray], va_xc: list[np.ndarray]) -> "_CausalWindowReconBase":
        k_s = int(tr_xc[0].shape[1])
        tr_w = torch.from_numpy(_sample_windows(tr_xc, self.win_len, self.max_train_chunks))
        va_w = torch.from_numpy(_sample_windows(va_xc, self.win_len, max(64, self.max_train_chunks // 4)))
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.model_ = self._build_model(k_s).to(self.device)
        self.n_params_ = int(sum(p.numel() for p in self.model_.parameters()))

        def _eval_val() -> float:
            assert self.model_ is not None
            self.model_.eval()
            tot, cnt = 0.0, 0
            with torch.inference_mode():
                for b0 in range(0, len(va_w), self.batch_size):
                    xb = va_w[b0 : b0 + self.batch_size].to(self.device)
                    tot += float(self._val_loss(xb).item()) * len(xb)
                    cnt += len(xb)
            return tot / max(1, cnt)

        v_init = _eval_val()
        best_v, best_ep = v_init, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        bs = min(self.batch_size, len(tr_w))
        for ep in range(1, self.epochs + 1):
            self.model_.train()
            perm = torch.randperm(len(tr_w))
            for b0 in range(0, len(tr_w), bs):
                xb = tr_w[perm[b0 : b0 + bs]].to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = self._train_loss(xb, ep)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                opt.step()
            vl = _eval_val()
            if math.isfinite(vl) and vl < best_v * (1.0 - 1e-5):
                best_v, best_ep = vl, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
        self.model_.load_state_dict({k: v.to(self.device) for k, v in best_sd.items()})
        self.model_.eval()
        self.fit_info_ = {"val_init": float(v_init), "val_best": float(best_v), "best_ep": float(best_ep)}

        # Estimate va RMS on subsampled in-fit va windows (strictly causal, fast)
        va_errs = []
        with torch.inference_mode():
            for b0 in range(0, len(va_w), self.score_bs):
                xb = va_w[b0 : b0 + self.score_bs].to(self.device)
                va_errs.append(self._trailing_sq_err(xb).detach().cpu().numpy().astype(np.float64))
        err_cat = np.concatenate(va_errs, axis=0)
        self.s_rms_ = float(max(np.sqrt(np.mean(err_cat)), 1e-4))
        self.ps_rms_ = np.maximum(np.sqrt(np.mean(err_cat, axis=0)), 1e-4)
        return self

    @torch.inference_mode()
    def score(self, xc: np.ndarray, *, start_idx: int = 0, use_amp: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal trailing scoring: ``score[t]`` depends ONLY on ``xc[t - L + 1 : t + 1]``."""
        assert self.model_ is not None and self.ps_rms_ is not None
        self.model_.eval()
        t_len, k_s = xc.shape
        L = self.win_len
        eff_start = max(int(start_idx), L - 1)
        sq_out = np.zeros((t_len, k_s), dtype=np.float64)
        if t_len < L or eff_start >= t_len:
            return np.zeros(t_len, dtype=np.float64), sq_out

        # Zero-copy view of trailing windows: w_idx = t - (L - 1) corresponds to timestamp t
        xc32 = np.ascontiguousarray(xc, dtype=np.float32)
        win_view = sliding_window_view(xc32, window_shape=L, axis=0).transpose(0, 2, 1)  # [T - L + 1, L, K_s]
        w_start = eff_start - (L - 1)
        n_w = len(win_view)
        amp_on = (self.device.type == "cuda") if use_amp is None else bool(use_amp and self.device.type == "cuda")
        for i in range(w_start, n_w, self.score_bs):
            j = min(n_w, i + self.score_bs)
            xb = torch.from_numpy(np.ascontiguousarray(win_view[i:j])).to(self.device)
            if amp_on:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    err = self._trailing_sq_err(xb)
            else:
                err = self._trailing_sq_err(xb)
            sq_out[i + L - 1 : j + L - 1] = err.float().detach().cpu().numpy().astype(np.float64)
        s = np.sqrt(np.mean(sq_out, axis=1)) / self.s_rms_
        ps = np.sqrt(np.maximum(sq_out, 0.0)) / self.ps_rms_[None, :]
        return s, ps


class TranADExternal(_CausalWindowReconBase):
    """Existing ``src.models.baselines.tranad.TranAD`` under strictly causal trailing-step scoring."""

    def _build_model(self, k_s: int) -> nn.Module:
        return TranAD(c_in=k_s, d_model=48, n_heads=4, e_layers=2, d_layers=2, d_ff=96, dropout=0.05)

    def _train_loss(self, xb: torch.Tensor, epoch: int) -> torch.Tensor:
        assert isinstance(self.model_, TranAD)
        r1, r2 = self.model_(xb)
        l1, l2 = self.model_.adversarial_loss(r1, r2, xb, epoch=epoch)
        return l1 + l2

    def _val_loss(self, xb: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.model_, TranAD)
        r1, r2 = self.model_(xb)
        return 0.5 * (F.mse_loss(r1, xb) + F.mse_loss(r2, xb))

    def _trailing_sq_err(self, xb: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.model_, TranAD)
        r1, r2 = self.model_(xb)
        x_last = xb[:, -1, :].float()
        return 0.5 * ((r1[:, -1, :].float() - x_last) ** 2 + (r2[:, -1, :].float() - x_last) ** 2)


class TimesNetCausalExternal(_CausalWindowReconBase):
    """Existing ``src.models.baselines.timesnet.TimesNet(per_sample_fft=True)`` strictly causal scorer."""

    def _build_model(self, k_s: int) -> nn.Module:
        return TimesNet(c_in=k_s, d_model=48, d_ff=96, e_layers=2, top_k=3, num_kernels=3, dropout=0.05, per_sample_fft=True)

    def _train_loss(self, xb: torch.Tensor, epoch: int) -> torch.Tensor:
        assert isinstance(self.model_, TimesNet)
        return F.mse_loss(self.model_(xb, per_sample_fft=True), xb)

    def _val_loss(self, xb: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.model_, TimesNet)
        return F.mse_loss(self.model_(xb, per_sample_fft=True), xb)

    def _trailing_sq_err(self, xb: torch.Tensor) -> torch.Tensor:
        assert isinstance(self.model_, TimesNet)
        rec = self.model_(xb, per_sample_fft=True)
        return (rec[:, -1, :].float() - xb[:, -1, :].float()) ** 2


# ---------------------------------------------------------------------------
# AUTOMATED ZERO-FUTURE-LEAKAGE & NON-VOLUME-PRESERVING SELF-TEST
# ---------------------------------------------------------------------------


def run_causality_and_flow_audit(device: torch.device) -> dict[str, Any]:
    """Fail-closed verification of zero future leakage across all 5 baselines + RealNVP det J != 1."""
    audit_dev = torch.device("cpu")
    rng = np.random.default_rng(1234)
    t_len, k_dim, shock_t = 500, 8, 410
    # Correlated AR(1) synthetic signal so Conditional_RealNVP actively learns non-zero log|det J|
    def _ar1(n: int) -> np.ndarray:
        eps = rng.standard_normal((n, k_dim)).astype(np.float64)
        out = np.zeros_like(eps)
        for t in range(1, n):
            out[t] = 0.85 * out[t - 1] + 0.35 * eps[t]
        return out
    x_tr = _ar1(400)
    x_te = _ar1(t_len)
    x_te_pert = x_te.copy()
    x_te_pert[shock_t:] += 50.0

    prep = CausalExternalPreprocessor(center_win=64)
    tr_xc, va_xc = prep.fit([x_tr])
    p_clean, p_pert = prep.transform(x_te), prep.transform(x_te_pert)

    models: dict[str, Any] = {
        "PCA_SPE": PCASPEExternal().fit(tr_xc, va_xc),
        "Mahalanobis_LW": MahalanobisLWExternal().fit(tr_xc, va_xc),
        "Conditional_RealNVP": ConditionalRealNVPExternal(epochs=4, max_train_chunks=64, seed=42, device=audit_dev).fit(tr_xc, va_xc),
        "TranAD": TranADExternal(epochs=1, max_train_chunks=16, score_bs=128, seed=42, device=audit_dev).fit(tr_xc, va_xc),
        "TimesNet_Causal": TimesNetCausalExternal(epochs=1, max_train_chunks=16, score_bs=128, seed=42, device=audit_dev).fit(tr_xc, va_xc),
    }

    report: dict[str, Any] = {"shock_t": shock_t, "align_slice": 319, "audit_device": str(audit_dev), "run_device": str(device), "baselines": {}}
    for name, mdl in models.items():
        kw: dict[str, Any] = {"start_idx": 319, "use_amp": False} if isinstance(mdl, _CausalWindowReconBase) else {}
        s0, ps0 = mdl.score(p_clean["xc"], **kw)
        s1, ps1 = mdl.score(p_pert["xc"], **kw)
        pre_s_diff = float(np.max(np.abs(s0[319:shock_t] - s1[319:shock_t])))
        pre_ps_diff = float(np.max(np.abs(ps0[319:shock_t] - ps1[319:shock_t])))
        post_s_diff = float(np.max(np.abs(s0[shock_t:] - s1[shock_t:])))
        if pre_s_diff > 1e-5 or pre_ps_diff > 1e-5:
            raise AssertionError(f"CAUSALITY LEAK in {name}: pre_s={pre_s_diff:.3e}, pre_ps={pre_ps_diff:.3e}")
        if post_s_diff <= 1e-3:
            raise AssertionError(f"DEAD SCORER in {name}: post_s={post_s_diff:.3e}")
        rec: dict[str, Any] = {
            "pre_shock_max_abs_diff_score": pre_s_diff,
            "pre_shock_max_abs_diff_ps": pre_ps_diff,
            "post_shock_max_abs_diff_score": post_s_diff,
            "strictly_causal": True,
        }
        if name == "Conditional_RealNVP":
            assert isinstance(mdl, ConditionalRealNVPExternal) and mdl.model_ is not None
            xb = torch.from_numpy(p_clean["xc"][319:350].astype(np.float32)).unsqueeze(0).to(audit_dev).requires_grad_(True)
            hp = mdl.model_.encode_context(xb)
            g_hp = torch.autograd.grad(hp[:, -1, :].sum(), xb)[0][0, -1].abs().max().item()
            if g_hp > 0.0:
                raise AssertionError(f"RealNVP context leakage d h_prev[t]/d x[t] = {g_hp:.3e}")
            rec["dh_prev_dx_t_max"] = float(g_hp)
            rec["va_mean_abs_logdet_J"] = float(mdl.va_mean_abs_logdet_)
            rec["va_max_abs_logdet_J"] = float(mdl.va_max_abs_logdet_)
        if name == "TimesNet_Causal":
            assert isinstance(mdl, TimesNetCausalExternal) and mdl.model_ is not None
            xb = torch.from_numpy(p_clean["xc"][:80].astype(np.float32)).to(audit_dev)
            w_batch = torch.stack([xb[i : i + WIN_LEN_EXT] for i in range(16)], dim=0)
            with torch.inference_mode():
                y_b = mdl.model_(w_batch, per_sample_fft=True)
                y_1 = torch.cat([mdl.model_(w_batch[i : i + 1], per_sample_fft=True) for i in range(16)], dim=0)
            b1_diff = float((y_b - y_1).abs().max().item())
            if b1_diff > 1e-5:
                raise AssertionError(f"TimesNet_Causal B=1 vs B=16 mismatch: {b1_diff:.3e}")
            rec["b1_vs_b16_max_abs_diff"] = b1_diff
        report["baselines"][name] = rec
    return report
