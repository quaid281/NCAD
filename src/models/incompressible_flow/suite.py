"""6-Arm Proposal 2 Strip-the-Physics Probe Suite (Incompressible Feature Flow).

Evaluates all 6 matched arms on a single shared float64 ``CausalStateSplitter``:
  1. ``IncompStream_Trained``       : Coordinate-free Cayley-vorticity + traceless strain + symplectic shear
  2. ``AdditiveNICE_StripPhys``     : Equal-capacity coordinate-split additive coupling flow (NICE, det J == 1)
  3. ``UnconstrainedEnc_Trained``   : Equal-width K_s trained encoder WITHOUT det J == 1 constraint
  4. ``UnconstrainedEnc_Untrained`` : Equal-width K_s untrained random encoder
  5. ``Classical_DiagZ_0NN``        : Fair 0-NN input-matched per-sensor max-z baseline
  6. ``UnconstrainedConv_ResOnly``  : Step-2 baseline via ``AnchoredFlowBackbone``
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Sequence

import numpy as np
import torch

from src.models._jepa_utils import resolvent_precision, symmetric_sqrt_precision
from src.models.incompressible_flow.operators import (
    AdditiveNICEFlow,
    IncompressibleStreamFlow,
    UnconstrainedPredictiveEncoder,
    incompressible_nll_loss,
    unconstrained_pred_vicreg_loss,
)
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64, sanitize_carry_forward_f64
from src.models.resolvent_ftle.backbone import AnchoredFlowBackbone, CausalStateSplitter, trapezoidal_residuals_np


def _train_early_stop(
    module: torch.nn.Module,
    n_tr: int,
    n_va: int,
    loss_fn: Callable[[bool, slice | torch.Tensor], torch.Tensor],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[float, float, int]:
    """Early-stopping AdamW trainer snapshotting best weights to host CPU."""
    if n_tr == 0 or n_va == 0 or epochs <= 0:
        return float("nan"), float("nan"), 0

    def _eval_val() -> float:
        module.eval()
        tot, cnt = 0.0, 0
        with torch.inference_mode():
            for b0 in range(0, n_va, batch_size):
                sl = slice(b0, min(n_va, b0 + batch_size))
                tot += float(loss_fn(False, sl).item()) * (sl.stop - sl.start)
                cnt += sl.stop - sl.start
        return tot / max(1, cnt)

    v_init = _eval_val()
    best_v, best_ep = v_init, 0
    best_sd = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=1e-3)
    bs = min(batch_size, n_tr)
    for ep in range(1, epochs + 1):
        module.train()
        perm = torch.randperm(n_tr)
        for b0 in range(0, n_tr, bs):
            opt.zero_grad(set_to_none=True)
            loss_fn(True, perm[b0 : b0 + bs]).backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            opt.step()
        vl = _eval_val()
        if math.isfinite(vl) and vl < best_v * (1.0 - 1e-5):
            best_v, best_ep = vl, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    module.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    module.eval()
    return v_init, best_v, best_ep


def _lift_sphere_f64(arr: np.ndarray, u_mu: np.ndarray, u_rms: float) -> np.ndarray:
    u = (arr.astype(np.float64, copy=False) - u_mu[None, :]) / float(u_rms)
    anc = np.full((len(u), 1), math.sqrt(float(u.shape[1])), dtype=np.float64)
    v = np.concatenate([u, anc], axis=1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def _fit_resolvent_head_f64(res_va: np.ndarray, reg: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit sphere lift + damped resolvent precision head strictly on held-out va in float64."""
    r64 = np.ascontiguousarray(res_va, dtype=np.float64)
    u_mu = np.mean(r64, axis=0)
    u_rms = float(np.sqrt(np.mean((r64 - u_mu[None, :]) ** 2) + 1e-4))
    lifted = _lift_sphere_f64(r64, u_mu, u_rms)
    z_bar = np.mean(lifted, axis=0)
    zc = lifted - z_bar[None, :]
    cov = torch.from_numpy((zc.T @ zc) / float(max(len(zc) - 1, 1)))
    omega_sqrt = symmetric_sqrt_precision(resolvent_precision(cov, u=float(reg))).numpy()
    return u_mu, u_rms, z_bar, omega_sqrt


def _score_resolvent_head_f64(
    res: np.ndarray, u_mu: np.ndarray, u_rms: float, z_bar: np.ndarray, omega_sqrt: np.ndarray
) -> np.ndarray:
    lifted = _lift_sphere_f64(res, u_mu, u_rms)
    return np.linalg.norm((lifted - z_bar[None, :]) @ omega_sqrt, axis=1)


class IncompressibleFlowSuite:
    """Self-contained 6-arm Proposal 2 suite on a shared float64 CausalStateSplitter."""

    ARM_NAMES: tuple[str, ...] = (
        "IncompStream_Trained",
        "AdditiveNICE_StripPhys",
        "UnconstrainedEnc_Trained",
        "UnconstrainedEnc_Untrained",
        "Classical_DiagZ_0NN",
        "UnconstrainedConv_ResOnly",
    )

    def __init__(
        self,
        *,
        center_win: int = 64,
        horizons: tuple[int, ...] = (1, 8, 64),
        hidden: int = 32,
        n_blocks: int = 2,
        rank: int = 8,
        eta_max: float = 1.5,
        shear_scale: float = 0.5,
        const_sd_floor: float = 1e-2,
        enc_reg: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 2e-3,
        max_train_chunks: int = 1536,
        seed: int = 42,
        fit_step2: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        self.center_win = int(center_win)
        self.horizons = tuple(int(h) for h in horizons)
        self.hidden, self.n_blocks, self.rank = int(hidden), int(n_blocks), int(rank)
        self.eta_max, self.shear_scale = float(eta_max), float(shear_scale)
        self.const_sd_floor, self.enc_reg = float(const_sd_floor), float(enc_reg)
        self.epochs, self.batch_size, self.lr = int(epochs), int(batch_size), float(lr)
        self.max_train_chunks, self.seed, self.fit_step2 = int(max_train_chunks), int(seed), bool(fit_step2)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.step2: AnchoredFlowBackbone | None = None
        self.splitter_: CausalStateSplitter | None = None
        self.const_mask_: np.ndarray | None = None
        self.incomp_net_: IncompressibleStreamFlow | None = None
        self.nice_net_: AdditiveNICEFlow | None = None
        self.enc_trained_: UnconstrainedPredictiveEncoder | None = None
        self.enc_untrained_: UnconstrainedPredictiveEncoder | None = None
        self.rms_incomp_: np.ndarray | None = None
        self.rms_nice_: np.ndarray | None = None
        self.rms_diag_: np.ndarray | None = None
        self.enc_tr_prec_: tuple[np.ndarray, float, np.ndarray, np.ndarray] | None = None
        self.enc_un_prec_: tuple[np.ndarray, float, np.ndarray, np.ndarray] | None = None
        self.metrics_fit_: dict[str, float] = {}

    @property
    def arm_param_counts(self) -> dict[str, int]:
        def _cnt(m: torch.nn.Module | None) -> int:
            return 0 if m is None else int(sum(p.numel() for p in m.parameters()))

        return {
            "IncompStream_Trained": _cnt(self.incomp_net_),
            "AdditiveNICE_StripPhys": _cnt(self.nice_net_),
            "UnconstrainedEnc_Trained": _cnt(self.enc_trained_),
            "UnconstrainedEnc_Untrained": _cnt(self.enc_untrained_),
            "Classical_DiagZ_0NN": 0,
            "UnconstrainedConv_ResOnly": 0 if self.step2 is None else self.step2.n_nl_params,
        }

    def _build_chunks(
        self, segs_x: list[np.ndarray], segs_u: list[np.ndarray], max_chunks: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = max(self.horizons) + 64
        x_ch, u_ch = [], []
        per_seg = max(8, max_chunks // max(1, len(segs_x)))
        for xc, uc in zip(segs_x, segs_u):
            w0 = min(self.center_win, len(xc) // 4)
            usable = len(xc) - w0 - chunk_len
            if usable <= 0:
                if len(xc) >= chunk_len:
                    x_ch.append(xc[-chunk_len:])
                    u_ch.append(uc[-chunk_len:])
                continue
            for st_i in np.linspace(w0, len(xc) - chunk_len, min(per_seg, usable + 1), dtype=int):
                x_ch.append(xc[st_i : st_i + chunk_len])
                u_ch.append(uc[st_i : st_i + chunk_len])
        if not x_ch:
            return (
                torch.empty((0, chunk_len, segs_x[0].shape[1])),
                torch.empty((0, chunk_len, segs_u[0].shape[1])),
            )
        return (
            torch.from_numpy(np.asarray(x_ch, dtype=np.float32)),
            torch.from_numpy(np.asarray(u_ch, dtype=np.float32)),
        )

    def _const_step_score_f64(self, x_clean: np.ndarray) -> np.ndarray:
        """Exact shift-invariant causal step deviation on strictly constant training channels."""
        if self.const_mask_ is None or not bool(np.any(self.const_mask_)):
            return np.zeros(len(x_clean), dtype=np.float64)
        c_cols = x_clean[:, self.const_mask_]
        return np.max(np.abs(c_cols - c_cols[0:1, :]), axis=1) / self.const_sd_floor

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> "IncompressibleFlowSuite":
        raw_segs = as_segments_f64(X_fit)
        if self.fit_step2:
            self.step2 = AnchoredFlowBackbone(
                horizons=self.horizons, center_win=self.center_win, hidden=36,
                epochs=self.epochs, batch_size=self.batch_size, lr=self.lr,
                max_train_chunks=self.max_train_chunks, seed=self.seed, device=self.device,
            )
            _, va_xc, va_uc = self.step2.fit(raw_segs)
            assert self.step2.splitter_ is not None
            self.splitter_ = self.step2.splitter_
        else:
            self.splitter_ = CausalStateSplitter(center_win=self.center_win).fit(raw_segs)
            va_xc, va_uc = [], []

        assert self.splitter_ is not None and self.splitter_.fallback_ is not None and self.splitter_.valid_cols_ is not None
        clean_cat = np.concatenate(
            [sanitize_carry_forward_f64(s, self.splitter_.fallback_, valid_cols=self.splitter_.valid_cols_)[0] for s in raw_segs],
            axis=0,
        )
        self.const_mask_ = self.splitter_.valid_cols_ & (np.std(clean_cat, axis=0) <= 1e-8)

        tr_xc, tr_uc = [], []
        chunk_min = max(self.horizons) + 64
        for seg in raw_segs:
            xc, uc, _ = self.splitter_.transform_centered_f64(seg)
            n_val_s = max(chunk_min + 16, int(0.15 * len(xc)))
            if len(xc) - n_val_s >= chunk_min + 32:
                tr_xc.append(xc[:-n_val_s])
                tr_uc.append(uc[:-n_val_s])
                if not self.fit_step2:
                    va_xc.append(xc[-n_val_s:])
                    va_uc.append(uc[-n_val_s:])
            else:
                tr_xc.append(xc)
                tr_uc.append(uc)
                if not self.fit_step2:
                    va_xc.append(xc)
                    va_uc.append(uc)

        tr_xc_s, tr_uc_s = [x[-65536:] for x in tr_xc], [u[-65536:] for u in tr_uc]
        va_xc_s, va_uc_s = [x[:32768] for x in va_xc], [u[:32768] for u in va_uc]
        x_tr_t, u_tr_t = self._build_chunks(tr_xc_s, tr_uc_s, self.max_train_chunks)
        x_va_t, u_va_t = self._build_chunks(va_xc_s, va_uc_s, max(64, self.max_train_chunks // 4))
        k_s, k_u, n_tr, n_va = int(tr_xc_s[0].shape[1]), int(tr_uc_s[0].shape[1]), len(x_tr_t), len(x_va_t)

        def _fit_arm(net: torch.nn.Module, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> tuple[float, float, int]:
            def _loss(is_tr: bool, idx: slice | torch.Tensor) -> torch.Tensor:
                xb = (x_tr_t if is_tr else x_va_t)[idx].to(self.device)
                ub = (u_tr_t if is_tr else u_va_t)[idx].to(self.device)
                return fn(xb, ub)
            return _train_early_stop(net, n_tr, n_va, _loss, epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device)

        # Arm 1: IncompStream_Trained (exact volume-preserving Gaussian NLL, zero penalty soup)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.incomp_net_ = IncompressibleStreamFlow(
            k_s, k_u, hidden=self.hidden, n_blocks=self.n_blocks,
            rank=self.rank, eta_max=self.eta_max, shear_scale=self.shear_scale,
        ).to(self.device)
        i_init, i_best, i_ep = _fit_arm(self.incomp_net_, lambda xb, ub: incompressible_nll_loss(self.incomp_net_(xb, ub)))

        # Arm 2: AdditiveNICE_StripPhys (equal-capacity coordinate-split NICE, exact same NLL)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.nice_net_ = AdditiveNICEFlow(k_s, k_u, hidden=self.hidden, n_blocks=self.n_blocks).to(self.device)
        n_init, n_best, n_ep = _fit_arm(self.nice_net_, lambda xb, ub: incompressible_nll_loss(self.nice_net_(xb, ub)))

        # Arms 3 & 4: Equal-width K_s unconstrained encoder (Trained vs Untrained snapshot)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.enc_trained_ = UnconstrainedPredictiveEncoder(k_s, k_u, hidden=self.hidden).to(self.device)
        self.enc_untrained_ = copy.deepcopy(self.enc_trained_).eval()
        e_init, e_best, e_ep = _fit_arm(self.enc_trained_, lambda xb, ub: unconstrained_pred_vicreg_loss(*self.enc_trained_(xb, ub)))

        self.metrics_fit_ = {
            "incomp_nll_init": i_init, "incomp_nll_best": i_best, "incomp_best_ep": float(i_ep),
            "nice_nll_init": n_init, "nice_nll_best": n_best, "nice_best_ep": float(n_ep),
            "enc_loss_init": e_init, "enc_loss_best": e_best, "enc_best_ep": float(e_ep),
        }

        z_inc_l, z_nic_l, r_etr_l, r_eun_l, xc_l = [], [], [], [], []
        for xc, uc in zip(va_xc_s, va_uc_s):
            zi, zn, ret, reu = self._eval_models_chunked(xc, uc)
            cut = min(self.center_win, len(xc) // 4)
            z_inc_l.append(zi[cut:])
            z_nic_l.append(zn[cut:])
            r_etr_l.append(ret[cut:])
            r_eun_l.append(reu[cut:])
            xc_l.append(xc[cut:])

        self.rms_incomp_ = np.maximum(np.sqrt(np.mean(np.concatenate(z_inc_l, axis=0) ** 2, axis=0)), 1e-4)
        self.rms_nice_ = np.maximum(np.sqrt(np.mean(np.concatenate(z_nic_l, axis=0) ** 2, axis=0)), 1e-4)
        self.rms_diag_ = np.maximum(np.sqrt(np.mean(np.concatenate(xc_l, axis=0) ** 2, axis=0)), 1e-4)
        self.enc_tr_prec_ = _fit_resolvent_head_f64(np.concatenate(r_etr_l, axis=0), self.enc_reg)
        self.enc_un_prec_ = _fit_resolvent_head_f64(np.concatenate(r_eun_l, axis=0), self.enc_reg)
        return self

    @torch.inference_mode()
    def _eval_models_chunked(
        self, xc: np.ndarray, uc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.incomp_net_ is not None and self.nice_net_ is not None
        assert self.enc_trained_ is not None and self.enc_untrained_ is not None
        for m in (self.incomp_net_, self.nice_net_, self.enc_trained_, self.enc_untrained_):
            m.eval()

        t_len, k_s = xc.shape
        z_inc = np.empty((t_len, k_s), dtype=np.float64)
        z_nic = np.empty((t_len, k_s), dtype=np.float64)
        r_etr = np.empty((t_len, k_s), dtype=np.float64)
        r_eun = np.empty((t_len, k_s), dtype=np.float64)

        pad_ctx, chunk, has_u = 24, 8192, uc.shape[1] > 0
        for c0 in range(0, t_len, chunk):
            c1 = min(t_len, c0 + chunk)
            p0 = max(0, c0 - pad_ctx)
            keep = c0 - p0
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            ub = torch.from_numpy(np.ascontiguousarray(uc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device) if has_u else None
            z_inc[c0:c1] = self.incomp_net_(xb, ub).squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            z_nic[c0:c1] = self.nice_net_(xb, ub).squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            zt, zt_hat = self.enc_trained_(xb, ub)
            r_etr[c0:c1] = (zt - zt_hat).squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            r_eun[c0:c1] = self.enc_untrained_.encode_spatial(xb).squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
        return z_inc, z_nic, r_etr, r_eun

    @staticmethod
    def _agg_max_z(arr: np.ndarray, rms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.abs(arr) / rms[None, :]
        return z.max(axis=1), z

    def score_all_arms(
        self, X: np.ndarray, *, return_per_sensor: bool = False
    ) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Score all 6 arms strictly causally with fail-closed ``ALARM_SENTINEL``."""
        assert self.splitter_ is not None and self.splitter_.fallback_ is not None
        assert self.rms_incomp_ is not None and self.rms_nice_ is not None and self.rms_diag_ is not None
        assert self.enc_tr_prec_ is not None and self.enc_un_prec_ is not None
        xc, uc, bad = self.splitter_.transform_centered_f64(X)
        x_clean, _ = sanitize_carry_forward_f64(X, self.splitter_.fallback_, valid_cols=self.splitter_.valid_cols_)
        s_const = self._const_step_score_f64(x_clean)
        z_inc, z_nic, r_etr, r_eun = self._eval_models_chunked(xc, uc)

        s_inc_raw, ps_inc = self._agg_max_z(z_inc, self.rms_incomp_)
        s_nic_raw, ps_nic = self._agg_max_z(z_nic, self.rms_nice_)
        z_diag = np.abs(xc) / self.rms_diag_[None, :]
        s_etr = _score_resolvent_head_f64(r_etr, *self.enc_tr_prec_)
        s_eun = _score_resolvent_head_f64(r_eun, *self.enc_un_prec_)

        if self.step2 is not None and self.step2.rms_ is not None:
            v0 = self.step2._linear_vel(xc, uc)
            r_s2 = trapezoidal_residuals_np(xc, v0 + self.step2.eval_velocity(xc), self.horizons)
            z_s2 = np.abs(r_s2) / self.step2.rms_[None, :, :]
            s_s2 = z_s2.max(axis=(1, 2))
        else:
            s_s2 = np.zeros(len(xc), dtype=np.float64)

        arms: dict[str, np.ndarray] = {
            "IncompStream_Trained": np.maximum(s_inc_raw, s_const),
            "AdditiveNICE_StripPhys": np.maximum(s_nic_raw, s_const),
            "UnconstrainedEnc_Trained": s_etr,
            "UnconstrainedEnc_Untrained": s_eun,
            "Classical_DiagZ_0NN": np.maximum(z_diag.max(axis=1), s_const),
            "UnconstrainedConv_ResOnly": s_s2,
        }
        if bool(np.any(bad)):
            for k in arms:
                arms[k] = np.where(bad, ALARM_SENTINEL, arms[k])
        if not return_per_sensor:
            return arms

        k_tot = x_clean.shape[1]
        per_sensor: dict[str, np.ndarray] = {}
        for name, ps_s in (("IncompStream_Trained", ps_inc), ("AdditiveNICE_StripPhys", ps_nic), ("Classical_DiagZ_0NN", z_diag)):
            full_ps = np.zeros((len(xc), k_tot), dtype=np.float64)
            full_ps[:, self.splitter_.state_idx_] = ps_s
            if self.const_mask_ is not None and bool(np.any(self.const_mask_)):
                c_cols = x_clean[:, self.const_mask_]
                full_ps[:, self.const_mask_] = np.abs(c_cols - c_cols[0:1, :]) / self.const_sd_floor
            per_sensor[name] = full_ps
        return arms, per_sensor
