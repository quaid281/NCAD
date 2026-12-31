"""6-Arm Unified Multi-Horizon Incompressible Quantile Flow Suite (Option A).

Evaluates all 6 matched arms on a single shared float64 ``CausalStateSplitter`` and
Step-2 linear Stokes anchor ``(A0, B0, c0)`` across ``H=(1,8,64)``:
  1. ``IncompQuantile_MH``         : Unified multi-horizon Q_t(u) continuity + Cauchy-Stokes det J == 1 flow
  2. ``AdditiveNICE_Quantile_MH``  : Strip-the-Physics #1: multi-horizon Q_t(u) + axis-aligned NICE det J == 1
  3. ``IncompRaw_MH``              : Ablation #2: multi-horizon Cauchy-Stokes det J == 1 on Eulerian x_t ONLY
  4. ``UnconstrainedQuantileConv`` : Phase 1 3-seed winner: multi-horizon Q_t(u) WITHOUT det J == 1 flow
  5. ``UnconstrainedMomentConv``   : Non-fluid rolling [mean, std, min, max] multi-horizon control
  6. ``UnconstrainedConv_ResOnly`` : Step-2 baseline via ``AnchoredFlowBackbone``
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from src.models.incompressible_flow.mh_operators import (
    MultiHorizonAdditiveNICEFlow,
    MultiHorizonIncompFlow,
    explicit_euler_residuals_np,
    multi_horizon_incomp_nll_loss,
)
from src.models.incompressible_flow.suite import _train_early_stop
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64, sanitize_carry_forward_f64
from src.models.quantile_fluid.lagrangian_ops import (
    DEFAULT_MASS_GRID,
    extract_quantile_fluid_f64,
    extract_rolling_moments_f64,
)
from src.models.quantile_fluid.nets import UnconstrainedMomentNet, UnconstrainedQuantileNet, trapezoidal_mse_loss
from src.models.resolvent_ftle.backbone import AnchoredFlowBackbone, trapezoidal_residuals_np


def _trapezoidal_l2_np(obs: np.ndarray, vel: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    """Multi-horizon trapezoidal residual RMS over the trailing parcel/moment axis -> ``[T, K, |H|]``."""
    t_len, k_s = obs.shape[:2]
    trap = np.zeros_like(vel, dtype=np.float32)
    if t_len > 1:
        trap[1:] = np.cumsum(0.5 * (vel[:-1] + vel[1:]), axis=0)
    out = np.zeros((t_len, k_s, len(horizons)), dtype=np.float64)
    for j, h in enumerate(horizons):
        if t_len > h:
            r = (obs[h:] - obs[:-h]) - (trap[h:] - trap[:-h])
            out[h:, :, j] = np.sqrt(np.mean(r * r, axis=-1, dtype=np.float64) + 1e-12)
    return out


class IncompQuantileMHSuite:
    """Self-contained 6-arm unified Option A suite on a shared float64 CausalStateSplitter."""

    ARM_NAMES: tuple[str, ...] = (
        "IncompQuantile_MH",
        "AdditiveNICE_Quantile_MH",
        "IncompRaw_MH",
        "UnconstrainedQuantileConv",
        "UnconstrainedMomentConv",
        "UnconstrainedConv_ResOnly",
    )

    def __init__(
        self,
        *,
        fluid_win: int = 32,
        center_win: int = 64,
        horizons: tuple[int, ...] = (1, 8, 64),
        mass_grid: tuple[float, ...] = DEFAULT_MASS_GRID,
        flow_hidden: int = 36,
        ctrl_hidden: int = 48,
        n_blocks: int = 2,
        rank: int = 8,
        eta_max: float = 1.5,
        shear_scale: float = 0.5,
        const_sd_floor: float = 1e-2,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 2e-3,
        max_train_chunks: int = 1536,
        seed: int = 42,
        device: torch.device | str | None = None,
    ) -> None:
        self.fluid_win, self.center_win = int(fluid_win), int(center_win)
        self.horizons = tuple(int(h) for h in horizons)
        self.mass_grid = tuple(float(u) for u in mass_grid)
        self.flow_hidden, self.ctrl_hidden = int(flow_hidden), int(ctrl_hidden)
        self.n_blocks, self.rank = int(n_blocks), int(rank)
        self.eta_max, self.shear_scale, self.const_sd_floor = float(eta_max), float(shear_scale), float(const_sd_floor)
        self.epochs, self.batch_size, self.lr = int(epochs), int(batch_size), float(lr)
        self.max_train_chunks, self.seed = int(max_train_chunks), int(seed)
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.step2 = AnchoredFlowBackbone(
            horizons=self.horizons, center_win=self.center_win, hidden=36, epochs=self.epochs,
            batch_size=self.batch_size, lr=self.lr, max_train_chunks=self.max_train_chunks, seed=self.seed, device=self.device,
        )
        self.const_mask_: np.ndarray | None = None
        self.tau_floor_: np.ndarray | None = None
        self.mu_log_spread_: np.ndarray | None = None
        self.mu_log_std_: np.ndarray | None = None
        self.incomp_q_net_: MultiHorizonIncompFlow | None = None
        self.nice_q_net_: MultiHorizonAdditiveNICEFlow | None = None
        self.incomp_raw_net_: MultiHorizonIncompFlow | None = None
        self.strip_q_net_: UnconstrainedQuantileNet | None = None
        self.strip_m_net_: UnconstrainedMomentNet | None = None
        self.rms_: dict[str, np.ndarray] = {}
        self.metrics_fit_: dict[str, float] = {}

    @property
    def arm_param_counts(self) -> dict[str, int]:
        def _cnt(m: torch.nn.Module | None) -> int:
            return 0 if m is None else int(sum(p.numel() for p in m.parameters()))

        return {
            "IncompQuantile_MH": _cnt(self.incomp_q_net_),
            "AdditiveNICE_Quantile_MH": _cnt(self.nice_q_net_),
            "IncompRaw_MH": _cnt(self.incomp_raw_net_),
            "UnconstrainedQuantileConv": _cnt(self.strip_q_net_),
            "UnconstrainedMomentConv": _cnt(self.strip_m_net_),
            "UnconstrainedConv_ResOnly": self.step2.n_nl_params,
        }

    def _build_fluid_feat(self, xc: np.ndarray, q: np.ndarray, tau: np.ndarray) -> np.ndarray:
        assert self.tau_floor_ is not None and self.mu_log_spread_ is not None
        log_sp = np.log(np.sum(tau, axis=-1) + self.tau_floor_[None, :]) - self.mu_log_spread_[None, :]
        return np.ascontiguousarray(np.concatenate([xc, q[:, :, q.shape[-1] // 2], np.clip(log_sp, -6.0, 6.0)], axis=1), dtype=np.float32)

    def _build_moment_feat(self, xc: np.ndarray, mom: np.ndarray) -> np.ndarray:
        assert self.tau_floor_ is not None and self.mu_log_std_ is not None
        log_sd = np.log(mom[:, :, 1].astype(np.float64) + self.tau_floor_[None, :]) - self.mu_log_std_[None, :]
        return np.ascontiguousarray(np.concatenate([xc, mom[:, :, 0], np.clip(log_sd, -6.0, 6.0)], axis=1), dtype=np.float32)

    def _build_chunks(self, segs: dict[str, list[np.ndarray]], max_chunks: int) -> dict[str, torch.Tensor]:
        chunk_len = max(self.horizons) + 64
        keys = list(segs.keys())
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        per_seg = max(8, max_chunks // max(1, len(segs["x"])))
        for i, x_seg in enumerate(segs["x"]):
            t_len = len(x_seg)
            w0 = min(self.center_win + self.fluid_win, t_len // 4)
            usable = t_len - w0 - chunk_len
            if usable <= 0:
                if t_len >= chunk_len:
                    for k in keys:
                        buckets[k].append(segs[k][i][-chunk_len:])
                continue
            for st_i in np.linspace(w0, t_len - chunk_len, min(per_seg, usable + 1), dtype=int):
                sl = slice(st_i, st_i + chunk_len)
                for k in keys:
                    buckets[k].append(segs[k][i][sl])
        return {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in buckets.items()}

    def _const_step_score_f64(self, x_clean: np.ndarray) -> np.ndarray:
        if self.const_mask_ is None or not bool(np.any(self.const_mask_)):
            return np.zeros(len(x_clean), dtype=np.float64)
        c_cols = x_clean[:, self.const_mask_]
        return np.max(np.abs(c_cols - c_cols[0:1, :]), axis=1) / self.const_sd_floor

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> "IncompQuantileMHSuite":
        raw_segs = as_segments_f64(X_fit)
        _, va_xc, va_uc = self.step2.fit(raw_segs)
        sp = self.step2.splitter_
        assert sp is not None and sp.fallback_ is not None and sp.valid_cols_ is not None

        clean_cat = np.concatenate(
            [sanitize_carry_forward_f64(s, sp.fallback_, valid_cols=sp.valid_cols_)[0] for s in raw_segs], axis=0
        )
        self.const_mask_ = sp.valid_cols_ & (np.std(clean_cat, axis=0) <= 1e-8)

        tr_xc, tr_uc = [], []
        chunk_min = max(self.horizons) + 64
        for seg in raw_segs:
            xc, uc, _ = sp.transform_centered_f64(seg)
            n_val_s = max(chunk_min + 16, int(0.15 * len(xc)))
            cut = -n_val_s if (len(xc) - n_val_s >= chunk_min + 32) else len(xc)
            tr_xc.append(xc[:cut])
            tr_uc.append(uc[:cut])

        tr_xc_s, tr_uc_s = [x[-65536:] for x in tr_xc], [u[-65536:] for u in tr_uc]
        va_xc_s, va_uc_s = [x[:32768] for x in va_xc], [u[:32768] for u in va_uc]
        tr_qt = [extract_quantile_fluid_f64(x, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device) for x in tr_xc_s]
        va_qt = [extract_quantile_fluid_f64(x, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device) for x in va_xc_s]
        tr_q, tr_tau = [p[0] for p in tr_qt], [p[1] for p in tr_qt]
        va_q, va_tau = [p[0] for p in va_qt], [p[1] for p in va_qt]
        tr_mom = [extract_rolling_moments_f64(x, win=self.fluid_win, device=self.device) for x in tr_xc_s]
        va_mom = [extract_rolling_moments_f64(x, win=self.fluid_win, device=self.device) for x in va_xc_s]

        w0 = self.center_win + self.fluid_win
        tot_cat = np.sum(np.concatenate([t[min(w0, len(t) // 4) :] for t in tr_tau], axis=0), axis=-1)
        mom_cat = np.concatenate([m[min(w0, len(m) // 4) :] for m in tr_mom], axis=0)
        self.tau_floor_ = np.maximum(0.05 * np.median(tot_cat, axis=0), 1e-8)
        self.mu_log_spread_ = np.mean(np.log(tot_cat + self.tau_floor_[None, :]), axis=0)
        self.mu_log_std_ = np.mean(np.log(mom_cat[:, :, 1].astype(np.float64) + self.tau_floor_[None, :]), axis=0)

        tr_v0 = [self.step2._linear_vel(x, u) for x, u in zip(tr_xc_s, tr_uc_s)]
        va_v0 = [self.step2._linear_vel(x, u) for x, u in zip(va_xc_s, va_uc_s)]
        tr_ft = [self._build_fluid_feat(x, q, t) for x, q, t in zip(tr_xc_s, tr_q, tr_tau)]
        va_ft = [self._build_fluid_feat(x, q, t) for x, q, t in zip(va_xc_s, va_q, va_tau)]
        tr_mf = [self._build_moment_feat(x, m) for x, m in zip(tr_xc_s, tr_mom)]
        va_mf = [self._build_moment_feat(x, m) for x, m in zip(va_xc_s, va_mom)]

        ch_tr = self._build_chunks({"x": tr_xc_s, "v0": tr_v0, "ft": tr_ft, "mf": tr_mf, "q": tr_q, "mom": tr_mom}, self.max_train_chunks)
        ch_va = self._build_chunks({"x": va_xc_s, "v0": va_v0, "ft": va_ft, "mf": va_mf, "q": va_q, "mom": va_mom}, max(64, self.max_train_chunks // 4))
        k_s, m_pts, n_tr, n_va = int(tr_xc_s[0].shape[1]), len(self.mass_grid), len(ch_tr["x"]), len(ch_va["x"])

        def _train(net: torch.nn.Module, fn: Callable[[dict[str, torch.Tensor], slice | torch.Tensor], torch.Tensor]) -> tuple[float, float, int]:
            return _train_early_stop(
                net, n_tr, n_va, lambda is_tr, idx: fn(ch_tr if is_tr else ch_va, idx),
                epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device,
            )

        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.incomp_q_net_ = MultiHorizonIncompFlow(
            3 * k_s, k_s, m_pts, hidden=self.flow_hidden, n_blocks=self.n_blocks,
            rank=self.rank, eta_max=self.eta_max, shear_scale=self.shear_scale,
        ).to(self.device)
        iq_i, iq_b, iq_e = _train(
            self.incomp_q_net_,
            lambda d, idx: multi_horizon_incomp_nll_loss(
                self.incomp_q_net_, d["ft"][idx].to(self.device), d["x"][idx].to(self.device),
                d["v0"][idx].to(self.device), self.horizons, d["q"][idx].to(self.device),
            ),
        )

        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.nice_q_net_ = MultiHorizonAdditiveNICEFlow(3 * k_s, k_s, m_pts, hidden=self.flow_hidden, n_blocks=self.n_blocks).to(self.device)
        nq_i, nq_b, nq_e = _train(
            self.nice_q_net_,
            lambda d, idx: multi_horizon_incomp_nll_loss(
                self.nice_q_net_, d["ft"][idx].to(self.device), d["x"][idx].to(self.device),
                d["v0"][idx].to(self.device), self.horizons, d["q"][idx].to(self.device),
            ),
        )

        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.incomp_raw_net_ = MultiHorizonIncompFlow(
            k_s, k_s, 0, hidden=self.flow_hidden, n_blocks=self.n_blocks,
            rank=self.rank, eta_max=self.eta_max, shear_scale=self.shear_scale,
        ).to(self.device)
        ir_i, ir_b, ir_e = _train(
            self.incomp_raw_net_,
            lambda d, idx: multi_horizon_incomp_nll_loss(
                self.incomp_raw_net_, d["x"][idx].to(self.device), d["x"][idx].to(self.device),
                d["v0"][idx].to(self.device), self.horizons, None,
            ),
        )

        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.strip_q_net_ = UnconstrainedQuantileNet(k_s, m_pts, hidden=self.ctrl_hidden).to(self.device)
        sq_i, sq_b, sq_e = _train(self.strip_q_net_, self._strip_q_loss)

        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.strip_m_net_ = UnconstrainedMomentNet(k_s, hidden=self.ctrl_hidden).to(self.device)
        sm_i, sm_b, sm_e = _train(self.strip_m_net_, self._strip_m_loss)

        self.metrics_fit_ = {
            "incomp_q_nll_init": iq_i, "incomp_q_nll_best": iq_b, "incomp_q_ep": float(iq_e),
            "nice_q_nll_init": nq_i, "nice_q_nll_best": nq_b, "nice_q_ep": float(nq_e),
            "incomp_raw_nll_init": ir_i, "incomp_raw_nll_best": ir_b, "incomp_raw_ep": float(ir_e),
            "strip_q_init": sq_i, "strip_q_best": sq_b, "strip_q_ep": float(sq_e),
            "strip_m_init": sm_i, "strip_m_best": sm_b, "strip_m_ep": float(sm_e),
        }

        w_cut = max(self.horizons) + self.center_win
        comps = [self._raw_components(x, u, q, t, m) for x, u, q, t, m in zip(va_xc_s, va_uc_s, va_q, va_tau, va_mom)]
        for k in ("iq_f", "iq_q", "nq_f", "nq_q", "ir_f", "sq_f", "sq_q", "sm_f", "sm_m"):
            cat = np.concatenate([c[k][min(w_cut, len(c[k]) // 4) :] for c in comps], axis=0)
            self.rms_[k] = np.maximum(np.sqrt(np.mean(cat * cat, axis=0)), 1e-4)
        return self

    def _strip_q_loss(self, d: dict[str, torch.Tensor], idx: slice | torch.Tensor) -> torch.Tensor:
        assert self.strip_q_net_ is not None
        xb, v0, qb = d["x"][idx].to(self.device), d["v0"][idx].to(self.device), d["q"][idx].to(self.device)
        gf, gq = self.strip_q_net_(d["ft"][idx].to(self.device), xb)
        return 0.5 * (trapezoidal_mse_loss(xb, v0 + gf, self.horizons) + trapezoidal_mse_loss(qb, v0.unsqueeze(-1) + gq, self.horizons))

    def _strip_m_loss(self, d: dict[str, torch.Tensor], idx: slice | torch.Tensor) -> torch.Tensor:
        assert self.strip_m_net_ is not None
        xb, v0, mb = d["x"][idx].to(self.device), d["v0"][idx].to(self.device), d["mom"][idx].to(self.device)
        gf, gm = self.strip_m_net_(d["mf"][idx].to(self.device), xb)
        v_anc = torch.stack([v0, torch.zeros_like(v0), v0, v0], dim=-1)
        return 0.5 * (trapezoidal_mse_loss(xb, v0 + gf, self.horizons) + trapezoidal_mse_loss(mb, v_anc + gm, self.horizons))

    @torch.inference_mode()
    def _eval_flow_mh(
        self, model: MultiHorizonIncompFlow | MultiHorizonAdditiveNICEFlow,
        feat: np.ndarray, xc: np.ndarray, v0: np.ndarray, q: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Compute transformed multi-horizon residuals ``(z_front [T,K,|H|], w2_z [T,K,|H|]|None)``."""
        model.eval()
        t_len, k_s, n_h = xc.shape[0], xc.shape[1], len(self.horizons)
        m_pts = 0 if q is None else q.shape[-1]
        gf_all = np.empty((t_len, k_s), dtype=np.float64)
        gq_all = np.empty((t_len, k_s, m_pts), dtype=np.float64) if m_pts > 0 else None
        h_all = np.empty((t_len, model.hidden), dtype=np.float32)

        pad_ctx, chunk = 24, 8192
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            keep = c0 - p0
            fb = torch.from_numpy(np.ascontiguousarray(feat[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            gf, gq, hp = model.forward_trunk(fb, xb)
            gf_all[c0:c1] = gf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            if gq_all is not None and gq is not None:
                gq_all[c0:c1] = gq.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            h_all[c0:c1] = hp.squeeze(0)[keep:].detach().cpu().numpy()

        rf = explicit_euler_residuals_np(xc, v0 + gf_all, self.horizons)
        rq = explicit_euler_residuals_np(q, v0[:, :, None] + gq_all, self.horizons) if (q is not None and gq_all is not None) else None

        z_f_out = np.empty((t_len, k_s, n_h), dtype=np.float64)
        z_q_out = np.empty((t_len, k_s, n_h), dtype=np.float64) if rq is not None else None
        for c0 in range(0, t_len, chunk):
            c1 = min(t_len, c0 + chunk)
            rf_c = np.transpose(rf[c0:c1], (0, 2, 1))
            r_cat = np.concatenate([rf_c, np.transpose(rq[c0:c1], (0, 3, 2, 1)).reshape(c1 - c0, n_h * m_pts, k_s)], axis=1) if rq is not None else rf_c
            rt = torch.from_numpy(np.ascontiguousarray(r_cat, dtype=np.float32)).to(self.device)
            ht = torch.from_numpy(np.ascontiguousarray(h_all[c0:c1], dtype=np.float32)).to(self.device)
            zt = model.apply_flow_multi(rt, ht).detach().cpu().numpy().astype(np.float64)
            z_f_out[c0:c1] = np.transpose(zt[:, :n_h, :], (0, 2, 1))
            if z_q_out is not None:
                zq = zt[:, n_h:, :].reshape(c1 - c0, n_h, m_pts, k_s)
                z_q_out[c0:c1] = np.transpose(np.sqrt(np.mean(zq * zq, axis=2) + 1e-12), (0, 2, 1))
        return z_f_out, z_q_out

    @torch.inference_mode()
    def _eval_strip_nets(self, ft: np.ndarray, mf: np.ndarray, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.strip_q_net_ is not None and self.strip_m_net_ is not None
        self.strip_q_net_.eval(); self.strip_m_net_.eval()
        t_len, k_s, m_pts = len(xc), xc.shape[1], len(self.mass_grid)
        sf, sq = np.empty((t_len, k_s), dtype=np.float64), np.empty((t_len, k_s, m_pts), dtype=np.float32)
        mf_v, mm_v = np.empty((t_len, k_s), dtype=np.float64), np.empty((t_len, k_s, 4), dtype=np.float32)
        pad_ctx, chunk = 24, 8192
        for c0 in range(0, t_len, chunk):
            c1, p0 = min(t_len, c0 + chunk), max(0, c0 - pad_ctx)
            keep = c0 - p0
            fb = torch.from_numpy(np.ascontiguousarray(ft[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            mb = torch.from_numpy(np.ascontiguousarray(mf[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            sgf, sgq = self.strip_q_net_(fb, xb)
            mgf, mgm = self.strip_m_net_(mb, xb)
            sf[c0:c1] = sgf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            sq[c0:c1] = sgq.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
            mf_v[c0:c1] = mgf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            mm_v[c0:c1] = mgm.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
        return sf, sq, mf_v, mm_v

    def _raw_components(
        self, xc: np.ndarray, uc: np.ndarray, q: np.ndarray, tau: np.ndarray, mom: np.ndarray
    ) -> dict[str, np.ndarray]:
        assert self.incomp_q_net_ is not None and self.nice_q_net_ is not None and self.incomp_raw_net_ is not None
        v0 = self.step2._linear_vel(xc, uc)
        ft, mf = self._build_fluid_feat(xc, q, tau), self._build_moment_feat(xc, mom)
        iq_f, iq_q = self._eval_flow_mh(self.incomp_q_net_, ft, xc, v0, q)
        nq_f, nq_q = self._eval_flow_mh(self.nice_q_net_, ft, xc, v0, q)
        ir_f, _ = self._eval_flow_mh(self.incomp_raw_net_, xc, xc, v0, None)
        assert iq_q is not None and nq_q is not None

        r_s2 = trapezoidal_residuals_np(xc, v0 + self.step2.eval_velocity(xc), self.horizons)
        sf, sq, mf_v, mm_v = self._eval_strip_nets(ft, mf, xc)
        v0_32 = v0.astype(np.float32)
        sq_f = trapezoidal_residuals_np(xc, v0 + sf, self.horizons)
        sq_q = _trapezoidal_l2_np(q.astype(np.float32, copy=False), v0_32[:, :, None] + sq, self.horizons)
        sm_f = trapezoidal_residuals_np(xc, v0 + mf_v, self.horizons)
        sm_m = _trapezoidal_l2_np(mom, np.stack([v0_32, np.zeros_like(v0_32), v0_32, v0_32], axis=-1) + mm_v, self.horizons)
        return {"iq_f": iq_f, "iq_q": iq_q, "nq_f": nq_f, "nq_q": nq_q, "ir_f": ir_f, "sq_f": sq_f, "sq_q": sq_q, "sm_f": sm_f, "sm_m": sm_m, "r_s2": r_s2}

    def score_all_arms(
        self, X: np.ndarray, *, return_per_sensor: bool = False
    ) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Score all 6 arms strictly causally with fail-closed ``ALARM_SENTINEL``."""
        sp = self.step2.splitter_
        assert sp is not None and sp.fallback_ is not None and self.step2.rms_ is not None
        xc, uc, bad = sp.transform_centered_f64(X)
        x_clean, _ = sanitize_carry_forward_f64(X, sp.fallback_, valid_cols=sp.valid_cols_)
        s_const = self._const_step_score_f64(x_clean)
        q, tau = extract_quantile_fluid_f64(xc, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device)
        mom = extract_rolling_moments_f64(xc, win=self.fluid_win, device=self.device)
        c = self._raw_components(xc, uc, q, tau, mom)

        def _ps(key: str, rms: np.ndarray) -> np.ndarray:
            return (np.abs(c[key]) / rms[None, :, :]).max(axis=2)

        ps_iq = np.maximum(_ps("iq_f", self.rms_["iq_f"]), _ps("iq_q", self.rms_["iq_q"]))
        ps_nq = np.maximum(_ps("nq_f", self.rms_["nq_f"]), _ps("nq_q", self.rms_["nq_q"]))
        ps_ir = _ps("ir_f", self.rms_["ir_f"])
        ps_sq = np.maximum(_ps("sq_f", self.rms_["sq_f"]), _ps("sq_q", self.rms_["sq_q"]))
        ps_sm = np.maximum(_ps("sm_f", self.rms_["sm_f"]), _ps("sm_m", self.rms_["sm_m"]))
        ps_s2 = _ps("r_s2", self.step2.rms_)

        arms: dict[str, np.ndarray] = {
            "IncompQuantile_MH": np.maximum(ps_iq.max(axis=1), s_const),
            "AdditiveNICE_Quantile_MH": np.maximum(ps_nq.max(axis=1), s_const),
            "IncompRaw_MH": np.maximum(ps_ir.max(axis=1), s_const),
            "UnconstrainedQuantileConv": ps_sq.max(axis=1),
            "UnconstrainedMomentConv": ps_sm.max(axis=1),
            "UnconstrainedConv_ResOnly": ps_s2.max(axis=1),
        }
        if bool(np.any(bad)):
            for k in arms:
                arms[k] = np.where(bad, ALARM_SENTINEL, arms[k])
        if not return_per_sensor:
            return arms

        k_tot = x_clean.shape[1]
        per_sensor: dict[str, np.ndarray] = {}
        for name, ps_s, add_c in (
            ("IncompQuantile_MH", ps_iq, True),
            ("AdditiveNICE_Quantile_MH", ps_nq, True),
            ("IncompRaw_MH", ps_ir, True),
            ("UnconstrainedQuantileConv", ps_sq, False),
            ("UnconstrainedConv_ResOnly", ps_s2, False),
        ):
            full_ps = np.zeros((len(xc), k_tot), dtype=np.float64)
            full_ps[:, sp.state_idx_] = ps_s
            if add_c and self.const_mask_ is not None and bool(np.any(self.const_mask_)):
                c_cols = x_clean[:, self.const_mask_]
                full_ps[:, self.const_mask_] = np.abs(c_cols - c_cols[0:1, :]) / self.const_sd_floor
            per_sensor[name] = full_ps
        return arms, per_sensor
