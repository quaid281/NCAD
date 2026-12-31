"""9-Arm Proposal 1 v3 Probe Suite (Helmholtz-Decoupled Dilatation Continuity + Bulk Barotropic Energy).

Evaluates all 9 arms on a single shared float64 CausalStateSplitter and Step-2 linear anchor:
  1. BrenierDilat_Coupled:                   Monotone dilatation continuity W_2^2 + bulk RMS-norm barotropic max
  2. BrenierDilat_TotalEnergy:               Additive total fluid energy E = z_kinetic + z_barotropic (zero weights)
  3. BrenierDilat_KineticOnly:               Pure monotone Lagrangian W_2^2 + dynamic dilatation transport
  4. BrenierDilat_BaroOnly:                  Bulk scale-free equilibrium barotropic Helmholtz free energy alone
  5. UnconstrainedQuantileConv_StripPhys:    Equal-capacity linear parcel velocity dQ/dt = v (zero monotonicity)
  6. UnconstrainedMomentConv_StripPhys:      Equal-capacity non-fluid rolling [mean, std, min, max] Conv
  7. UnconstrainedConv_Plus_LogIQR_StripPhys: Step-2 UnconstrainedConv + scale-free generic |log IQR|
  8. MarginalFluid_W2_Baro_0NN:              Pure 0-NN marginal W_2^2 + bulk RMS-norm barotropic free energy
  9. UnconstrainedConv_ResOnly:              Step-2 winning unconstrained multi-horizon residual baseline
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch

from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, as_segments_f64
from src.models.quantile_fluid.lagrangian_ops import (
    DEFAULT_MASS_GRID,
    barotropic_free_energy_np,
    extract_quantile_fluid_f64,
    extract_rolling_moments_f64,
    propagate_dilatation_tau_np,
    reconstruct_brenier_quantiles_np,
)
from src.models.quantile_fluid.nets import (
    BrenierContinuityNet,
    UnconstrainedMomentNet,
    UnconstrainedQuantileNet,
    brenier_continuity_loss,
    trapezoidal_mse_loss,
)
from src.models.resolvent_ftle.backbone import AnchoredFlowBackbone, trapezoidal_residuals_np


def _train_module_early_stop(
    module: torch.nn.Module,
    n_tr: int,
    n_va: int,
    loss_fn: Callable[[bool, slice | torch.Tensor], torch.Tensor],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> float:
    """Generic clean early-stopping AdamW loop snapshotting best state_dict to host CPU."""
    if n_tr == 0 or n_va == 0:
        return 0.0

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
    best_v = v_init
    best_sd = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=1e-3)
    bs = min(batch_size, n_tr)
    for _ in range(epochs):
        module.train()
        perm = torch.randperm(n_tr)
        for b0 in range(0, n_tr, bs):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(True, perm[b0 : b0 + bs])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            opt.step()
        vl = _eval_val()
        if math.isfinite(vl) and vl < best_v * (1.0 - 1e-5):
            best_v = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    module.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    module.eval()
    return (v_init - best_v) / max(v_init, 1e-12)


class QuantileFluidProbeSuite:
    """Self-contained 9-arm Proposal 1 v2 probe suite on a shared float64 CausalStateSplitter."""

    ARM_NAMES: tuple[str, ...] = (
        "BrenierDilat_Coupled",
        "BrenierDilat_TotalEnergy",
        "BrenierDilat_KineticOnly",
        "BrenierDilat_BaroOnly",
        "UnconstrainedQuantileConv_StripPhys",
        "UnconstrainedMomentConv_StripPhys",
        "UnconstrainedConv_Plus_LogIQR_StripPhys",
        "MarginalFluid_W2_Baro_0NN",
        "UnconstrainedConv_ResOnly",
    )

    def __init__(
        self,
        *,
        fluid_win: int = 32,
        center_win: int = 64,
        horizons: tuple[int, ...] = (1, 8, 64),
        mass_grid: tuple[float, ...] = DEFAULT_MASS_GRID,
        alpha_baro: float = 0.10,
        hidden: int = 48,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 2e-3,
        max_train_chunks: int = 1536,
        seed: int = 42,
        device: torch.device | str | None = None,
    ) -> None:
        self.fluid_win = int(fluid_win)
        self.center_win = int(center_win)
        self.horizons = tuple(int(h) for h in horizons)
        self.mass_grid = tuple(float(u) for u in mass_grid)
        self.alpha_baro = float(alpha_baro)
        self.hidden = int(hidden)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.max_train_chunks = int(max_train_chunks)
        self.seed = int(seed)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.step2 = AnchoredFlowBackbone(
            horizons=self.horizons,
            center_win=self.center_win,
            hidden=36,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            max_train_chunks=self.max_train_chunks,
            seed=self.seed,
            device=self.device,
        )
        self.brenier_net_: BrenierContinuityNet | None = None
        self.strip_qnet_: UnconstrainedQuantileNet | None = None
        self.strip_mnet_: UnconstrainedMomentNet | None = None

        self.tau_eq_tot_: np.ndarray | None = None
        self.tau_floor_: np.ndarray | None = None
        self.tau_int_floor_: np.ndarray | None = None
        self.cont_fluid_mask_: np.ndarray | None = None
        self.mu_log_spread_: np.ndarray | None = None
        self.mu_log_std_: np.ndarray | None = None
        self.med_log_iqr_: np.ndarray | None = None
        self.std_log_iqr_: np.ndarray | None = None

        self.rms_: dict[str, np.ndarray] = {}
        self.stats_: dict[str, tuple[float, float]] = {}
        self.brenier_val_gain_: float = 0.0
        self.strip_q_val_gain_: float = 0.0
        self.strip_m_val_gain_: float = 0.0

    def _build_fluid_feat(self, xc: np.ndarray, q: np.ndarray, tau: np.ndarray) -> np.ndarray:
        assert self.tau_floor_ is not None and self.mu_log_spread_ is not None
        q_med = q[:, :, q.shape[-1] // 2]
        log_sp = np.log(np.sum(tau, axis=-1) + self.tau_floor_[None, :]) - self.mu_log_spread_[None, :]
        return np.ascontiguousarray(np.concatenate([xc, q_med, np.clip(log_sp, -6.0, 6.0)], axis=1), dtype=np.float32)

    def _build_moment_feat(self, xc: np.ndarray, mom: np.ndarray) -> np.ndarray:
        assert self.tau_floor_ is not None and self.mu_log_std_ is not None
        log_sd = np.log(mom[:, :, 1].astype(np.float64) + self.tau_floor_[None, :]) - self.mu_log_std_[None, :]
        return np.ascontiguousarray(np.concatenate([xc, mom[:, :, 0], np.clip(log_sd, -6.0, 6.0)], axis=1), dtype=np.float32)

    def _build_chunks(self, segs: dict[str, list[np.ndarray]], max_chunks: int) -> dict[str, torch.Tensor]:
        chunk_len = max(self.horizons) + 64
        keys = list(segs.keys())
        buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        n_seg = len(segs["x"])
        per_seg = max(8, max_chunks // max(1, n_seg))
        for i in range(n_seg):
            t_len = len(segs["x"][i])
            w0 = min(self.center_win + self.fluid_win, t_len // 4)
            usable = t_len - w0 - chunk_len
            if usable <= 0:
                if t_len >= chunk_len:
                    for k in keys:
                        buckets[k].append(segs[k][i][-chunk_len:])
                continue
            starts = np.linspace(w0, t_len - chunk_len, min(per_seg, usable + 1), dtype=int)
            for st_i in starts:
                sl = slice(st_i, st_i + chunk_len)
                for k in keys:
                    buckets[k].append(segs[k][i][sl])
        return {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in buckets.items()}

    @staticmethod
    def _fit_upper_stat(vals: np.ndarray) -> tuple[float, float]:
        med = float(np.median(vals))
        span = float(max(np.quantile(vals, 0.99) - med, np.std(vals), 1e-4))
        return med, span

    def _z_up(self, x: np.ndarray, key: str) -> np.ndarray:
        m, s = self.stats_[key]
        return (x - m) / s

    def fit(self, X_fit: np.ndarray | Sequence[np.ndarray]) -> "QuantileFluidProbeSuite":
        raw_segs = as_segments_f64(X_fit)
        _, va_xc, va_uc = self.step2.fit(raw_segs)
        assert self.step2.splitter_ is not None

        tr_xc, tr_uc = [], []
        chunk_min = max(self.horizons) + 64
        for seg in raw_segs:
            xc, uc, _ = self.step2.splitter_.transform_centered_f64(seg)
            n_val_s = max(chunk_min + 16, int(0.15 * len(xc)))
            if len(xc) - n_val_s >= chunk_min + 32:
                tr_xc.append(xc[:-n_val_s])
                tr_uc.append(uc[:-n_val_s])
            else:
                tr_xc.append(xc)
                tr_uc.append(uc)

        tr_xc_s = [x[-65536:] for x in tr_xc]
        tr_uc_s = [u[-65536:] for u in tr_uc]
        va_xc_s = [x[:32768] for x in va_xc]
        va_uc_s = [u[:32768] for u in va_uc]

        tr_q, tr_tau, tr_mom = [], [], []
        for x in tr_xc_s:
            q, tau = extract_quantile_fluid_f64(x, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device)
            tr_q.append(q)
            tr_tau.append(tau)
            tr_mom.append(extract_rolling_moments_f64(x, win=self.fluid_win, device=self.device))
        va_q, va_tau, va_mom = [], [], []
        for x in va_xc_s:
            q, tau = extract_quantile_fluid_f64(x, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device)
            va_q.append(q)
            va_tau.append(tau)
            va_mom.append(extract_rolling_moments_f64(x, win=self.fluid_win, device=self.device))

        # Scale-free continuous fluid mask (zero arbitrary 1e-3 magic cutoff! Binary flat switches have exact 0.0)
        w0 = self.center_win + self.fluid_win
        tau_cat = np.concatenate([t[min(w0, len(t) // 4) :] for t in tr_tau], axis=0)
        mom_cat = np.concatenate([m[min(w0, len(m) // 4) :] for m in tr_mom], axis=0)
        tot_cat = np.sum(tau_cat, axis=-1)
        med_tot = np.median(tot_cat, axis=0)
        n_int = tau_cat.shape[-1]
        self.cont_fluid_mask_ = med_tot > 1e-12
        self.tau_floor_ = np.maximum(0.05 * med_tot, 1e-8)
        self.tau_int_floor_ = np.maximum(0.05 * med_tot / float(n_int), 1e-8)
        self.tau_eq_tot_ = np.maximum(med_tot, self.tau_floor_)
        self.mu_log_spread_ = np.mean(np.log(tot_cat + self.tau_floor_[None, :]), axis=0)
        self.mu_log_std_ = np.mean(np.log(mom_cat[:, :, 1].astype(np.float64) + self.tau_floor_[None, :]), axis=0)

        # Scale-free generic IQR stats for fair StripPhys LogIQR control
        iqr_cat = np.sum(tau_cat[:, :, 2:6], axis=-1)
        log_iqr_cat = np.log(iqr_cat + self.tau_floor_[None, :])
        self.med_log_iqr_ = np.median(log_iqr_cat, axis=0)
        self.std_log_iqr_ = np.maximum(np.std(log_iqr_cat, axis=0), 0.1)

        tr_v0 = [self.step2._linear_vel(x, u) for x, u in zip(tr_xc_s, tr_uc_s)]
        va_v0 = [self.step2._linear_vel(x, u) for x, u in zip(va_xc_s, va_uc_s)]
        tr_ft = [self._build_fluid_feat(x, q, tau) for x, q, tau in zip(tr_xc_s, tr_q, tr_tau)]
        va_ft = [self._build_fluid_feat(x, q, tau) for x, q, tau in zip(va_xc_s, va_q, va_tau)]
        tr_mf = [self._build_moment_feat(x, m) for x, m in zip(tr_xc_s, tr_mom)]
        va_mf = [self._build_moment_feat(x, m) for x, m in zip(va_xc_s, va_mom)]

        ch_tr = {
            k: v.to(self.device)
            for k, v in self._build_chunks(
                {"x": tr_xc_s, "v0": tr_v0, "ft": tr_ft, "mf": tr_mf, "q": tr_q, "tau": tr_tau, "mom": tr_mom},
                self.max_train_chunks,
            ).items()
        }
        ch_va = {
            k: v.to(self.device)
            for k, v in self._build_chunks(
                {"x": va_xc_s, "v0": va_v0, "ft": va_ft, "mf": va_mf, "q": va_q, "tau": va_tau, "mom": va_mom},
                max(64, self.max_train_chunks // 4),
            ).items()
        }

        k_s, m_pts = tr_xc_s[0].shape[1], len(self.mass_grid)
        tau_fl_t = torch.tensor(self.tau_int_floor_, dtype=torch.float32, device=self.device).view(1, 1, k_s, 1)
        cont_t = torch.tensor(self.cont_fluid_mask_.astype(np.float32), device=self.device).view(1, 1, k_s, 1)

        # Train 1: BrenierContinuityNet (exact monotone Lagrangian dilatation continuity)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.brenier_net_ = BrenierContinuityNet(k_s, m_pts - 1, hidden=self.hidden).to(self.device)

        def _bren_loss(is_tr: bool, idx: slice | torch.Tensor) -> torch.Tensor:
            d = ch_tr if is_tr else ch_va
            assert self.brenier_net_ is not None
            xb = d["x"][idx]
            v0 = d["v0"][idx]
            gf, gm, th = self.brenier_net_(d["ft"][idx], xb)
            return brenier_continuity_loss(
                xb, v0, d["q"][idx], d["tau"][idx],
                gf, gm, th, tau_fl_t, cont_t, self.horizons, self.alpha_baro,
            )

        self.brenier_val_gain_ = _train_module_early_stop(
            self.brenier_net_, len(ch_tr["x"]), len(ch_va["x"]), _bren_loss,
            epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device,
        )

        # Train 2: UnconstrainedQuantileNet (linear dQ/dt = v, zero monotonicity / barotropic law)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.strip_qnet_ = UnconstrainedQuantileNet(k_s, m_pts, hidden=self.hidden).to(self.device)

        def _strip_q_loss(is_tr: bool, idx: slice | torch.Tensor) -> torch.Tensor:
            d = ch_tr if is_tr else ch_va
            assert self.strip_qnet_ is not None
            xb, v0, qb = d["x"][idx], d["v0"][idx], d["q"][idx]
            gf, gq = self.strip_qnet_(d["ft"][idx], xb)
            l_f = trapezoidal_mse_loss(xb, v0 + gf, self.horizons)
            l_q = trapezoidal_mse_loss(qb, v0.unsqueeze(-1) + gq, self.horizons)
            return 0.5 * (l_f + l_q)

        self.strip_q_val_gain_ = _train_module_early_stop(
            self.strip_qnet_, len(ch_tr["x"]), len(ch_va["x"]), _strip_q_loss,
            epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device,
        )

        # Train 3: UnconstrainedMomentNet (non-fluid rolling [mean, std, min, max] control)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.strip_mnet_ = UnconstrainedMomentNet(k_s, hidden=self.hidden).to(self.device)

        def _strip_m_loss(is_tr: bool, idx: slice | torch.Tensor) -> torch.Tensor:
            d = ch_tr if is_tr else ch_va
            assert self.strip_mnet_ is not None
            xb, v0, mb = d["x"][idx], d["v0"][idx], d["mom"][idx]
            gf, gm = self.strip_mnet_(d["mf"][idx], xb)
            l_f = trapezoidal_mse_loss(xb, v0 + gf, self.horizons)
            # Only mean/min/max share x-velocity anchor v0; std velocity anchored at 0
            v_anc = torch.stack([v0, torch.zeros_like(v0), v0, v0], dim=-1)
            l_m = trapezoidal_mse_loss(mb, v_anc + gm, self.horizons)
            return 0.5 * (l_f + l_m)

        self.strip_m_val_gain_ = _train_module_early_stop(
            self.strip_mnet_, len(ch_tr["x"]), len(ch_va["x"]), _strip_m_loss,
            epochs=self.epochs, batch_size=self.batch_size, lr=self.lr, device=self.device,
        )
        del ch_tr, ch_va

        self._fit_va_calibrations(va_xc_s, va_uc_s, va_q, va_tau, va_mom)
        return self

    @torch.inference_mode()
    def _eval_nets_chunked(
        self, xc: np.ndarray, q: np.ndarray, tau: np.ndarray, mom: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.brenier_net_ is not None and self.strip_qnet_ is not None and self.strip_mnet_ is not None
        t_len, k_s, m_pts = q.shape
        ft = self._build_fluid_feat(xc, q, tau)
        mf = self._build_moment_feat(xc, mom)

        bf = np.empty((t_len, k_s), dtype=np.float64)
        bm = np.empty((t_len, k_s), dtype=np.float64)
        bth = np.empty((t_len, k_s, m_pts - 1), dtype=np.float32)
        sf = np.empty((t_len, k_s), dtype=np.float64)
        sq = np.empty((t_len, k_s, m_pts), dtype=np.float32)
        mf_v = np.empty((t_len, k_s), dtype=np.float64)
        mm_v = np.empty((t_len, k_s, 4), dtype=np.float32)

        pad_ctx, chunk = 24, 8192
        for c0 in range(0, t_len, chunk):
            c1 = min(t_len, c0 + chunk)
            p0 = max(0, c0 - pad_ctx)
            keep = c0 - p0
            fb = torch.from_numpy(np.ascontiguousarray(ft[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            mb = torch.from_numpy(np.ascontiguousarray(mf[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            xb = torch.from_numpy(np.ascontiguousarray(xc[p0:c1], dtype=np.float32)).unsqueeze(0).to(self.device)
            gf, gm, th = self.brenier_net_(fb, xb)
            sgf, sgq = self.strip_qnet_(fb, xb)
            mgf, mgm = self.strip_mnet_(mb, xb)
            bf[c0:c1] = gf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            bm[c0:c1] = gm.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            bth[c0:c1] = th.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
            sf[c0:c1] = sgf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            sq[c0:c1] = sgq.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
            mf_v[c0:c1] = mgf.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float64)
            mm_v[c0:c1] = mgm.squeeze(0)[keep:].detach().cpu().numpy().astype(np.float32)
        return bf, bm, bth, sf, sq, mf_v, mm_v

    def _raw_components(
        self, xc: np.ndarray, uc: np.ndarray, q: np.ndarray, tau: np.ndarray, mom: np.ndarray
    ) -> dict[str, np.ndarray]:
        assert self.tau_eq_tot_ is not None and self.tau_floor_ is not None and self.cont_fluid_mask_ is not None
        assert self.med_log_iqr_ is not None and self.std_log_iqr_ is not None

        t_len, k_s, m_pts = q.shape
        v0 = self.step2._linear_vel(xc, uc)
        r_s2 = trapezoidal_residuals_np(xc, v0 + self.step2.eval_velocity(xc), self.horizons)
        bf, bm, bth, sf, sq, mf_v, mm_v = self._eval_nets_chunked(xc, q, tau, mom)

        # 1. Exact Lagrangian Brenier Continuity residuals (front + monotone W_2^2 + dynamic dilatation)
        r_bf = trapezoidal_residuals_np(xc, v0 + bf, self.horizons)
        q_med_obs = q[:, :, m_pts // 2]
        v_med = v0 + bm
        trap_m = np.zeros_like(v_med)
        if t_len > 1:
            trap_m[1:] = np.cumsum(0.5 * (v_med[:-1] + v_med[1:]), axis=0)
        int_th = np.zeros_like(bth, dtype=np.float32)
        if t_len > 1:
            int_th[1:] = np.cumsum(bth[:-1], axis=0)

        q32 = q.astype(np.float32, copy=False)
        tau32 = tau.astype(np.float32, copy=False)
        assert self.tau_int_floor_ is not None
        fl32 = self.tau_int_floor_.astype(np.float32)[None, :, None]
        w2_bren = np.zeros((t_len, k_s, len(self.horizons)), dtype=np.float64)
        for j, h in enumerate(self.horizons):
            if t_len > h:
                q_med_hat = (q_med_obs[:-h] + (trap_m[h:] - trap_m[:-h])).astype(np.float32)
                tau_hat = propagate_dilatation_tau_np(tau32[:-h], int_th[h:] - int_th[:-h], fl32)
                q_hat = reconstruct_brenier_quantiles_np(q_med_hat, tau_hat)
                diff = q32[h:] - q_hat
                w2_bren[h:, :, j] = np.sqrt(np.mean(diff * diff, axis=-1, dtype=np.float64) + 1e-12)

        # 2. Bulk scale-free equilibrium barotropic Helmholtz free energy (per-channel RMS-normalized in score_all_arms)
        c_mask = self.cont_fluid_mask_.astype(np.float64)
        if bool(np.any(self.cont_fluid_mask_)):
            tot_tau = np.sum(tau, axis=-1)
            baro_ch = barotropic_free_energy_np(tot_tau, self.tau_eq_tot_[None, :], self.tau_floor_[None, :]) * c_mask[None, :]
            iqr = np.sum(tau[:, :, 2:6], axis=-1)
            z_iqr = (np.abs(np.log(iqr + self.tau_floor_[None, :]) - self.med_log_iqr_[None, :]) / self.std_log_iqr_[None, :]) * c_mask[None, :]
            log_iqr = z_iqr.max(axis=1)
        else:
            baro_ch = np.zeros((t_len, k_s), dtype=np.float64)
            log_iqr = np.zeros(t_len, dtype=np.float64)

        # 3. Strip-the-Physics #1: UnconstrainedQuantileNet
        r_sf = trapezoidal_residuals_np(xc, v0 + sf, self.horizons)
        v_qt = v0.astype(np.float32)[:, :, None] + sq
        trap_q = np.zeros_like(v_qt)
        if t_len > 1:
            trap_q[1:] = np.cumsum(0.5 * (v_qt[:-1] + v_qt[1:]), axis=0)
        q_strip = np.zeros((t_len, k_s, len(self.horizons)), dtype=np.float64)
        for j, h in enumerate(self.horizons):
            if t_len > h:
                rq = (q32[h:] - q32[:-h]) - (trap_q[h:] - trap_q[:-h])
                q_strip[h:, :, j] = np.sqrt(np.mean(rq * rq, axis=-1, dtype=np.float64) + 1e-12)

        # 4. Strip-the-Physics #2: UnconstrainedMomentNet (rolling [mean, std, min, max])
        r_mf = trapezoidal_residuals_np(xc, v0 + mf_v, self.horizons)
        v0_32 = v0.astype(np.float32)
        v_mt = np.stack([v0_32, np.zeros_like(v0_32), v0_32, v0_32], axis=-1) + mm_v
        trap_mm = np.zeros_like(v_mt)
        if t_len > 1:
            trap_mm[1:] = np.cumsum(0.5 * (v_mt[:-1] + v_mt[1:]), axis=0)
        m_strip = np.zeros((t_len, k_s, len(self.horizons)), dtype=np.float64)
        for j, h in enumerate(self.horizons):
            if t_len > h:
                rm = (mom[h:] - mom[:-h]) - (trap_mm[h:] - trap_mm[:-h])
                m_strip[h:, :, j] = np.sqrt(np.mean(rm * rm, axis=-1, dtype=np.float64) + 1e-12)

        # 5. Classical 0-NN Marginal Fluid W_2^2 displacement
        m0_w2 = np.zeros((t_len, k_s, len(self.horizons)), dtype=np.float64)
        for j, h in enumerate(self.horizons):
            if t_len > h:
                dq = q32[h:] - q32[:-h]
                m0_w2[h:, :, j] = np.sqrt(np.mean(dq * dq, axis=-1, dtype=np.float64) + 1e-12)

        return {
            "r_s2": r_s2, "r_bf": r_bf, "w2_bren": w2_bren, "baro_ch": baro_ch,
            "r_sf": r_sf, "q_strip": q_strip, "r_mf": r_mf, "m_strip": m_strip,
            "m0_w2": m0_w2, "log_iqr": log_iqr,
        }

    @staticmethod
    def _agg_norm(arr: np.ndarray, rms: np.ndarray) -> np.ndarray:
        return (np.abs(arr) / rms[None, :, :]).max(axis=(1, 2))

    @staticmethod
    def _agg_norm_1d(arr: np.ndarray, rms: np.ndarray) -> np.ndarray:
        return (np.abs(arr) / rms[None, :]).max(axis=1)

    def _fit_va_calibrations(
        self,
        va_xc: list[np.ndarray],
        va_uc: list[np.ndarray],
        va_q: list[np.ndarray],
        va_tau: list[np.ndarray],
        va_mom: list[np.ndarray],
    ) -> None:
        w0 = max(self.horizons) + self.center_win
        comps = [self._raw_components(x, u, q, t, m) for x, u, q, t, m in zip(va_xc, va_uc, va_q, va_tau, va_mom)]

        def _cat(key: str) -> np.ndarray:
            return np.concatenate([c[key][min(w0, len(c[key]) // 4) :] for c in comps], axis=0)

        for k in ("r_bf", "w2_bren", "baro_ch", "r_sf", "q_strip", "r_mf", "m_strip", "m0_w2"):
            self.rms_[k] = np.maximum(np.sqrt(np.mean(_cat(k) ** 2, axis=0)), 1e-4)

        has_cont = bool(np.any(self.cont_fluid_mask_)) if self.cont_fluid_mask_ is not None else False
        if has_cont and self.cont_fluid_mask_ is not None:
            # Data-derived median floor prevents finite-sample low-RMS channels from amplifying background kurtosis
            med_baro_rms = max(float(np.median(self.rms_["baro_ch"][self.cont_fluid_mask_])), 1e-4)
            self.rms_["baro_ch"] = np.maximum(self.rms_["baro_ch"], med_baro_rms)

        assert self.step2.rms_ is not None
        s_s2 = self._agg_norm(_cat("r_s2"), self.step2.rms_)
        s_bk = np.maximum(self._agg_norm(_cat("r_bf"), self.rms_["r_bf"]), self._agg_norm(_cat("w2_bren"), self.rms_["w2_bren"]))
        s_m0 = self._agg_norm(_cat("m0_w2"), self.rms_["m0_w2"])
        b_va = _cat("baro_ch")
        s_be = self._agg_norm_1d(b_va, self.rms_["baro_ch"]) if has_cont else np.zeros(len(b_va), dtype=np.float64)

        self.stats_["s2"] = self._fit_upper_stat(s_s2)
        self.stats_["bren_k"] = self._fit_upper_stat(s_bk)
        self.stats_["m0_k"] = self._fit_upper_stat(s_m0)
        self.stats_["baro_eq"] = self._fit_upper_stat(s_be)
        self.stats_["log_iqr"] = self._fit_upper_stat(_cat("log_iqr"))

    def score_all_arms(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Score all 9 arms strictly causally in ONE pass, with fail-closed ALARM_SENTINEL."""
        assert self.step2.splitter_ is not None and self.step2.rms_ is not None
        xc, uc, bad = self.step2.splitter_.transform_centered_f64(X)
        q, tau = extract_quantile_fluid_f64(xc, win=self.fluid_win, mass_grid=self.mass_grid, device=self.device)
        mom = extract_rolling_moments_f64(xc, win=self.fluid_win, device=self.device)
        c = self._raw_components(xc, uc, q, tau, mom)

        has_cont = bool(np.any(self.cont_fluid_mask_)) if self.cont_fluid_mask_ is not None else False
        s_s2 = self._agg_norm(c["r_s2"], self.step2.rms_)
        s_bk = np.maximum(self._agg_norm(c["r_bf"], self.rms_["r_bf"]), self._agg_norm(c["w2_bren"], self.rms_["w2_bren"]))
        s_sq = np.maximum(self._agg_norm(c["r_sf"], self.rms_["r_sf"]), self._agg_norm(c["q_strip"], self.rms_["q_strip"]))
        s_sm = np.maximum(self._agg_norm(c["r_mf"], self.rms_["r_mf"]), self._agg_norm(c["m_strip"], self.rms_["m_strip"]))
        s_m0 = self._agg_norm(c["m0_w2"], self.rms_["m0_w2"])
        s_be = self._agg_norm_1d(c["baro_ch"], self.rms_["baro_ch"]) if has_cont else np.zeros(len(s_bk), dtype=np.float64)

        z_s2 = self._z_up(s_s2, "s2")
        z_bk = self._z_up(s_bk, "bren_k")
        z_be = self._z_up(s_be, "baro_eq")
        z_m0 = self._z_up(s_m0, "m0_k")
        z_iqr = self._z_up(c["log_iqr"], "log_iqr")

        arms: dict[str, np.ndarray] = {
            "BrenierDilat_Coupled": np.maximum(z_bk, z_be) if has_cont else z_bk,
            "BrenierDilat_TotalEnergy": (np.maximum(z_bk, 0.0) + np.maximum(z_be, 0.0)) if has_cont else z_bk,
            "BrenierDilat_KineticOnly": s_bk,
            "BrenierDilat_BaroOnly": z_be,
            "UnconstrainedQuantileConv_StripPhys": s_sq,
            "UnconstrainedMomentConv_StripPhys": s_sm,
            "UnconstrainedConv_Plus_LogIQR_StripPhys": np.maximum(z_s2, z_iqr) if has_cont else z_s2,
            "MarginalFluid_W2_Baro_0NN": np.maximum(z_m0, z_be) if has_cont else z_m0,
            "UnconstrainedConv_ResOnly": s_s2,
        }
        if bool(np.any(bad)):
            for k in arms:
                arms[k] = np.where(bad, ALARM_SENTINEL, arms[k])
        return arms
