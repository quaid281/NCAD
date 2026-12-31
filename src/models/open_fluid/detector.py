"""Unified strictly causal Open-Fluid Detector sharing one pipeline across all arms.

Pipeline (strictly causal, float64 preprocessing, 1 loss term, 1 tail-matched post-hoc stage):
  1. Fit ``ViscoelasticFrontend`` (multi-scale Maxwell or boxcar) strictly on ``X_fit``,
     identifying permanently dead NaN columns and continuous fluctuating thermal-bath channels.
  2. Chronological 85/15 split inside ``X_fit`` (zero calibration/test leakage) for host-CPU
     best-epoch checkpointing.
  3. Train with 1 single physical objective: multi-horizon fluctuating GLE / 2nd-FDT NLL over
     ``H = (1, 8, 64)`` (for ``crouzeix_mz_fdt`` / ``hetero_conv``), multi-horizon balance MSE
     (for ``mse_conv``), or discrete Boltzmann H-functional (for ``bgk_permanence`` / ``cat_binned_conv``).
  4. Score strictly causally via:
     - Unsmoothed multi-horizon FDT hot shock (H=1, 8, 64 -> crisp bursts + sustained drifts),
     - Continuous-bath cold collapse (EMA of orthogonal kinetic energy ratio strictly on
       continuous active channels -> freezes/drifts with zero false alarms on binary bits),
     fused via exact ``X_fit``-val 99th-percentile tail matching (zero magic constants).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn

from src.models.open_fluid.bgk_kinetic import BGKPermanenceField
from src.models.open_fluid.controls import (
    HeteroscedasticConvControl,
    UnconstrainedMSEConvControl,
    build_matched_bgk_control_hidden,
    build_matched_crouzeix_controls,
    count_params,
)
from src.models.open_fluid.crouzeix_mz import CrouzeixMZFDTField
from src.models.open_fluid.visco_frontend import ALARM_SENTINEL, ViscoelasticFrontend, as_segments_f64

VALID_MODES: tuple[str, ...] = (
    "crouzeix_mz_fdt",
    "hetero_conv",
    "bgk_permanence",
    "cat_binned_conv",
    "mse_conv",
    "zero_pred_maxwell",
)


def _causal_ema_1d(arr: np.ndarray, beta: float, init_val: float) -> np.ndarray:
    """Fast vectorized causal EMA along axis 0 initialized at ``init_val``."""
    if len(arr) == 0:
        return arr.copy()
    a = 1.0 - float(beta)
    shifted = arr.astype(np.float64) - float(init_val)
    out = lfilter(np.array([float(beta)], dtype=np.float64), np.array([1.0, -a], dtype=np.float64), shifted, axis=0)
    return out + float(init_val)


def _multi_horizon_ratio_np(
    resid: np.ndarray,
    temp: np.ndarray | None,
    horizons: tuple[int, ...],
    v_nom: np.ndarray | None = None,
) -> np.ndarray:
    """Return unsmoothed multi-horizon balance magnitudes ``[T, K, |H|]`` in float64.

    When ``temp`` is provided, computes exact 2nd-FDT NLL surprise
    ``sqrt(max(R^(h)^2 / V^(h) + max(0, log(V^(h) / V_nom^(h))), 0))`` so OOD variance
    inflation in ``V^(h)`` can NEVER hide a shock (strictly bounded below by ``1 + log(R^2 / V_nom)``),
    while preserving full heteroscedastic sharpness whenever ``V^(h) < V_nom^(h)``.
    When ``temp`` is None, computes ``|R^(h)|``.
    """
    t_len, k_ch = resid.shape
    r0 = resid.astype(np.float64, copy=True)
    if t_len > 0:
        r0[0] = 0.0
    cs_r = np.cumsum(r0, axis=0)
    if temp is not None:
        v0 = temp.astype(np.float64, copy=True)
        if t_len > 0:
            v0[0] = 0.0
        cs_v = np.cumsum(v0, axis=0)
    else:
        cs_v = None

    out = np.zeros((t_len, k_ch, len(horizons)), dtype=np.float64)
    for j, h in enumerate(horizons):
        if t_len <= h:
            continue
        r_h = cs_r[h:] - cs_r[:-h]
        if cs_v is not None:
            v_h = np.maximum(cs_v[h:] - cs_v[:-h], 1e-4)
            if v_nom is not None:
                vn = np.maximum(v_nom[None, :, j], 1e-4)
                # Guard against OOD variance inflation hiding shocks: combine NLL entropy + capped-V ratio
                v_eff = np.minimum(v_h, 2.0 * vn)
                nll_pos = (r_h * r_h) / v_eff + np.maximum(np.log(v_h / vn), 0.0)
                out[h:, :, j] = np.sqrt(np.maximum(nll_pos, 0.0))
            else:
                out[h:, :, j] = np.sqrt((r_h * r_h) / v_h)
        else:
            out[h:, :, j] = np.abs(r_h)
    return out


def _sample_chunks(
    stress_segs: list[np.ndarray],
    prim_segs: list[np.ndarray],
    chunk_len: int,
    max_chunks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically slice evenly spaced causal chunks ``[N, L, K, M]`` and ``[N, L, K]``."""
    s_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []
    total_avail = sum(max(0, len(p) - chunk_len + 1) for p in prim_segs)
    if total_avail <= 0:
        L = min(chunk_len, min(len(p) for p in prim_segs))
        for st, pr in zip(stress_segs, prim_segs):
            s_list.append(st[:L])
            p_list.append(pr[:L])
        return np.stack(s_list, axis=0), np.stack(p_list, axis=0)

    stride = max(1, total_avail // max(1, max_chunks))
    for st, pr in zip(stress_segs, prim_segs):
        n_pos = len(pr) - chunk_len + 1
        if n_pos <= 0:
            continue
        for start in range(0, n_pos, stride):
            s_list.append(st[start : start + chunk_len])
            p_list.append(pr[start : start + chunk_len])
            if len(s_list) >= max_chunks:
                break
        if len(s_list) >= max_chunks:
            break
    return np.stack(s_list, axis=0), np.stack(p_list, axis=0)


class OpenFluidDetector:
    """Canonical detector for Crouzeix-MZ-FDT, BGK-Permanence-AD, and Strip-the-Physics controls."""

    def __init__(
        self,
        mode: str = "crouzeix_mz_fdt",
        *,
        frontend_mode: str = "maxwell",
        taus: tuple[float, ...] = (4.0, 32.0, 256.0),
        boxcar_win: int = 64,
        horizons: tuple[int, ...] = (1, 8, 64),
        include_cold: bool = True,
        hidden: int = 48,
        rank: int = 8,
        chunk_len: int = 128,
        max_train_chunks: int = 1536,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 2.5e-3,
        ema_beta: float = 0.0625,
        seed: int = 42,
        device: torch.device | str | None = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_MODES}.")
        self.mode = str(mode)
        self.frontend_mode = str(frontend_mode)
        self.taus = tuple(float(t) for t in taus)
        self.boxcar_win = int(boxcar_win)
        self.horizons = tuple(int(h) for h in horizons)
        self.include_cold = bool(include_cold)
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.chunk_len = int(chunk_len)
        self.max_train_chunks = int(max_train_chunks)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.ema_beta = float(ema_beta)
        self.seed = int(seed)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.frontend_: ViscoelasticFrontend | None = None
        self.model_: nn.Module | None = None
        self.inc_scale_t_: torch.Tensor | None = None
        self.mh_rms_: np.ndarray | None = None  # [K, |H|]
        self.mh_v_nom_: np.ndarray | None = None  # [K, |H|]
        self.fdt_kin_scale_: np.ndarray | None = None  # [K]
        self.bgk_nom_eq_: np.ndarray | None = None  # [K, 5]
        self.hot_med_: float = 0.0
        self.hot_span_: float = 1.0
        self.cold_med_: float = 0.0
        self.cold_span_: float = 1.0
        self.val_loss_init_: float = float("nan")
        self.val_loss_best_: float = float("nan")
        self.best_epoch_: int = 0

    @property
    def n_params(self) -> int:
        return 0 if self.model_ is None else count_params(self.model_)

    def _build_model(self, k_ch: int, n_scales: int) -> nn.Module | None:
        if self.mode == "zero_pred_maxwell":
            return None
        if self.mode == "crouzeix_mz_fdt":
            return CrouzeixMZFDTField(
                k_ch, n_scales=n_scales, hidden=self.hidden, rank=self.rank, horizons=self.horizons
            )
        if self.mode in ("hetero_conv", "mse_conv"):
            ref = CrouzeixMZFDTField(
                k_ch, n_scales=n_scales, hidden=self.hidden, rank=self.rank, horizons=self.horizons
            )
            h_het, h_mse = build_matched_crouzeix_controls(k_ch, n_scales, ref)
            if self.mode == "hetero_conv":
                return HeteroscedasticConvControl(k_ch, n_scales=n_scales, hidden=h_het, horizons=self.horizons)
            return UnconstrainedMSEConvControl(k_ch, n_scales=n_scales, hidden=h_mse, horizons=self.horizons)
        if self.mode == "bgk_permanence":
            return BGKPermanenceField(k_ch, n_scales=n_scales, hidden=self.hidden, use_mrt=True)
        ref_bgk = BGKPermanenceField(k_ch, n_scales=n_scales, hidden=self.hidden, use_mrt=True)
        h_cat = build_matched_bgk_control_hidden(k_ch, n_scales, ref_bgk)
        return BGKPermanenceField(k_ch, n_scales=n_scales, hidden=h_cat, use_mrt=False)

    def _forward_model(self, st_t: torch.Tensor, pr_t: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self.model_ is not None
        if self.mode in ("bgk_permanence", "cat_binned_conv"):
            assert self.inc_scale_t_ is not None
            return self.model_(st_t, pr_t, self.inc_scale_t_)
        return self.model_(st_t, pr_t)

    def _eval_chunks_loss(self, st_np: np.ndarray, pr_np: np.ndarray) -> float:
        assert self.model_ is not None
        self.model_.eval()
        tot, cnt = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(pr_np), self.batch_size):
                sb = torch.from_numpy(st_np[i : i + self.batch_size]).to(self.device, non_blocking=True)
                pb = torch.from_numpy(pr_np[i : i + self.batch_size]).to(self.device, non_blocking=True)
                loss = self.model_.compute_loss(self._forward_model(sb, pb))
                b = len(pb)
                tot += float(loss.detach().item()) * b
                cnt += b
        return tot / max(cnt, 1)

    def _forward_full_stream(self, st_f32: np.ndarray, pr_f32: np.ndarray) -> dict[str, np.ndarray]:
        """Run causal overlapping-slice forward pass on a full stream without VRAM spikes."""
        t_len, k_ch = pr_f32.shape
        if self.mode == "zero_pred_maxwell":
            dx = np.zeros((t_len, k_ch), dtype=np.float64)
            if t_len > 1:
                dx[1:] = pr_f32[1:].astype(np.float64) - pr_f32[:-1].astype(np.float64)
            return {"resid": dx}

        assert self.model_ is not None
        self.model_.eval()
        slice_len = 16384
        overlap = 64
        if self.mode in ("crouzeix_mz_fdt", "hetero_conv"):
            resid = np.zeros((t_len, k_ch), dtype=np.float64)
            temp = np.ones((t_len, k_ch), dtype=np.float64)
            eta_kin = np.ones((t_len, k_ch), dtype=np.float64)
            with torch.inference_mode():
                start = 0
                while start < t_len:
                    ctx_start = max(0, start - overlap)
                    end = min(t_len, start + slice_len)
                    sb = torch.from_numpy(st_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                    pb = torch.from_numpy(pr_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                    res = self._forward_model(sb, pb)
                    keep = start - ctx_start
                    r_c = res["resid"][0].detach().cpu().numpy().astype(np.float64)
                    t_c = res["temp"][0].detach().cpu().numpy().astype(np.float64)
                    dx_o = res["dx_obs"][0].detach().cpu().numpy().astype(np.float64)
                    dx_p = res["dx_pred"][0].detach().cpu().numpy().astype(np.float64)
                    e_k = (dx_o * dx_o) / np.maximum(dx_p * dx_p + t_c, 1e-6)
                    resid[start:end] = r_c[keep:]
                    temp[start:end] = t_c[keep:]
                    eta_kin[start:end] = e_k[keep:]
                    start = end
            return {"resid": resid, "temp": temp, "eta_kin": eta_kin}

        if self.mode in ("bgk_permanence", "cat_binned_conv"):
            f_obs = np.zeros((t_len, k_ch, 5), dtype=np.float64)
            f_post = np.zeros((t_len, k_ch, 5), dtype=np.float64)
            e_tail = np.zeros((t_len, k_ch), dtype=np.float64)
            with torch.inference_mode():
                start = 0
                while start < t_len:
                    ctx_start = max(0, start - overlap)
                    end = min(t_len, start + slice_len)
                    sb = torch.from_numpy(st_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                    pb = torch.from_numpy(pr_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                    res = self._forward_model(sb, pb)
                    keep = start - ctx_start
                    f_obs[start:end] = res["f_obs"][0].detach().cpu().numpy().astype(np.float64)[keep:]
                    f_post[start:end] = res["f_post"][0].detach().cpu().numpy().astype(np.float64)[keep:]
                    e_tail[start:end] = res["e_tail"][0].detach().cpu().numpy().astype(np.float64)[keep:]
                    start = end
            return {"f_obs": f_obs, "f_post": f_post, "e_tail": e_tail}

        # mse_conv
        resid = np.zeros((t_len, k_ch), dtype=np.float64)
        with torch.inference_mode():
            start = 0
            while start < t_len:
                ctx_start = max(0, start - overlap)
                end = min(t_len, start + slice_len)
                sb = torch.from_numpy(st_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                pb = torch.from_numpy(pr_f32[ctx_start:end]).unsqueeze(0).to(self.device, non_blocking=True)
                res = self._forward_model(sb, pb)
                keep = start - ctx_start
                resid[start:end] = res["resid"][0].detach().cpu().numpy().astype(np.float64)[keep:]
                start = end
        return {"resid": resid}

    def _compute_hot_and_cold(self, out: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(s_hot [T], s_cold [T], per_sensor [T, K])`` strictly causally."""
        assert self.frontend_ is not None
        valid = self.frontend_.valid_col_mask_
        cont = self.frontend_.cont_bath_mask_
        assert valid is not None and cont is not None

        if self.mode in ("bgk_permanence", "cat_binned_conv"):
            f_obs, f_post, e_tail = out["f_obs"], out["f_post"], out["e_tail"]
            t_len, k_ch, _ = f_obs.shape
            f_o_flat = f_obs.reshape(t_len, k_ch * 5)
            f_p_flat = f_post.reshape(t_len, k_ch * 5)
            init_f = self.bgk_nom_eq_.reshape(1, k_ch * 5) if self.bgk_nom_eq_ is not None else f_p_flat[0:1]
            a = 1.0 - float(self.ema_beta)
            b_arr = np.array([float(self.ema_beta)], dtype=np.float64)
            a_arr = np.array([1.0, -a], dtype=np.float64)
            bar_fo = (lfilter(b_arr, a_arr, f_o_flat - init_f, axis=0) + init_f).reshape(t_len, k_ch, 5)
            bar_fp = (lfilter(b_arr, a_arr, f_p_flat - init_f, axis=0) + init_f).reshape(t_len, k_ch, 5)
            bar_fo = np.clip(bar_fo, 1e-7, 1.0)
            bar_fo /= np.sum(bar_fo, axis=-1, keepdims=True)
            bar_fp = np.clip(bar_fp, 1e-7, 1.0)
            bar_fp /= np.sum(bar_fp, axis=-1, keepdims=True)
            kl_dyn = np.maximum(np.sum(bar_fo * (np.log(bar_fo) - np.log(bar_fp)), axis=-1), 0.0)
            tail = np.maximum(e_tail, _causal_ema_1d(e_tail, 0.125, init_val=0.0))
            if self.bgk_nom_eq_ is not None:
                f_nom = np.clip(self.bgk_nom_eq_[None, :, :], 1e-7, 1.0)
                kl_nom = np.maximum(np.sum(bar_fo * (np.log(bar_fo) - np.log(f_nom)), axis=-1), 0.0)
                per_s = 0.5 * (kl_dyn + kl_nom) + tail
            else:
                per_s = kl_dyn + tail
            if not bool(np.all(valid)):
                per_s[:, ~valid] = 0.0
            s_hot = np.maximum(np.max(per_s, axis=1), np.sqrt(np.mean(per_s * per_s, axis=1)))
            return s_hot, np.zeros_like(s_hot), per_s

        # Multi-horizon unsmoothed hot balance shock (exact Step-2 structure, H=(1, 8, 64))
        temp = out.get("temp", None)
        mh = _multi_horizon_ratio_np(out["resid"], temp, self.horizons, v_nom=self.mh_v_nom_)  # [T, K, |H|]
        rms = self.mh_rms_ if self.mh_rms_ is not None else np.ones((mh.shape[1], mh.shape[2]), dtype=np.float64)
        z_mh = mh / rms[None, :, :]
        if not bool(np.all(valid)):
            z_mh[:, ~valid, :] = 0.0
        per_sensor = np.maximum(np.max(z_mh, axis=2), np.sqrt(np.mean(z_mh * z_mh, axis=2)))
        s_hot = np.maximum(np.max(z_mh, axis=(1, 2)), np.sqrt(np.mean(z_mh * z_mh, axis=(1, 2))))

        # Cold thermal-bath collapse STRICTLY on continuous fluctuating channels (zero false alarms on binary bits!)
        if self.mode in ("crouzeix_mz_fdt", "hetero_conv") and self.include_cold and bool(np.any(cont)):
            ks = self.fdt_kin_scale_ if self.fdt_kin_scale_ is not None else np.ones(mh.shape[1], dtype=np.float64)
            ek_cont = out["eta_kin"][:, cont] / ks[None, cont]
            bar_k = np.clip(_causal_ema_1d(ek_cont, self.ema_beta, init_val=1.0), 1e-4, 1e6)
            cold_ch = np.maximum(-np.log(np.minimum(bar_k, 1.0)), 0.0)
            s_cold = np.mean(cold_ch, axis=1)
        else:
            s_cold = np.zeros_like(s_hot)
        return s_hot, s_cold, per_sensor

    def fit(self, X: np.ndarray | Sequence[np.ndarray]) -> "OpenFluidDetector":
        segs = as_segments_f64(X)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.frontend_ = ViscoelasticFrontend(
            mode=self.frontend_mode, taus=self.taus, boxcar_win=self.boxcar_win
        ).fit(segs)
        k_ch = self.frontend_.k_channels_
        n_scales = self.frontend_.n_scales_
        assert self.frontend_.inc_scale_ is not None
        self.inc_scale_t_ = torch.tensor(self.frontend_.inc_scale_, dtype=torch.float32, device=self.device)

        tr_st, tr_pr, va_st, va_pr = [], [], [], []
        min_va = max(self.horizons) + 64
        for s in segs:
            st, pr, _ = self.frontend_.transform(s)
            n = len(pr)
            n_va = max(min_va, int(n * 0.15))
            split = n - n_va
            if split >= min_va and n_va >= min_va:
                tr_st.append(st[:split])
                tr_pr.append(pr[:split])
                va_st.append(st[split:])
                va_pr.append(pr[split:])
            else:
                tr_st.append(st)
                tr_pr.append(pr)
                va_st.append(st)
                va_pr.append(pr)

        self.model_ = self._build_model(k_ch, n_scales)
        if self.model_ is not None:
            self.model_.to(self.device)
            eff_chunk = min(self.chunk_len, min(len(p) for p in tr_pr))
            st_tr_c, pr_tr_c = _sample_chunks(tr_st, tr_pr, eff_chunk, self.max_train_chunks)
            st_va_c, pr_va_c = _sample_chunks(va_st, va_pr, min(eff_chunk, min(len(p) for p in va_pr)), 256)

            self.val_loss_init_ = self._eval_chunks_loss(st_va_c, pr_va_c)
            best_val = self.val_loss_init_
            best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
            self.best_epoch_ = 0

            opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
            rng = np.random.default_rng(self.seed)
            n_tr = len(pr_tr_c)

            for ep in range(1, self.epochs + 1):
                self.model_.train()
                perm = rng.permutation(n_tr)
                for i in range(0, n_tr, self.batch_size):
                    idx = perm[i : i + self.batch_size]
                    sb = torch.from_numpy(st_tr_c[idx]).to(self.device, non_blocking=True)
                    pb = torch.from_numpy(pr_tr_c[idx]).to(self.device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    loss = self.model_.compute_loss(self._forward_model(sb, pb))
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 2.0)
                        opt.step()
                sched.step()
                v_loss = self._eval_chunks_loss(st_va_c, pr_va_c)
                if np.isfinite(v_loss) and v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    self.best_epoch_ = ep

            self.val_loss_best_ = float(best_val)
            self.model_.load_state_dict(best_state)
            self.model_.to(self.device).eval()

        # Fit strictly in-fit multi-horizon RMS and cold kinetic scales on held-out va_st/va_pr
        va_outs = [self._forward_full_stream(st[:32768], pr[:32768]) for st, pr in zip(va_st, va_pr)]
        max_h = max(self.horizons)
        w_skip = min(max_h + 8, max(1, min(len(p) for p in va_pr) - 16))

        if self.mode in ("bgk_permanence", "cat_binned_conv"):
            fo_cat = np.concatenate([o["f_obs"][max(1, w_skip) :] for o in va_outs], axis=0)
            nom = np.clip(np.mean(fo_cat, axis=0), 1e-4, 1.0)
            self.bgk_nom_eq_ = nom / np.sum(nom, axis=-1, keepdims=True)
        else:
            # First fit nominal integrated bath variance V_nom^(h) per channel & horizon on X_fit-val
            if self.mode in ("crouzeix_mz_fdt", "hetero_conv"):
                v_nom = np.ones((k_ch, len(self.horizons)), dtype=np.float64)
                for j, h in enumerate(self.horizons):
                    v_vals = []
                    for o in va_outs:
                        if len(o["temp"]) > h + 8:
                            v0 = o["temp"].astype(np.float64, copy=True)
                            v0[0] = 0.0
                            cs_v = np.cumsum(v0, axis=0)
                            v_h = np.maximum(cs_v[h:] - cs_v[:-h], 1e-4)
                            v_vals.append(v_h[8:] if len(v_h) > 16 else v_h)
                    if v_vals:
                        v_nom[:, j] = np.maximum(np.median(np.concatenate(v_vals, axis=0), axis=0), 1e-4)
                self.mh_v_nom_ = v_nom

            # Compute per-horizon RMS strictly over valid post-warmup indices t >= h + 8 (never include 0-padded prefix!)
            mh_rms = np.ones((k_ch, len(self.horizons)), dtype=np.float64)
            mh_per_seg = [
                _multi_horizon_ratio_np(o["resid"], o.get("temp", None), self.horizons, v_nom=self.mh_v_nom_)
                for o in va_outs
            ]
            for j, h in enumerate(self.horizons):
                vals_j = [m[h + 8 :, :, j] for m in mh_per_seg if len(m) > h + 16]
                if not vals_j:
                    vals_j = [m[h:, :, j] for m in mh_per_seg if len(m) > h]
                if vals_j:
                    cat_j = np.concatenate(vals_j, axis=0)
                    mh_rms[:, j] = np.maximum(np.sqrt(np.mean(cat_j * cat_j, axis=0)), 1e-4)
            self.mh_rms_ = mh_rms
            if self.mode in ("crouzeix_mz_fdt", "hetero_conv"):
                ek_cat = np.concatenate([o["eta_kin"][max(1, w_skip) :] for o in va_outs], axis=0)
                self.fdt_kin_scale_ = np.maximum(np.mean(ek_cat, axis=0), 1e-4)

        # Fit exact empirical 99th-percentile tail-matching scales strictly on post-warmup X_fit-val
        hot_va, cold_va = [], []
        for o in va_outs:
            sh, sc, _ = self._compute_hot_and_cold(o)
            skip_s = max_h + 8 if len(sh) > max_h + 24 else max(1, len(sh) // 4)
            hot_va.append(sh[skip_s:])
            cold_va.append(sc[skip_s:])
        h_cat = np.concatenate(hot_va, axis=0)
        c_cat = np.concatenate(cold_va, axis=0)
        self.hot_med_ = float(np.median(h_cat))
        self.hot_span_ = float(max(np.quantile(h_cat, 0.99) - self.hot_med_, np.std(h_cat), 1e-4))
        self.cold_med_ = float(np.median(c_cat))
        self.cold_span_ = float(max(np.quantile(c_cat, 0.99) - self.cold_med_, np.std(c_cat), 1e-4))
        return self

    def score_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return strictly causal tail-matched score, per-sensor matrix, hot/cold traces, and bad_mask."""
        assert self.frontend_ is not None
        st_f32, pr_f32, bad_mask = self.frontend_.transform(X)
        out = self._forward_full_stream(st_f32, pr_f32)
        s_hot, s_cold, per_sensor = self._compute_hot_and_cold(out)
        z_hot = (s_hot - self.hot_med_) / self.hot_span_
        cont = self.frontend_.cont_bath_mask_
        if self.mode in ("crouzeix_mz_fdt", "hetero_conv") and self.include_cold and cont is not None and bool(np.any(cont)):
            z_cold = (s_cold - self.cold_med_) / self.cold_span_
            score = np.maximum(z_hot, z_cold)
        else:
            z_cold = np.zeros_like(z_hot)
            score = z_hot.copy()
        if bool(np.any(bad_mask)):
            score = np.where(bad_mask, ALARM_SENTINEL, score)
            per_sensor = np.where(bad_mask[:, None], ALARM_SENTINEL, per_sensor)
        return {
            "score": score,
            "state_per_sensor": per_sensor,
            "z_hot": z_hot,
            "z_cold": z_cold,
            "bad_mask": bad_mask,
        }

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.score_components(X)["score"]
