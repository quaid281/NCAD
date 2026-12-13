#!/usr/bin/env python3
"""Subset Ablation: Unified SSM+PEER Panel & Fluid-Mechanics Losses on Laminar-JEPA-Lite.

Evaluates on the 9-stream diverse subset (`reports/streams_taildiag_9.txt`) x 3 seeds:
  Experiment A (Zero Retraining, on Loss_Base_VICReg whitened residuals):
    1. RelTrans_Base          : RelationalTransitionDialPanel (clamped IIR + peer subtraction)
    2. SSM_Peer_Separate      : SelectiveSSMRelDialPanel (independent diagonal SSM -> peer subtraction)
    3. SSM_Peer_UnifiedGate   : Single peer-gated diagonal SSM (peer residual inside freeze gate only)
    4. SSM_Peer_UnifiedGateSub: Single peer-gated diagonal SSM + output-level peer subtraction
    5. SSM_Peer_Laplacian     : Coupled Graph-Laplacian SSM (peer diffusion + peer-gated freeze)

  Experiment B (Fluid-Mechanics Losses on LaminarJEPAModel):
    1. Loss_Base_VICReg       : Stock MSE + VICReg whitening defect
    2. Loss_Incomp_LogDet     : MSE + Burg/Stein incompressible volume preservation (tr(C) - logdet(C))
    3. Loss_Advection_Incomp  : Loss_Incomp_LogDet + Sobolev H1 cross-horizon velocity consistency
    4. Loss_TKE_Incomp        : Loss_Incomp_LogDet + scalar Turbulent Kinetic Energy (TKE) closure
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "tnnls_revision"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

from common_eval import atomic_write_csv
from scripts.run_laminar_paired_benchmarks import (
    C,
    CSMConfig,
    S,
    _split_nominal_dev_4block,
    _train_fixed_epochs,
    compute_metrics,
    event_stats,
    load_stream,
)
from src.models.laminar_jepa import LaminarJEPAModel, LaminarEncoder
from src.scoring.laminar_panel import aggregate_vector_stream
from src.scoring.laminar_panel import (
    aggregate_prefix_pd_stream,
    build_position_drift_dials,
)
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    SelectiveSSMRelDialPanel,
    fit_cross_dial_attention,
    scale_normalized_saliency_rms,
)


def _diagonal_ssm_scan(
    d64: np.ndarray,
    init_mu: np.ndarray,
    gate_thr: np.ndarray,
    gate_signal: np.ndarray,
    betas: tuple[float, ...] = (0.992, 0.999),
    gamma: float = 2.0,
) -> np.ndarray:
    """Vectorized / chunked associative affine diagonal SSM scan driven by `gate_signal`."""
    n_steps, n_dials = d64.shape
    if n_steps == 0:
        return np.empty_like(d64, dtype=np.float32)

    one_m_betas = np.array([1.0 - float(b) for b in betas], dtype=np.float64)
    excess = np.maximum(0.0, gate_signal - gate_thr[None, :])
    decay_gate = np.exp(np.clip(-float(gamma) * (excess ** 2), -50.0, 0.0))
    delta = one_m_betas[:, None, None] * decay_gate[None, :, :]
    a_seq = 1.0 - delta
    u_seq = delta * d64[None, :, :]

    h_states = np.repeat(init_mu[None, :], len(betas), axis=0)
    if n_steps <= 4096:
        h_mean = np.empty_like(d64)
        for t in range(n_steps):
            h_mean[t] = h_states.mean(axis=0)
            h_states = a_seq[:, t, :] * h_states + u_seq[:, t, :]
    else:
        chunk = 256
        h_mean = np.empty_like(d64)
        for s0 in range(0, n_steps, chunk):
            s1 = min(s0 + chunk, n_steps)
            a_blk = a_seq[:, s0:s1, :]
            u_blk = u_seq[:, s0:s1, :]
            m_len = s1 - s0
            a_cum = np.ones((len(betas), m_len + 1, n_dials), dtype=np.float64)
            u_cum = np.zeros((len(betas), m_len + 1, n_dials), dtype=np.float64)
            for k in range(m_len):
                a_cum[:, k + 1, :] = a_blk[:, k, :] * a_cum[:, k, :]
                u_cum[:, k + 1, :] = a_blk[:, k, :] * u_cum[:, k, :] + u_blk[:, k, :]
            blk_states = a_cum[:, :-1, :] * h_states[:, None, :] + u_cum[:, :-1, :]
            h_mean[s0:s1] = blk_states.mean(axis=0)
            h_states = a_cum[:, -1, :] * h_states + u_cum[:, -1, :]

    return np.maximum(0.0, d64 - (h_mean - init_mu[None, :])).astype(np.float32)


def _laplacian_ssm_scan(
    d64: np.ndarray,
    init_mu: np.ndarray,
    gate_thr: np.ndarray,
    gate_signal: np.ndarray,
    w_peer: np.ndarray,
    betas: tuple[float, ...] = (0.992, 0.999),
    gamma: float = 2.0,
    eta: float = 0.15,
) -> np.ndarray:
    """Peer-coupled Graph-Laplacian selective SSM: baseline diffuses toward peer consensus."""
    n_steps = len(d64)
    if n_steps == 0:
        return np.empty_like(d64, dtype=np.float32)
    one_m_betas = np.array([1.0 - float(b) for b in betas], dtype=np.float64)
    excess = np.maximum(0.0, gate_signal - gate_thr[None, :])
    decay_gate = np.exp(np.clip(-float(gamma) * (excess ** 2), -50.0, 0.0))
    delta = one_m_betas[:, None, None] * decay_gate[None, :, :]

    w_t = w_peer.T
    h_states = np.repeat(init_mu[None, :], len(betas), axis=0)
    h_mean = np.empty_like(d64)
    for t in range(n_steps):
        h_mean[t] = h_states.mean(axis=0)
        h_peer = h_states @ w_t
        h_states = h_states + delta[:, t, :] * ((d64[t][None, :] - h_states) + eta * (h_peer - h_states))
    return np.maximum(0.0, d64 - (h_mean - init_mu[None, :])).astype(np.float32)


class UnifiedPeerSSMPanel:
    """Single-component Peer-Gated or Graph-Laplacian Selective SSM Panel."""

    def __init__(
        self,
        mode: str = "unified_gate",
        betas: tuple[float, ...] = (0.992, 0.999),
        gamma: float = 2.0,
        gate_pct: float = 80.0,
        peer_weight: float = 0.5,
        eta: float = 0.15,
        mask_same_coord: bool = True,
        tau_s: float = 0.5,
        alpha: float = 0.5,
    ):
        self.mode = mode
        self.betas = tuple(float(b) for b in betas)
        self.gamma = float(gamma)
        self.gate_pct = float(gate_pct)
        self.peer_weight = float(peer_weight)
        self.eta = float(eta)
        self.mask_same_coord = bool(mask_same_coord)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.init_mu_: np.ndarray | None = None
        self.gate_thr_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "UnifiedPeerSSMPanel":
        a_d = build_position_drift_dials(ref_a_ew).astype(np.float64)
        b_d = build_position_drift_dials(ref_b_ew).astype(np.float64)
        init_mu = np.mean(b_d, axis=0)
        w_peer = fit_cross_dial_attention(np.concatenate([a_d, b_d], axis=0), mask_same_coord=self.mask_same_coord)
        peer_raw_b = np.maximum(0.0, b_d - self.peer_weight * (b_d @ w_peer.T))
        gate_thr = np.percentile(peer_raw_b, self.gate_pct, axis=0)

        self.init_mu_ = init_mu
        self.gate_thr_ = gate_thr
        self.w_peer_ = w_peer
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.gate_thr_ is not None and self.w_peer_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
        gate_sig = np.maximum(0.0, d - self.peer_weight * (d @ self.w_peer_.T))
        if self.mode == "laplacian":
            d_adj = _laplacian_ssm_scan(
                d, self.init_mu_, self.gate_thr_, gate_sig, self.w_peer_,
                betas=self.betas, gamma=self.gamma, eta=self.eta,
            ).astype(np.float64)
        else:
            d_adj = _diagonal_ssm_scan(
                d, self.init_mu_, self.gate_thr_, gate_sig, betas=self.betas, gamma=self.gamma,
            ).astype(np.float64)
            if self.mode == "unified_gate_sub":
                d_adj = np.maximum(0.0, d_adj - self.peer_weight * (d_adj @ self.w_peer_.T))
        return scale_normalized_saliency_rms(d_adj, tau_s=self.tau_s, alpha=self.alpha)


class FluidLossLaminarJEPA(LaminarJEPAModel):
    """Laminar-JEPA-Lite with parsimonious fluid-mechanics objective variants."""

    def __init__(self, context_encoder: torch.nn.Module, loss_mode: str = "base_vicreg", **kwargs):
        super().__init__(context_encoder, **kwargs)
        self.loss_mode = loss_mode

    @staticmethod
    def _incompressible_logdet_loss(z: torch.Tensor, beta: float = 0.05, eps: float = 1e-3) -> torch.Tensor:
        """Burg/Stein incompressible phase-space volume loss: tr(C)/D - logdet(C)/D - 1."""
        bsz, dim = z.shape
        if bsz <= 1:
            return z.new_zeros(())
        zc = z - z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(bsz - 1)
        cov = cov + eps * torch.eye(dim, device=z.device, dtype=z.dtype)
        _, logdet = torch.linalg.slogdet(cov)
        return beta * (torch.trace(cov) / float(dim) - logdet / float(dim) - 1.0)

    def compute_objective(self, ctx: torch.Tensor, tgt: torch.Tensor, config=None, **kwargs):
        if self.loss_mode == "base_vicreg":
            return super().compute_objective(ctx, tgt, config=config, **kwargs)

        _, _, _, z_sub_pred, z_sub_tgt = self.forward(ctx, tgt)
        assert z_sub_tgt is not None
        m_cnt = self.num_horizons
        weights = [0.50 / max(m_cnt - 1, 1)] * (m_cnt - 1) + [0.50]

        base_loss = sum(
            w_m * (F.mse_loss(z_sub_pred[:, m, :], z_sub_tgt[:, m, :]) + self._incompressible_logdet_loss(z_sub_pred[:, m, :]))
            for m, w_m in enumerate(weights)
        )

        if self.loss_mode == "incomp_logdet":
            loss = base_loss
        elif self.loss_mode == "advection_incomp":
            vel_pred = z_sub_pred[:, 1:, :] - z_sub_pred[:, :-1, :]
            vel_tgt = z_sub_tgt[:, 1:, :] - z_sub_tgt[:, :-1, :]
            loss = base_loss + 0.25 * F.mse_loss(vel_pred, vel_tgt)
        elif self.loss_mode == "tke_incomp":
            fluct_pred = z_sub_pred - z_sub_pred.mean(dim=1, keepdim=True)
            fluct_tgt = z_sub_tgt - z_sub_tgt.mean(dim=1, keepdim=True)
            tke_pred = 0.5 * fluct_pred.pow(2).sum(dim=-1).mean(dim=1)
            tke_tgt = 0.5 * fluct_tgt.pow(2).sum(dim=-1).mean(dim=1)
            loss = base_loss + 0.25 * F.mse_loss(tke_pred, tke_tgt)
        else:
            raise ValueError(f"Unknown loss_mode '{self.loss_mode}'.")

        return loss, {"loss": float(loss.detach().item())}


def _score_scalar_panel(
    panel: Any,
    q_a_ew: np.ndarray,
    q_b_ew: np.ndarray,
    cal_ew: np.ndarray,
    hold_ew: np.ndarray,
    te_ew: np.ndarray,
    len_cal: int,
    len_hold: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Fit scalar panel on disjoint `(q_a, q_b)` and evaluate `trailing` and `smear`."""
    panel.fit(q_a_ew, q_b_ew)
    cal_s = panel.score_windows(cal_ew)[:, None]
    hold_s = panel.score_windows(hold_ew)[:, None]
    te_s = panel.score_windows(te_ew)[:, None]

    out: dict[str, dict[str, float]] = {}
    for mapping in ("trailing", "smear"):
        cp, cm = aggregate_vector_stream(cal_s, len_cal, C, S, mapping)
        hp, hm = aggregate_vector_stream(hold_s, len_hold, C, S, mapping)
        tp, tm = aggregate_vector_stream(te_s, len_test, C, S, mapping)
        c_pts, h_pts, t_pts = cp[cm, 0], hp[hm, 0], tp[tm, 0]
        thr = float(np.percentile(c_pts, 99.5)) * 1.12
        hold_pred = (h_pts > thr).astype(int)
        test_pred = (t_pts > thr).astype(int)
        tl = y_test[tm]
        has_both = bool(np.any(tl == 1) and np.any(tl == 0))
        mt = compute_metrics(tl, test_pred, scores=t_pts, valid_mask=np.ones_like(tl, dtype=bool), use_pa=False)
        er, dl = event_stats(tl, test_pred)
        pr = float(average_precision_score(tl, t_pts)) if has_both else float("nan")
        out[mapping] = {
            "f1": float(mt.get("f1", 0.0)),
            "pr_auc": pr,
            "event_recall": float(er) if er == er else float("nan"),
            "delay": float(dl) if dl == dl else float("nan"),
            "hold_fpr": float(hold_pred.mean()) if len(hold_pred) > 0 else 0.0,
            "test_fpr": float(test_pred[tl == 0].mean()) if np.any(tl == 0) else 0.0,
        }
    return out


def _score_pd_quorum(
    cal_ew: np.ndarray,
    hold_ew: np.ndarray,
    te_ew: np.ndarray,
    len_cal: int,
    len_hold: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Score deployed 128-dial P+D quorum panel on explicit disjoint cal/hold blocks."""
    num_horizons = int(cal_ew.shape[1])
    cal_pd = build_position_drift_dials(cal_ew)
    hold_pd = build_position_drift_dials(hold_ew)
    te_pd = build_position_drift_dials(te_ew)

    tau = np.percentile(cal_pd, 98.5, axis=0, keepdims=True) + 1e-4
    b_cal = (cal_pd > tau).astype(np.float32)
    b_hold = (hold_pd > tau).astype(np.float32)
    b_te = (te_pd > tau).astype(np.float32)
    floor_bal = max(2.0, 3.5 * (float(b_cal.shape[1]) / 128.0))

    out: dict[str, dict[str, float]] = {}
    for mapping in ("trailing", "smear"):
        if mapping == "smear":
            c_g = b_cal.reshape(len(b_cal), num_horizons + 1, -1).sum(axis=2)
            h_g = b_hold.reshape(len(b_hold), num_horizons + 1, -1).sum(axis=2)
            t_g = b_te.reshape(len(b_te), num_horizons + 1, -1).sum(axis=2)
            cp, cm = aggregate_prefix_pd_stream(c_g, len_cal, C, S, num_horizons, mapping)
            hp, hm = aggregate_prefix_pd_stream(h_g, len_hold, C, S, num_horizons, mapping)
            tp, tm = aggregate_prefix_pd_stream(t_g, len_test, C, S, num_horizons, mapping)
            c_cnt, h_cnt, t_cnt = cp[cm].sum(axis=1), hp[hm].sum(axis=1), tp[tm].sum(axis=1)
        else:
            cp, cm = aggregate_vector_stream(b_cal.sum(axis=1, keepdims=True), len_cal, C, S, mapping)
            hp, hm = aggregate_vector_stream(b_hold.sum(axis=1, keepdims=True), len_hold, C, S, mapping)
            tp, tm = aggregate_vector_stream(b_te.sum(axis=1, keepdims=True), len_test, C, S, mapping)
            c_cnt, h_cnt, t_cnt = cp[cm, 0], hp[hm, 0], tp[tm, 0]

        k_bal = max(float(np.percentile(c_cnt, 99.5)) * 1.12, floor_bal)
        hold_pred = (h_cnt > k_bal).astype(int)
        test_pred = (t_cnt > k_bal).astype(int)
        tl = y_test[tm]
        has_both = bool(np.any(tl == 1) and np.any(tl == 0))
        mt = compute_metrics(tl, test_pred, scores=t_cnt, valid_mask=np.ones_like(tl, dtype=bool), use_pa=False)
        er, dl = event_stats(tl, test_pred)
        pr = float(average_precision_score(tl, t_cnt)) if has_both else float("nan")
        out[mapping] = {
            "f1": float(mt.get("f1", 0.0)),
            "pr_auc": pr,
            "event_recall": float(er) if er == er else float("nan"),
            "delay": float(dl) if dl == dl else float("nan"),
            "hold_fpr": float(hold_pred.mean()) if len(hold_pred) > 0 else 0.0,
            "test_fpr": float(test_pred[tl == 0].mean()) if np.any(tl == 0) else 0.0,
        }
    return out


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) < 3 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return 1.0


def _summarize_table(df: pd.DataFrame, baseline_arm: str, title: str, extra_group: str | None = None) -> None:
    print(f"\n=== {title} ===")
    group_cols = ["mapping"] + ([extra_group] if extra_group else [])
    for grp_vals, g_df in df.groupby(group_cols):
        print(f"\n-- Group: {grp_vals} --")
        st = g_df.groupby(["arm", "stream"], as_index=False)[["f1", "pr_auc", "event_recall", "hold_fpr", "test_fpr"]].mean()
        base = st[st["arm"] == baseline_arm].set_index("stream")
        header = f"{'Arm':<26} | {'F1':>6} | {'PR-AUC':>6} | {'EvtRec':>6} | {'HoldFPR':>7} | {'TestFPR':>7} | {'p(F1)':>7} | {'p(PR)':>7}"
        print(header)
        print("-" * len(header))
        for arm, a_df in st.groupby("arm", sort=False):
            a_idx = a_df.set_index("stream").reindex(base.index)
            p_f1 = 1.0 if arm == baseline_arm else _paired_wilcoxon(a_idx["f1"].to_numpy(), base["f1"].to_numpy())
            p_pr = 1.0 if arm == baseline_arm else _paired_wilcoxon(a_idx["pr_auc"].to_numpy(), base["pr_auc"].to_numpy())
            print(
                f"{arm:<26} | "
                f"{a_idx['f1'].mean():>6.3f} | "
                f"{a_idx['pr_auc'].mean():>6.3f} | "
                f"{a_idx['event_recall'].mean():>6.3f} | "
                f"{a_idx['hold_fpr'].mean():>7.4f} | "
                f"{a_idx['test_fpr'].mean():>7.4f} | "
                f"{p_f1:>7.4f} | "
                f"{p_pr:>7.4f}"
            )


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams_file = ROOT / "reports" / "streams_taildiag_9.txt"
    stream_list = [tuple(ln.strip().split(":", 1)) for ln in streams_file.read_text().splitlines() if ln.strip()]
    seeds = [42, 123, 456]
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)

    panel_arms = {
        "RelTrans_Base": lambda: RelationalTransitionDialPanel(),
        "SSM_Peer_Separate": lambda: SelectiveSSMRelDialPanel(),
        "SSM_Peer_UnifiedGate": lambda: UnifiedPeerSSMPanel(mode="unified_gate"),
        "SSM_Peer_UnifiedGateSub": lambda: UnifiedPeerSSMPanel(mode="unified_gate_sub"),
        "SSM_Peer_Laplacian": lambda: UnifiedPeerSSMPanel(mode="laplacian", eta=0.15),
    }
    loss_arms = [
        ("Loss_Base_VICReg", "base_vicreg"),
        ("Loss_Incomp_LogDet", "incomp_logdet"),
        ("Loss_Advection_Incomp", "advection_incomp"),
        ("Loss_TKE_Incomp", "tke_incomp"),
    ]

    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_csv = out_dir / "ablation_unified_ssm_peer_9streams.csv"
    loss_csv = out_dir / "ablation_fluid_losses_9streams.csv"

    panel_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []

    for s_idx, (ds, ch) in enumerate(stream_list, start=1):
        key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        tr_w, q_w, va_w, te_w, _ = _split_nominal_dev_4block(train, test)
        k_ch = int(train.shape[1])

        mid_q = len(q_w) // 2
        if mid_q < 20:
            raise RuntimeError(f"Stream {key} has insufficient q_w length ({len(q_w)}) for disjoint panel fit.")
        q_a_w, q_b_w = q_w[:mid_q], q_w[mid_q:]

        n_cal_w = (len(va_w) - S) // 2
        if n_cal_w < 32 or (len(va_w) - n_cal_w - S) < 32:
            raise RuntimeError(f"Stream {key} has insufficient va_w length ({len(va_w)}) for isolated cal/hold split.")
        cal_w = va_w[:n_cal_w]
        hold_w = va_w[n_cal_w + S :]
        len_cal = len(cal_w) + C + S - 1
        len_hold = len(hold_w) + C + S - 1
        len_test = len(test)

        print(f"[{s_idx}/{len(stream_list)}] {key} (K={k_ch}, tr={len(tr_w)}, q={len(q_w)}, cal={len(cal_w)}, hold={len(hold_w)})", flush=True)

        for sd in seeds:
            for arm_name, loss_mode in loss_arms:
                torch.manual_seed(sd)
                np.random.seed(sd)
                enc = LaminarEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, dyadic_min_channels=25, proj_dim=None)
                model = FluidLossLaminarJEPA(
                    enc, loss_mode=loss_mode, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3
                ).to(device)
                _train_fixed_epochs(model, tr_w, cfg, epochs=15, device=device)
                model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
                with torch.no_grad():
                    _, qa_ew = model.extract_raw_and_whitened_residuals(q_a_w, context_len=C, batch_size=512)
                    _, qb_ew = model.extract_raw_and_whitened_residuals(q_b_w, context_len=C, batch_size=512)
                    _, cal_ew = model.extract_raw_and_whitened_residuals(cal_w, context_len=C, batch_size=512)
                    _, hold_ew = model.extract_raw_and_whitened_residuals(hold_w, context_len=C, batch_size=512)
                    _, te_ew = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=512)
                del model

                if not (np.all(np.isfinite(cal_ew)) and np.all(np.isfinite(te_ew))):
                    raise RuntimeError(f"Non-finite residuals encountered for {key} seed={sd} arm={arm_name}.")

                # Experiment A: compare SSM+PEER panel variants on the baseline residuals
                if arm_name == "Loss_Base_VICReg":
                    for p_name, p_factory in panel_arms.items():
                        res_p = _score_scalar_panel(
                            p_factory(), qa_ew, qb_ew, cal_ew, hold_ew, te_ew, len_cal, len_hold, len_test, y
                        )
                        for m_name, vals in res_p.items():
                            panel_rows.append({"stream": key, "k_ch": k_ch, "seed": sd, "arm": p_name, "mapping": m_name, **vals})

                # Experiment B: evaluate each loss arm under both P+D Quorum and SSM+PEER Separate
                res_pd = _score_pd_quorum(cal_ew, hold_ew, te_ew, len_cal, len_hold, len_test, y)
                for m_name, vals in res_pd.items():
                    loss_rows.append({"stream": key, "k_ch": k_ch, "seed": sd, "arm": arm_name, "scorer": "PD_Quorum_128", "mapping": m_name, **vals})

                res_ssm = _score_scalar_panel(
                    SelectiveSSMRelDialPanel(), qa_ew, qb_ew, cal_ew, hold_ew, te_ew, len_cal, len_hold, len_test, y
                )
                for m_name, vals in res_ssm.items():
                    loss_rows.append({"stream": key, "k_ch": k_ch, "seed": sd, "arm": arm_name, "scorer": "SSM_Peer_Separate", "mapping": m_name, **vals})

        atomic_write_csv(pd.DataFrame(panel_rows), panel_csv)
        atomic_write_csv(pd.DataFrame(loss_rows), loss_csv)

    panel_df = pd.DataFrame(panel_rows)
    loss_df = pd.DataFrame(loss_rows)
    _summarize_table(panel_df, baseline_arm="SSM_Peer_Separate", title="EXPERIMENT A: SSM+PEER Panel Ablation (N=9 streams, 3 seeds)")
    _summarize_table(loss_df, baseline_arm="Loss_Base_VICReg", title="EXPERIMENT B: Fluid-Mechanics Loss Ablation (N=9 streams, 3 seeds)", extra_group="scorer")
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved:\n  {panel_csv}\n  {loss_csv}")


if __name__ == "__main__":
    main()
