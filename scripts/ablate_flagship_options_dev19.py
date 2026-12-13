#!/usr/bin/env python3
"""19-Stream x 3-Seed Flagship Showdown: Options 1, 2, 3 vs. Current Flagship.

Evaluates 8 arms across all 19 non-GHL primary dev streams (`reports/streams_19_nonghl.txt`)
x 3 seeds (`42, 123, 456`) under the strictly disjoint 4-block split:
  1. Current_Flagship_PD128   : Base_VICReg + Full_96x96_ZCA + PD_Quorum_128
  2. Current_Flagship_SSM_Peer: Base_VICReg + Full_96x96_ZCA + SelectiveSSMRelDialPanel
  3. Opt1_DataDriven_UnifiedSSM: Base_VICReg + Full_96x96_ZCA + DataDrivenUnifiedSSMPanel
  4. Opt1_SharedZCA_DataDriven: Base_VICReg + Shared_32x32_ZCA + DataDrivenUnifiedSSMPanel
  5. Opt1_PD128_TKE           : VICReg_TKE + Full_96x96_ZCA + PD_Quorum_128
  6. Opt2_Hybrid_NeuralSSM_Base: Base_VICReg + Full_96x96_ZCA + AdaptiveNeuralSSMPanel(closed peer)
  7. Opt2_Hybrid_NeuralSSM_TKE : VICReg_TKE + Full_96x96_ZCA + AdaptiveNeuralSSMPanel(closed peer)
  8. Opt3_FullNeural_MambaPeer : Base_VICReg + Full_96x96_ZCA + AdaptiveNeuralSSMPanel(neural peer)
"""

from __future__ import annotations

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

from ablate_neural_ssm_peer import (
    NeuralSurpriseSSM,
    ZeroDiagPeerAttention,
    _train_neural_ssm,
    _train_zero_diag_peer,
)
from ablate_stage2_whitening import _fit_and_apply_stage2_modes
from ablate_unified_ssm_and_fluid_losses import (
    _paired_wilcoxon,
    _score_pd_quorum,
    _score_scalar_panel,
)
from common_eval import atomic_write_csv, effective_sample_size
from scripts.run_laminar_paired_benchmarks import (
    C,
    CSMConfig,
    S,
    _split_nominal_dev_4block,
    _train_fixed_epochs,
    load_stream,
)
from src.models.jepa.alien_jepas import _whitening_defect_loss
from src.models.laminar_jepa import LaminarJEPAModel, LaminarEncoder
from src.scoring.laminar_panel import build_position_drift_dials
from src.scoring.relational_dial_panel import (
    SelectiveSSMRelDialPanel,
    fit_cross_dial_attention,
    scale_normalized_saliency_rms,
)


class VICRegTKELaminarJEPA(LaminarJEPAModel):
    """Laminar-JEPA (L-JEPA) with stock VICReg plus scalar Turbulent Kinetic Energy (TKE) closure."""

    def __init__(self, context_encoder: torch.nn.Module, tke_weight: float = 0.25, **kwargs):
        super().__init__(context_encoder, **kwargs)
        self.tke_weight = float(tke_weight)

    def compute_objective(self, ctx: torch.Tensor, tgt: torch.Tensor, config=None, **kwargs):
        _, _, _, z_sub_pred, z_sub_tgt = self.forward(ctx, tgt)
        assert z_sub_tgt is not None
        m_cnt = self.num_horizons
        weights = [0.50 / max(m_cnt - 1, 1)] * (m_cnt - 1) + [0.50]
        base_loss = sum(
            w_m * (F.mse_loss(z_sub_pred[:, m, :], z_sub_tgt[:, m, :]) + _whitening_defect_loss(z_sub_pred[:, m, :], gamma=0.75))
            for m, w_m in enumerate(weights)
        )
        fluct_pred = z_sub_pred - z_sub_pred.mean(dim=1, keepdim=True)
        fluct_tgt = z_sub_tgt - z_sub_tgt.mean(dim=1, keepdim=True)
        tke_pred = 0.5 * fluct_pred.pow(2).sum(dim=-1).mean(dim=1)
        tke_tgt = 0.5 * fluct_tgt.pow(2).sum(dim=-1).mean(dim=1)
        loss = base_loss + self.tke_weight * F.mse_loss(tke_pred, tke_tgt)
        return loss, {"loss": float(loss.detach().item())}


def _associative_affine_scan(d64: np.ndarray, init_mu: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Exact vectorized/chunked strictly causal affine scan `h_{t+1} = (1 - delta_t) h_t + delta_t d_t`."""
    n_steps, n_dials = d64.shape
    if n_steps == 0:
        return np.empty_like(d64, dtype=np.float32)
    a_seq = 1.0 - delta
    u_seq = delta * d64
    h = init_mu.copy()
    h_hist = np.empty_like(d64)
    if n_steps <= 4096:
        for t in range(n_steps):
            h_hist[t] = h
            h = a_seq[t] * h + u_seq[t]
    else:
        chunk = 256
        for s0 in range(0, n_steps, chunk):
            s1 = min(s0 + chunk, n_steps)
            a_blk, u_blk = a_seq[s0:s1], u_seq[s0:s1]
            m_len = s1 - s0
            a_cum = np.ones((m_len + 1, n_dials), dtype=np.float64)
            u_cum = np.zeros((m_len + 1, n_dials), dtype=np.float64)
            for k in range(m_len):
                a_cum[k + 1] = a_blk[k] * a_cum[k]
                u_cum[k + 1] = a_blk[k] * u_cum[k] + u_blk[k]
            h_hist[s0:s1] = a_cum[:-1] * h[None, :] + u_cum[:-1]
            h = a_cum[-1] * h + u_cum[-1]
    return np.maximum(0.0, d64 - (h_hist - init_mu[None, :])).astype(np.float32)


@torch.no_grad()
def _predict_peer_hat(peer_mod: ZeroDiagPeerAttention, d_np: np.ndarray) -> np.ndarray:
    device = next(peer_mod.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(d_np), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(d_np[i : i + 2048])).float().to(device)
            chunks.append(peer_mod(xb).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float64)


def _fit_adaptive_peer_and_brake(
    d_q: np.ndarray,
    b_d: np.ndarray,
    peer_mod: ZeroDiagPeerAttention | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Fit cross-dial peer operator, per-dial OLS shrinkage `lam_peer`, and MAD brake scale."""
    if peer_mod is None:
        w_peer = fit_cross_dial_attention(d_q, mask_same_coord=True)
        d_hat_q = d_q @ w_peer.T
        d_hat_b = b_d @ w_peer.T
    else:
        w_peer = None
        d_hat_q = _predict_peer_hat(peer_mod, d_q)
        d_hat_b = _predict_peer_hat(peer_mod, b_d)

    dq_c = d_q - d_q.mean(axis=0, keepdims=True)
    dh_c = d_hat_q - d_hat_q.mean(axis=0, keepdims=True)
    cov = np.mean(dq_c * dh_c, axis=0)
    var = np.var(d_hat_q, axis=0) + 1e-6
    lam_peer = np.clip(cov / var, 0.0, 1.0)

    peer_b = np.maximum(0.0, b_d - lam_peer[None, :] * d_hat_b)
    gate_thr = np.percentile(peer_b, 80.0, axis=0)
    med = np.median(peer_b, axis=0)
    mad = 1.4826 * np.median(np.abs(peer_b - med[None, :]), axis=0)
    sd = np.std(peer_b, axis=0)
    brake_scale = np.maximum(np.maximum(mad, 0.5 * sd), 1e-3)
    return w_peer, lam_peer, gate_thr, brake_scale


class DataDrivenUnifiedSSMPanel:
    """Zero-magic-number Unified Peer-Gated SSM (Sokal tau_i, OLS lam_peer, MAD z-brake)."""

    def __init__(self, tau_s: float = 0.5, alpha: float = 0.5):
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.init_mu_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None
        self.lam_peer_: np.ndarray | None = None
        self.one_m_beta_: np.ndarray | None = None
        self.gate_thr_: np.ndarray | None = None
        self.brake_scale_: np.ndarray | None = None

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "DataDrivenUnifiedSSMPanel":
        a_d = build_position_drift_dials(ref_a_ew).astype(np.float64)
        b_d = build_position_drift_dials(ref_b_ew).astype(np.float64)
        d_q = np.concatenate([a_d, b_d], axis=0)
        init_mu = np.mean(b_d, axis=0)

        w_peer, lam_peer, gate_thr, brake_scale = _fit_adaptive_peer_and_brake(d_q, b_d, peer_mod=None)
        taus = np.array([effective_sample_size(d_q[:, i])[0] for i in range(d_q.shape[1])], dtype=np.float64)
        tau_eff = np.clip(taus, 20.0, 2000.0)
        one_m_beta = 1.0 - np.exp(-1.0 / tau_eff)

        self.init_mu_ = init_mu
        self.w_peer_ = w_peer
        self.lam_peer_ = lam_peer
        self.one_m_beta_ = one_m_beta
        self.gate_thr_ = gate_thr
        self.brake_scale_ = brake_scale
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.w_peer_ is not None and self.lam_peer_ is not None
        assert self.one_m_beta_ is not None and self.gate_thr_ is not None and self.brake_scale_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
        gate_sig = np.maximum(0.0, d - self.lam_peer_[None, :] * (d @ self.w_peer_.T))
        z_exc = np.maximum(0.0, gate_sig - self.gate_thr_[None, :]) / self.brake_scale_[None, :]
        brake = np.exp(np.clip(-0.5 * (z_exc ** 2), -50.0, 0.0))
        delta = self.one_m_beta_[None, :] * brake
        d_adj = _associative_affine_scan(d, self.init_mu_, delta).astype(np.float64)
        return scale_normalized_saliency_rms(d_adj, tau_s=self.tau_s, alpha=self.alpha)


class AdaptiveNeuralSSMPanel:
    """Learned NeuralSurpriseSSM paired with adaptive-lambda closed or neural Zero-Diag Peer + MAD z-brake."""

    def __init__(
        self,
        use_neural_peer: bool,
        peer_mod: ZeroDiagPeerAttention | None = None,
        ssm_mod: NeuralSurpriseSSM | None = None,
        device: torch.device | None = None,
        tau_s: float = 0.5,
        alpha: float = 0.5,
    ):
        self.use_neural_peer = bool(use_neural_peer)
        self.peer_mod_ = peer_mod
        self.ssm_mod_ = ssm_mod
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.init_mu_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None
        self.lam_peer_: np.ndarray | None = None
        self.gate_thr_: np.ndarray | None = None
        self.brake_scale_: np.ndarray | None = None

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "AdaptiveNeuralSSMPanel":
        a_d = build_position_drift_dials(ref_a_ew).astype(np.float64)
        b_d = build_position_drift_dials(ref_b_ew).astype(np.float64)
        d_q = np.concatenate([a_d, b_d], axis=0)
        init_mu = np.mean(b_d, axis=0)

        if self.use_neural_peer and self.peer_mod_ is None:
            self.peer_mod_ = _train_zero_diag_peer(d_q, self.device)
        if self.ssm_mod_ is None:
            self.ssm_mod_ = _train_neural_ssm(d_q, init_mu, self.device)

        w_peer, lam_peer, gate_thr, brake_scale = _fit_adaptive_peer_and_brake(
            d_q, b_d, peer_mod=(self.peer_mod_ if self.use_neural_peer else None)
        )
        self.init_mu_ = init_mu
        self.w_peer_ = w_peer
        self.lam_peer_ = lam_peer
        self.gate_thr_ = gate_thr
        self.brake_scale_ = brake_scale
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.lam_peer_ is not None
        assert self.gate_thr_ is not None and self.brake_scale_ is not None and self.ssm_mod_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
        if self.use_neural_peer:
            assert self.peer_mod_ is not None
            d_hat = _predict_peer_hat(self.peer_mod_, d)
        else:
            assert self.w_peer_ is not None
            d_hat = d @ self.w_peer_.T

        gate_sig = np.maximum(0.0, d - self.lam_peer_[None, :] * d_hat)
        z_exc = np.maximum(0.0, gate_sig - self.gate_thr_[None, :]) / self.brake_scale_[None, :]
        brake = np.exp(np.clip(-0.5 * (z_exc ** 2), -50.0, 0.0))

        with torch.no_grad():
            one_m_beta = (
                1.0 - (self.ssm_mod_.beta_min + self.ssm_mod_.beta_span * torch.sigmoid(self.ssm_mod_.beta_logit))
            ).detach().cpu().numpy().astype(np.float64)
            w_in = self.ssm_mod_.w_in.detach().cpu().numpy().astype(np.float64)
            b_in = self.ssm_mod_.b_in.detach().cpu().numpy().astype(np.float64)

        lin = np.clip(w_in[None, :] * (d - self.init_mu_[None, :]) + b_in[None, :], -30.0, 30.0)
        mamba_gate = 1.0 / (1.0 + np.exp(-lin))
        delta = one_m_beta[None, :] * mamba_gate * brake
        d_adj = _associative_affine_scan(d, self.init_mu_, delta).astype(np.float64)
        return scale_normalized_saliency_rms(d_adj, tau_s=self.tau_s, alpha=self.alpha)


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    arr = diffs[np.isfinite(diffs)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _print_flagship_tables(df: pd.DataFrame) -> None:
    arm_order = [
        "Current_Flagship_PD128",
        "Current_Flagship_SSM_Peer",
        "Opt1_DataDriven_UnifiedSSM",
        "Opt1_SharedZCA_DataDriven",
        "Opt1_PD128_TKE",
        "Opt2_Hybrid_NeuralSSM_Base",
        "Opt2_Hybrid_NeuralSSM_TKE",
        "Opt3_FullNeural_MambaPeer",
    ]
    print("\n=== 19-STREAM FLAGSHIP SHOWDOWN (N=19 streams, 3 seeds) ===")
    for mapping in ("smear", "trailing"):
        g = df[df["mapping"] == mapping]
        st = g.groupby(["arm", "stream"], as_index=False)[["f1", "pr_auc", "event_recall", "hold_fpr", "test_fpr"]].mean()
        b_pd = st[st["arm"] == "Current_Flagship_PD128"].set_index("stream")
        b_ssm = st[st["arm"] == "Current_Flagship_SSM_Peer"].set_index("stream")
        print(f"\n-- Mapping: {mapping} --")
        hdr = (
            f"{'Arm':<27} | {'F1':>5} | {'PR':>5} | {'EvtR':>5} | {'HoldF':>6} | {'TestF':>6} | "
            f"{'dPR_PD128 [95% CI]':>21} | {'pPD':>6} | {'dPR_SSM [95% CI]':>21} | {'pSSM':>6} | {'W/L/T':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for arm in arm_order:
            a_df = st[st["arm"] == arm]
            if a_df.empty:
                continue
            a = a_df.set_index("stream").reindex(b_pd.index)
            diff_pd = (a["pr_auc"] - b_pd["pr_auc"]).to_numpy()
            diff_ssm = (a["pr_auc"] - b_ssm["pr_auc"]).to_numpy()
            ci_pd = _bootstrap_ci(diff_pd)
            ci_ssm = _bootstrap_ci(diff_ssm)
            p_pd = 1.0 if arm == "Current_Flagship_PD128" else _paired_wilcoxon(a["pr_auc"].to_numpy(), b_pd["pr_auc"].to_numpy())
            p_ssm = 1.0 if arm == "Current_Flagship_SSM_Peer" else _paired_wilcoxon(a["pr_auc"].to_numpy(), b_ssm["pr_auc"].to_numpy())
            w = int(np.sum(diff_pd > 1e-4))
            l = int(np.sum(diff_pd < -1e-4))
            t = int(len(diff_pd) - w - l)
            print(
                f"{arm:<27} | {a['f1'].mean():>5.3f} | {a['pr_auc'].mean():>5.3f} | {a['event_recall'].mean():>5.3f} | "
                f"{a['hold_fpr'].mean():>6.4f} | {a['test_fpr'].mean():>6.4f} | "
                f"{np.nanmean(diff_pd):>+6.3f} [{ci_pd[0]:>+6.3f},{ci_pd[1]:>+6.3f}] | {p_pd:>6.4f} | "
                f"{np.nanmean(diff_ssm):>+6.3f} [{ci_ssm[0]:>+6.3f},{ci_ssm[1]:>+6.3f}] | {p_ssm:>6.4f} | {w}/{l}/{t}"
            )

    print("\n=== STRATIFIED PR-AUC & HOLD-FPR BY STREAM LENGTH (Short vs Long) ===")
    for mapping in ("smear", "trailing"):
        for reg in ("Short (tr_w < 100)", "Long (tr_w >= 250)"):
            g = df[(df["mapping"] == mapping) & (df["regime"] == reg)]
            if g.empty:
                continue
            st = g.groupby(["arm", "stream"], as_index=False)[["f1", "pr_auc", "event_recall", "hold_fpr"]].mean()
            n_st = st["stream"].nunique()
            print(f"\n-- {mapping} | {reg} (N={n_st}) --")
            for arm in arm_order:
                a = st[st["arm"] == arm]
                if a.empty:
                    continue
                print(f"  {arm:<27} | F1={a['f1'].mean():.3f} | PR={a['pr_auc'].mean():.3f} | EvtR={a['event_recall'].mean():.3f} | HoldF={a['hold_fpr'].mean():.4f}")


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stream_list = [tuple(ln.strip().split(":", 1)) for ln in (ROOT / "reports" / "streams_19_nonghl.txt").read_text().splitlines() if ln.strip()]
    seeds = [42, 123, 456]
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)

    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ablation_flagship_options_dev19.csv"

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    counts: dict[tuple[str, int], int] = {}
    for r in rows:
        k = (str(r["stream"]), int(r["seed"]))
        counts[k] = counts.get(k, 0) + 1
    done_pairs = {k for k, v in counts.items() if v >= 16}

    for s_idx, (ds, ch) in enumerate(stream_list, start=1):
        key = f"{ds}:{ch}"
        if all((key, sd) in done_pairs for sd in seeds):
            print(f"[{s_idx}/{len(stream_list)}] {key} (cached)", flush=True)
            continue

        train, test, y = load_stream(ds, ch)
        tr_w, q_w, va_w, te_w, _ = _split_nominal_dev_4block(train, test)
        k_ch = int(train.shape[1])
        mid_q = len(q_w) // 2
        if mid_q < 20:
            raise RuntimeError(f"Stream {key} has insufficient q_w length ({len(q_w)}).")
        q_a_w, q_b_w = q_w[:mid_q], q_w[mid_q:]
        n_cal_w = (len(va_w) - S) // 2
        cal_w = va_w[:n_cal_w]
        hold_w = va_w[n_cal_w + S :]
        len_cal = len(cal_w) + C + S - 1
        len_hold = len(hold_w) + C + S - 1
        len_test = len(test)
        regime = "Short (tr_w < 100)" if len(tr_w) < 100 else "Long (tr_w >= 250)"

        print(f"[{s_idx}/{len(stream_list)}] {key} (K={k_ch}, tr={len(tr_w)}, q={len(q_w)}, {regime})", flush=True)

        for sd in seeds:
            if (key, sd) in done_pairs:
                continue

            # Clear any partial rows for this (stream, seed) before re-running
            rows = [r for r in rows if not (str(r["stream"]) == key and int(r["seed"]) == sd)]

            def _train_extract(use_tke: bool):
                torch.manual_seed(sd)
                np.random.seed(sd)
                enc = LaminarEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, dyadic_min_channels=25, proj_dim=None)
                if use_tke:
                    m = VICRegTKELaminarJEPA(enc, tke_weight=0.25, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3).to(device)
                else:
                    m = LaminarJEPAModel(enc, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3).to(device)
                _train_fixed_epochs(m, tr_w, cfg, epochs=15, device=device)
                with torch.no_grad():
                    raw_tr, _ = m.extract_raw_and_whitened_residuals(tr_w, context_len=C, batch_size=512)
                m.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
                with torch.no_grad():
                    raw_qa, zca_qa = m.extract_raw_and_whitened_residuals(q_a_w, context_len=C, batch_size=512)
                    raw_qb, zca_qb = m.extract_raw_and_whitened_residuals(q_b_w, context_len=C, batch_size=512)
                    raw_cal, zca_cal = m.extract_raw_and_whitened_residuals(cal_w, context_len=C, batch_size=512)
                    raw_hold, zca_hold = m.extract_raw_and_whitened_residuals(hold_w, context_len=C, batch_size=512)
                    raw_te, zca_te = m.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=512)
                del m
                return (
                    raw_tr,
                    {"qa": raw_qa, "qb": raw_qb, "cal": raw_cal, "hold": raw_hold, "te": raw_te},
                    {"qa": zca_qa, "qb": zca_qb, "cal": zca_cal, "hold": zca_hold, "te": zca_te},
                )

            raw_tr_b, raw_b, zca_b = _train_extract(use_tke=False)
            shared_b = _fit_and_apply_stage2_modes(raw_tr_b, raw_b, zca_b)["Shared_32x32_ZCA"]
            _, _, zca_tke = _train_extract(use_tke=True)

            # Pre-train shared neural modules strictly on disjoint q_w for Base and TKE
            a_b = build_position_drift_dials(zca_b["qa"]).astype(np.float64)
            b_b = build_position_drift_dials(zca_b["qb"]).astype(np.float64)
            dq_b = np.concatenate([a_b, b_b], axis=0)
            torch.manual_seed(sd)
            peer_mod_b = _train_zero_diag_peer(dq_b, device)
            ssm_mod_b = _train_neural_ssm(dq_b, np.mean(b_b, axis=0), device)

            a_t = build_position_drift_dials(zca_tke["qa"]).astype(np.float64)
            b_t = build_position_drift_dials(zca_tke["qb"]).astype(np.float64)
            dq_t = np.concatenate([a_t, b_t], axis=0)
            torch.manual_seed(sd)
            ssm_mod_t = _train_neural_ssm(dq_t, np.mean(b_t, axis=0), device)

            eval_jobs = [
                ("Current_Flagship_PD128", "pd", zca_b, None),
                ("Current_Flagship_SSM_Peer", "scalar", zca_b, SelectiveSSMRelDialPanel()),
                ("Opt1_DataDriven_UnifiedSSM", "scalar", zca_b, DataDrivenUnifiedSSMPanel()),
                ("Opt1_SharedZCA_DataDriven", "scalar", shared_b, DataDrivenUnifiedSSMPanel()),
                ("Opt1_PD128_TKE", "pd", zca_tke, None),
                ("Opt2_Hybrid_NeuralSSM_Base", "scalar", zca_b, AdaptiveNeuralSSMPanel(False, ssm_mod=ssm_mod_b, device=device)),
                ("Opt2_Hybrid_NeuralSSM_TKE", "scalar", zca_tke, AdaptiveNeuralSSMPanel(False, ssm_mod=ssm_mod_t, device=device)),
                ("Opt3_FullNeural_MambaPeer", "scalar", zca_b, AdaptiveNeuralSSMPanel(True, peer_mod=peer_mod_b, ssm_mod=ssm_mod_b, device=device)),
            ]

            for arm_name, mode_kind, sp, panel_obj in eval_jobs:
                if mode_kind == "pd":
                    res = _score_pd_quorum(sp["cal"], sp["hold"], sp["te"], len_cal, len_hold, len_test, y)
                else:
                    res = _score_scalar_panel(
                        panel_obj, sp["qa"], sp["qb"], sp["cal"], sp["hold"], sp["te"], len_cal, len_hold, len_test, y
                    )
                for m_name, vals in res.items():
                    if not (np.isfinite(vals["f1"]) and np.isfinite(vals["hold_fpr"])):
                        raise RuntimeError(f"Non-finite result for {key} sd={sd} arm={arm_name} map={m_name}.")
                    rows.append({
                        "stream": key, "k_ch": k_ch, "regime": regime, "seed": sd,
                        "arm": arm_name, "mapping": m_name, **vals,
                    })

        atomic_write_csv(pd.DataFrame(rows), out_csv)

    df = pd.DataFrame(rows)
    _print_flagship_tables(df)
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved: {out_csv}")


if __name__ == "__main__":
    main()
