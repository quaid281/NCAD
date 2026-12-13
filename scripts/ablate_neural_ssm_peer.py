#!/usr/bin/env python3
"""Subset Ablation: Neural Zero-Diagonal Peer Attention & Surprise-Gated Mamba SSM.

Evaluates on the 9-stream subset (`reports/streams_taildiag_9.txt`) x 3 seeds (`42, 123, 456`):
  1. Analytical_SSM_Peer      : Closed-form `UnifiedPeerSSMPanel(mode="unified_gate")`
  2. Neural_ZeroDiag_Peer     : Trained `ZeroDiagPeerAttention` + analytical diagonal SSM scan
  3. Neural_SurpriseSSM       : Closed-form peer attention + trained `NeuralSurpriseSSM` (gamma=2.0)
  4. Neural_Mamba_ZeroDiagPeer: Trained `ZeroDiagPeerAttention` + trained `NeuralSurpriseSSM` (gamma=2.0)
  5. Neural_Mamba_NoBrake     : Trained `ZeroDiagPeerAttention` + trained `NeuralSurpriseSSM` (gamma=0.0)

All neural peer/SSM modules train strictly unsupervised on disjoint pre-calibration `q_w`
(`ZeroDiagPeerAttention` via zero-diagonal reconstruction; `NeuralSurpriseSSM` via causal
next-step Huber prediction), with zero leakage into `X_cal` or `X_hold`.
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
import torch.nn as nn
import torch.nn.functional as F

from ablate_unified_ssm_and_fluid_losses import (
    UnifiedPeerSSMPanel,
    _diagonal_ssm_scan,
    _score_scalar_panel,
    _summarize_table,
)
from common_eval import atomic_write_csv
from scripts.run_laminar_paired_benchmarks import (
    C,
    CSMConfig,
    S,
    _split_nominal_dev_4block,
    _train_fixed_epochs,
    load_stream,
)
from src.models.laminar_jepa import LaminarJEPAModel, LaminarEncoder
from src.scoring.laminar_panel import build_position_drift_dials
from src.scoring.relational_dial_panel import (
    fit_cross_dial_attention,
    scale_normalized_saliency_rms,
)


class ZeroDiagPeerAttention(nn.Module):
    """Context-dependent zero-diagonal self-attention over `D_dials` residual monitors."""

    def __init__(self, n_dials: int = 128, rank: int = 16, mask_same_coord: bool = True, num_groups: int = 4):
        super().__init__()
        self.n_dials = int(n_dials)
        self.rank = int(rank)
        self.u_q = nn.Parameter(0.02 * torch.randn(n_dials, rank))
        self.v_k = nn.Parameter(0.02 * torch.randn(n_dials, rank))
        self.w_q = nn.Parameter(0.02 * torch.randn(rank))
        self.w_k = nn.Parameter(0.02 * torch.randn(rank))

        mask = torch.eye(n_dials, dtype=torch.bool)
        if mask_same_coord and num_groups > 1 and n_dials % num_groups == 0:
            latent_dim = n_dials // num_groups
            idx = torch.arange(n_dials) % latent_dim
            mask = mask | (idx[:, None] == idx[None, :])
        self.register_buffer("peer_mask", mask)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        q = self.u_q.unsqueeze(0) + d.unsqueeze(-1) * self.w_q.view(1, 1, -1)
        k = self.v_k.unsqueeze(0) + d.unsqueeze(-1) * self.w_k.view(1, 1, -1)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(float(self.rank))
        logits = logits.masked_fill(self.peer_mask.unsqueeze(0), -1e9)
        attn = F.softmax(logits, dim=-1)
        return torch.bmm(attn, d.unsqueeze(-1)).squeeze(-1)


def _train_zero_diag_peer(d_q_np: np.ndarray, device: torch.device, epochs: int = 40) -> ZeroDiagPeerAttention:
    n_dials = d_q_np.shape[1]
    mod = ZeroDiagPeerAttention(n_dials=n_dials, rank=16, mask_same_coord=True).to(device)
    opt = torch.optim.AdamW(mod.parameters(), lr=5e-3, weight_decay=1e-2)
    x_gpu = torch.from_numpy(np.ascontiguousarray(d_q_np)).float().to(device)
    bs = min(256, len(x_gpu))
    mod.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_gpu), device=device)
        for i in range(0, len(perm), bs):
            xb = x_gpu[perm[i : i + bs]]
            loss = F.mse_loss(mod(xb), xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    mod.eval()
    return mod


@torch.no_grad()
def _infer_peer_excess(mod: ZeroDiagPeerAttention, d_np: np.ndarray, peer_weight: float = 0.5) -> np.ndarray:
    device = next(mod.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(d_np), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(d_np[i : i + 2048])).float().to(device)
            chunks.append(mod(xb).detach().cpu().numpy())
    d_peer = np.concatenate(chunks, axis=0).astype(np.float64)
    return np.maximum(0.0, d_np.astype(np.float64, copy=False) - peer_weight * d_peer)


class NeuralSurpriseSSM(nn.Module):
    """Per-dial learned-timescale Mamba gate trained via causal Huber prediction."""

    def __init__(self, n_dials: int = 128, beta_min: float = 0.90, beta_max: float = 0.9995):
        super().__init__()
        self.n_dials = int(n_dials)
        self.beta_min = float(beta_min)
        self.beta_span = float(beta_max - beta_min)
        init_p = (0.992 - beta_min) / self.beta_span
        init_logit = math.log(init_p / (1.0 - init_p))
        self.beta_logit = nn.Parameter(torch.full((n_dials,), init_logit))
        self.w_in = nn.Parameter(torch.zeros(n_dials))
        self.b_in = nn.Parameter(torch.zeros(n_dials))

    def forward_sequence(self, d_seq: torch.Tensor, mu0: torch.Tensor) -> torch.Tensor:
        """Run strictly causal SSM prediction `[B, L, D]` -> `[B, L, D]`."""
        bsz, seq_len, n_dials = d_seq.shape
        one_m_beta = 1.0 - (self.beta_min + self.beta_span * torch.sigmoid(self.beta_logit))
        mamba_gate = torch.sigmoid(self.w_in.view(1, 1, n_dials) * (d_seq - mu0.view(1, 1, n_dials)) + self.b_in.view(1, 1, n_dials))
        delta = one_m_beta.view(1, 1, n_dials) * mamba_gate
        a_seq = 1.0 - delta
        u_seq = delta * d_seq

        h = mu0.view(1, n_dials).expand(bsz, n_dials)
        preds = []
        for t in range(seq_len):
            preds.append(h)
            h = a_seq[:, t, :] * h + u_seq[:, t, :]
        return torch.stack(preds, dim=1)


def _train_neural_ssm(d_q_np: np.ndarray, init_mu_np: np.ndarray, device: torch.device, steps: int = 30) -> NeuralSurpriseSSM:
    n_dials = d_q_np.shape[1]
    mod = NeuralSurpriseSSM(n_dials=n_dials).to(device)
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-2, weight_decay=1e-4)
    x_gpu = torch.from_numpy(np.ascontiguousarray(d_q_np)).float().to(device)
    mu0_gpu = torch.from_numpy(np.ascontiguousarray(init_mu_np)).float().to(device)
    win_len = min(128, len(x_gpu))
    max_start = max(1, len(x_gpu) - win_len + 1)
    bs = 32
    offsets = torch.arange(win_len, device=device)

    mod.train()
    for _ in range(steps):
        starts = torch.randint(0, max_start, (bs, 1), device=device)
        batch_seq = x_gpu[starts + offsets.unsqueeze(0)]
        h_pred = mod.forward_sequence(batch_seq, mu0_gpu)
        loss = F.huber_loss(h_pred, batch_seq, delta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mod.eval()
    return mod


def _neural_ssm_scan(
    d64: np.ndarray,
    init_mu: np.ndarray,
    gate_thr: np.ndarray,
    gate_signal: np.ndarray,
    ssm_mod: NeuralSurpriseSSM,
    gamma: float = 2.0,
) -> np.ndarray:
    """Exact float64 associative scan using trained Mamba gate + test-time surprise brake."""
    n_steps, n_dials = d64.shape
    if n_steps == 0:
        return np.empty_like(d64, dtype=np.float32)

    with torch.no_grad():
        one_m_beta = (1.0 - (ssm_mod.beta_min + ssm_mod.beta_span * torch.sigmoid(ssm_mod.beta_logit))).detach().cpu().numpy().astype(np.float64)
        w_in = ssm_mod.w_in.detach().cpu().numpy().astype(np.float64)
        b_in = ssm_mod.b_in.detach().cpu().numpy().astype(np.float64)

    lin = np.clip(w_in[None, :] * (d64 - init_mu[None, :]) + b_in[None, :], -30.0, 30.0)
    mamba_gate = 1.0 / (1.0 + np.exp(-lin))

    if gamma > 0.0:
        excess = np.maximum(0.0, gate_signal - gate_thr[None, :])
        brake = np.exp(np.clip(-float(gamma) * (excess ** 2), -50.0, 0.0))
    else:
        brake = 1.0

    delta = one_m_beta[None, :] * mamba_gate * brake
    a_seq = 1.0 - delta
    u_seq = delta * d64

    h = init_mu.copy()
    if n_steps <= 4096:
        h_hist = np.empty_like(d64)
        for t in range(n_steps):
            h_hist[t] = h
            h = a_seq[t] * h + u_seq[t]
    else:
        chunk = 256
        h_hist = np.empty_like(d64)
        for s0 in range(0, n_steps, chunk):
            s1 = min(s0 + chunk, n_steps)
            a_blk = a_seq[s0:s1]
            u_blk = u_seq[s0:s1]
            m_len = s1 - s0
            a_cum = np.ones((m_len + 1, n_dials), dtype=np.float64)
            u_cum = np.zeros((m_len + 1, n_dials), dtype=np.float64)
            for k in range(m_len):
                a_cum[k + 1] = a_blk[k] * a_cum[k]
                u_cum[k + 1] = a_blk[k] * u_cum[k] + u_blk[k]
            h_hist[s0:s1] = a_cum[:-1] * h[None, :] + u_cum[:-1]
            h = a_cum[-1] * h + u_cum[-1]

    return np.maximum(0.0, d64 - (h_hist - init_mu[None, :])).astype(np.float32)


class NeuralPeerSSMPanel:
    """Configurable panel pairing analytical or neural Zero-Diag Peer + analytical or neural SSM."""

    def __init__(
        self,
        use_neural_peer: bool,
        use_neural_ssm: bool,
        gamma: float = 2.0,
        gate_pct: float = 80.0,
        peer_weight: float = 0.5,
        tau_s: float = 0.5,
        alpha: float = 0.5,
        peer_mod: ZeroDiagPeerAttention | None = None,
        ssm_mod: NeuralSurpriseSSM | None = None,
        device: torch.device | None = None,
    ):
        self.use_neural_peer = bool(use_neural_peer)
        self.use_neural_ssm = bool(use_neural_ssm)
        self.gamma = float(gamma)
        self.gate_pct = float(gate_pct)
        self.peer_weight = float(peer_weight)
        self.tau_s = float(tau_s)
        self.alpha = float(alpha)
        self.peer_mod_ = peer_mod
        self.ssm_mod_ = ssm_mod
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.init_mu_: np.ndarray | None = None
        self.gate_thr_: np.ndarray | None = None
        self.w_peer_: np.ndarray | None = None

    def fit(self, ref_a_ew: np.ndarray, ref_b_ew: np.ndarray) -> "NeuralPeerSSMPanel":
        a_d = build_position_drift_dials(ref_a_ew).astype(np.float64)
        b_d = build_position_drift_dials(ref_b_ew).astype(np.float64)
        d_q = np.concatenate([a_d, b_d], axis=0)
        init_mu = np.mean(b_d, axis=0)

        if self.use_neural_peer:
            if self.peer_mod_ is None:
                self.peer_mod_ = _train_zero_diag_peer(d_q, self.device)
            peer_raw_b = _infer_peer_excess(self.peer_mod_, b_d, peer_weight=self.peer_weight)
        else:
            self.w_peer_ = fit_cross_dial_attention(d_q, mask_same_coord=True)
            peer_raw_b = np.maximum(0.0, b_d - self.peer_weight * (b_d @ self.w_peer_.T))

        gate_thr = np.percentile(peer_raw_b, self.gate_pct, axis=0)
        if self.use_neural_ssm and self.ssm_mod_ is None:
            self.ssm_mod_ = _train_neural_ssm(d_q, init_mu, self.device)

        self.init_mu_ = init_mu
        self.gate_thr_ = gate_thr
        return self

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.gate_thr_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
        if self.use_neural_peer:
            assert self.peer_mod_ is not None
            gate_sig = _infer_peer_excess(self.peer_mod_, d, peer_weight=self.peer_weight)
        else:
            assert self.w_peer_ is not None
            gate_sig = np.maximum(0.0, d - self.peer_weight * (d @ self.w_peer_.T))

        if self.use_neural_ssm:
            assert self.ssm_mod_ is not None
            d_adj = _neural_ssm_scan(d, self.init_mu_, self.gate_thr_, gate_sig, self.ssm_mod_, gamma=self.gamma).astype(np.float64)
        else:
            d_adj = _diagonal_ssm_scan(d, self.init_mu_, self.gate_thr_, gate_sig, betas=(0.992, 0.999), gamma=self.gamma).astype(np.float64)
        return scale_normalized_saliency_rms(d_adj, tau_s=self.tau_s, alpha=self.alpha)


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams_file = ROOT / "reports" / "streams_taildiag_9.txt"
    stream_list = [tuple(ln.strip().split(":", 1)) for ln in streams_file.read_text().splitlines() if ln.strip()]
    seeds = [42, 123, 456]
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)

    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ablation_neural_ssm_peer_9streams.csv"
    rows: list[dict[str, Any]] = []

    for s_idx, (ds, ch) in enumerate(stream_list, start=1):
        key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        tr_w, q_w, va_w, te_w, _ = _split_nominal_dev_4block(train, test)
        k_ch = int(train.shape[1])

        mid_q = len(q_w) // 2
        q_a_w, q_b_w = q_w[:mid_q], q_w[mid_q:]
        n_cal_w = (len(va_w) - S) // 2
        cal_w = va_w[:n_cal_w]
        hold_w = va_w[n_cal_w + S :]
        len_cal = len(cal_w) + C + S - 1
        len_hold = len(hold_w) + C + S - 1
        len_test = len(test)
        length_regime = "Short (tr_w < 100)" if len(tr_w) < 100 else "Long (tr_w >= 250)"

        print(f"[{s_idx}/{len(stream_list)}] {key} (K={k_ch}, tr={len(tr_w)}, q={len(q_w)}, regime={length_regime})", flush=True)

        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            enc = LaminarEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, dyadic_min_channels=25, proj_dim=None)
            model = LaminarJEPAModel(enc, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3).to(device)
            _train_fixed_epochs(model, tr_w, cfg, epochs=15, device=device)
            model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
            with torch.no_grad():
                _, qa_ew = model.extract_raw_and_whitened_residuals(q_a_w, context_len=C, batch_size=512)
                _, qb_ew = model.extract_raw_and_whitened_residuals(q_b_w, context_len=C, batch_size=512)
                _, cal_ew = model.extract_raw_and_whitened_residuals(cal_w, context_len=C, batch_size=512)
                _, hold_ew = model.extract_raw_and_whitened_residuals(hold_w, context_len=C, batch_size=512)
                _, te_ew = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=512)
            del model

            a_d = build_position_drift_dials(qa_ew).astype(np.float64)
            b_d = build_position_drift_dials(qb_ew).astype(np.float64)
            d_q = np.concatenate([a_d, b_d], axis=0)
            init_mu = np.mean(b_d, axis=0)

            torch.manual_seed(sd)
            peer_mod = _train_zero_diag_peer(d_q, device)
            ssm_mod = _train_neural_ssm(d_q, init_mu, device)

            arms = [
                ("Analytical_SSM_Peer", UnifiedPeerSSMPanel(mode="unified_gate")),
                ("Neural_ZeroDiag_Peer", NeuralPeerSSMPanel(use_neural_peer=True, use_neural_ssm=False, gamma=2.0, peer_mod=peer_mod, device=device)),
                ("Neural_SurpriseSSM", NeuralPeerSSMPanel(use_neural_peer=False, use_neural_ssm=True, gamma=2.0, ssm_mod=ssm_mod, device=device)),
                ("Neural_Mamba_ZeroDiagPeer", NeuralPeerSSMPanel(use_neural_peer=True, use_neural_ssm=True, gamma=2.0, peer_mod=peer_mod, ssm_mod=ssm_mod, device=device)),
                ("Neural_Mamba_NoBrake", NeuralPeerSSMPanel(use_neural_peer=True, use_neural_ssm=True, gamma=0.0, peer_mod=peer_mod, ssm_mod=ssm_mod, device=device)),
            ]

            for arm_name, panel in arms:
                res = _score_scalar_panel(panel, qa_ew, qb_ew, cal_ew, hold_ew, te_ew, len_cal, len_hold, len_test, y)
                for m_name, vals in res.items():
                    if not (np.isfinite(vals["f1"]) and np.isfinite(vals["hold_fpr"])):
                        raise RuntimeError(f"Non-finite metrics for {key} sd={sd} arm={arm_name} map={m_name}.")
                    rows.append({
                        "stream": key, "k_ch": k_ch, "regime": length_regime, "seed": sd,
                        "arm": arm_name, "mapping": m_name, **vals,
                    })

        atomic_write_csv(pd.DataFrame(rows), out_csv)

    df = pd.DataFrame(rows)
    _summarize_table(df, baseline_arm="Analytical_SSM_Peer", title="NEURAL ZERO-DIAG PEER & SURPRISE-SSM ABLATION (Overall N=9 streams, 3 seeds)")
    _summarize_table(df, baseline_arm="Analytical_SSM_Peer", title="STRATIFIED BY STREAM LENGTH (Short N=5 vs Long N=4)", extra_group="regime")
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved: {out_csv}")


if __name__ == "__main__":
    main()
