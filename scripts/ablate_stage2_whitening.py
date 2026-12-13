#!/usr/bin/env python3
"""Subset Ablation: Can Training-Time Residual Isotropy Replace Stage 2 ZCA Whitening?

Evaluates on the 9-stream subset (`reports/streams_taildiag_9.txt`) x 3 seeds (`42, 123, 456`):
  Trainable Arms (2):
    1. Base_VICReg   : Stock LaminarJEPAModel (MSE + VICReg embedding hinge)
    2. ResidIso_Loss : Base_VICReg + scale-invariant residual isotropy penalty on `z_tgt - z_pred`

  Stage 2 Residual Whitening Modes (4, fitted strictly on `tr_w`):
    1. NoWhiten_Raw    : Centered raw residuals (`raw - mu_tr`), zero scaling/decorrelation
    2. Diag_Std        : Per-(horizon, coord) diagonal standardization `(raw - mu_tr) / (std_tr + 1e-4)`
    3. Shared_32x32_ZCA: Kronecker shared 32x32 ZCA across pooled horizons
    4. Full_96x96_ZCA  : Stock `(M*D) x (M*D)` resolvent precision ZCA

All 2 x 4 = 8 combinations are scored under both `PD_Quorum_128` and `SSM_Peer_UnifiedGate`
across `trailing` and `smear` mappings.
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

from ablate_unified_ssm_and_fluid_losses import (
    UnifiedPeerSSMPanel,
    _score_pd_quorum,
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
from src.models.jepa.alien_jepas import _whitening_defect_loss
from src.models.laminar_jepa import LaminarJEPAModel, LaminarEncoder


class ResidIsotropyLaminarJEPA(LaminarJEPAModel):
    """Laminar-JEPA (L-JEPA) augmented with scale-invariant residual isotropy regularization."""

    def __init__(self, context_encoder: torch.nn.Module, iso_weight: float = 0.25, **kwargs):
        super().__init__(context_encoder, **kwargs)
        self.iso_weight = float(iso_weight)

    @staticmethod
    def _residual_isotropy_loss(err: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        """Scale-free variance equalization + correlation decorrelation on `[B, D]` residuals."""
        bsz, dim = err.shape
        if bsz <= 1:
            return err.new_zeros(())
        ec = err - err.mean(dim=0, keepdim=True)
        sd = torch.sqrt(ec.var(dim=0, unbiased=False) + eps)
        iso_var = ((sd / (sd.mean() + eps)) - 1.0).pow(2).mean()
        en = ec / sd.unsqueeze(0)
        corr = (en.T @ en) / float(bsz - 1)
        off = corr - torch.diag(torch.diag(corr))
        iso_corr = off.pow(2).sum() / float(max(dim, 1))
        return iso_var + 0.5 * iso_corr

    def compute_objective(self, ctx: torch.Tensor, tgt: torch.Tensor, config=None, **kwargs):
        _, _, _, z_sub_pred, z_sub_tgt = self.forward(ctx, tgt)
        assert z_sub_tgt is not None
        m_cnt = self.num_horizons
        weights = [0.50 / max(m_cnt - 1, 1)] * (m_cnt - 1) + [0.50]

        loss = sum(
            w_m
            * (
                F.mse_loss(z_sub_pred[:, m, :], z_sub_tgt[:, m, :])
                + _whitening_defect_loss(z_sub_pred[:, m, :], gamma=0.75)
                + self.iso_weight * self._residual_isotropy_loss(z_sub_tgt[:, m, :] - z_sub_pred[:, m, :])
            )
            for m, w_m in enumerate(weights)
        )
        return loss, {"loss": float(loss.detach().item())}


def _fit_and_apply_stage2_modes(
    raw_tr: np.ndarray,
    raw_splits: dict[str, np.ndarray],
    full_zca_splits: dict[str, np.ndarray],
    reg: float = 1e-3,
) -> dict[str, dict[str, np.ndarray]]:
    """Build 4 Stage 2 residual representations strictly from `raw_tr` moments."""
    r64 = raw_tr.astype(np.float64, copy=False)
    mu_md = r64.mean(axis=0, keepdims=True)
    sd_md = np.std(r64, axis=0, keepdims=True) + 1e-4

    # Shared 32x32 Kronecker ZCA across pooled horizons
    pooled = r64.reshape(-1, r64.shape[-1])
    mu_d = pooled.mean(axis=0, keepdims=True)
    xc = pooled - mu_d
    cov_d = (xc.T @ xc) / float(max(len(pooled), 1))
    cov_d = 0.5 * (cov_d + cov_d.T) + reg * np.eye(cov_d.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_d)
    if not (np.all(np.isfinite(eigvals)) and np.all(eigvals > 0.0)):
        raise RuntimeError("Non-finite or non-positive eigenvalues in Shared_32x32_ZCA.")
    w_zca = (eigvecs / np.sqrt(eigvals)[None, :]) @ eigvecs.T

    out: dict[str, dict[str, np.ndarray]] = {
        "NoWhiten_Raw": {},
        "Diag_Std": {},
        "Shared_32x32_ZCA": {},
        "Full_96x96_ZCA": full_zca_splits,
    }
    for name, arr in raw_splits.items():
        a64 = arr.astype(np.float64, copy=False)
        out["NoWhiten_Raw"][name] = (a64 - mu_md).astype(np.float32)
        out["Diag_Std"][name] = ((a64 - mu_md) / sd_md).astype(np.float32)
        out["Shared_32x32_ZCA"][name] = ((a64 - mu_d[None, :, :]) @ w_zca.T).astype(np.float32)
    return out


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams_file = ROOT / "reports" / "streams_taildiag_9.txt"
    stream_list = [tuple(ln.strip().split(":", 1)) for ln in streams_file.read_text().splitlines() if ln.strip()]
    seeds = [42, 123, 456]
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)

    train_arms = [
        ("Base_VICReg", lambda k_ch: LaminarJEPAModel(
            LaminarEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, dyadic_min_channels=25, proj_dim=None),
            latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3,
        )),
        ("ResidIso_Loss", lambda k_ch: ResidIsotropyLaminarJEPA(
            LaminarEncoder(k_ch, latent_dim=32, filters=48, tcn_layers=4, dyadic_min_channels=25, proj_dim=None),
            iso_weight=0.25, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3,
        )),
    ]

    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ablation_stage2_whitening_9streams.csv"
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

        print(f"[{s_idx}/{len(stream_list)}] {key} (K={k_ch}, tr={len(tr_w)}, cal={len(cal_w)}, hold={len(hold_w)})", flush=True)

        for sd in seeds:
            for t_name, m_factory in train_arms:
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = m_factory(k_ch).to(device)
                _train_fixed_epochs(model, tr_w, cfg, epochs=15, device=device)

                with torch.no_grad():
                    raw_tr, _ = model.extract_raw_and_whitened_residuals(tr_w, context_len=C, batch_size=512)
                model.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
                with torch.no_grad():
                    raw_qa, zca_qa = model.extract_raw_and_whitened_residuals(q_a_w, context_len=C, batch_size=512)
                    raw_qb, zca_qb = model.extract_raw_and_whitened_residuals(q_b_w, context_len=C, batch_size=512)
                    raw_cal, zca_cal = model.extract_raw_and_whitened_residuals(cal_w, context_len=C, batch_size=512)
                    raw_hold, zca_hold = model.extract_raw_and_whitened_residuals(hold_w, context_len=C, batch_size=512)
                    raw_te, zca_te = model.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=512)
                del model

                modes = _fit_and_apply_stage2_modes(
                    raw_tr,
                    {"qa": raw_qa, "qb": raw_qb, "cal": raw_cal, "hold": raw_hold, "te": raw_te},
                    {"qa": zca_qa, "qb": zca_qb, "cal": zca_cal, "hold": zca_hold, "te": zca_te},
                )

                for w_mode, sp in modes.items():
                    if not (np.all(np.isfinite(sp["cal"])) and np.all(np.isfinite(sp["te"]))):
                        raise RuntimeError(f"Non-finite residuals for {key} sd={sd} arm={t_name}__{w_mode}")
                    arm_label = f"{t_name}__{w_mode}"

                    res_pd = _score_pd_quorum(sp["cal"], sp["hold"], sp["te"], len_cal, len_hold, len_test, y)
                    for m_name, vals in res_pd.items():
                        rows.append({
                            "stream": key, "k_ch": k_ch, "seed": sd, "train_arm": t_name,
                            "stage2_mode": w_mode, "arm": arm_label, "scorer": "PD_Quorum_128",
                            "mapping": m_name, **vals,
                        })

                    res_ssm = _score_scalar_panel(
                        UnifiedPeerSSMPanel(mode="unified_gate"),
                        sp["qa"], sp["qb"], sp["cal"], sp["hold"], sp["te"],
                        len_cal, len_hold, len_test, y,
                    )
                    for m_name, vals in res_ssm.items():
                        rows.append({
                            "stream": key, "k_ch": k_ch, "seed": sd, "train_arm": t_name,
                            "stage2_mode": w_mode, "arm": arm_label, "scorer": "SSM_Peer_UnifiedGate",
                            "mapping": m_name, **vals,
                        })

        atomic_write_csv(pd.DataFrame(rows), out_csv)

    df = pd.DataFrame(rows)
    _summarize_table(
        df,
        baseline_arm="Base_VICReg__Full_96x96_ZCA",
        title="STAGE 2 WHITENING & RESIDUAL ISOTROPY ABLATION (N=9 streams, 3 seeds)",
        extra_group="scorer",
    )
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved: {out_csv}")


if __name__ == "__main__":
    main()
