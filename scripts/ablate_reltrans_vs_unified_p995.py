#!/usr/bin/env python3
"""Paper-Protocol Flagship Showdown: Rel.-Trans. vs. Unified Data-Driven & Neural SSM (p99.5, Causal).

Evaluates 7 same-checkpoint L-JEPA scoring rules on all 19 non-GHL dev streams (`reports/streams_19_nonghl.txt`)
x 3 seeds (`42, 123, 456`) using the paper's exact causal `trailing` mapping, exact `p99.5` cutoff (no `1.12`
safety multiplier), and `exact_pauc_er` (`pA@5`, `pA@1`):
  1. Binary_Voting_p995        : 128-dial binary tripwire count (`tau=p98.5(cal)`) at exact `p99.5`
  2. ZCA_Softmax_p995          : `scale_normalized_saliency_rms` over 128 P+D dials at `p99.5`
  3. RelTrans_Paper_Flagship   : Stock `RelationalTransitionDialPanel()` at `p99.5`
  4. SSM_Peer_Separate         : Stock `SelectiveSSMRelDialPanel()` at `p99.5`
  5. Opt1_UnifiedSSM_GateOnly  : Zero-magic-number `DataDrivenUnifiedSSMPanel` (peer in gate only)
  6. Opt1_UnifiedSSM_GateAndSub: `DataDrivenUnifiedSSMPanel` + adaptive output-level peer subtraction
  7. Opt2_NeuralSSM_GateAndSub : Trained `NeuralSurpriseSSM` + adaptive OLS `lam_peer` gate & output subtraction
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
from sklearn.metrics import average_precision_score

from ablate_flagship_options_dev19 import (
    AdaptiveNeuralSSMPanel,
    DataDrivenUnifiedSSMPanel,
    _associative_affine_scan,
    _bootstrap_ci,
)
from ablate_neural_ssm_peer import _train_neural_ssm
from ablate_unified_ssm_and_fluid_losses import _paired_wilcoxon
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
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from src.models.laminar_jepa import LaminarJEPAModel, LaminarEncoder
from src.scoring.laminar_panel import aggregate_vector_stream, build_position_drift_dials
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    SelectiveSSMRelDialPanel,
    scale_normalized_saliency_rms,
)


def _segments_from_labels(y_bin: np.ndarray) -> list[tuple[int, int]]:
    """Extract half-open `[start, end)` contiguous anomaly intervals where `y_bin == 1`."""
    arr = np.asarray(y_bin, dtype=int)
    if arr.size == 0 or not np.any(arr == 1):
        return []
    padded = np.concatenate(([0], arr, [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


class UnifiedDataDrivenGateSubPanel(DataDrivenUnifiedSSMPanel):
    """DataDrivenUnifiedSSMPanel with adaptive output-level peer subtraction before saliency RMS."""

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.w_peer_ is not None and self.lam_peer_ is not None
        assert self.one_m_beta_ is not None and self.gate_thr_ is not None and self.brake_scale_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
        gate_sig = np.maximum(0.0, d - self.lam_peer_[None, :] * (d @ self.w_peer_.T))
        z_exc = np.maximum(0.0, gate_sig - self.gate_thr_[None, :]) / self.brake_scale_[None, :]
        brake = np.exp(np.clip(-0.5 * (z_exc ** 2), -50.0, 0.0))
        delta = self.one_m_beta_[None, :] * brake
        d_adj = _associative_affine_scan(d, self.init_mu_, delta).astype(np.float64)
        d_sub = np.maximum(0.0, d_adj - self.lam_peer_[None, :] * (d_adj @ self.w_peer_.T))
        return scale_normalized_saliency_rms(d_sub, tau_s=self.tau_s, alpha=self.alpha)


class NeuralSSMGateSubPanel(AdaptiveNeuralSSMPanel):
    """AdaptiveNeuralSSMPanel (closed peer) with adaptive output-level peer subtraction."""

    def score_windows(self, ew: np.ndarray) -> np.ndarray:
        assert self.init_mu_ is not None and self.w_peer_ is not None and self.lam_peer_ is not None
        assert self.gate_thr_ is not None and self.brake_scale_ is not None and self.ssm_mod_ is not None
        d = build_position_drift_dials(ew).astype(np.float64)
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
        d_sub = np.maximum(0.0, d_adj - self.lam_peer_[None, :] * (d_adj @ self.w_peer_.T))
        return scale_normalized_saliency_rms(d_sub, tau_s=self.tau_s, alpha=self.alpha)


def _score_trailing_p995(
    cal_s: np.ndarray,
    hold_s: np.ndarray,
    te_s: np.ndarray,
    len_cal: int,
    len_hold: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Evaluate scalar window scores under strictly causal `trailing` mapping and exact `p99.5` cutoff."""
    cp, cm = aggregate_vector_stream(cal_s[:, None], len_cal, C, S, "trailing")
    hp, hm = aggregate_vector_stream(hold_s[:, None], len_hold, C, S, "trailing")
    tp, tm = aggregate_vector_stream(te_s[:, None], len_test, C, S, "trailing")
    c_pts, h_pts, t_pts = cp[cm, 0], hp[hm, 0], tp[tm, 0]

    thr = float(np.percentile(c_pts, 99.5))
    hold_pred = (h_pts > thr).astype(int)
    test_pred = (t_pts > thr).astype(int)
    tl = y_test[tm]
    has_both = bool(np.any(tl == 1) and np.any(tl == 0))

    mt = compute_metrics(tl, test_pred, scores=t_pts, valid_mask=np.ones_like(tl, dtype=bool), use_pa=False)
    er, dl = event_stats(tl, test_pred)
    segs = _segments_from_labels(tl)
    pauc = exact_pauc_er(t_pts, tl, segs, max_fprs=(0.05, 0.01), randomized_ties=False)
    pr = float(average_precision_score(tl, t_pts)) if has_both else float("nan")

    return {
        "pt_f1": float(mt.get("f1", 0.0)),
        "er": float(er) if er == er else float("nan"),
        "delay": float(dl) if dl == dl else float("nan"),
        "hFPR": float(hold_pred.mean()) if len(hold_pred) > 0 else 0.0,
        "tFPR": float(test_pred[tl == 0].mean()) if np.any(tl == 0) else 0.0,
        "pr_auc": pr,
        "pA05": float(pauc["exact_pauc_05"]),
        "pA01": float(pauc["exact_pauc_01"]),
    }


def _print_table(df: pd.DataFrame, title: str, subset_mask: pd.Series | None = None) -> None:
    sub = df if subset_mask is None else df[subset_mask]
    if sub.empty:
        return
    arm_order = [
        "Binary_Voting_p995",
        "ZCA_Softmax_p995",
        "RelTrans_Paper_Flagship",
        "SSM_Peer_Separate",
        "Opt1_UnifiedSSM_GateOnly",
        "Opt1_UnifiedSSM_GateAndSub",
        "Opt2_NeuralSSM_GateAndSub",
    ]
    st = sub.groupby(["arm", "stream"], as_index=False)[["pt_f1", "er", "hFPR", "tFPR", "pr_auc", "pA05", "pA01"]].mean()
    anchor = st[st["arm"] == "RelTrans_Paper_Flagship"].set_index("stream")
    print(f"\n=== {title} (N={st['stream'].nunique()} streams) ===")
    hdr = (
        f"{'Rule':<27} | {'Pt-F1':>5} | {'ER':>5} | {'hFPR':>6} | {'tFPR':>6} | "
        f"{'PR':>5} | {'pA@5':>5} | {'pA@1':>5} | {'dpA@5 vs Rel [95% CI]':>23} | {'p(pA5)':>6} | {'W/L/T':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for arm in arm_order:
        a_df = st[st["arm"] == arm]
        if a_df.empty:
            continue
        a = a_df.set_index("stream").reindex(anchor.index)
        diff = (a["pA05"] - anchor["pA05"]).to_numpy()
        ci = _bootstrap_ci(diff)
        p_val = 1.0 if arm == "RelTrans_Paper_Flagship" else _paired_wilcoxon(a["pA05"].to_numpy(), anchor["pA05"].to_numpy())
        valid = diff[np.isfinite(diff)]
        w = int(np.sum(valid > 1e-4))
        l = int(np.sum(valid < -1e-4))
        t = int(len(valid) - w - l)
        print(
            f"{arm:<27} | {a['pt_f1'].mean():>5.3f} | {a['er'].mean():>5.3f} | "
            f"{a['hFPR'].mean():>6.4f} | {a['tFPR'].mean():>6.4f} | "
            f"{a['pr_auc'].mean():>5.3f} | {a['pA05'].mean():>5.3f} | {a['pA01'].mean():>5.3f} | "
            f"{np.nanmean(diff):>+6.3f} [{ci[0]:>+6.3f}, {ci[1]:>+6.3f}] | {p_val:>6.4f} | {w}/{l}/{t}"
        )


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stream_list = [tuple(ln.strip().split(":", 1)) for ln in (ROOT / "reports" / "streams_19_nonghl.txt").read_text().splitlines() if ln.strip()]
    seeds = [42, 123, 456]
    cfg = CSMConfig(model_type="laminar_jepa", context_size=C, suspect_size=S, latent_dim=32)

    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ablation_reltrans_vs_unified_p995_dev19.csv"

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    counts: dict[tuple[str, int], int] = {}
    for r in rows:
        k = (str(r["stream"]), int(r["seed"]))
        counts[k] = counts.get(k, 0) + 1
    done_pairs = {k for k, v in counts.items() if v >= 7}

    for s_idx, (ds, ch) in enumerate(stream_list, start=1):
        key = f"{ds}:{ch}"
        if all((key, sd) in done_pairs for sd in seeds):
            print(f"[{s_idx}/{len(stream_list)}] {key} (cached)", flush=True)
            continue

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
        regime = "Short (tr_w < 100)" if len(tr_w) < 100 else "Long (tr_w >= 250)"

        print(f"[{s_idx}/{len(stream_list)}] {key} (K={k_ch}, tr={len(tr_w)}, q={len(q_w)}, {regime})", flush=True)

        for sd in seeds:
            if (key, sd) in done_pairs:
                continue
            rows = [r for r in rows if not (str(r["stream"]) == key and int(r["seed"]) == sd)]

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

            # 1. Binary Voting at exact p99.5
            cal_pd = build_position_drift_dials(cal_ew)
            hold_pd = build_position_drift_dials(hold_ew)
            te_pd = build_position_drift_dials(te_ew)
            tau_pd = np.percentile(cal_pd, 98.5, axis=0, keepdims=True) + 1e-4
            res_bv = _score_trailing_p995(
                (cal_pd > tau_pd).sum(axis=1).astype(np.float32),
                (hold_pd > tau_pd).sum(axis=1).astype(np.float32),
                (te_pd > tau_pd).sum(axis=1).astype(np.float32),
                len_cal, len_hold, len_test, y,
            )
            rows.append({"stream": key, "k_ch": k_ch, "regime": regime, "seed": sd, "arm": "Binary_Voting_p995", **res_bv})

            # 2. ZCA Softmax at exact p99.5
            res_sm = _score_trailing_p995(
                scale_normalized_saliency_rms(cal_pd, tau_s=0.5, alpha=0.5),
                scale_normalized_saliency_rms(hold_pd, tau_s=0.5, alpha=0.5),
                scale_normalized_saliency_rms(te_pd, tau_s=0.5, alpha=0.5),
                len_cal, len_hold, len_test, y,
            )
            rows.append({"stream": key, "k_ch": k_ch, "regime": regime, "seed": sd, "arm": "ZCA_Softmax_p995", **res_sm})

            # Pre-train NeuralSurpriseSSM once on disjoint q_w
            a_d = build_position_drift_dials(qa_ew).astype(np.float64)
            b_d = build_position_drift_dials(qb_ew).astype(np.float64)
            d_q = np.concatenate([a_d, b_d], axis=0)
            torch.manual_seed(sd)
            ssm_mod = _train_neural_ssm(d_q, np.mean(b_d, axis=0), device)

            # 3-7. Relational / SSM Panels at exact p99.5
            panel_jobs = [
                ("RelTrans_Paper_Flagship", RelationalTransitionDialPanel()),
                ("SSM_Peer_Separate", SelectiveSSMRelDialPanel()),
                ("Opt1_UnifiedSSM_GateOnly", DataDrivenUnifiedSSMPanel()),
                ("Opt1_UnifiedSSM_GateAndSub", UnifiedDataDrivenGateSubPanel()),
                ("Opt2_NeuralSSM_GateAndSub", NeuralSSMGateSubPanel(use_neural_peer=False, ssm_mod=ssm_mod, device=device)),
            ]
            for arm_name, panel in panel_jobs:
                panel.fit(qa_ew, qb_ew)
                res_p = _score_trailing_p995(
                    panel.score_windows(cal_ew),
                    panel.score_windows(hold_ew),
                    panel.score_windows(te_ew),
                    len_cal, len_hold, len_test, y,
                )
                rows.append({"stream": key, "k_ch": k_ch, "regime": regime, "seed": sd, "arm": arm_name, **res_p})

        atomic_write_csv(pd.DataFrame(rows), out_csv)

    df = pd.DataFrame(rows)
    _print_table(df, "OVERALL CAUSAL p99.5 SHOWDOWN (Paper Protocol)")
    _print_table(df, "SHORT STREAMS (tr_w < 100)", subset_mask=(df["regime"] == "Short (tr_w < 100)"))
    _print_table(df, "LONG STREAMS (tr_w >= 250)", subset_mask=(df["regime"] == "Long (tr_w >= 250)"))
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved: {out_csv}")


if __name__ == "__main__":
    main()
