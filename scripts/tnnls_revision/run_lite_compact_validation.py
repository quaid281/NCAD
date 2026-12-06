"""Dev-19 validation of the combined Lite-Compact candidate (19 streams x 3 seeds).

Combines the three parsimony winners identified in `run_lite_parsimony_sweep.py`:
  1. Depth3            : 3 dense TCN blocks (dilations {1, 2, 4}; -19% params, -21% latency)
  2. NoStem            : removes dead-weight channel_stem + stem_gate (-19% latency)
  3. Shared 32x32 ZCA  : Kronecker shared whitening (I_M (x) Omega_D^{1/2}), dropping Eq. (4) & X_q

Evaluates strictly on the 19 non-GHL development streams (`dev19_4block`, 3 seeds):
  - Base                    : Loaded from `lite_parsimony_sweep_dev19.csv` (or run if absent)
  - Compact_FullZCA_Xq      : Depth3 + NoStem with stock 96x96 ZCA + X_q (architecture combo alone)
  - Compact_SameSplit       : Depth3 + NoStem + Shared 32x32 ZCA (u=1e-3), NO X_q, exact same fit/cal/hold
  - Compact_SameSplit_u1e2  : Depth3 + NoStem + Shared 32x32 ZCA (u=1e-2), NO X_q, exact same fit/cal/hold
  - Compact_ReclaimCal      : Same checkpoint as Compact_SameSplit, reclaiming X_q into X_cal (exact same X_hold)
  - Compact_ReclaimFit      : Depth3 + NoStem + Shared 32x32 ZCA (u=1e-3), NO X_q, reclaiming X_q into X_fit
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "reviewer_analyses", ROOT / "scripts" / "tnnls_revision"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

from common_eval import (
    apply_horizon_whitening_operator,
    atomic_write_csv,
    atomic_write_json,
    fit_horizon_whitening_operator,
)
from run_lite_parsimony_sweep import _bootstrap_ci, _extract_raw_and_white_cached, _measure_gpu_batch_ms
from scripts.run_laminar_paired_benchmarks import (
    C,
    CSMConfig,
    S,
    W,
    _build_schedule,
    _split_nominal_dev_4block,
    _standardize_arrays,
    _train_fixed_epochs,
    compute_metrics,
    event_stats,
    load_stream,
)
from src.data.data_loader import DataLoader
from src.models.laminar_lite import LaminarJEPALiteModel, LaminarLiteEncoder
from src.scoring.circuit_breaker_panel import aggregate_vector_stream, stabilize_whitened_subblocks
from src.scoring.laminar_lite_panel import (
    PositionDriftLitePanel,
    aggregate_prefix_pd_stream,
    build_position_drift_dials,
)


def _build_compact(k_ch: int, device: torch.device) -> LaminarJEPALiteModel:
    enc = LaminarLiteEncoder(
        input_dim=k_ch,
        latent_dim=32,
        filters=48,
        tcn_layers=3,
        dyadic_min_channels=25,
        proj_dim=None,
    )
    enc.channel_stem = None
    enc.stem_gate = None
    return LaminarJEPALiteModel(enc, latent_dim=32, predictor_hidden_dim=64, ema_decay=0.996, num_horizons=3).to(device)


@torch.no_grad()
def _measure_cpu_window_ms(model: LaminarJEPALiteModel, sample_w: np.ndarray, context_len: int = C) -> float:
    """Measure single-window single-thread CPU latency (ms/window) on a CPU copy."""
    orig_threads = torch.get_num_threads()
    cpu_model = LaminarJEPALiteModel(
        LaminarLiteEncoder(
            input_dim=int(sample_w.shape[-1]),
            latent_dim=model.latent_dim,
            filters=model.context_encoder.filters,
            tcn_layers=model.context_encoder.tcn_layers,
            dyadic_min_channels=model.context_encoder.dyadic_min_channels,
            proj_dim=None,
        ),
        latent_dim=model.latent_dim,
        predictor_hidden_dim=64,
        ema_decay=0.996,
        num_horizons=model.num_horizons,
    ).cpu().eval()
    if model.context_encoder.channel_stem is None:
        cpu_model.context_encoder.channel_stem = None
        cpu_model.context_encoder.stem_gate = None
        cpu_model.target_encoder.channel_stem = None
        cpu_model.target_encoder.stem_gate = None
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    x = torch.from_numpy(np.ascontiguousarray(sample_w[:1])).float()
    ctx, tgt = x[:, :context_len], x[:, context_len:]
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            for _ in range(3):
                cpu_model.forward(ctx, tgt)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                cpu_model.forward(ctx, tgt)
                times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(orig_threads)
    return float(np.median(times))


def _score_explicit_cal_hold(
    cal_ew: np.ndarray,
    hold_ew: np.ndarray,
    te_ew: np.ndarray,
    len_cal: int,
    len_hold: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Score P+D single-quorum panel with explicit disjoint calibration and holdout arrays."""
    num_horizons = int(cal_ew.shape[1])
    cal_pd = build_position_drift_dials(cal_ew)
    hold_pd = build_position_drift_dials(hold_ew)
    te_pd = build_position_drift_dials(te_ew)

    tau = np.percentile(cal_pd, 98.5, axis=0, keepdims=True) + 1e-4
    b_cal = (cal_pd > tau).astype(np.float32)
    b_hold = (hold_pd > tau).astype(np.float32)
    b_te = (te_pd > tau).astype(np.float32)
    n_dials = float(b_cal.shape[1])
    floor_bal = max(2.0, 3.5 * (n_dials / 128.0))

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
        pr = float(average_precision_score(tl, t_cnt)) if has_both else 0.0
        out[mapping] = {
            "f1": float(mt.get("f1", 0.0)),
            "pr_auc": pr,
            "event_recall": float(er) if er == er else float("nan"),
            "delay": float(dl) if dl == dl else float("nan"),
            "hold_fpr": float(hold_pred.mean()) if len(hold_pred) > 0 else 0.0,
            "test_fpr": float(test_pred[tl == 0].mean()) if np.any(tl == 0) else 0.0,
            "n_cal": int(len(c_cnt)),
        }
    return out


def _score_standard_panel(
    panel: PositionDriftLitePanel,
    va_ew: np.ndarray,
    te_ew: np.ndarray,
    len_va: int,
    len_test: int,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    n_cal_w = len(va_ew) // 2
    bits = panel.calibrate_and_trip_windows(va_ew, te_ew, n_cal_w)
    out: dict[str, dict[str, float]] = {}
    for mapping in ("trailing", "smear"):
        dec = panel.evaluate_stream_decisions(bits, len_va, len_test, mapping)
        tl = y_test[dec.valid_mask]
        has_both = bool(np.any(tl == 1) and np.any(tl == 0))
        mt = compute_metrics(tl, dec.test_pred_balanced, scores=dec.test_switch_counts,
                             valid_mask=np.ones_like(tl, dtype=bool), use_pa=False)
        er, dl = event_stats(tl, dec.test_pred_balanced)
        pr = float(average_precision_score(tl, dec.test_switch_counts)) if has_both else 0.0
        out[mapping] = {
            "f1": float(mt.get("f1", 0.0)),
            "pr_auc": pr,
            "event_recall": float(er) if er == er else float("nan"),
            "delay": float(dl) if dl == dl else float("nan"),
            "hold_fpr": float(dec.hold_pred_balanced.mean()) if len(dec.hold_pred_balanced) > 0 else 0.0,
            "test_fpr": float(dec.test_pred_balanced[tl == 0].mean()) if np.any(tl == 0) else 0.0,
            "n_cal": int(len(dec.cal_switch_counts)),
        }
    return out


def _split_reclaim_helpers(train: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    """Build both standard 4-block arrays and X_q-reclaimed splits (strictly disjoint, S-step gaps)."""
    n_tot = len(train)
    n_val = int(n_tot * 0.35)
    n_tr = n_tot - n_val
    offset_va = max(256, int(n_tot * 0.15))
    n_fit = n_tr - offset_va

    # Standard fit/q/va/te (identical to _split_nominal_dev_4block)
    tr_s, post_s, va_s, te_s = _standardize_arrays(train[:n_fit], train[n_fit:], train[-n_val:], test)
    tr_w = DataLoader.create_windows(tr_s, W, step=16, copy=False)
    post_w = DataLoader.create_windows(post_s, W, step=1, copy=False)
    q_end = offset_va - S
    q_w = post_w[max(0, q_end - 2048) : q_end]
    va_w = DataLoader.create_windows(va_s, W, step=1, copy=False)
    te_w = DataLoader.create_windows(te_s, W, step=1, copy=False)

    # Reclaim X_q into X_cal (exact same X_fit and exact same X_hold tail, S-step gaps on both ends)
    n_cal_base = len(va_w) // 2
    cal_ext_s = post_s[S : offset_va + n_cal_base + W - 1]
    hold_s = post_s[offset_va + n_cal_base + S :]
    cal_ext_w = DataLoader.create_windows(cal_ext_s, W, step=1, copy=False)
    hold_w = DataLoader.create_windows(hold_s, W, step=1, copy=False)

    # Reclaim X_q into X_fit (fit up to n_tr - S; exact same va_s = train[-n_val:])
    fit_ext_len = n_tr - S
    tr_ext_s, va_ext_s, te_ext_s = _standardize_arrays(train[:fit_ext_len], train[-n_val:], test)
    tr_ext_w = DataLoader.create_windows(tr_ext_s, W, step=16, copy=False)
    va_ext_w = DataLoader.create_windows(va_ext_s, W, step=1, copy=False)
    te_ext_w = DataLoader.create_windows(te_ext_s, W, step=1, copy=False)

    return {
        "tr_w": tr_w, "q_w": q_w, "va_w": va_w, "te_w": te_w, "len_va": n_val,
        "cal_ext_w": cal_ext_w, "hold_w": hold_w, "len_cal_ext": len(cal_ext_s), "len_hold": len(hold_s),
        "tr_ext_w": tr_ext_w, "va_ext_w": va_ext_w, "te_ext_w": te_ext_w,
    }


def _summarize(df: pd.DataFrame) -> dict[str, Any]:
    s_avg = df.groupby(["arm", "mapping", "stream"]).mean(numeric_only=True).reset_index()
    cols = ["f1", "pr_auc", "event_recall", "delay", "hold_fpr", "test_fpr",
            "params_train", "tot_mib", "batch_ms", "cpu_ms", "n_cal"]
    present = [c for c in cols if c in s_avg.columns]
    summary: dict[str, Any] = {"arms": {}, "paired_vs_base": {}}
    for mp in ("trailing", "smear"):
        sub = s_avg[s_avg["mapping"] == mp]
        summary["arms"][mp] = sub.groupby("arm")[present].mean().to_dict(orient="index")
        base_g = sub[sub["arm"] == "Base"].set_index("stream")
        summary["paired_vs_base"][mp] = {}
        for arm in sorted(sub["arm"].unique()):
            if arm == "Base":
                continue
            g = sub[sub["arm"] == arm].set_index("stream").reindex(base_g.index)
            entry: dict[str, Any] = {}
            for met in ("f1", "pr_auc", "event_recall", "delay", "hold_fpr", "test_fpr"):
                d = (g[met] - base_g[met]).dropna().to_numpy(dtype=np.float64)
                entry[f"delta_{met}"] = float(d.mean()) if d.size else float("nan")
                entry[f"ci_{met}"] = _bootstrap_ci(d)
                entry[f"p_{met}"] = float(wilcoxon(d).pvalue) if d.size and not np.allclose(d, 0) else 1.0
            summary["paired_vs_base"][mp][arm] = entry
    return summary


def main() -> None:
    out_dir = ROOT / "reports" / "latent_diagnosis"
    out_csv = out_dir / "lite_compact_validation_dev19.csv"
    out_json = out_dir / "lite_compact_validation_dev19_summary.json"
    sweep_csv = out_dir / "lite_parsimony_sweep_dev19.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    schedule = _build_schedule("dev19_4block")
    panel = PositionDriftLitePanel(context_size=C, suspect_size=S)
    cfg = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)

    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict(orient="records") if out_csv.exists() else []
    done = {(str(r["stream"]), int(r["seed"]), str(r["arm"])) for r in rows}

    # Pre-seed Base rows from prior sweep if available and not yet in out_csv (measuring Base CPU latency once/stream)
    base_df = pd.read_csv(sweep_csv) if sweep_csv.exists() else pd.DataFrame()
    base_lookup = base_df[base_df["arm"] == "Base"] if len(base_df) else pd.DataFrame()
    t_start = time.perf_counter()

    for idx, (ds, ch, seeds) in enumerate(schedule, start=1):
        key = f"{ds}:{ch}"
        train, test, y = load_stream(ds, ch)
        sp = _split_reclaim_helpers(train, test)
        k_ch = int(train.shape[1])

        # Measure Base single-thread CPU latency once per stream for apples-to-apples speed comparison
        base_model_cpu = LaminarJEPALiteModel(LaminarLiteEncoder(k_ch)).to(device)
        base_cpu_ms = _measure_cpu_window_ms(base_model_cpu, sp["va_w"], context_len=C)
        del base_model_cpu

        for sd in seeds:
            # 0. Base reference
            if (key, sd, "Base") not in done:
                match = base_lookup[(base_lookup["stream"] == key) & (base_lookup["seed"] == sd)] if len(base_lookup) else pd.DataFrame()
                if len(match) == 2:
                    n_cal_base = len(sp["va_w"]) // 2
                    for rec in match.to_dict(orient="records"):
                        rows.append({
                            "stream": key, "k_channels": k_ch, "seed": sd, "arm": "Base",
                            "mapping": rec["mapping"], "params_train": rec["params_train"],
                            "tot_mib": rec["tot_mib"], "batch_ms": rec["batch_ms"], "cpu_ms": base_cpu_ms,
                            "f1": rec["f1"], "pr_auc": rec["pr_auc"], "event_recall": rec["event_recall"],
                            "delay": rec["delay"], "hold_fpr": rec["hold_fpr"], "test_fpr": rec["test_fpr"],
                            "n_cal": n_cal_base,
                        })
                    done.add((key, sd, "Base"))

            # 1. Compact on exact same X_fit (covers FullZCA_Xq, SameSplit, SameSplit_u1e2, ReclaimCal)
            needed_same = ("Compact_FullZCA_Xq", "Compact_SameSplit", "Compact_SameSplit_u1e2", "Compact_ReclaimCal")
            if any((key, sd, a) not in done for a in needed_same):
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = _build_compact(k_ch, device)
                p_tr = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
                p_all = int(sum(p.numel() for p in model.parameters()))
                tot_mib = float((p_all * 4) / (1024.0 ** 2))
                _train_fixed_epochs(model, sp["tr_w"], cfg, epochs=15, device=device)
                model.fit_resolvent_whitening(sp["tr_w"], context_len=C, batch_size=512)
                batch_ms = _measure_gpu_batch_ms(model, sp["va_w"], context_len=C)
                cpu_ms = _measure_cpu_window_ms(model, sp["va_w"], context_len=C) if sd == seeds[0] else float("nan")

                tr_r = _extract_raw_and_white_cached(model, sp["tr_w"], context_len=C, batch_size=512)[0]
                q_r, q_wht = _extract_raw_and_white_cached(model, sp["q_w"], context_len=C, batch_size=512)
                va_r, va_wht = _extract_raw_and_white_cached(model, sp["va_w"], context_len=C, batch_size=512)
                te_r, te_wht = _extract_raw_and_white_cached(model, sp["te_w"], context_len=C, batch_size=512)
                cal_ext_r = _extract_raw_and_white_cached(model, sp["cal_ext_w"], context_len=C, batch_size=512)[0]
                hold_r = _extract_raw_and_white_cached(model, sp["hold_w"], context_len=C, batch_size=512)[0]
                del model

                meta = {"params_train": p_tr, "tot_mib": tot_mib, "batch_ms": batch_ms, "cpu_ms": cpu_ms}
                n_cal_w = len(va_r) // 2
                va_ew_full, te_ew_full = stabilize_whitened_subblocks(va_wht, te_wht, va_r, te_r, n_cal_w, q_wht, q_r)
                op3 = fit_horizon_whitening_operator(tr_r, mode="shared_kronecker_zca", reg=1e-3)
                op2 = fit_horizon_whitening_operator(tr_r, mode="shared_kronecker_zca", reg=1e-2)

                eval_map = {
                    "Compact_FullZCA_Xq": _score_standard_panel(panel, va_ew_full, te_ew_full, sp["len_va"], len(test), y),
                    "Compact_SameSplit": _score_standard_panel(
                        panel, apply_horizon_whitening_operator(va_r, op3), apply_horizon_whitening_operator(te_r, op3),
                        sp["len_va"], len(test), y,
                    ),
                    "Compact_SameSplit_u1e2": _score_standard_panel(
                        panel, apply_horizon_whitening_operator(va_r, op2), apply_horizon_whitening_operator(te_r, op2),
                        sp["len_va"], len(test), y,
                    ),
                    "Compact_ReclaimCal": _score_explicit_cal_hold(
                        apply_horizon_whitening_operator(cal_ext_r, op3),
                        apply_horizon_whitening_operator(hold_r, op3),
                        apply_horizon_whitening_operator(te_r, op3),
                        sp["len_cal_ext"], sp["len_hold"], len(test), y,
                    ),
                }
                for arm_name, res in eval_map.items():
                    if (key, sd, arm_name) not in done:
                        for mp, vals in res.items():
                            rows.append({"stream": key, "k_channels": k_ch, "seed": sd, "arm": arm_name,
                                         "mapping": mp, **meta, **vals})
                        done.add((key, sd, arm_name))

            # 2. Compact reclaiming X_q into X_fit (exact same X_cal & X_hold)
            if (key, sd, "Compact_ReclaimFit") not in done:
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = _build_compact(k_ch, device)
                p_tr = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
                p_all = int(sum(p.numel() for p in model.parameters()))
                tot_mib = float((p_all * 4) / (1024.0 ** 2))
                _train_fixed_epochs(model, sp["tr_ext_w"], cfg, epochs=15, device=device)
                batch_ms = _measure_gpu_batch_ms(model, sp["va_ext_w"], context_len=C)
                tr_r = _extract_raw_and_white_cached(model, sp["tr_ext_w"], context_len=C, batch_size=512)[0]
                va_r = _extract_raw_and_white_cached(model, sp["va_ext_w"], context_len=C, batch_size=512)[0]
                te_r = _extract_raw_and_white_cached(model, sp["te_ext_w"], context_len=C, batch_size=512)[0]
                del model
                op3 = fit_horizon_whitening_operator(tr_r, mode="shared_kronecker_zca", reg=1e-3)
                res = _score_standard_panel(
                    panel, apply_horizon_whitening_operator(va_r, op3), apply_horizon_whitening_operator(te_r, op3),
                    sp["len_va"], len(test), y,
                )
                for mp, vals in res.items():
                    rows.append({"stream": key, "k_channels": k_ch, "seed": sd, "arm": "Compact_ReclaimFit",
                                 "mapping": mp, "params_train": p_tr, "tot_mib": tot_mib,
                                 "batch_ms": batch_ms, "cpu_ms": float("nan"), **vals})
                done.add((key, sd, "Compact_ReclaimFit"))
            atomic_write_csv(pd.DataFrame(rows), out_csv)
        elapsed = time.perf_counter() - t_start
        print(f"[{idx:2d}/{len(schedule)}] {key:22s} done | elapsed={elapsed:.1f}s", flush=True)

    summary = _summarize(pd.DataFrame(rows))
    atomic_write_json(summary, out_json)
    print("\n=== COMPACT VALIDATION SUMMARY WRITTEN ===", out_json, flush=True)


if __name__ == "__main__":
    main()
