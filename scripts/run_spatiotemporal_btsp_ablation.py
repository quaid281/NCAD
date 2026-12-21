#!/usr/bin/env python3
"""Ablate SpatioTemporal CA3 Encoders vs. frozen Spatial NeuralBTSP on temporal probes & dev19.

Strictly dev-only ([INV-FROZEN-DEV-ONLY]): tests 3 synthetic purely-temporal
contextual probes (where cross-channel ratios remain valid at every instant t)
and the 19-stream development suite (dev19).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_laminar_paired_benchmarks import W, load_stream
from scripts.run_two_tier_ablation import _to_trailing_points
from scripts.run_unified_btsp_ablation import _resolve_unified_streams
from scripts.tnnls_revision.common_eval import _rate_threshold, atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.r9_revision.metrics_r9 import exact_pauc_er
from scripts.tnnls_revision.run_r4_audit_experiments import _fast_event_stats, _fast_segs, _split_nominal_5block_post
from src.models.neural_btsp import TwoPopNeuralBTSPModel
from src.models.spatiotemporal_btsp import SpatioTemporalNeuralBTSPModel


def _make_synthetic_temporal_probes() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Construct 3 purely temporal contextual anomalies where cross-channel ratios stay intact."""
    rng = np.random.default_rng(1234)
    probes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    n_tr, n_te = 2400, 1800
    t_tr = np.arange(n_tr, dtype=np.float64)
    t_te = np.arange(n_te, dtype=np.float64)

    # 1. Lockstep frequency doubling (all K=8 channels stay in exact fixed cross-channel ratio!)
    gains = np.array([1.0, -0.8, 1.2, 0.5, -1.1, 0.7, 0.9, -0.6])
    phase_tr = 2.0 * np.pi * t_tr / 24.0
    tr1 = np.sin(phase_tr)[:, None] * gains[None, :] + 0.05 * rng.normal(size=(n_tr, 8))
    freq_te = np.full(n_te, 2.0 * np.pi / 24.0)
    freq_te[900:1150] = 2.0 * np.pi / 8.0  # 3x faster oscillation in exact lockstep
    phase_te = np.cumsum(freq_te)
    te1 = np.sin(phase_te)[:, None] * gains[None, :] + 0.05 * rng.normal(size=(n_te, 8))
    y1 = np.zeros(n_te, dtype=np.float32)
    y1[900:1150] = 1.0
    probes.append(("synth:lockstep_freq_shift", tr1.astype(np.float32), te1.astype(np.float32), y1))

    # 2. Lockstep waveform shape/sawtooth-flip (same amplitude & exact cross-channel ratios)
    tr2 = np.sin(phase_tr)[:, None] * gains[None, :] + 0.05 * rng.normal(size=(n_tr, 8))
    base_te2 = np.sin(2.0 * np.pi * t_te / 24.0)
    # Replace sine with sharp triangle/square burst of identical amplitude in lockstep
    anom_wave = np.sign(np.sin(2.0 * np.pi * t_te / 10.0)) * 0.95
    sig_te2 = base_te2.copy()
    sig_te2[900:1100] = anom_wave[900:1100]
    te2 = sig_te2[:, None] * gains[None, :] + 0.05 * rng.normal(size=(n_te, 8))
    y2 = np.zeros(n_te, dtype=np.float32)
    y2[900:1100] = 1.0
    probes.append(("synth:lockstep_wave_shape", tr2.astype(np.float32), te2.astype(np.float32), y2))

    # 3. Univariate K=1 periodic pulse train with missing/extra beat timing fault
    tr3 = (np.sin(2.0 * np.pi * t_tr / 20.0) + 0.05 * rng.normal(size=n_tr))[:, None]
    sig3 = np.sin(2.0 * np.pi * t_te / 20.0)
    sig3[900:1080] = np.sin(2.0 * np.pi * t_te[900:1080] / 6.0)
    te3 = (sig3 + 0.05 * rng.normal(size=n_te))[:, None]
    y3 = np.zeros(n_te, dtype=np.float32)
    y3[900:1080] = 1.0
    probes.append(("synth:k1_rhythm_shift", tr3.astype(np.float32), te3.astype(np.float32), y3))

    return probes


def _eval_stream(
    s_key: str,
    ds: str,
    tr: np.ndarray,
    te: np.ndarray,
    y: np.ndarray,
    seeds: list[int],
    device: torch.device,
) -> list[dict[str, Any]]:
    sp = _split_nominal_5block_post(tr, te)
    tr_w, post_w, va_w, te_w = sp["tr_w"], sp["post_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal = len(va_w) // 2
    sel_end = int(sp["n_sel_w"])
    sel_w = post_w[max(0, sel_end - 2048) : sel_end]
    q_w = post_w[sp["q_start"] : sp["q_end"]]
    cal_w, hold_w = va_w[:n_cal], va_w[n_cal:]
    y_tl = y[W - 1 :] if len(y) > W - 1 else y
    segs = _fast_segs(y_tl > 0.5)
    pos, nom = y_tl > 0.5, ~(y_tl > 0.5)
    k_ch = int(tr.shape[1])

    rows: list[dict[str, Any]] = []
    specs = [
        ("Spatial_BTSP_V1", lambda: TwoPopNeuralBTSPModel(input_dim=k_ch)),
        ("ST_PeerTCN_BTSP", lambda: SpatioTemporalNeuralBTSPModel(input_dim=k_ch, temporal_mode="peer_tcn")),
        ("ST_SelfLag_BTSP", lambda: SpatioTemporalNeuralBTSPModel(input_dim=k_ch, temporal_mode="self_lag_tcn")),
    ]
    for sd in seeds:
        for arm, ctor in specs:
            t0 = time.perf_counter()
            m = ctor().to(device)
            tel = m.fit_two_phase(tr_w, sel_w, q_w, device, seed=sd)
            sc_c, _ = m.score_block(cal_w, enable_plasticity=True)
            sc_h, _ = m.score_block(hold_w, enable_plasticity=True)
            sc_t, info = m.score_block(te_w, enable_plasticity=True)
            c_pt, h_pt, t_pt = _to_trailing_points(sc_c, sc_h, sc_t, len_va, len_test)
            tau = float(_rate_threshold(c_pt, 0.005))
            p_d = exact_pauc_er(t_pt, pos, segs)
            pred = (t_pt > tau).astype(np.int8)
            tp = int(np.sum((pred > 0) & pos))
            fp = int(np.sum((pred > 0) & nom))
            fn = int(np.sum((pred == 0) & pos))
            denom = 2 * tp + fp + fn
            f1 = float(2 * tp / denom) if denom > 0 else 0.0
            ev_rec, delay = _fast_event_stats(segs, pred)
            rows.append(
                {
                    "stream": s_key,
                    "dataset": ds,
                    "k_channels": k_ch,
                    "seed": sd,
                    "arm": arm,
                    "exact_pauc_05": float(p_d["exact_pauc_05"]),
                    "exact_pauc_01": float(p_d["exact_pauc_01"]),
                    "event_recall": float(ev_rec),
                    "f1": float(f1),
                    "test_fpr": float(np.mean(t_pt[nom] > tau)) if np.any(nom) else float("nan"),
                    "hold_fpr": float(np.mean(h_pt > tau)) if len(h_pt) else float("nan"),
                    "mean_delay": float(delay),
                    "learned_eta": float(tel.get("learned_eta", 0.0)),
                    "max_abs_w": float(info.get("max_abs_w", 0.0)),
                    "n_params": int(sum(p.numel() for p in m.parameters())),
                    "sec": float(time.perf_counter() - t0),
                }
            )
            del m
    return rows


def _print_summary(df: pd.DataFrame) -> None:
    for grp_name, sub in [
        ("SYNTHETIC TEMPORAL PROBES", df[df["dataset"] == "synth_temporal"]),
        ("DEV19 REAL (19 streams)", df[df["dataset"] != "synth_temporal"]),
    ]:
        if sub.empty:
            continue
        s = sub.groupby(["arm", "dataset", "stream"], as_index=False).mean(numeric_only=True)
        print(f"\n=== {grp_name} ===", flush=True)
        if grp_name.startswith("SYNTH"):
            print(
                s[["stream", "arm", "exact_pauc_05", "event_recall", "f1", "test_fpr", "learned_eta"]]
                .round(4)
                .to_string(index=False),
                flush=True,
            )
        else:
            print(
                s.groupby("arm")[["exact_pauc_05", "exact_pauc_01", "event_recall", "f1", "test_fpr", "hold_fpr", "n_params"]]
                .mean()
                .round(4)
                .to_string(),
                flush=True,
            )
            print("\nPer-dataset dev19 breakdown:", flush=True)
            print(
                s.groupby(["dataset", "arm"])[["exact_pauc_05", "event_recall", "f1", "test_fpr"]]
                .mean()
                .round(4)
                .to_string(),
                flush=True,
            )

            base = s[s["arm"] == "Spatial_BTSP_V1"].set_index("stream")
            for arm in ("ST_PeerTCN_BTSP", "ST_SelfLag_BTSP"):
                cand = s[s["arm"] == arm].set_index("stream")
                common = base.index.intersection(cand.index)
                d5 = (cand.loc[common, "exact_pauc_05"] - base.loc[common, "exact_pauc_05"]).to_numpy(float)
                der = (cand.loc[common, "event_recall"] - base.loc[common, "event_recall"]).to_numpy(float)
                p5 = float(stats.wilcoxon(d5).pvalue) if np.any(np.abs(d5) > 1e-12) else 1.0
                per = float(stats.wilcoxon(der).pvalue) if np.any(np.abs(der) > 1e-12) else 1.0
                print(
                    f"  Paired {arm} vs Spatial_BTSP_V1: d_pAUC5={d5.mean():+.4f} (p={p5:.4g}), d_ER={der.mean():+.4f} (p={per:.4g})",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate SpatioTemporal CA3 BTSP on temporal probes and dev19.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--synth-only", action="store_true")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    out_csv = ROOT / "reports" / "st_ca3_ablation_dev19.csv"
    if args.merge_shards:
        parts = sorted((ROOT / "reports").glob("st_ca3_ablation_dev19_shard*.csv"))
        synth_csv = ROOT / "reports" / "st_ca3_ablation_synth.csv"
        dfs = ([pd.read_csv(synth_csv)] if synth_csv.exists() else []) + [pd.read_csv(p) for p in parts]
        df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["stream", "seed", "arm"], keep="last")
        atomic_write_csv(df, out_csv)
        _print_summary(df)
        atomic_write_json({"rows": len(df), "csv": str(out_csv)}, ROOT / "reports" / "st_ca3_ablation_dev19_summary.json")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.synth_only:
        print("=== Running 3 Synthetic Purely-Temporal Contextual Probes ===", flush=True)
        synth_rows: list[dict[str, Any]] = []
        for s_key, tr, te, y in _make_synthetic_temporal_probes():
            synth_rows.extend(_eval_stream(s_key, "synth_temporal", tr, te, y, args.seeds, device))
        df_s = pd.DataFrame(synth_rows)
        atomic_write_csv(df_s, ROOT / "reports" / "st_ca3_ablation_synth.csv")
        _print_summary(df_s)
        return

    target_csv = (
        ROOT / "reports" / f"st_ca3_ablation_dev19_shard{args.shard_idx}.csv"
        if args.num_shards > 1
        else out_csv
    )
    all_rows: list[dict[str, Any]] = pd.read_csv(target_csv).to_dict("records") if target_csv.exists() else []
    done_streams = {str(r["stream"]) for r in all_rows}

    streams = _resolve_unified_streams("dev19", None)
    if args.num_shards > 1:
        streams = [s for i, s in enumerate(streams) if i % args.num_shards == args.shard_idx]
    print(f"=== Running dev19 shard {args.shard_idx}/{args.num_shards} ({len(streams)} streams x {len(args.seeds)} seeds) ===", flush=True)
    for i, (ds, ch) in enumerate(streams, start=1):
        s_key = f"{ds}:{ch}"
        if s_key in done_streams:
            print(f"  [{i:2d}/{len(streams)}] {s_key} cached", flush=True)
            continue
        t_s = time.perf_counter()
        tr, te, y = load_stream(ds, ch)
        all_rows.extend(_eval_stream(s_key, ds, tr, te, y, args.seeds, device))
        atomic_write_csv(pd.DataFrame(all_rows), target_csv)
        print(f"  [{i:2d}/{len(streams)}] {s_key} done ({time.perf_counter() - t_s:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    if args.num_shards == 1:
        _print_summary(df)
        atomic_write_json({"rows": len(df), "csv": str(out_csv)}, ROOT / "reports" / "st_ca3_ablation_dev19_summary.json")


if __name__ == "__main__":
    main()
