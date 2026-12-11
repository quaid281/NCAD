#!/usr/bin/env python3
"""R7 Frozen Prospective Holdout Validation on Never-Seen Datasets (CICIDS, MITDB, SVDB).

Evaluates the frozen Laminar-JEPA-Lite 128-dial Relational-Transition panel (and matched
same-checkpoint controls) on 131 genuinely unseen multivariate streams using identical
5-block chronological splits (panel fitted strictly on `(X_sel, X_q)`).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reviewer_analyses.run_matched_budget_archive import _series
from scripts.run_laminar_paired_benchmarks import (
    C, S, _fast_val_checkpoint_train, load_stream,
)
from scripts.tnnls_revision.common_eval import atomic_write_csv
from scripts.tnnls_revision.r6_audit.common_r6 import eval_curve_and_rules, saliency_rms_np
from scripts.tnnls_revision.run_r4_audit_experiments import (
    _eval_dials, _fast_segs, _split_nominal_5block_post,
)
from scripts.tnnls_revision.run_r5_confound_and_chance_audit import SEEDS_3
from src.config import CSMConfig
from src.engine.trainer import build_ts_jepa_model
from src.models.laminar_lite import LaminarJEPALiteModel
from src.scoring.circuit_breaker_panel import stabilize_whitened_subblocks
from src.scoring.relational_dial_panel import (
    RelationalTransitionDialPanel,
    SelectiveSSMRelDialPanel,
)

PROSPECTIVE_DATASETS = ("cicids", "MITDB", "SVDB")


def discover_prospective_streams(datasets: tuple[str, ...] = PROSPECTIVE_DATASETS) -> list[tuple[str, str]]:
    """Return sorted `(dataset, channel)` pairs with valid anomaly labels and >=1200 nominal rows."""
    pairs: list[tuple[str, str]] = []
    data_root = ROOT / "mTSBench_data"
    for ds in datasets:
        ds_dir = data_root / ds
        if not ds_dir.is_dir():
            continue
        pat = re.compile(rf"^(?:{re.escape(ds)}_)?(.+)_train\.csv$")
        for tr_path in sorted(ds_dir.glob("*_train.csv")):
            m = pat.match(tr_path.name)
            if not m:
                continue
            ch = m.group(1)
            te_path = ds_dir / tr_path.name.replace("_train.csv", "_test.csv")
            if not te_path.exists():
                continue
            # Quick header/length check without loading all columns
            with open(tr_path, "r", encoding="utf-8", errors="ignore") as f:
                n_tr = sum(1 for _ in f) - 1
            if n_tr < 1200:
                continue
            te_lbl = pd.read_csv(te_path, usecols=lambda c: c in ("is_anomaly", "label", "labels"))
            if te_lbl.empty or int((te_lbl.iloc[:, 0].to_numpy() > 0).sum()) == 0:
                continue
            pairs.append((ds, ch))
    return pairs


def _run_one_prospective(
    ds: str, ch: str, seed: int, sp: dict[str, Any], y: np.ndarray, k_ch: int, t_nom: int,
    device: torch.device, rows: list[dict[str, Any]],
) -> None:
    tr_w, val_mon_w, va_w, te_w = sp["tr_w"], sp["val_mon_w"], sp["va_w"], sp["te_w"]
    len_va, len_test = sp["len_va"], sp["len_test"]
    n_cal_w = len(va_w) // 2

    torch.manual_seed(seed); np.random.seed(seed)
    cfg_l = CSMConfig(model_type="laminar_jepa_lite", context_size=C, suspect_size=S, latent_dim=32)
    m_l = build_ts_jepa_model(cfg_l, input_dim=k_ch, device=device)
    assert isinstance(m_l, LaminarJEPALiteModel)
    _fast_val_checkpoint_train(m_l, tr_w, val_mon_w, cfg_l, device, epochs=12, patience=4)
    m_l.fit_resolvent_whitening(tr_w, context_len=C, batch_size=512)
    post_raw, post_white = m_l.extract_raw_and_whitened_residuals(sp["post_w"], context_len=C, batch_size=2048)
    te_raw, te_white = m_l.extract_raw_and_whitened_residuals(te_w, context_len=C, batch_size=2048)
    del m_l

    sel_end = int(sp["n_sel_w"])
    sel_start = max(0, sel_end - 2048)
    sel_raw, sel_white = post_raw[sel_start:sel_end], post_white[sel_start:sel_end]
    q_raw, q_white = post_raw[sp["q_start"] : sp["q_end"]], post_white[sp["q_start"] : sp["q_end"]]
    va_raw, va_white = post_raw[sp["offset_va"] :], post_white[sp["offset_va"] :]
    va_ew, te_ew = stabilize_whitened_subblocks(va_white, te_white, va_raw, te_raw, n_cal_w, q_white, q_raw)
    q_ew, _ = stabilize_whitened_subblocks(q_white, te_white[:2], q_raw, te_raw[:2], n_cal_w, q_white, q_raw)
    sel_ew, _ = stabilize_whitened_subblocks(sel_white, te_white[:2], sel_raw, te_raw[:2], n_cal_w, q_white, q_raw)

    res_lite = _eval_dials(va_ew, te_ew, n_cal_w, len_va, len_test, y, True, False, S)["trailing"]
    y_tl = res_lite["y_tl"]
    segs = _fast_segs(y_tl)
    win_norm = np.sqrt(np.mean(va_ew ** 2, axis=(1, 2)))
    ks_norm = float(stats.ks_2samp(win_norm[:n_cal_w], win_norm[n_cal_w + S :]).statistic) if len(win_norm) > n_cal_w + S + 10 else float("nan")
    meta = {
        "dataset": ds, "channel": ch, "k_channels": k_ch, "t_nom": t_nom, "seed": seed,
        "n_cal": float(n_cal_w), "ks_norm": ks_norm, "lite_hold_fpr": float(res_lite["hold_fpr"]),
    }

    eval_curve_and_rules(
        meta, "Lite_ZCA_Quorum", res_lite["cal"], res_lite["hold"], res_lite["test"],
        y_tl, segs, seed, rows, deployed_th=float(res_lite["th"]),
    )

    pairs: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = [
        ("Lite_Raw_L2", (np.sqrt(np.mean(va_raw ** 2, axis=(1, 2))), np.sqrt(np.mean(te_raw ** 2, axis=(1, 2))))),
        ("Lite_ZCA_Mahal_L2", (np.sqrt(np.mean(va_ew ** 2, axis=(1, 2))), np.sqrt(np.mean(te_ew ** 2, axis=(1, 2))))),
        ("Lite_ZCA_Softmax", (saliency_rms_np(va_ew.reshape(len(va_ew), -1)), saliency_rms_np(te_ew.reshape(len(te_ew), -1)))),
    ]
    for pname, panel in (
        ("Lite_128Dial_RelTrans", RelationalTransitionDialPanel()),
        ("Lite_128Dial_SSM", SelectiveSSMRelDialPanel(peer_weight=0.0)),
    ):
        panel.fit(sel_ew, q_ew)
        p_va = np.concatenate([panel.score_windows(va_ew[:n_cal_w]), panel.score_windows(va_ew[n_cal_w:])])
        p_te = panel.score_windows(te_ew)
        pairs.append((pname, (p_va, p_te)))

    for mname, ws_pair in pairs:
        v_s, t_s, _ = _series(ws_pair, len_va, len_test, "trailing")
        h_s = len(v_s) // 2
        eval_curve_and_rules(meta, mname, v_s[:h_s], v_s[h_s + S :], t_s, y_tl, segs, seed, rows, include_spot=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--datasets", nargs="+", default=list(PROSPECTIVE_DATASETS))
    ap.add_argument("--one-per-dataset", action="store_true")
    ap.add_argument("--prefix", type=str, default="r7_prospective")
    args = ap.parse_args()

    rep = ROOT / "reports"
    suf = f"shard{args.shard_id}.csv" if args.num_shards > 1 else "smoke.csv"
    out_csv = rep / f"{args.prefix}_{suf}"
    rows: list[dict[str, Any]] = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(str(r["dataset"]), str(r["channel"]), int(r["seed"])) for r in rows if r["model"] == "Lite_128Dial_RelTrans" and r["rule"] == "cal0.005"}

    sched = discover_prospective_streams(tuple(args.datasets))
    if args.one_per_dataset:
        seen_ds: set[str] = set()
        picked: list[tuple[str, str]] = []
        for ds, ch in sched:
            if ds not in seen_ds:
                picked.append((ds, ch))
                seen_ds.add(ds)
        sched = picked
    if args.num_shards > 1:
        sched = [it for i, it in enumerate(sched) if i % args.num_shards == args.shard_id]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(sched, start=1):
        need = [sd for sd in SEEDS_3 if (ds, ch, sd) not in done]
        if not need:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        for sd in need:
            _run_one_prospective(ds, ch, sd, sp, y, int(train.shape[1]), int(len(train)), device, rows)
            done.add((ds, ch, sd))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[{args.prefix.upper()} S{args.shard_id} {idx:3d}/{len(sched)}] {ds}:{ch} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
