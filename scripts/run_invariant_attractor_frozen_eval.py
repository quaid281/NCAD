#!/usr/bin/env python3
"""Frozen 249-stream GPU evaluation of Gem 1 (QuotientScoreAttractor + controls).

Evaluates the exact Dev-19-frozen hyperparameters ([INV-FROZEN-DEV-ONLY]) across
untouched Archive-118 (n=118) and Holdout-131 (n=131) under identical 5-block
chronological splits, 64-step isolation gaps, seeds {42, 123, 456}, and static
cal0.005 / SPOT rules used in `scripts/run_galilean_ljepa_frozen_eval.py`.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.35")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# CRITICAL IMPORT ORDER: import `src.models` BEFORE `scripts.tnnls_revision` / `src.scoring`.
from src.data.data_loader import DataLoader
from src.models.invariant_attractor import (
    DEFAULT_WIN_LEN,
    QuotientGaussianControl,
    QuotientScoreAttractor,
)

from scripts.run_fluid_sota_benchmark import _discover_suite_streams
from scripts.run_fluid_v2_dev19_bakeoff import _record_scores
from scripts.run_galilean_ljepa_frozen_eval import (
    HOLD_GROUPS,
    REFS,
    SEEDS,
    SUITE_N,
    _summarize_frame,
)
from scripts.run_laminar_paired_benchmarks import _standardize_arrays, load_stream
from scripts.tnnls_revision.common_eval import atomic_write_csv, atomic_write_json
from scripts.tnnls_revision.run_r4_audit_experiments import _split_nominal_5block_post

MAX_TR_WIN: int = 1536
ENC_BATCH: int = 2048
SCORE_BATCH: int = 8192
GEM1_ARMS: tuple[str, ...] = (
    "Gem1_QuotientScoreAttractor",
    "Control_QuotientGaussian",
    "Gem1_Untrained_DSM",
    "Gem1_FrozenEnc",
)
EXTRA_REFS: dict[str, tuple[tuple[str, tuple[str, ...], str], ...]] = {
    "archive118": (
        ("reports/galilean_ljepa_arch118.csv", ("Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "Unwhitened_MultiLagDiff_ZeroPred"), ""),
        ("reports/centered_sota_arch118.csv", ("Centered_TimesNet", "Centered_CATCH"), ""),
    ),
    "holdout131": (
        ("reports/galilean_ljepa_holdout131.csv", ("Galilean_LJEPA_Base_ZCA", "Galilean_LJEPA_Untrained_Rand", "Unwhitened_MultiLagDiff_ZeroPred"), ""),
        ("reports/centered_sota_holdout131.csv", ("Centered_CATCH",), ""),
    ),
}


def make_tr64_windows(train: np.ndarray, max_tr_win: int = MAX_TR_WIN) -> np.ndarray:
    """Extract strictly X_fit W=64 training windows matching `_split_nominal_5block_post`."""
    n_tot = len(train)
    n_fit = (n_tot - int(n_tot * 0.35)) - max(416, int(n_tot * 0.22))
    tr_s = _standardize_arrays(train[:n_fit])[0]
    step = max(1, (len(tr_s) - DEFAULT_WIN_LEN) // max_tr_win)
    tr64 = DataLoader.create_windows(tr_s, DEFAULT_WIN_LEN, step=step, copy=False)
    if len(tr64) > max_tr_win:
        tr64 = tr64[np.linspace(0, len(tr64) - 1, max_tr_win, dtype=int)]
    return np.ascontiguousarray(tr64, dtype=np.float32)


@torch.inference_mode()
def chunked_score_latents(model: QuotientScoreAttractor, z_cpu: torch.Tensor, batch_size: int = SCORE_BATCH) -> np.ndarray:
    """Evaluate `||s_phi(z, sigma_min)||_2` in bounded chunks to avoid large-stream VRAM spikes."""
    if len(z_cpu) == 0:
        return np.empty(0, dtype=np.float32)
    dev = next(model.parameters()).device
    model.eval()
    parts = [
        model.score_latents(z_cpu[i : i + batch_size].to(dev, non_blocking=True)).detach().cpu().numpy()
        for i in range(0, len(z_cpu), batch_size)
    ]
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


class FrozenGem1Bundle:
    """Fits the 4 Dev-19-frozen Gem 1 arms once per (stream, seed) on GPU or CPU."""

    def __init__(self, tr64: np.ndarray, val64: np.ndarray, k_ch: int, seed: int, device: torch.device) -> None:
        self.device = device
        self.times: dict[str, float] = {}
        self.params: dict[str, int] = {}

        t0 = time.perf_counter()
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.gem1 = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN).to(device)
        self.init_score_sd = {k: v.detach().cpu().clone() for k, v in self.gem1.score_net.state_dict().items()}
        self.gem1.fit_nominal(tr64, val64, seed=int(seed), vicreg_epochs=6, dsm_epochs=60)
        self.trained_score_sd = {k: v.detach().cpu().clone() for k, v in self.gem1.score_net.state_dict().items()}
        z_tr1 = self.gem1.encode_windows(tr64, batch_size=ENC_BATCH)
        self.ctrl_gauss = QuotientGaussianControl().fit_latents(z_tr1)
        dt1 = float(time.perf_counter() - t0)
        self.times["Gem1_QuotientScoreAttractor"] = dt1
        self.times["Control_QuotientGaussian"] = dt1
        self.times["Gem1_Untrained_DSM"] = dt1
        self.params["Gem1_QuotientScoreAttractor"] = self.gem1.n_params
        self.params["Gem1_Untrained_DSM"] = self.gem1.n_params
        self.params["Control_QuotientGaussian"] = self.gem1.encoder_params

        t0 = time.perf_counter()
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.gem1_frozen = QuotientScoreAttractor(input_dim=k_ch, win_len=DEFAULT_WIN_LEN).to(device)
        self.gem1_frozen.fit_nominal(tr64, val64, seed=int(seed), vicreg_epochs=0, dsm_epochs=60)
        dt_f = float(time.perf_counter() - t0)
        self.times["Gem1_FrozenEnc"] = dt_f
        self.params["Gem1_FrozenEnc"] = self.gem1_frozen.n_params

    def score_all(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        w64 = windows[:, -DEFAULT_WIN_LEN:, :]
        z1 = self.gem1.encode_windows(w64, batch_size=ENC_BATCH)
        zf = self.gem1_frozen.encode_windows(w64, batch_size=ENC_BATCH)
        self.gem1.score_net.load_state_dict({k: v.to(self.device) for k, v in self.trained_score_sd.items()})
        s_g1 = chunked_score_latents(self.gem1, z1)
        self.gem1.score_net.load_state_dict({k: v.to(self.device) for k, v in self.init_score_sd.items()})
        s_untr = chunked_score_latents(self.gem1, z1)
        self.gem1.score_net.load_state_dict({k: v.to(self.device) for k, v in self.trained_score_sd.items()})
        s_froz = chunked_score_latents(self.gem1_frozen, zf)
        return {
            "Gem1_QuotientScoreAttractor": s_g1,
            "Control_QuotientGaussian": self.ctrl_gauss.score_latents(z1),
            "Gem1_Untrained_DSM": s_untr,
            "Gem1_FrozenEnc": s_froz,
        }


def run_suite(
    suite: str,
    out_csv: Path,
    seeds: tuple[int, ...],
    device: torch.device,
    *,
    resume: bool = True,
    max_streams: Optional[int] = None,
) -> pd.DataFrame:
    streams = _discover_suite_streams(suite)
    if len(streams) != SUITE_N[suite]:
        raise RuntimeError(f"Expected {SUITE_N[suite]} streams for {suite}, got {len(streams)}.")
    if max_streams is not None:
        streams = streams[:max_streams]
    rows: list[dict[str, Any]] = (
        pd.read_csv(out_csv, dtype={"dataset": str, "channel": str}).to_dict("records")
        if (resume and out_csv.exists())
        else []
    )
    done = {
        (str(r["dataset"]), str(r["channel"]), int(r["seed"]), str(r["model"]))
        for r in rows
        if r.get("rule") == "cal0.005"
    }
    t0 = time.perf_counter()
    for idx, (ds, ch) in enumerate(streams, start=1):
        todo_seeds = [int(sd) for sd in seeds if any((str(ds), str(ch), int(sd), arm) not in done for arm in GEM1_ARMS)]
        if not todo_seeds:
            continue
        train, test, y = load_stream(ds, ch)
        sp = _split_nominal_5block_post(train, test)
        tr64 = make_tr64_windows(train)
        val64 = np.ascontiguousarray(sp["val_mon_w"][:, -DEFAULT_WIN_LEN:, :], dtype=np.float32)
        va_w = sp["post_w"][int(sp["offset_va"]) :]
        k_ch, t_nom = int(train.shape[1]), int(len(train))
        del train, test
        cache: dict[str, Any] = {}
        for sd in todo_seeds:
            bundle = FrozenGem1Bundle(tr64, val64, k_ch, sd, device)
            t_sc = time.perf_counter()
            va_all = bundle.score_all(va_w)
            te_all = bundle.score_all(sp["te_w"])
            dt_sc = float(time.perf_counter() - t_sc) / float(len(GEM1_ARMS))
            for arm in GEM1_ARMS:
                if (str(ds), str(ch), sd, arm) in done:
                    continue
                _record_scores(
                    arm, va_all[arm], te_all[arm], sp, ds, ch, k_ch, t_nom,
                    sd, bundle.params[arm], bundle.times[arm] + dt_sc, y, cache, rows,
                )
                done.add((str(ds), str(ch), sd, arm))
            del bundle, va_all, te_all
        del sp, tr64, val64, va_w, y, cache
        gc.collect()
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        vram = float(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0
        print(
            f"[GEM1 {suite.upper()} {idx:3d}/{len(streams)}] {ds}:{ch:18s} K={k_ch:2d} "
            f"({time.perf_counter() - t0:.1f}s, peakVRAM={vram:.0f}MB)",
            flush=True,
        )
    return pd.DataFrame(rows)


def _load_with_all_refs(suite: str, new_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    df_new = pd.read_csv(new_csv, dtype={"dataset": str, "channel": str})
    df_new["stream"] = df_new["dataset"].astype(str) + ":" + df_new["channel"].astype(str)
    seen_models = set(df_new["model"].unique())
    streams = set(df_new["stream"].unique())
    frames, loaded = [df_new], []
    for pat, keep, prefix in EXTRA_REFS[suite] + REFS[suite]:
        paths = sorted(glob.glob(str(ROOT / pat)))
        if not paths:
            continue
        ref = pd.concat([pd.read_csv(p, dtype={"dataset": str, "channel": str}) for p in paths], ignore_index=True)
        ref["stream"] = ref["dataset"].astype(str) + ":" + ref["channel"].astype(str)
        sub = ref[ref["model"].isin(keep) & ref["stream"].isin(streams)].copy()
        sub["model"] = prefix + sub["model"].astype(str)
        sub = sub[~sub["model"].isin(seen_models)]
        if not sub.empty:
            frames.append(sub)
            seen_models.update(sub["model"].unique())
            loaded.append(pat)
        del ref
    return pd.concat(frames, ignore_index=True), loaded


def summarize_all(arch_csv: Path, hold_csv: Path, out_json: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "meta": {
            "arms": list(GEM1_ARMS),
            "seeds": list(seeds),
            "win_len": DEFAULT_WIN_LEN,
            "frozen_from": "reports/invariant_attractor_dev19_3seed.json",
        }
    }
    focals = ["Gem1_QuotientScoreAttractor", "Control_QuotientGaussian"]
    if arch_csv.exists():
        df_a, loaded_a = _load_with_all_refs("archive118", arch_csv)
        payload["archive118"] = {"loaded_refs": loaded_a, **_summarize_frame(df_a, focals, "ARCHIVE-118")}
    if hold_csv.exists():
        df_h, loaded_h = _load_with_all_refs("holdout131", hold_csv)
        payload["holdout131"] = {
            "loaded_refs": loaded_h,
            **_summarize_frame(df_h, focals, "HOLDOUT-131", groups=HOLD_GROUPS),
        }
    atomic_write_json(payload, out_json)
    print(f"\nSaved atomic 249-stream summary JSON -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("archive118", "holdout131", "summarize", "all"), default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-streams", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    tag = "_smoke" if args.smoke else ""
    arch_csv = ROOT / "reports" / f"invariant_attractor_arch118{tag}.csv"
    hold_csv = ROOT / "reports" / f"invariant_attractor_holdout131{tag}.csv"
    out_json = ROOT / "reports" / f"invariant_attractor_frozen_summary{tag}.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s) for s in args.seeds)
    resume = not bool(args.no_resume)
    print(f"[GEM1-FROZEN] device={device} phase={args.phase} seeds={seeds} resume={resume}", flush=True)

    if args.phase in ("archive118", "all"):
        run_suite("archive118", arch_csv, seeds, device, resume=resume, max_streams=args.max_streams)
    if args.phase in ("holdout131", "all"):
        run_suite("holdout131", hold_csv, seeds, device, resume=resume, max_streams=args.max_streams)
    if args.phase in ("summarize", "all"):
        summarize_all(arch_csv, hold_csv, out_json, seeds)


if __name__ == "__main__":
    main()
